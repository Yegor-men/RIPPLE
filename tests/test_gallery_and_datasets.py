"""Shared character workflows, controlled gallery inputs, batching and profiling."""
import importlib
import json
from pathlib import Path

import pytest
import torch

from modules import gallery, inspection, training
from modules.character_data import CharacterImages, within_class_split
from modules.conditioning import ClassLabelConditioner
from modules.profiling import InferenceProfiler
from modules.ripple import RIPPLE


def test_omniglot_holdout_keeps_class_ids_without_overlapping_drawings(monkeypatch):
    class Dataset:
        _characters = ['alphabet/character01','alphabet/character02']
        _flat_character_images = [(str(index),label) for label in range(2) for index in range(20)]
        def __getitem__(self,index):
            return torch.zeros(3,4,4),self._flat_character_images[index][1]
    calls=[]
    def factory(*args,**kwargs):
        calls.append(kwargs)
        return Dataset()
    monkeypatch.setattr('modules.character_data.datasets.Omniglot',factory)
    train = CharacterImages('Omniglot',True,download=False)
    held = CharacterImages('Omniglot',False,download=False)
    assert len(train)==32 and len(held)==8
    assert not set(train.indices.tolist()) & set(held.indices.tolist())
    assert set(train.targets.tolist())==set(held.targets.tolist())=={0,1}
    assert all(call['background'] is True for call in calls)
    assert all(call['download'] is False for call in calls)
    assert train.num_classes==held.num_classes==2
    assert train[0][0].shape==(3,4,4)
    for label in range(2):
        assert int((train.targets==label).sum())==16
        assert int((held.targets==label).sum())==4


def test_split_is_repeatable_for_interleaved_classes():
    labels = torch.arange(3).repeat(20)
    training_indices = within_class_split(labels,True)
    validation_indices = within_class_split(labels,False)
    assert len(training_indices)==48 and len(validation_indices)==12
    assert set(training_indices.tolist()) | set(validation_indices.tolist())==set(range(60))
    torch.testing.assert_close(validation_indices,within_class_split(labels,False),rtol=0,atol=0)


def test_omniglot_class_ids_and_drawing_splits_do_not_depend_on_file_listing_order(monkeypatch):
    class Dataset:
        _characters=['z/character','a/character']
        _flat_character_images=[(f'{index:02}',label) for label in (0,1) for index in range(20)][::-1]
        def __getitem__(self,index):
            filename,label=self._flat_character_images[index]
            return torch.full((3,2,2),float(label)),label
    monkeypatch.setattr('modules.character_data.datasets.Omniglot',lambda *args,**kwargs:Dataset())
    held=CharacterImages('Omniglot',False,download=False)
    assert held.class_names==['a/character','z/character']
    assert held[0][1]==0
    assert float(held[0][0].mean())==1.
    names=[held.dataset._flat_character_images[int(index)][0] for index in held.indices[:4]]
    assert names==['00','05','10','15']


def test_entry_points_are_configuration_only_and_use_ripple_folders(monkeypatch):
    def forbidden(*args,**kwargs):
        raise AssertionError('Importing an entry point must not load data or start a workflow')
    monkeypatch.setattr('modules.character_data.datasets.MNIST',forbidden)
    monkeypatch.setattr('modules.character_data.datasets.Omniglot',forbidden)
    for folder,dataset in (('MNIST','MNIST'),('omniglot','Omniglot')):
        for role in ('train','inspection','inference'):
            module=importlib.import_module(f'{folder}.{role}')
            assert module.CONFIG.DATASET_NAME==dataset
            assert module.CONFIG.MODEL_DIR.name=='ripple'
            if role == 'train' and dataset == 'Omniglot':
                assert module.CONFIG.LOCAL_FEATURES is True
                assert module.CONFIG.GRADIENT_LOSS_WEIGHT == .1
        assert not (Path(folder)/'test.py').exists()


def test_selected_noncontiguous_class_ids_cycle_within_the_inspection_set():
    cfg=inspection.InspectionConfig(CLASS_IDS=(3,27,104))
    labels=torch.tensor([3,27,104])
    torch.testing.assert_close(inspection.cyclic_edit_labels(labels,1,cfg=cfg),torch.tensor([27,104,3]))
    torch.testing.assert_close(inspection.class_labels(2,'cpu',cfg=cfg),torch.tensor([3,3,27,27,104,104]))


def test_dataset_vocabulary_size_reaches_checkpoint_configuration():
    cfg=training.TrainingConfig(DATASET_NAME='Omniglot',NUM_CLASSES=964)
    config=training.checkpoint_config(cfg=cfg)
    assert config['model']['num_classes']==964
    assert config['model']['architecture']==training.checkpoint_config()['model']['architecture']
    assert cfg.MODEL_DIR.name=='ripple'


@pytest.mark.parametrize('keep_optimizer', [True, False])
def test_training_resumes_from_latest_epoch(monkeypatch, tmp_path, keep_optimizer):
    class TinyDataset(torch.utils.data.TensorDataset):
        class_names = ['0', '1']
        num_classes = len(class_names)
        split_description = 'synthetic'

    data = TinyDataset(torch.ones(2, 3, 3, 3), torch.arange(2))
    monkeypatch.setattr(training, 'CharacterImages', lambda *args: data)
    monkeypatch.setattr(training, 'render_samples', lambda *args, **kwargs: None)
    cfg = training.TrainingConfig(IMAGE_SIZE=3, D_CHANNELS=8, TOKEN_COUNT=2, BLOCK_COUNT=1,
                                  BATCH_SIZE=2, NUM_WORKERS=0, MODEL_DIR=tmp_path,
                                  TRIANGLE_LOSS_EVERY=0, SHOW_PLOTS=False)
    options = ['--device', 'cpu', '--validation-batches', '1']
    training.main([*options, '--epochs', '1'], cfg=cfg)
    first = tmp_path / 'MNIST_E0001_rift.safetensors'
    first_contents = first.read_bytes()
    state_path = tmp_path / 'MNIST_training_state.pt'
    if not keep_optimizer:
        state_path.unlink()

    # The checkpoint's architecture takes precedence over fresh-run defaults.
    cfg.D_CHANNELS = 16
    training.main([*options, '--epochs', '2'], cfg=cfg)
    assert first.read_bytes() == first_contents
    second_config = json.loads((tmp_path / 'MNIST_E0002_config.json').read_text())
    assert second_config['model']['d_channels'] == 8
    assert second_config['training']['completed_steps'] == 2
    history = json.loads((tmp_path / 'history.json').read_text())
    assert [(row['epoch'], row['step']) for row in history] == [(1, 1), (2, 2)]
    state = torch.load(state_path, weights_only=True, map_location='cpu')
    assert {entry['step'].item() for entry in state['optimizer']['state'].values()} == {
        2 if keep_optimizer else 1
    }


def test_inspection_reads_saved_training_and_rgb_histories(monkeypatch,tmp_path):
    import matplotlib.pyplot as plt
    (tmp_path/'step_losses.json').write_text(json.dumps([
        dict(step=1,loss=.2,R=.3,G=.2,B=.1), dict(step=2,loss=.1,R=.15,G=.1,B=.05)]))
    (tmp_path/'history.json').write_text(json.dumps([dict(epoch=1,step=2,validation_loss=.12)]))
    seen=[]
    monkeypatch.setattr(inspection,'present_figure',lambda figure,*args,**kwargs:seen.append(figure))
    inspection.show_loss_curves(cfg=inspection.InspectionConfig(MODEL_DIR=tmp_path))
    figure=seen[0]
    try:
        assert len(figure.axes[0].lines)==3
        assert len(figure.axes[1].lines)==3
        assert any(line.get_label()=='EMA validation' for line in figure.axes[0].lines)
    finally:
        plt.close(figure)


def test_gallery_reuses_exact_noise_for_all_labels_cfg_and_resolution_cells(monkeypatch,tmp_path):
    cfg=gallery.GalleryConfig(CLASS_IDS=(0,7),SIZES=(14,28,1024),CFG_VALUES=(0.,2.),CFG_GRID_SIZE=28,
                              DEVICE='cpu',SHOW_IMAGES=False,SAVE_IMAGES=False,SHOW_PROGRESS=False,OUTPUT_DIR=tmp_path)
    metadata={'model':{'image_channels':3,'num_classes':10}}
    monkeypatch.setattr(gallery,'load_checkpoint',lambda *args:(object(),object(),metadata,Path('checkpoint')))
    by_size={}
    calls=[]
    def generate(model,conditioner,noise,label,guidance,device,settings,*,progress_bar=None):
        assert noise.shape[0]==1
        size=tuple(noise.shape[-2:])
        if size in by_size:
            torch.testing.assert_close(noise,by_size[size],rtol=0,atol=0)
        else:
            by_size[size]=noise.clone()
        calls.append((size,label,guidance))
        record=dict(label=label,cfg_scale=guidance,height=size[0],width=size[1],wall_seconds=.01,
                    modules={},peak_allocated_bytes=None,peak_reserved_bytes=None)
        return torch.zeros_like(noise[0]),record
    monkeypatch.setattr(gallery,'generate_one',generate)
    monkeypatch.setattr(gallery,'show_gallery',lambda *args,**kwargs:None)
    monkeypatch.setattr(gallery,'print_profile',lambda *args:None)
    before=torch.random.get_rng_state()
    records=gallery.run_gallery(cfg)
    torch.testing.assert_close(torch.random.get_rng_state(),before,rtol=0,atol=0)
    assert len(records)==10
    assert sum(size==(1024,1024) for size,_,_ in calls)==2
    assert {guidance for size,_,guidance in calls if size==(28,28)}=={0.,2.,4.}
    payload=json.loads((tmp_path/'seed_0'/'timings.json').read_text())
    assert len(payload['outputs'])==10
    assert payload['seed']==cfg.SEED


def test_single_sample_generation_records_each_block_and_stage():
    model=RIPPLE(d_channels=16,num_heads=2,token_count=5,block_count=1,processor_repeats=1,pos_freq=2).eval()
    conditioner=ClassLabelConditioner(10,5,16).eval()
    noise=torch.rand(1,3,5,7)
    cfg=gallery.GalleryConfig(SAMPLE_STEPS=2,SHOW_PROGRESS=False,PRECISION='fp32')
    output,record=gallery.generate_one(model,conditioner,noise,5,2.,'cpu',cfg)
    assert output.shape==(3,5,7)
    assert output.device.type=='cpu'
    assert record['wall_seconds']>0
    timings=record['modules']
    assert timings['model']['calls']==2
    assert timings['conditioner']['calls']==2
    assert timings['coefficient_embedding']['calls']==2
    for stage in ('preprocess','read','postprocess','write'):
        assert timings[f'block.0.{stage}']['calls']==4
    assert all(value['seconds']>=0 for value in timings.values())
    assert not model._forward_hooks and not model._forward_pre_hooks


def test_gallery_reuses_one_bar_and_sampler_reports_steps_without_nested_bars(monkeypatch,tmp_path):
    from modules import triangle_sampling
    model=RIPPLE(d_channels=8,num_heads=1,token_count=3,block_count=1,processor_repeats=1,pos_freq=2).eval()
    conditioner=ClassLabelConditioner(10,3,8).eval()
    metadata={'model':{'image_channels':3,'num_classes':10}}
    monkeypatch.setattr(gallery,'load_checkpoint',lambda *args:(model,conditioner,metadata,Path('checkpoint')))
    monkeypatch.setattr(gallery,'show_gallery',lambda *args,**kwargs:None)
    monkeypatch.setattr(gallery,'print_profile',lambda *args:None)
    bars=[]
    class Bar:
        def __init__(self,**kwargs):
            self.total=kwargs['total']
            self.n=0
            self.descriptions=[]
            self.postfixes=[]
            bars.append(self)
        def __enter__(self): return self
        def __exit__(self,*args): return False
        def set_description(self,text,**kwargs): self.descriptions.append(text)
        def set_postfix(self,**kwargs): self.postfixes.append(kwargs)
        def refresh(self): pass
        def update(self,count): self.n+=count
    def nested_bar(*args,**kwargs):
        raise AssertionError('The sampler must update the gallery bar instead of creating another bar')
    monkeypatch.setattr(gallery,'tqdm',Bar)
    monkeypatch.setattr(triangle_sampling,'tqdm',nested_bar)
    settings=gallery.GalleryConfig(CLASS_IDS=(0,7),SIZES=(3,5),CFG_VALUES=(0.,2.),CFG_GRID_SIZE=3,
        SAMPLE_STEPS=2,DEVICE='cpu',SHOW_IMAGES=False,SAVE_IMAGES=False,SAVE_PROFILES=False,
        SHOW_PROGRESS=True,OUTPUT_DIR=tmp_path)
    records=gallery.run_gallery(settings)
    assert len(bars)==1
    assert bars[0].n==bars[0].total==len(records)*settings.SAMPLE_STEPS
    assert any('5x5 c7 CFG4' in text for text in bars[0].descriptions)
    assert any('3x3 c0 CFG0' in text for text in bars[0].descriptions)
    assert sum(postfix.get('step')=='2/2' for postfix in bars[0].postfixes)==len(records)


def test_profiler_removes_hooks_when_forward_raises():
    class Broken(torch.nn.Module):
        def forward(self,*args):
            raise RuntimeError('deliberate failure')
    model=Broken()
    with pytest.raises(RuntimeError,match='deliberate'):
        with InferenceProfiler(model,'cpu'):
            model(torch.ones(1))
    assert not model._forward_hooks and not model._forward_pre_hooks


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
def test_cuda_profile_records_events_and_peak_memory():
    model=RIPPLE(d_channels=16,num_heads=2,token_count=5,block_count=1,processor_repeats=1,pos_freq=2).cuda().eval()
    conditioner=ClassLabelConditioner(10,5,16).cuda().eval()
    cfg=gallery.GalleryConfig(SAMPLE_STEPS=1,SHOW_PROGRESS=False)
    output,record=gallery.generate_one(model,conditioner,torch.rand(1,3,4,6),5,1.,'cuda',cfg)
    assert output.device.type=='cpu'
    assert record['peak_allocated_bytes']>0
    assert record['modules']['model']['seconds']>0
