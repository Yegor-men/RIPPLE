"""Actual velocity-error probes on/off the training grid, with reproducible inputs."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import torch

from modules.conditioning import ClassLabelConditioner
from modules.velocity_diagnostics import (VelocityCase, fixed_character_cases, triangle_probes,
                                          evaluate_triangle_losses, plot_triangle_losses, save_triangle_losses)
from modules.endpoint_diffusion import quantize_simplex
from modules import training as train


class TripletOracle(torch.nn.Module):
    def __init__(self, case, offset=0.):
        super().__init__()
        for name,image in (('x',case.clean),('n',case.noise),('y',case.source)):
            self.register_buffer(name,image[None])
        self.offset = offset
        self.calls = []
        self.dropout = torch.nn.Dropout(.5)
        self.parameter = torch.nn.Parameter(torch.tensor(1.))
        self.parameter.grad = torch.tensor(7.)

    def forward(self, image, conditioning, coefficients):
        self.calls.append(coefficients.detach().cpu().clone())
        assert not self.training and not self.dropout.training
        a,b,c = (value[:,None,None,None] for value in coefficients.unbind(1))
        torch.testing.assert_close(image,a*self.x+b*self.n+c*self.y)
        torch.rand(1)  # Diagnostic mode must preserve the caller's RNG even for this model.
        rest = b+c
        base = (b*self.n+c*self.y)/rest.clamp_min(torch.finfo(rest.dtype).tiny)
        return [torch.where(rest>0,self.x-base,0)+self.offset]


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(22)
        x,n,y = (torch.rand(3,3,5,generator=generator) for _ in range(3))
        self.case = VelocityCase(x,n,y,5,7,1,2,22)
        self.conditioner = ClassLabelConditioner(10,5,8)

    def test_probe_classes_include_true_midpoints_and_paired_grid_counterparts(self):
        weights,on,pairs = triangle_probes(2,100)
        torch.testing.assert_close(weights.sum(1),torch.ones(len(weights)),atol=1e-6,rtol=0)
        torch.testing.assert_close(weights[on]*100,(weights[on]*100).round(),atol=1e-5,rtol=0)
        self.assertTrue(bool(((weights[~on]*100-(weights[~on]*100).round()).abs().amax(1)>1e-4).all()))
        torch.testing.assert_close(weights[pairs[:,0]],quantize_simplex(weights[pairs[:,1]]))
        for axis in range(3):
            edge = weights[~on & (weights[:,axis]==0)]
            self.assertEqual(len(edge),100)
            other = (axis+1)%3
            expected = (torch.arange(100)+.5)/100
            torch.testing.assert_close(edge[:,other].sort().values,expected)

    def test_oracle_loss_is_zero_for_actual_unrounded_inputs_and_chunking_is_bounded(self):
        model = TripletOracle(self.case)
        model.train()
        model.dropout.eval()  # Preserve deliberately mixed submodule modes too.
        before = torch.random.get_rng_state()
        result = evaluate_triangle_losses(model,self.conditioner,[self.case],'cpu',divisions=2,
                                           training_divisions=4,batch_size=3)[0]
        torch.testing.assert_close(result['mse_rgb'],torch.zeros_like(result['mse_rgb']),atol=1e-13,rtol=0)
        self.assertTrue(all(len(weights)<=3 for weights in model.calls))
        torch.testing.assert_close(torch.cat(model.calls),result['weights'])
        self.assertTrue(model.training)
        self.assertFalse(model.dropout.training)
        self.assertTrue(self.conditioner.training)
        torch.testing.assert_close(model.parameter.grad,torch.tensor(7.))
        torch.testing.assert_close(torch.random.get_rng_state(),before,rtol=0,atol=0)
        self.assertTrue(bool((result['weights'][result['pairs'][:,0],0]<1).all()))

    def test_nonzero_loss_json_and_plots_share_a_fixed_color_scale(self):
        result = evaluate_triangle_losses(TripletOracle(self.case,.1),self.conditioner,[self.case],'cpu',
                                           divisions=2,training_divisions=4,batch_size=5)
        torch.testing.assert_close(result[0]['mse_rgb'],torch.full_like(result[0]['mse_rgb'],.01))
        with tempfile.TemporaryDirectory() as directory, patch.object(plt,'show') as show:
            figure = save_triangle_losses(result,directory,'loss',title='Known offset')
            try:
                self.assertTrue((Path(directory)/'loss.png').exists())
                payload = json.loads((Path(directory)/'loss.json').read_text())
                self.assertEqual(len(payload['cases'][0]['weights']),len(result[0]['weights']))
                self.assertEqual(payload['cases'][0]['noise_seed'],22)
                heats = [axis.collections[0] for axis in figure.axes if axis.get_title().startswith('RGB mean:')]
                self.assertEqual(len(heats),2)
                self.assertEqual([(heat.norm.vmin,heat.norm.vmax) for heat in heats],[(1e-6,1.)]*2)
                show.assert_not_called()
            finally:
                plt.close(figure)
        figure = plot_triangle_losses(result,split_rgb=True)
        try:
            self.assertEqual(sum(axis.get_title().startswith(('R:','G:','B:')) for axis in figure.axes),6)
        finally:
            plt.close(figure)

    def test_fixed_cases_use_local_noise_rng_and_held_out_labels(self):
        class Dataset:
            targets = torch.tensor([5,7,3,8])
            def __getitem__(self,index):
                return torch.full((3,3,5),index/4),int(self.targets[index])
        before = torch.random.get_rng_state()
        first = fixed_character_cases(Dataset(),size=7)
        second = fixed_character_cases(Dataset(),size=7)
        torch.testing.assert_close(torch.random.get_rng_state(),before,rtol=0,atol=0)
        for a,b in zip(first,second):
            torch.testing.assert_close(a.noise,b.noise,rtol=0,atol=0)
            self.assertEqual(a.clean.shape,(3,7,7))
        self.assertNotEqual(first[0].seed,first[1].seed)

    def test_training_hook_saves_maps_and_uses_normal_blocking_show(self):
        result = evaluate_triangle_losses(TripletOracle(self.case),self.conditioner,[self.case],'cpu',
                                           divisions=2,training_divisions=4)
        args = SimpleNamespace(triangle_loss_divisions=20,triangle_loss_batch_size=8,
                               triangle_loss_rgb=False,show_plots=True)
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(train,'evaluate_triangle_losses',return_value=result) as evaluate, \
             patch.object(plt,'show') as show:
            train.render_triangle_loss_maps(None,None,[self.case],'cpu',directory,1000,False,args)
            show.assert_called_once()
            self.assertEqual(evaluate.call_args.kwargs['training_divisions'],train.DEFAULT_CONFIG.COEFFICIENT_GRID_DIVISIONS)
            self.assertTrue((Path(directory)/'triangle_losses_step_0001000.json').exists())


if __name__ == '__main__':
    unittest.main()
