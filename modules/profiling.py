"""Inference wall times and inclusive per-module CPU/GPU timings."""
from collections import defaultdict
from time import perf_counter

import torch


class InferenceProfiler:
    """Profile stage/block calls; CUDA event pairs avoid per-hook synchronization.

    Block/model totals include child stages. They must not be added to their
    children when computing a grand total. CUDA results become available after
    one synchronization when the profiling context exits.
    """
    def __init__(self, model, device, conditioner=None):
        self.model, self.device = model, torch.device(device)
        self.conditioner = conditioner
        self.handles = []
        self.pending = defaultdict(list)
        self.starts = defaultdict(list)
        self.timings = {}

    def _stamp(self):
        if self.device.type == 'cuda':
            with torch.cuda.device(self.device):
                event = torch.cuda.Event(enable_timing=True)
                event.record(torch.cuda.current_stream(self.device))
                return event
        return perf_counter()

    def _attach(self, name, module):
        def before(_module, _arguments):
            self.starts[name].append(self._stamp())
        def after(_module, _arguments, _output):
            start = self.starts[name].pop()
            self.pending[name].append((start,self._stamp()))
        self.handles.extend((module.register_forward_pre_hook(before),module.register_forward_hook(after)))

    def __enter__(self):
        self._attach('model',self.model)
        if self.conditioner is not None:
            self._attach('conditioner',self.conditioner)
        for name in ('image_projection','coefficient_embedding','output_norm','velocity_head'):
            if hasattr(self.model,name):
                self._attach(name,getattr(self.model,name))
        for index,block in enumerate(getattr(self.model,'blocks',())):
            self._attach(f'block.{index}',block)
            for stage in ('preprocess','read','postprocess','write'):
                self._attach(f'block.{index}.{stage}',getattr(block,stage))
        return self

    def __exit__(self, exc_type, exc, traceback):
        for handle in self.handles:
            handle.remove()
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        for name,pairs in self.pending.items():
            seconds = sum(start.elapsed_time(end)/1000 if self.device.type=='cuda' else end-start for start,end in pairs)
            self.timings[name] = dict(seconds=seconds,calls=len(pairs))
        if 'model' in self.timings:
            covered = sum(value['seconds'] for name,value in self.timings.items()
                          if name in {'image_projection','coefficient_embedding','output_norm','velocity_head'}
                          or name.startswith('block.') and len(name.split('.'))==2)
            self.timings['other_model_work'] = dict(seconds=max(0.,self.timings['model']['seconds']-covered),
                                                   calls=self.timings['model']['calls'])
        return False
