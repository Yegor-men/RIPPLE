"""Character inspection, shared editing inputs and visible loss plots."""
import unittest
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import matplotlib.pyplot as plt
import torch
from modules import training as train, inspection as experiments
from modules.conditioning import ClassLabelConditioner


class ExperimentTests(unittest.TestCase):
    def test_rectangles_allow_small_and_odd_dimensions(self):
        self.assertEqual(experiments.aspect_size(1,1,29), (29,29))
        self.assertEqual(experiments.aspect_size(3,4,28), (32,24))
        self.assertEqual(experiments.aspect_size(1,2,28), (40,20))
        for rw,rh in experiments.DEFAULT_CONFIG.ASPECT_RATIOS:
            h,w = experiments.aspect_size(rw,rh)
            self.assertLess(abs(h*w/128**2-1), .05)
            self.assertEqual((w,h), experiments.aspect_size(rh,rw))
        for bad in (0, -1, float('nan')):
            with self.assertRaises(ValueError):
                experiments.aspect_size(1,bad)

    def test_sampler_receives_explicit_editing_coordinates(self):
        labels, initial = torch.tensor([5,7]), torch.rand(2,3,5,7)
        conditioner = ClassLabelConditioner(10,5,16)
        with patch.object(experiments, 'run_triangle_sampling') as sample:
            experiments.sample_with_labels(None, conditioner, initial, labels, mode='editing', initial_weights=[0,.3,.7])
        self.assertEqual(sample.call_args.kwargs['initial_weights'], [0,.3,.7])
        self.assertEqual(sample.call_args.kwargs['mode'], 'editing')
        self.assertEqual(sample.call_args.kwargs['num_steps'], experiments.DEFAULT_CONFIG.SAMPLE_NUM_STEPS)

    def test_all_ninety_edits_share_inputs_noise_and_control(self):
        sources = torch.linspace(0,.9,10).view(10,1,1,1).expand(-1,3,4,4).clone()
        calls = []
        def sampler(model, conditioner, initial, labels, **kwargs):
            fraction = (0.,.3,1.)[len(calls)//10]
            self.assertEqual(kwargs['initial_weights'], (0.,fraction,1-fraction))
            self.assertEqual(kwargs['mode'], 'editing')
            calls.append((initial.clone(),labels.clone()))
            return SimpleNamespace(samples=initial)
        with patch.object(experiments, 'load_edit_sources', return_value=sources), \
             patch.object(experiments, 'sample_with_labels', side_effect=sampler), \
             patch.object(experiments, 'show_edit_grid') as plot, \
             patch.object(experiments.DEFAULT_CONFIG, 'SHOW_VELOCITY_TRACES', False), \
             patch.object(experiments.DEFAULT_CONFIG, 'EDIT_NOISE_FRACTIONS', (0.,.3,1.)):
            experiments.run_editing_experiments(None,None,{'image_channels':3},'cpu')
        self.assertEqual(len(calls),30)
        self.assertEqual(plot.call_count,3)
        for level in range(3):
            initial, labels = calls[level*10]
            torch.testing.assert_close(labels, torch.arange(10))
            for shift in range(1,10):
                image, targets = calls[level*10+shift]
                torch.testing.assert_close(image, initial)
                torch.testing.assert_close(targets, (labels+shift)%10)
        torch.testing.assert_close(calls[10][0], .7*sources+.3*calls[20][0])

    def test_sampling_density_is_one_triangle_and_preserves_rng(self):
        before = torch.random.get_rng_state()
        with patch.object(experiments, 'present_figure') as present:
            experiments.show_sampling_density((1., 1., 1.), cfg=experiments.InspectionConfig(SAMPLING_DENSITY_SAMPLES=321))
        figure, name = present.call_args.args
        try:
            self.assertEqual(name, 'training_sampling_density')
            self.assertEqual(len(figure.axes), 2)  # Triangle and colorbar.
            self.assertEqual(sum('%' in text.get_text() for text in figure.axes[0].texts), 6)
            self.assertIn('321 simulated draws', figure.axes[0].get_title())
            cells = figure.axes[0].collections[0]
            self.assertEqual(len(cells.get_paths()), 400)
            self.assertTrue(all(len(cell.vertices) == 4 for cell in cells.get_paths()))
            torch.testing.assert_close(torch.random.get_rng_state(), before)
        finally:
            plt.close(figure)

    def test_loss_plot_shows_rgb_and_raw_axis_losses_with_older_history(self):
        records = [dict(step=i,loss=.2/i,R=.3/i,G=.2/i,B=.1/i) for i in range(1,11)]
        records[-1].update(horizontal_loss=.3, vertical_loss=.5)
        with tempfile.TemporaryDirectory() as directory, patch.object(plt,'show') as show:
            figure = train.plot_step_losses(records,[],Path(directory),show=True)
            try:
                show.assert_called_once()
                self.assertEqual(len(figure.axes), 4)
                self.assertEqual([line.get_color() for line in figure.axes[1].lines],
                                 ['tab:red', 'tab:green', 'tab:blue'])
                for axis, expected in zip(figure.axes[2:], (.3, .5)):
                    self.assertEqual(axis.lines[0].get_xdata().tolist(), [10])
                    self.assertEqual(axis.lines[0].get_ydata().tolist(), [expected])
                self.assertTrue((Path(directory)/'step_losses.png').exists())
                self.assertTrue((Path(directory)/'step_losses.json').exists())
            finally:
                plt.close(figure)

    def test_saved_epoch_loss_does_not_open_a_window(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(plt,'show') as show:
            train.save_loss_plot([dict(epoch=1,train_loss=.1,validation_loss=.2)],Path(directory))
            show.assert_not_called()
            self.assertTrue((Path(directory)/'losses.png').exists())


if __name__ == '__main__':
    unittest.main()
