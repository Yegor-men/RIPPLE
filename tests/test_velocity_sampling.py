"""Known direct-path velocities, explicit ABC conditioning, CFG and checkpoints."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import torch
from safetensors.torch import load_file

from modules import training as train, inspection as experiments
from modules.conditioning import ClassLabelConditioner
from modules.endpoint_diffusion import triangle_training_pair
from modules.inference import build_model_from_config
from modules.ripple import RIPPLE
from modules.triangle_sampling import run_triangle_sampling


class OracleVelocity(torch.nn.Module):

    def __init__(self, velocity):
        super().__init__()
        self.register_buffer('velocity', velocity)
        self.coordinates = []

    def forward(self, image, text, coefficients):
        self.coordinates.append(coefficients.detach().clone())
        conditions = text if isinstance(text, list) else [text]
        return [self.velocity.expand_as(image) * (1 if value is None else float(value.flatten()[0]))
                for value in conditions]


class VelocityTests(unittest.TestCase):
    def test_near_x_interior_draws_keep_their_path_velocities(self):
        x = torch.zeros(2,3,2,2)
        unrounded = torch.tensor([[.999999,.0000008,.0000002], [.999999,.0000002,.0000008]])
        with patch('torch.distributions.Dirichlet.sample', return_value=unrounded), \
             patch('modules.endpoint_diffusion.torch.rand', return_value=torch.full((2, 2), .9)):
            batch = triangle_training_pair(x,torch.ones_like(x),noise=torch.full_like(x,.5))
        expected = unrounded
        torch.testing.assert_close(batch.weights,expected)
        a,b,c = (value[:,None,None,None] for value in expected.unbind(1))
        torch.testing.assert_close(batch.image,a*x+b*.5+c)
        torch.testing.assert_close(batch.velocity[0],torch.full_like(x[0],-.6))
        torch.testing.assert_close(batch.velocity[1],torch.full_like(x[1],-.9))
        class ConstantVelocity(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.value = torch.nn.Parameter(torch.tensor(.2))
            def forward(self,image,conditioning,coefficients):
                return [self.value.expand_as(image)]
        model = ConstantVelocity()
        conditioner = ClassLabelConditioner(10,5,16)
        with patch.object(train,'build_triangle_pair',return_value=batch), \
             patch.object(model,'forward',wraps=model.forward) as forward:
            loss, channels = train.prediction_loss(model,conditioner,x,torch.tensor([5,7]),
                                                   condition_dropout=0.,return_components=True)
        self.assertEqual(forward.call_args.args[0].shape[0],2)
        torch.testing.assert_close(loss,torch.tensor(.925))
        torch.testing.assert_close(channels,torch.full((3,),.925))
        loss.backward()
        torch.testing.assert_close(model.value.grad,torch.tensor(1.9))

    def test_targets_follow_each_fixed_noise_source_ratio_and_reach_x_in_one_full_step(self):
        torch.manual_seed(1)
        x, n, y = (torch.rand(4, 3, 5, 7) for _ in range(3))
        weights = torch.tensor([[.2, .8, 0.], [.3, 0., .7], [.4, .2, .4], [1., 0., 0.]])
        batch = triangle_training_pair(x, y, noise=n, weights=weights)
        torch.testing.assert_close(batch.velocity[0], x[0]-n[0])
        torch.testing.assert_close(batch.velocity[1], x[1]-y[1])
        torch.testing.assert_close(batch.velocity[2], x[2]-(n[2]+2*y[2])/3)
        torch.testing.assert_close(batch.velocity[3], torch.zeros_like(x[3]))
        torch.testing.assert_close(batch.image + (1-weights[:, :1, None, None])*batch.velocity, x)
        self.assertTrue(bool((batch.velocity.abs() <= 1).all()))

    def test_oracle_linear_and_phi_sampling_preserve_ratio_and_condition_every_call(self):
        x, n, y = (torch.rand(1, 3, 3, 5) for _ in range(3))
        start = .25*n+.75*y
        velocity = x-start
        for schedule, steps in (('linear', 25), ('phi', 30)):
            model = OracleVelocity(velocity)
            result = run_triangle_sampling(model, start, initial_weights=[0,.25,.75],
                                           mode='editing', schedule=schedule,
                                           num_steps=steps, return_trace=True)
            torch.testing.assert_close(result.samples, x, atol=2e-6, rtol=0)
            for fed, recorded in zip(model.coordinates, result.weights_trace):
                torch.testing.assert_close(fed.cpu(), recorded)
                if float(fed[:, 1:].sum()) > 1e-6:
                    self.assertAlmostEqual(float(fed[:, 1]/fed[:, 1:].sum(1)), .25, places=5)
            self.assertEqual(len(result.positive_velocity_trace), steps)
            if schedule == 'linear':
                for image in result.image_trace[20:]:
                    torch.testing.assert_close(image, result.image_trace[20], rtol=0, atol=0)

    def test_cfg_guides_velocities_before_step_scaling_and_pixel_clipping(self):
        initial = torch.full((1, 3, 2, 2), .5)
        result = run_triangle_sampling(OracleVelocity(torch.full_like(initial, .1)), initial,
                                       torch.ones(1,1,1), -torch.ones(1,1,1), cfg_scale=3., num_steps=1,
                                       return_trace=True)
        torch.testing.assert_close(result.velocity_trace[0], torch.full_like(initial, .5))
        torch.testing.assert_close(result.samples, initial+.05*.5)

    def test_velocity_training_and_ema_checkpoint_roundtrip(self):
        cfg = train.TrainingConfig(LOCAL_FEATURES=False, GRADIENT_LOSS_WEIGHT=0.)
        settings = dict(d_channels=16, num_heads=2, token_count=5, block_count=1, processor_repeats=1,
                        pos_freq=2, dropout=0., query_chunk_size=13)
        model, conditioner = RIPPLE(**settings), ClassLabelConditioner(10, 5, 16)
        self.assertFalse(hasattr(model, 'rgb'))
        image, labels = torch.rand(2,3,5,7), torch.tensor([5,7])
        with patch.object(model, 'forward', wraps=model.forward) as forward:
            loss, components = train.prediction_loss(model, conditioner, image, labels, return_components=True, cfg=cfg)
            loss.backward()
            self.assertEqual(forward.call_count, 1)
            self.assertEqual(forward.call_args.kwargs['coefficients'].shape, (2,3))
            torch.testing.assert_close(loss.detach(), components.mean())
        self.assertGreater(float(model.velocity_head.weight.grad.abs().sum()), 0.)
        ema = copy.deepcopy(model).eval().requires_grad_(False)
        train.update_ema(model, ema)
        config = train.checkpoint_config(settings, cfg=cfg)
        with tempfile.TemporaryDirectory() as directory:
            train.save_checkpoint(ema, conditioner, Path(directory), 1, config)
            rebuilt, restored_conditioner, _ = build_model_from_config(config, torch.device('cpu'))
            rebuilt.load_state_dict(load_file(str(Path(directory)/'MNIST_E0001_rift.safetensors')), strict=True)
            restored_conditioner.load_state_dict(load_file(str(Path(directory)/'MNIST_E0001_conditioner.safetensors')))
            rebuilt.eval()
            with torch.no_grad():
                actual = rebuilt(image, restored_conditioner(labels), [0,1,0])[0]
                expected = ema(image, conditioner(labels), [0,1,0])[0]
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            self.assertEqual(actual.shape, image.shape)
            self.assertTrue(bool((actual.abs() < 1).all()))

    def test_local_features_and_zero_initialized_head_roundtrip(self):
        from modules.ripple import local_pixel_features

        image = torch.tensor([[[[0., 1.]], [[0., .5]], [[0., .25]]]])
        expected = torch.tensor([
            1., .5, .25, (21 / 16) ** .5,
            .5, .25, .125, (21 / 64) ** .5,
            .25, .0625, .015625, (273 / 4096) ** .5,
        ])
        torch.testing.assert_close(local_pixel_features(image)[0, :, 0, 1], expected)
        settings = dict(d_channels=16, num_heads=2, token_count=5, block_count=1, processor_repeats=1,
                        pos_freq=2, dropout=0., query_chunk_size=1)
        model = RIPPLE(**settings, local_features=True)
        conditioner = ClassLabelConditioner(10, 5, 16)
        tokens = conditioner(torch.tensor([5]))
        velocity = model(image, tokens, [0, 1, 0])[0]
        torch.testing.assert_close(velocity, torch.zeros_like(image), rtol=0, atol=0)
        velocity.sum().backward()
        self.assertGreater(float(model.velocity_head[-1].weight.grad.abs().sum()), 0.)
        self.assertEqual(int(model.velocity_head[0].weight.grad.count_nonzero()), 0)
        with torch.no_grad():
            model.velocity_head[-1].weight.add_(model.velocity_head[-1].weight.grad, alpha=-.01)
        trained_velocity = model.eval()(image, tokens, [0, 1, 0])[0]
        self.assertGreater(int(trained_velocity.count_nonzero()), 0)

        config = train.checkpoint_config(settings)
        self.assertEqual(config['training']['gradient_loss_weight'], .1)
        restored, _, _ = build_model_from_config(config, torch.device('cpu'))
        restored.load_state_dict(model.state_dict(), strict=True)
        restored.query_chunk_size = 2
        torch.testing.assert_close(restored.eval()(image, tokens, [0, 1, 0])[0], trained_velocity)

    def test_gradient_loss_matches_velocity_error_differences(self):
        x = torch.ones(1, 3, 2, 3)
        batch = triangle_training_pair(x, x, noise=torch.zeros_like(x), weights=[0, 1, 0])
        prediction = torch.tensor([[0., 1., 0.], [1., 1., 0.]]).expand_as(x)
        conditioner = ClassLabelConditioner(10, 5, 16)
        with patch.object(train, 'build_triangle_pair', return_value=batch), \
             patch.object(conditioner, 'forward', return_value=None):
            loss, components = train.prediction_loss(
                OracleVelocity(prediction), conditioner, x, torch.tensor([5]),
                return_gradients=True,
            )
        torch.testing.assert_close(components, torch.tensor([.5, .5, .5, .75, 1 / 3]))
        torch.testing.assert_close(loss, torch.tensor(.5 + .1 * (.75 + 1 / 3)))

    def test_velocity_trace_is_rendered_without_fabricated_anchors(self):
        image = torch.full((1,3,2,2), .4)
        result = run_triangle_sampling(OracleVelocity(image*.1), image,
                                       num_steps=2, return_trace=True)
        with patch.object(experiments, 'present_figure') as present:
            experiments.show_velocity_trace(result, 0, 'velocity', 'velocity')
        fig = present.call_args.args[0]
        try:
            self.assertEqual(len(fig.axes), 12)
            self.assertIn('RGB-mean signed velocity', fig._suptitle.get_text())
        finally:
            plt.close(fig)


if __name__ == '__main__':
    unittest.main()
