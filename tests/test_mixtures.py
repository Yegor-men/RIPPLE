"""Continuous training mixtures, diagnostic rounding and finite corner targets."""
import unittest
import torch

from modules import training as train
from modules.endpoint_diffusion import quantize_simplex, triangle_training_pair, triangle_step_coefficients


class MixtureTests(unittest.TestCase):
    def test_near_edges_and_corners_round_to_the_grid_without_renormalizing(self):
        weights = torch.tensor([[.999,.0005,.0005], [.0005,.999,.0005], [.0005,.0005,.999],
                                [.501,.496,.003], [.334,.333,.333], [.335,.335,.330]])
        result = quantize_simplex(weights)
        expected = torch.tensor([[1.,0,0], [0,1.,0], [0,0,1.], [.50,.50,0], [.34,.33,.33], [.34,.33,.33]])
        torch.testing.assert_close(result, expected)
        units = (result*100).round().long()
        torch.testing.assert_close(units.sum(1), torch.full((len(weights),), 100))
        self.assertTrue(bool((result >= 0).all()))
        torch.testing.assert_close(result*100, units.float(), atol=1e-5, rtol=0)

    def test_sampled_weights_cover_edges_and_interior_and_match_the_actual_input(self):
        torch.manual_seed(17)
        image = torch.rand(24000,3,1,1)
        batch = triangle_training_pair(image, image.roll(1, dims=0))
        torch.testing.assert_close(batch.weights.sum(1), torch.ones(len(image)))
        a, b, c = batch.weights.unbind(1)
        interior = (batch.weights > 0).all(1)
        regions = (interior, (c == 0) & (a > 0), (b == 0) & (a > 0),
                   (a == 0) & (b > 0) & (c > 0), b == 1, c == 1)
        rates = torch.stack([region.float().mean() for region in regions])
        torch.testing.assert_close(rates, torch.tensor([2/3, 1/9, 1/9, 1/18, 1/36, 1/36]),
                                   atol=.01, rtol=0)
        self.assertTrue(bool(((b + c) > 0).all()))
        units = batch.weights[interior] * 1000
        self.assertTrue(bool(((units - units.round()).abs() > .01).any()))
        a,b,c = (value[:,None,None,None] for value in batch.weights.unbind(1))
        torch.testing.assert_close(batch.image, a*batch.clean+b*batch.noise+c*batch.source)
        self.assertTrue(bool(torch.isfinite(batch.velocity).all()))

    def test_rounding_is_nearby_and_does_not_shift_the_distribution(self):
        torch.manual_seed(9)
        weights = torch.distributions.Dirichlet(torch.ones(3)).sample((20000,))
        rounded = quantize_simplex(weights)
        self.assertLess(float((rounded-weights).abs().max()), .01)
        torch.testing.assert_close(rounded.mean(0), weights.mean(0), atol=.0001, rtol=0)
        for axis in range(3):
            self.assertTrue(bool((rounded[:,axis] == 0).any()))

    def test_exact_vertices_have_finite_targets_and_zero_terminal_velocity(self):
        x,n,y = (torch.rand(3,3,2,2) for _ in range(3))
        batch = triangle_training_pair(x,y,noise=n,weights=torch.eye(3))
        torch.testing.assert_close(batch.image[0], x[0])
        torch.testing.assert_close(batch.velocity[0], torch.zeros_like(x[0]))
        torch.testing.assert_close(batch.velocity[1], x[1]-n[1])
        torch.testing.assert_close(batch.velocity[2], x[2]-y[2])

    def test_single_class_batch_folds_source_into_noise(self):
        batch = train.build_triangle_pair(torch.rand(8,3,2,2), torch.ones(8,dtype=torch.long))
        self.assertTrue(bool((batch.weights[:,2] == 0).all()))
        torch.testing.assert_close(batch.weights.sum(1), torch.ones(8))
        torch.testing.assert_close(batch.velocity, batch.clean - batch.noise)

    def test_inference_steps_are_not_rounded_to_the_training_grid(self):
        weights = torch.tensor([[0.,.333,.667]])
        advanced, delta = triangle_step_coefficients(weights, .003)
        self.assertAlmostEqual(float(advanced[0,0]), .003, places=6)
        self.assertAlmostEqual(float(advanced[0,1]/advanced[0,1:].sum()), .333, places=6)
        self.assertAlmostEqual(float(delta), .003, places=6)

    def test_invalid_quantization_inputs_are_rejected(self):
        for weights in (torch.ones(2,3), torch.tensor([[-.1,.5,.6]]), torch.tensor([[float('nan'),0,1]])):
            with self.assertRaises(ValueError):
                quantize_simplex(weights)
        with self.assertRaises(ValueError):
            quantize_simplex(torch.tensor([[1.,0,0]]), divisions=0)


if __name__ == '__main__':
    unittest.main()
