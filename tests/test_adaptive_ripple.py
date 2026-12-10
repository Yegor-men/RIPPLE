"""Coefficient-conditioned preprocess/read/postprocess/write routing and gated AdaLN."""
import copy
import unittest
from unittest.mock import patch

import torch

from modules.conditioning import ClassLabelConditioner
from modules.ripple import RIPPLE, CoefficientEmbedding, modulated_input


class AdaptiveRIPPLETests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(73)
        self.model = RIPPLE(d_channels=16, num_heads=2, token_count=5, block_count=2,
                            processor_repeats=2, pos_freq=2, dropout=0., query_chunk_size=13)
        self.conditioner = ClassLabelConditioner(10, 5, 16)
        self.image = torch.rand(2, 3, 5, 7)
        self.tokens = self.conditioner(torch.tensor([5, 10]))
        self.weights = torch.tensor([[.2, .3, .5], [.5, .5, 0.]])

    def test_class_and_null_sequences_use_active_shared_padding(self):
        ids = self.conditioner.token_ids(torch.tensor([5, 10]))
        torch.testing.assert_close(ids[0], torch.tensor([10,10,10,10,5]))
        torch.testing.assert_close(ids[1], torch.full((5,),10))
        self.assertEqual(self.conditioner.embedding.weight.shape, (11,16))
        self.assertIsNone(self.conditioner.embedding.padding_idx)
        self.conditioner(torch.tensor([5,10])).sum().backward()
        self.assertGreater(float(self.conditioner.embedding.weight.grad[10].abs().sum()), 0.)

    def test_odd_rectangular_and_different_resolutions_remain_supported(self):
        model = RIPPLE(d_channels=16, num_heads=2, token_count=5, block_count=1, pos_freq=2).eval()
        tokens = self.conditioner(torch.tensor([5]))
        with torch.no_grad():
            for height,width in ((1,1), (7,11), (28,28), (64,64), (128,128), (256,256), (17,33)):
                image = torch.rand(1,3,height,width)
                before = torch.random.get_rng_state()
                velocity = model(image,tokens,[0,1,0])[0]
                self.assertEqual(velocity.shape,image.shape)
                self.assertTrue(bool((velocity.abs()<1).all()))
                torch.testing.assert_close(torch.random.get_rng_state(),before,rtol=0,atol=0)

    @staticmethod
    def open_gates(model):
        # Nonzero gates exercise all attention paths without an optimizer run.
        with torch.no_grad():
            for block in model.blocks:
                for stage in (block.preprocess, block.read, block.postprocess, block.write):
                    for projection in (stage.attention_modulation, stage.mlp_modulation):
                        torch.nn.init.normal_(projection[-1].weight, std=.02)
                        projection[-1].bias[2 * model.d_channels:].fill_(.7)

    def test_four_independent_stages_reuse_one_immutable_coefficient_embedding(self):
        events, embeddings, hooks = [], [], []
        for index, block in enumerate(self.model.blocks):
            for name in ('preprocess', 'read', 'postprocess', 'write'):
                hooks.append(getattr(block, name).register_forward_pre_hook(
                    lambda _, args, kwargs, i=index, n=name:
                    (events.append((i, n)), embeddings.append(kwargs.get('conditioning', args[2] if len(args)>2 else
                                                                        args[1] if n in ('preprocess','postprocess') else None)), None)[-1],
                    with_kwargs=True))
        try:
            with torch.no_grad(), patch.object(self.model.coefficient_embedding, 'forward',
                                               wraps=self.model.coefficient_embedding.forward) as embed:
                self.model.eval()(self.image, [self.tokens, self.tokens.clone()], self.weights)
            self.assertEqual(embed.call_count, 1)
            expected = [(i, stage) for i in range(2) for stage in ('preprocess', 'read', 'postprocess', 'write')]
            self.assertEqual(events, expected * 4)  # Two repeats, two CFG branches.
            self.assertTrue(all(value is embeddings[0] for value in embeddings))
            for block in self.model.blocks:
                self.assertIsNot(block.preprocess, block.postprocess)
                self.assertFalse(set(map(id,block.preprocess.parameters())) & set(map(id,block.postprocess.parameters())))
                self.assertEqual(set(block._modules), {'preprocess','read','postprocess','write'})
        finally:
            for hook in hooks:
                hook.remove()

    def test_zero_modulations_are_identity_for_every_receiver(self):
        block = self.model.blocks[0]
        condition = self.model.coefficient_embedding(self.weights)
        pixels = torch.randn(2, 35, 16)
        for stage, receiver, context in ((block.preprocess, self.tokens, None),
                                          (block.postprocess, self.tokens, None),
                                          (block.read, self.tokens, pixels), (block.write, pixels, self.tokens)):
            result = stage(receiver, condition) if context is None else stage(receiver, context, conditioning=condition)
            torch.testing.assert_close(result, receiver, rtol=0, atol=0)
            norm = stage.attention_norm if context is None else stage.query_norm
            self.assertIsNone(norm.weight)
            self.assertIsNone(stage.mlp_norm.weight)

    def test_all_four_stages_own_independent_parameters(self):
        block = self.model.blocks[0]
        stages = [block.preprocess, block.read, block.postprocess, block.write]
        parameters = [set(map(id,stage.parameters())) for stage in stages]
        for index, owned in enumerate(parameters):
            for other in parameters[index+1:]:
                self.assertFalse(owned & other)
        self.assertFalse(torch.equal(block.preprocess.query.weight,block.postprocess.query.weight))
        old = block.postprocess.mlp.down.weight.detach().clone()
        with torch.no_grad():
            block.preprocess.mlp.down.weight.add_(1)
        torch.testing.assert_close(block.postprocess.mlp.down.weight,old,rtol=0,atol=0)

    def test_checkpoint_metadata_identifies_independent_stage_architecture(self):
        from modules import training as train
        from modules.inference import build_model_from_config
        config = train.checkpoint_config()
        self.assertEqual(config['model']['stage_order'],['preprocess','read','postprocess','write'])
        self.assertFalse(config['model']['shared_process'])
        config['model']['architecture'] = 'ripple_velocity_adaln_v1'
        with self.assertRaisesRegex(ValueError,'Unsupported architecture'):
            build_model_from_config(config,torch.device('cpu'))

    def test_adaln_scale_shift_and_gate_have_separate_roles(self):
        stage = self.model.blocks[0].postprocess
        condition = self.model.coefficient_embedding(self.weights)
        gamma = torch.linspace(-.3, .3, 16)
        beta, alpha = gamma.flip(0), torch.linspace(.1, .9, 16)
        with torch.no_grad():
            stage.attention_modulation[-1].bias.copy_(torch.cat((gamma, beta, alpha)))
        value, gate = modulated_input(self.tokens, stage.attention_norm, stage.attention_modulation, condition)
        torch.testing.assert_close(value, stage.attention_norm(self.tokens) * (1+gamma) + beta)
        torch.testing.assert_close(gate, alpha[None, None].expand(2, 1, 16))

    def test_embedding_distinguishes_vertices_and_reaches_all_stage_projections(self):
        embed = CoefficientEmbedding(16)
        features = embed(torch.eye(3))
        self.assertFalse(torch.equal(features[0], features[1]))
        self.assertFalse(torch.equal(features[0], features[2]))
        self.open_gates(self.model)
        loss = sum(value.square().mean() for value in self.model(self.image, self.tokens, self.weights)[0])
        loss.backward()
        for name, parameter in self.model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(bool(torch.isfinite(parameter.grad).all()), name)
        for block in self.model.blocks:
            for stage in (block.preprocess, block.read, block.postprocess, block.write):
                for projection in (stage.attention_modulation, stage.mlp_modulation):
                    self.assertGreater(float(projection[-1].weight.grad.abs().sum()), 0.)
        self.assertGreater(float(self.model.coefficient_embedding.mlp[0].weight.grad.abs().sum()), 0.)

    def test_chunking_and_checkpointed_bfloat16_backward(self):
        self.open_gates(self.model)
        model, whole = self.model.eval(), copy.deepcopy(self.model).eval()
        for block in whole.blocks:
            block.write.query_chunk_size = 1000
        left, right = model(self.image, self.tokens, self.weights)[0], whole(self.image, self.tokens, self.weights)[0]
        for actual, expected in zip(left, right):
            torch.testing.assert_close(actual, expected)
        model.train()
        with torch.autocast('cpu', dtype=torch.bfloat16):
            loss = sum(value.square().mean() for value in model(self.image, self.tokens, self.weights)[0])
        loss.backward()
        self.assertTrue(bool(torch.isfinite(model.blocks[0].read.query.weight.grad).all()))
        self.assertGreater(float(model.blocks[0].write.query.weight.grad.abs().sum()), 0.)

    def test_coefficients_are_required_and_validated(self):
        with self.assertRaisesRegex(ValueError, 'explicit'):
            self.model(self.image, self.tokens)
        for invalid in ([1, 1, 1], [-.1, .5, .6], [float('nan'), 0, 1]):
            with self.assertRaises(ValueError):
                self.model(self.image, self.tokens, invalid)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_adaptive_velocity_cuda_flash_attention_backward(self):
        from torch.nn.attention import SDPBackend, sdpa_kernel
        model = RIPPLE(d_channels=64, num_heads=1, token_count=5, block_count=1,
                        processor_repeats=1, query_chunk_size=128).cuda()
        self.open_gates(model)
        conditioner = ClassLabelConditioner(10, 5, 64).cuda()
        image = torch.rand(2, 3, 8, 12, device='cuda')
        tokens = conditioner(torch.tensor([5, 10], device='cuda'))
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda', dtype=dtype):
            velocity = model(image, tokens, [[.2,.3,.5], [0,1,0]])[0]
            loss = velocity.square().mean()
        (loss*4096).backward()
        self.assertTrue(bool(torch.isfinite(model.blocks[0].write.query.weight.grad).all()))
        self.assertGreater(float(model.blocks[0].read.query.weight.grad.abs().sum()), 0.)


if __name__ == '__main__':
    unittest.main()
