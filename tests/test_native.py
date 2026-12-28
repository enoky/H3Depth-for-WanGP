"""CPU exercise of WanGP's real H3 code with small, random weights."""
from contextlib import ExitStack
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, Mock
from types import SimpleNamespace

import torch
from shared.utils import files_locator
from plugins.h3depth import settings, native


class NativeTests(unittest.TestCase):
    def setUp(self):
        from shared.attention import attention_shared_state
        from shared.kernels import ops
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(attention_shared_state("sdpa"))
        # The CUDA memory planner queries torch.cuda.current_device even for tiny CPU matrices.
        stack.enter_context(patch.object(ops, "mlp_chunk_rows", side_effect=lambda total, *a, **kw: total))

    def test_discovery(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(files_locator, "_checkpoints_paths", [tmp]):
            root = Path(tmp)
            int8, bf16 = settings.BASE["unet"]
            (root / "MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors").touch()
            self.assertNotIn("unet", settings.model_paths(False, []))
            (root / bf16).touch()
            self.assertEqual(settings.model_paths(False, [])["unet"], str(root / bf16))
            (root / int8).touch()
            subdir, flat, fp16 = settings.BASE["vae"]
            (root / fp16).touch()
            self.assertEqual(settings.model_paths(False, [])["vae"], str(root / fp16))
            (root / flat).touch()
            self.assertEqual(settings.model_paths(False, [])["vae"], str(root / flat))
            (root / subdir).parent.mkdir()
            (root / subdir).touch()
            paths = settings.model_paths(False, [])
            self.assertEqual(paths["unet"], str(root / int8))
            self.assertEqual(paths["vae"], str(root / subdir))
            self.assertEqual(settings.model_paths(False, [], "FP16")["vae"], str(root / fp16))
            self.assertEqual(settings.model_paths(False, [], "INT8")["vae"], str(root / subdir))
            self.assertNotIn("2x", paths)
            self.assertNotIn("inpaint", paths)

    @torch.inference_mode()
    def test_transformer(self):
        from models.minimax_h3.transformer import MiniMaxH3Model
        torch.manual_seed(42)
        model = MiniMaxH3Model(hidden_size=128, num_layers=1, token_refiner_num_layers=1,
                               num_attention_heads=1, ffn_hidden_size=256, time_embed_hidden_size=128,
                               time_embed_dim=64, dtype=torch.float32, device="cpu").eval()
        caption, = torch.load(settings.CAPTION, map_location="cpu", weights_only=True)
        guide = torch.randn(1, 24, 7, 4, 4)
        noise, clean = torch.randn_like(guide), torch.randn_like(guide)
        audio = torch.randn(1, 32, 2, 37)
        mask = torch.tensor([0, 0.5, 1, 1, 1, 1, 1]).view(1, 1, 7, 1, 1)
        out, tokens = native.predict(model, caption, guide, noise, audio, clean, mask, 42)
        self.assertEqual(out.shape, guide.shape)
        self.assertEqual(tokens.shape, (7, 2, 2, 128))
        self.assertTrue(torch.isfinite(out).all())
        self.assertFalse(model.final_layer.video_out._forward_pre_hooks)

        from plugins.h3depth.worker import backend
        backend()
        fake = SimpleNamespace(encoder=torch.nn.Identity(), decoder=torch.nn.Identity(),
                               quant_conv=torch.nn.Identity())
        vae = SimpleNamespace(model=fake, device=torch.device("cpu"), latents_mean=torch.zeros(24),
                              latents_std=torch.ones(24))
        vae.first_stage_model = vae
        pipe = dict(vae=vae, model=model, manager=Mock(), caption=caption, timing={}, lcm=None)
        frames = torch.rand(39, 64, 64, 3)
        moments = torch.zeros(1, 48, 7, 4, 4)
        prefix = torch.randn(1, 48, 5, 4, 4)
        with patch("rowan_d10.long_video.guide_moments_trained", return_value=moments) as encode:
            result, cached = native.sample_window(pipe, frames, clean, 42, soft=2, guide_prefix=prefix)
        self.assertEqual(len(encode.call_args.args[1]), 22)
        torch.testing.assert_close(cached[:, :, :5], prefix)
        torch.testing.assert_close(result[:, :, :5], clean[:, :, :5])
        self.assertEqual(pipe["_tokens"].shape, (12, 2, 2, 128))
        pipe["manager"].unload_all.assert_called_once()

    @torch.inference_mode()
    def test_decoder(self):
        from models.minimax_h3.components.video_autoencoder import MiniMaxH3VideoViTDecoder3d
        from plugins.h3depth.worker import backend
        backend()
        decoder = MiniMaxH3VideoViTDecoder3d(num_attention_heads=1, attention_head_dim=64,
                                             num_layers=36, patch_size=2).eval()
        head = SimpleNamespace(K=35, side_out=torch.nn.Linear(3, 64), lora={}, head=torch.nn.Identity())
        for name in ("attn.to_qkv", "attn.to_out", "ff.w1", "ff.w2", "proj_out.self"):
            layer = decoder.proj_out if name == "proj_out.self" else decoder.transformer_blocks[35].get_submodule(name)
            key = name if name == "proj_out.self" else "35." + name
            head.lora[key + ".up"] = torch.ones(layer.out_features, 1) * 0.01
            head.lora[key + ".down"] = torch.ones(1, layer.in_features)
        original = decoder.proj_out.weight
        vae = SimpleNamespace(decoder=decoder, post_quant_conv=torch.nn.Identity(),
                              _latents_mean=torch.zeros(24), _latents_std=torch.ones(24),
                              _model_dtype=torch.float32, _blend=None, tokens_chunk_size=5,
                              token_overlap=2, vae_ratio_t=4, frame_pre_padding=3, frame_overlap=5)
        adapter = native.DepthVAE(vae, head, torch.device("cpu"))
        torch.testing.assert_close(decoder.proj_out.weight, original + 0.01)
        with patch("rowan_d10.depth_head.run_head", side_effect=lambda net, tok, stock, *a, **k: stock):
            result = adapter._adaptive_decode(torch.randn(1, 27, 7, 2, 2))
        self.assertEqual(result.shape, (1, 3, 28, 4, 4))
        self.assertFalse(decoder.transformer_blocks[35]._forward_pre_hooks)

    def test_decoder_side_injection(self):
        side = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
        for wrapped in (False, True):
            with self.subTest(wrapped=wrapped):
                hidden = torch.ones(2, 5, 4, dtype=torch.float16)
                native._inject_side([hidden] if wrapped else hidden, side)
                torch.testing.assert_close(hidden[:, :3], side.half() + 1)
                torch.testing.assert_close(hidden[:, 3:], torch.ones_like(hidden[:, 3:]))
        with self.assertRaisesRegex(RuntimeError, "decoder shape"):
            native._inject_side(torch.ones(1, 5, 4), side)

    def test_depth_tile_size_and_blending(self):
        from models.minimax_h3.components.video_autoencoder import AutoencoderKLMiniMaxH3
        model = AutoencoderKLMiniMaxH3.__new__(AutoencoderKLMiniMaxH3)
        model.spatial_compression_ratio = 16
        model.decoder = SimpleNamespace(patch_size=16)
        adapter = native.DepthVAE.__new__(native.DepthVAE)
        adapter.model, adapter.blend = model, model._blend
        sizes = []

        def decode(z):
            sizes.append(z.shape[-2:])
            return z.repeat_interleave(16, -2).repeat_interleave(16, -1)

        adapter._decode_tile = decode
        z = torch.arange(48 * 80, dtype=torch.float32).reshape(1, 1, 1, 48, 80)
        result = adapter._adaptive_decode(z)
        self.assertEqual(set(sizes), {(16, 16)})
        torch.testing.assert_close(result, decode(z))

        # Four constant tiles with 128 px overlaps contribute equally at the centre.
        values = iter((0., 1., 2., 3.))
        adapter._decode_tile = lambda z: z.new_full((1, 1, 1, 256, 256), next(values))
        result = adapter._adaptive_decode(z[..., :24, :24])
        self.assertEqual(result.shape[-2:], (384, 384))
        self.assertEqual(result[..., 192, 192].item(), 1.5)

    @torch.inference_mode()
    def test_split_convrot_decoder(self):
        from shared.qtypes.int8_convrot import (QLinearInt8ConvRot, Int8ConvRotWeightTensor,
                                                _QINT8_CONVROT_QTYPE, _rotate_activation)
        torch.manual_seed(42)
        linear = torch.nn.Linear
        attn = SimpleNamespace(heads=2, dim_head=4, to_out=linear(8, 8))
        ff = SimpleNamespace(w1=linear(8, 8), w2=linear(8, 8))
        block = SimpleNamespace(attn=attn, ff=ff)
        decoder = SimpleNamespace(transformer_blocks=[None] * 35 + [block], proj_out=linear(8, 8))
        head = SimpleNamespace(K=35, lora={})
        for name in ("35.attn.to_qkv", "35.attn.to_out", "35.ff.w1", "35.ff.w2", "proj_out.self"):
            head.lora[name + ".up"] = torch.randn(24 if name.endswith("qkv") else 8, 2)
            head.lora[name + ".down"] = torch.randn(2, 8)
        x = torch.randn(3, 8)
        expected = []
        for name in ("to_q", "to_k", "to_v"):
            layer = QLinearInt8ConvRot(8, 8, weights=_QINT8_CONVROT_QTYPE, dtype=torch.float32)
            packed = torch.randint(-100, 100, (8, 8), dtype=torch.int8)
            scales = torch.rand(8, 1)
            weight = Int8ConvRotWeightTensor.create(_QINT8_CONVROT_QTYPE, 0, packed.size(),
                                                   packed.stride(), packed, scales, compute_dtype=torch.float32)
            layer.weight = torch.nn.Parameter(weight, requires_grad=False)
            layer._convrot_group_size = 4
            setattr(attn, name, layer)
            expected.append(torch.nn.functional.linear(_rotate_activation(x, 4),
                                                       packed.float() * scales, layer.bias))
        base = torch.stack([y.reshape(3, 2, 4) for y in expected], dim=2).flatten(1)
        delta = x @ head.lora["35.attn.to_qkv.down"].T @ head.lora["35.attn.to_qkv.up"].T
        native.merge_decoder(decoder, head)
        actual = torch.stack([layer(x).reshape(3, 2, 4) for layer in
                              (attn.to_q, attn.to_k, attn.to_v)], dim=2).flatten(1)
        torch.testing.assert_close(actual, base + delta, atol=1e-4, rtol=1e-5)


class SamplingDeviceTests(unittest.TestCase):
    @torch.inference_mode()
    def test_seeded_noise_with_cuda_default(self):
        from plugins.h3depth.worker import backend
        from models.minimax_h3.transformer import patchify_video, VISUAL_COND_TIMESTEP
        lv = backend().long_video
        moments = torch.zeros(1, 48, 7, 4, 4)
        frames = torch.zeros(22, 64, 64, 3)
        vae = SimpleNamespace(device=torch.device("cpu"), latents_mean=torch.zeros(24),
                              latents_std=torch.ones(24), model=SimpleNamespace(
                                  encoder=torch.nn.Identity(), decoder=torch.nn.Identity(),
                                  quant_conv=torch.nn.Identity()))
        projection = torch.nn.Identity()
        seen = []

        def forward(video, audio, sigma, sigma_audio, cond, payload):
            seen.append((video, audio, payload["cond_video_rows"]))
            projection(video.new_zeros((28, 8)))
            return torch.zeros_like(video), None

        model = Mock(side_effect=forward, dtype=torch.float32, patch_size=(1, 2, 2),
                     hidden_size=8, final_layer=SimpleNamespace(video_out=projection))
        pipe = dict(vae=vae, model=model, manager=Mock(), timing={},
                    caption=(torch.zeros(1, 1, 8), {"minimax_token_tags": torch.zeros(1)}))
        # MMGP sets the default to CUDA even when an individual draw needs a CPU generator.
        # All actual model tensors in this regression test stay on CPU.
        previous = torch.get_default_device()
        try:
            torch.set_default_device("cuda")
            with patch.object(lv, "guide_moments_trained", return_value=moments):
                native.sample_window(pipe, frames, None, 17)
        finally:
            torch.set_default_device(previous)

        video, audio, rows = seen[0]
        rng = torch.Generator(device="cpu").manual_seed(17)
        torch.testing.assert_close(video, torch.randn(video.shape, generator=rng))
        torch.testing.assert_close(audio, torch.randn(audio.shape, generator=rng))
        guide = patchify_video(lv.guide_from_moments(vae, moments, True), model.patch_size)
        aug = VISUAL_COND_TIMESTEP
        perturbation = torch.randn(rows.shape, generator=rng.manual_seed(17))
        torch.testing.assert_close(rows, guide * aug + perturbation * (1 - aug))
