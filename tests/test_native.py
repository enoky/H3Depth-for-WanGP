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
            (root / settings.BASE["vae"][0]).touch()
            paths = settings.model_paths(False, [])
            self.assertEqual(paths["unet"], str(root / int8))
            self.assertIn("vae", paths)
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
