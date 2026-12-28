"""Rowan D10 inference on WanGP's Ref2VA transformer and stock video VAE."""
from pathlib import Path
from contextlib import contextmanager
import time

import torch


def merge_decoder(decoder, head):
    """Merge only into private tensors. WanGP can memory-map checkpoint weights."""
    blocks = decoder.transformer_blocks
    if len(blocks) != 36 or not 0 <= head.K < len(blocks):
        raise ValueError("D10 requires the full 36-block MiniMax H3 video decoder.")

    def merge(parent, name, key, up=None):
        layer = getattr(parent, name)
        weight = layer.weight
        if hasattr(layer, "_convrot_group_size"):
            from shared.qtypes.int8_convrot import Int8ConvRotWeightTensor, _rotate_activation
            if not isinstance(weight, Int8ConvRotWeightTensor):
                raise ValueError(f"Unrecognized WanGP ConvRot weights for {key}")
            # ConvRot transforms the input before the linear projection. Apply the
            # same symmetric rotation to the rows to recover the ordinary basis.
            base = weight._data.float() * weight._scale.float().reshape(-1, 1)
            base = _rotate_activation(base, layer._convrot_group_size)
        elif weight.dtype in (torch.float16, torch.bfloat16, torch.float32):
            base = weight.float()
        else:
            raise ValueError(f"Unsupported H3 decoder projection {key}: {weight.dtype}")
        if up is None:
            up = head.lora[key + ".up"]
        down = head.lora[key + ".down"]
        merged = torch.addmm(base, up.float(), down.float())
        # Use a plain linear so the new weight cannot be rotated again by the
        # quantized forward path. Never write to WanGP's memory-mapped storage.
        linear = torch.nn.Linear(layer.in_features, layer.out_features, bias=False, device="meta")
        linear.weight = torch.nn.Parameter(merged.to(weight.dtype), requires_grad=False)
        if layer.bias is not None:
            linear.bias = torch.nn.Parameter(layer.bias.detach().to(weight.dtype), requires_grad=False)
        setattr(parent, name, linear.eval())

    for i in range(head.K, len(blocks)):
        attn, ff = blocks[i].attn, blocks[i].ff
        key = f"{i}.attn.to_qkv"
        if hasattr(attn, "to_qkv"):
            merge(attn, "to_qkv", key)
        else:
            # Rowan stores heads × Q/K/V × head_dim. WanGP splits grouped
            # projections. Only the output factor is split, all share the input.
            up = head.lora[key + ".up"].unflatten(0, (attn.heads, 3, attn.dim_head))
            for name, part in zip(("to_q", "to_k", "to_v"), up.unbind(1)):
                merge(attn, name, key, part.flatten(0, 1))
        merge(attn, "to_out", f"{i}.attn.to_out")
        for name in ("w1", "w2"):
            merge(ff, name, f"{i}.ff.{name}")
    merge(decoder, "proj_out", "proj_out.self")


def _inject_side(hidden, side):
    """Add D10 features to patch tokens, preserving register and CLS rows."""
    # Older WanGP blocks receive [hidden]. Newer blocks receive the tensor directly.
    if isinstance(hidden, (list, tuple)):
        hidden, = hidden
    if (hidden.ndim != 3 or hidden.shape[0] != side.shape[0]
            or hidden.shape[1] < side.shape[1] or hidden.shape[2] != side.shape[2]):
        raise RuntimeError(f"Unexpected WanGP decoder shape {tuple(hidden.shape)} for D10 {tuple(side.shape)}")
    hidden[:, :side.shape[1]].add_(side.to(hidden))


class DepthVAE:
    """Adapt the native VAE to the streaming decoder and 17-frame guide encoder."""
    def __init__(self, vae, head, device):
        self.model, self.head, self.device = vae, head, device
        self.vae_dtype = vae._model_dtype
        self.latents_mean, self.latents_std = vae._latents_mean, vae._latents_std
        self.blend = vae._blend
        for key in ("tokens_chunk_size", "token_overlap", "vae_ratio_t", "frame_pre_padding", "frame_overlap"):
            setattr(self, key, getattr(vae, key))
        merge_decoder(vae.decoder, head)

    @property
    def first_stage_model(self):
        return self

    def _normalize_pixels(self, x):
        return (x.add(1).mul_(0.5) - self.model.pixel_mean.to(x)) / self.model.pixel_std.to(x)

    def _finalize_pixels(self, x):
        return (x * self.model.pixel_std.to(x) + self.model.pixel_mean.to(x)).clamp_(0, 1)

    def _encode_moments(self, clip):
        return self.model.quant_conv(self.model.encoder(clip))

    def _adaptive_decode(self, z):
        # H3's ViT decoder produces a visible patch grid above 256 px. This
        # limit is independent of the larger tiles used for guide encoding.
        scale = self.model.decoder.patch_size
        height, width = (n * scale for n in z.shape[-2:])
        if max(height, width) <= 256:
            return self._decode_tile(z)
        ys, heights, y_overlap = self.model._split_tiles(height, 256, 64)
        xs, widths, x_overlap = self.model._split_tiles(width, 256, 64)
        canvas = None
        for i, (y, dy) in enumerate(zip(ys, heights)):
            # Save the previous row before overwriting it. At intersections
            # both neighbours must include their already blended overlaps.
            above = canvas[..., y:y + y_overlap[i-1], :].clone() if i else None
            for j, (x, dx) in enumerate(zip(xs, widths)):
                tile = self._decode_tile(z[..., y//scale:(y+dy)//scale, x//scale:(x+dx)//scale])
                if canvas is None:
                    canvas = tile.new_empty((*tile.shape[:-2], height, width))
                if i:
                    tile = self.blend(above[..., x:x+dx], tile, y_overlap[i-1], dim=-2)
                if j:
                    left = canvas[..., y:y+dy, x:x+x_overlap[j-1]]
                    tile = self.blend(left, tile, x_overlap[j-1], dim=-1)
                canvas[..., y:y+dy, x:x+dx].copy_(tile)
                del tile
        return canvas

    def _decode_tile(self, z):
        from rowan_d10.depth_head import run_head
        decoder = self.model.decoder.to(self.device)
        _, _, t, h, w = z.shape
        latent = self.model.post_quant_conv.to(self.device)(z[:, :24])
        side = self.head.side_out.to(self.device)(z[:, 24:].flatten(2).transpose(1, 2).float())
        side = side - side.mean(dim=1, keepdim=True)

        def inject(module, args):
            _inject_side(args[0], side)

        handle = decoder.transformer_blocks[self.head.K].register_forward_pre_hook(inject)
        try:
            tokens = decoder(latent, tokens=True)
        finally:
            handle.remove()
        stock = decoder.unpatchify(decoder.proj_out(tokens), t, h, w)
        if getattr(self, "fast", False):
            from rowan_d10.depth_head import stock_to_depth, depth_to_pixels
            from rowan_d10.fast_head import FastHead
            if self.fast_head is None:
                self.fast_head = FastHead(self.head.head, self.device)
            return depth_to_pixels(torch.cat([
                self.fast_head(token, t, h, w, stock_to_depth(pixel.float()))
                for token, pixel in zip(tokens.split(1), stock.split(1))
            ]))
        return run_head(self.head.head.to(self.device), tokens, stock, t, h, w, dtype=torch.bfloat16)


def predict(model, caption, guide, noise, audio, clean, mask, seed):
    """One Euler step. Context rows run at their own noise levels."""
    from models.minimax_h3.transformer import patchify_video, VISUAL_COND_TIMESTEP
    cond, metadata = caption
    aug = VISUAL_COND_TIMESTEP
    rows = patchify_video(guide.float(), model.patch_size)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    perturbation = torch.randn(rows.shape, device="cpu", dtype=torch.float32, generator=rng).to(rows.device)
    payload = dict(fps=24, attention_sparsity=1.0, text_token_tags=metadata["minimax_token_tags"],
                   keyframes=[dict(anchor="first", latent_frame_count=guide.shape[2])],
                   cond_video_rows=rows * aug + perturbation * (1 - aug))
    injected = clean * aug + noise * (1 - aug)
    video = torch.lerp(injected, noise, mask)
    sigma = mask.flatten().clamp_min(1 - aug)
    # Smart Inputs Chunker can invoke video_out several times in a single forward.
    chunks = []

    def capture(module, inputs):
        chunks.append(inputs[0].detach().reshape(-1, model.hidden_size).to("cpu", torch.float16))

    handle = model.final_layer.video_out.register_forward_pre_hook(capture)
    try:
        velocity, _ = model(video, audio, sigma, sigma.new_ones(1),
                            cond.to(video.device, model.dtype), payload)
    finally:
        handle.remove()
    t, h, w = noise.shape[2:]
    if sum(len(x) for x in chunks) != t * (h // 2) * (w // 2):
        raise RuntimeError("WanGP returned an unexpected number of H3 video tokens.")
    tokens = torch.cat(chunks).view(t, h // 2, w // 2, model.hidden_size)
    return video + mask * velocity.float(), tokens


def sample_window(pipe, frames, ctx, seed, soft=0, guide_prefix=None):
    from rowan_d10 import long_video as lv
    vae = pipe["vae"]
    device = vae.device
    start = time.perf_counter()
    vae.model.decoder.cpu()
    vae.model.encoder.to(device)
    vae.model.quant_conv.to(device)
    prefix = 0 if guide_prefix is None else guide_prefix.shape[2] // 5
    moments = lv.guide_moments_trained(vae, frames[17 * prefix:])
    if prefix:
        moments = torch.cat((guide_prefix, moments), dim=2)
    vae.model.encoder.cpu()
    vae.model.quant_conv.cpu()
    lv.check_finite("guide moments", moments)
    # MMGP defaults allocations to CUDA. Rowan uses a seeded CPU generator.
    with torch.device("cpu"):
        guide = lv.guide_from_moments(vae, moments, True)
    encoded = time.perf_counter()
    rng = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn(guide.shape, device="cpu", dtype=torch.float32, generator=rng).to(device)
    audio = torch.randn((1, 32, 2, round(len(frames) / lv.FPS * lv.AUDIO_LATENT_FPS)),
                        device="cpu", dtype=torch.float32, generator=rng).to(device)
    clean = torch.zeros_like(noise)
    mask = torch.ones((1, 1, noise.shape[2], 1, 1), device=device)
    if ctx is not None:
        n = ctx.shape[2]
        clean[:, :, :n] = lv.apply_lcm(pipe["lcm"], ctx).to(device)
        mask[:, :, :n] = 0
        if soft:
            mask[0, 0, n-soft:n, 0, 0] = torch.arange(1, soft + 1, device=device) / (soft + 1)
    out, tokens = predict(pipe["model"], pipe["caption"], guide, noise, audio, clean, mask, seed)
    pipe["manager"].unload_all()
    if ctx is not None:
        # Hand back raw latents so the continuity correction is applied only once.
        out[:, :, :n] = torch.lerp(ctx.to(device), out[:, :, :n], mask[:, :, :n])
    lv.check_finite("video tokens", tokens)
    lv.check_finite("sampled latents", out)
    pipe["_tokens"] = tokens
    timing = pipe["timing"]
    timing["encode_s"] = timing.get("encode_s", 0) + encoded - start
    timing["sample_s"] = timing.get("sample_s", 0) + time.perf_counter() - encoded
    return out.cpu(), moments


def profile_options(memory):
    """Map WanGP's fractional profiles to MMGP's integer profiles and modifiers."""
    profile = memory["profile"]
    options = dict(profile_no=int(profile), autoPreload=memory["dynamic"],
                   minimumBudget=memory["preload"], smartPinning=0)
    if profile == 3.5:
        options["pinnedMemory"] = False
    elif profile == 4.5:
        options["asyncTransfers"] = False
    return options


@contextmanager
def pipeline(h3, paths, caption_path, memory):
    from models.minimax_h3.minimax_h3_main import _load_transformer, _load_video_vae
    from mmgp import offload, quant_router
    from safetensors import safe_open
    from shared.attention import attention_shared_state

    from shared.kernels import int8_backend, rowmap_linear  # register projection kernels
    quant_router.register_handler("shared.qtypes.int8_convrot")
    int8_backend.configure("auto", 1)
    caption, = torch.load(caption_path, map_location="cpu", weights_only=True)
    head = h3._load_head(paths["head"])
    up = h3.load_head_2x(paths["2x"]) if "2x" in paths else None
    with safe_open(paths["lora"], framework="pt") as payload:
        state = {k.removeprefix("h3_lcm."): payload.get_tensor(k).float()
                 for k in payload.keys() if k.startswith("h3_lcm.")}
    lcm = None
    if state:
        lcm = h3._LatentContinuity(state["conv1.weight"].shape[0])
        lcm.load_state_dict(state)
        lcm.eval().requires_grad_(False)

    vae = DepthVAE(_load_video_vae(paths["vae"], qkv_splitting=False), head, torch.device("cuda"))
    vae.fast_head = None
    vae.fast = (memory.get("fast_head", True) and torch.cuda.is_bf16_supported()
                and hasattr(torch.nn.functional, "rms_norm")
                and Path(h3.__file__).with_name("fast_head.py").is_file())
    print(f"H3> Depth head: {'fast BF16' if vae.fast else 'standard'}", flush=True)
    model = _load_transformer(paths["unet"], torch.bfloat16)
    manager = offload.profile({"transformer": model}, **profile_options(memory), quantizeTransformer=False,
                              loras=["transformer"], cudaGraphs=False)

    def preprocess(weights):
        adapters = {k: v for k, v in weights.items() if not k.startswith("h3_lcm.")}
        return model.preprocess_loras("minimax_h3_ref2va_pruned", adapters)

    def park():
        # Keep MMGP hooks, the loaded LoRA and merged VAE weights for the next clip.
        manager.unload_all()
        vae.fast_head = None
        vae.model.cpu()
        head.cpu()
        if lcm is not None:
            lcm.cpu()
        torch.cuda.empty_cache()

    def release():
        nonlocal manager
        if manager is not None:
            manager.release()
            manager = None
            vae.fast_head = None
            vae.model.cpu()
            head.cpu()
            if lcm is not None:
                lcm.cpu()
            torch.cuda.empty_cache()

    try:
        loaded = offload.load_loras_into_model(model, [paths["lora"]], preprocess_sd=preprocess,
                                                split_linear_modules_map=model.split_linear_modules_map)
        if not loaded:
            raise ValueError("WanGP could not apply the D10 LoRA to the Ref2VA Pruned checkpoint.")
        with attention_shared_state():
            yield dict(model=model, vae=vae, head=head, up2x=up, lcm=lcm, caption=caption,
                       manager=manager, sample_window=sample_window, release=release, park=park)
    finally:
        release()
