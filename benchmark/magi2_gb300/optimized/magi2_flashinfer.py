"""FlashInfer #11630 routed experts for the MAGI-2 release EP8 benchmark."""

import hashlib
from functools import lru_cache
from pathlib import Path

import torch

REVISION = "09d7b8cda95d53a1cdbcbba37bad7186979c3125"
SOURCE_HASH = "2070690455759ce5d77a7a455088bf7a316170b529b9c5363ad82c9398b6363a"


def verify_sources(root):
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    if digest.hexdigest() != SOURCE_HASH:
        raise RuntimeError(
            f"Expected FlashInfer multi_head_latent_moe at {REVISION}, got {root}"
        )


@lru_cache(maxsize=1)
def _api():
    from flashinfer.fused_moe.multi_head_latent_moe import api

    verify_sources(Path(api.__file__).resolve().parent)
    return api


def pack(w13, w2, router):
    from flashinfer.fused_moe.multi_head_latent_moe import _blackwell_fused

    api = _api()
    device = w13.device
    if torch.cuda.get_device_capability(device) != (10, 3):
        raise ValueError("The benchmark requires SM103")
    backend = api._quantized_module("nvfp4", device)
    if backend is not _blackwell_fused.nvfp4_backend or not callable(backend.run_full):
        raise RuntimeError("Expected FlashInfer fused SM103 NVFP4 backend")
    if w13.shape != (512, 4096, 512) or w2.shape != (512, 512, 2048):
        raise ValueError("Expected two local heads, 256 experts per head, D512/I2048")
    # SGLang interleaves gate/up rows and stores linear weights transposed.
    return api.prepare_weights(
        w13[:, 0::2].transpose(1, 2).contiguous(),
        w13[:, 1::2].transpose(1, 2).contiguous(),
        w2.transpose(1, 2).contiguous(),
        router.view(2, 256, 512),
        backend="sm100",
        quantization="nvfp4",
    )


@torch.no_grad()
def prepare(moe):
    router = moe.router
    if not (
        (moe.ep_size, moe.local_num_heads, router.top_k) == (8, 2, 8)
        and router.route_norm
        and router.score_func == "sigmoid"
        and abs(router.route_scale - 5.16) < 1e-6
        and router.expert_bias.dtype == torch.float32
        and router.expert_bias.shape == (512,)
        and router.expert_bias.device == router.gate.device
        and moe.nvfp4_activation == "mixed"
    ):
        raise ValueError("Expected MAGI-2 Base EP8 router and mixed NVFP4 activation")
    moe._fi_weights = pack(moe.experts.w13_weight, moe.experts.w2, router.gate)


def video(x, weights, bias, *, return_routing=False):
    return _api().multi_head_latent_moe(
        x.contiguous(),
        weights,
        bias.view(2, 256).contiguous(),
        top_k=8,
        route_scale=5.16,
        return_routing=return_routing,
    )


def complement(n, spans):
    video_spans = []
    start = 0
    for lo, hi in spans:
        if start < lo:
            video_spans.append((start, lo))
        start = hi
    if start < n:
        video_spans.append((start, n))
    return video_spans


def select_rows(owned, spans):
    if len(spans) == 1:
        return owned[slice(*spans[0])].contiguous()
    return torch.cat([owned[a:b] for a, b in spans])


def run_local(moe, owned, tail_start, ranges, step, ctx):
    fp4 = moe.experts._blackwell_fp4
    if not len(owned) or (step is not None and 0 <= step < fp4.w4a16_early_steps):
        return None
    protected = fp4._normalize_nonvideo_ranges(len(owned), tail_start or 0, ranges)
    spans = complement(len(owned), protected)
    if not spans:
        return None
    if moe._fi_weights is None:
        raise RuntimeError("Repack the FlashInfer weights after a weight update")
    # One invocation over all video spans preserves the rank-wide activation gain.
    x = select_rows(owned, spans)
    y = video(x, moe._fi_weights, moe.router.expert_bias)
    if ctx is not None:
        ctx.fi_video[ctx.step] += 1
        ctx.fi_rows += len(x)
    if not protected:
        return y.view(-1, 512)

    other = select_rows(owned, protected)
    if ctx is not None:
        ctx.fi_protected_rows += len(other)
    ranked = moe.router.route_ranked(other, with_ranks=False)
    ids, probs = moe.router(other) if ranked is None else ranked
    other_y = fp4(other.view(-1, 512), ids, probs, early_step=True).view_as(other)
    out = torch.empty_like(owned, memory_format=torch.contiguous_format)
    for runs, result in ((spans, y), (protected, other_y)):
        offset = 0
        for lo, hi in runs:
            out[lo:hi].copy_(result[offset : offset + hi - lo])
            offset += hi - lo
    return out.view(-1, 512)
