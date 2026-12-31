"""Request-scoped MAGI-2 Sol2 experiments in a serial SGLang worker.

Before each request: import attention, hybrid; attention.apply(hybrid, variant)
Use "baseline" to restore the original module functions. No SGLang source edits.
The sink variant intentionally rounds the final merge only once to BF16.
"""

import math
from typing import NamedTuple

_active = None


def _require(ok, message):
    if not ok:
        raise RuntimeError("Sol2 optimization: " + message)


def _direct(hybrid, q, k, v, op):
    import experiment
    import torch

    ctx = experiment.ACTIVE
    _require(ctx is not None, "missing request context")
    batch, tokens, heads, dim = q.shape
    groups = k.size(2)
    _require(
        batch == 1
        and (heads, groups) in ((8, 1), (16, 2))
        and dim == 128
        and k.shape == v.shape == (1, tokens, groups, 128)
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and tokens > 0
        and tokens % 128 == 0,
        "expected aligned EP4/EP8 BF16 video GQA",
    )

    # Physical order is KV0 repeated for Q0-7, then KV1 for Q8-15.
    # Materialize each K/V once, keeping the unexpanded inputs for the FA legs.
    def expand(x):
        return (
            x.unsqueeze(3)
            .expand(1, tokens, groups, 8, 128)
            .reshape(1, tokens, heads, 128)
            .contiguous()
        )

    result, state = op(
        q.contiguous(), expand(k), expand(v), beta=hybrid.BETA, return_state=True
    )
    _require(
        result.shape == q.shape
        and result.dtype == q.dtype
        and result.is_contiguous()
        and state.basis.shape == state.denominator.shape == (heads, tokens)
        and state.basis.dtype == state.denominator.dtype == torch.float32,
        "unexpected SM103 Full4 state",
    )
    ctx.kernels += 1
    if ctx.route is None:
        # Preserve the previous "first 8 Q heads of first sampled request" diagnostic.
        ctx.route = (state.words[:8].clone(), tokens)
    raw = (state.basis * math.log(2) + torch.log(state.denominator)).unsqueeze(0)
    ctx.v4_direct = getattr(ctx, "v4_direct", 0) + 1
    return result, raw


class _Parts(NamedTuple):
    video: object
    video_lse: object
    tail: object
    tail_lse: object
    extra: object
    extra_lse: object
    sink: object
    ctx: object


def _parts(hybrid, q, k, v, sink, mask, scale, fa, op, ctx):
    """Keep the pinned BF16 probes, validation set and log-mass calibration."""
    import torch

    n = q.size(1)
    _require(
        ctx is not None
        and math.isclose(scale, 128**-0.5, rel_tol=1e-5)
        and k.shape[1] == n
        and v.shape == k.shape,
        "unsupported self-attention input",
    )
    samples = hybrid.SAMPLES
    if ctx.bounds is None:
        ctx.bounds = hybrid.split_bounds(mask, n)
        lo, hi = ctx.bounds
        ctx.probes = torch.arange(samples, device=q.device, dtype=torch.long) * (
            hi - lo
        ) // samples + (hi - lo) // (samples * 2)
    lo, hi = ctx.bounds
    _require(
        lo == 0 and 0 < hi < n and hi % 128 == 0,
        "fusion requires a protected suffix only",
    )
    qv, kv, vv = (x[:, :hi].contiguous() for x in (q, k, v))
    out, raw = hybrid.video_4bit(qv, kv, vv, op)
    qo = torch.cat((qv.index_select(1, ctx.probes), q[:, hi:].contiguous()), dim=1)
    ext, le = hybrid.normalized_fa(fa, qo, k, v)
    tail, lt = hybrid.normalized_fa(
        fa, qv, k[:, hi:].contiguous(), v[:, hi:].contiguous()
    )
    total = le[:, :, :samples]
    other = lt.index_select(2, ctx.probes)
    gap = (other - total).clamp(max=-1e-6)
    ref = total + torch.log(-torch.expm1(gap))
    estimates = raw.index_select(2, ctx.probes)
    fit = (ref - estimates)[:, :, ::2].median(dim=-1, keepdim=True).values
    video_mass = raw + fit
    # Full-size logaddexp is unnecessary: only 16 validation rows are observed.
    sampled = torch.logaddexp(video_mass.index_select(2, ctx.probes), other)[:, :, 1::2]
    ref_lse = total[:, :, 1::2]
    z = sink.reshape(1, -1, 1).float()
    err = (sampled - ref_lse).abs()
    gate_err = (torch.sigmoid(sampled - z) - torch.sigmoid(ref_lse - z)).abs()
    ctx.diagnostics.append(
        torch.stack(
            (
                err.mean(),
                err.amax(),
                gate_err.mean(),
                gate_err.amax(),
                fit.mean(),
                fit.abs().amax(),
            )
        )
    )
    return _Parts(
        out,
        video_mass.contiguous(),
        tail,
        lt.contiguous(),
        ext[:, samples:],
        le[:, :, samples:].contiguous(),
        sink,
        ctx,
    )


def _finish(layers, parts, lse, sink, total_len):
    """Consume our private marker at exactly the existing Sol2 sink call site."""
    import experiment

    _require(
        isinstance(parts, _Parts)
        and lse is None
        and sink is parts.sink
        and parts.ctx is experiment.ACTIVE,
        "unexpected source for fused sink",
    )
    o, lv, tail, lt, ext, le, _, ctx = parts
    # Check all conditions of the pinned Triton dispatch. Never use its portable fallback.
    _require(
        layers._TRITON_AVAILABLE
        and o.is_cuda
        and o.size(-1) == 128
        and all(t.stride(-1) == 1 for t in (o, lv, tail, lt, ext, le))
        and total_len >= o.size(1) + ext.size(1)
        and sink.numel() == o.size(2),
        "Triton modality merge is not available for this layout",
    )
    merged = layers.magi2_merge_modality_attn_sink_pad(
        o, lv, tail, lt, ext, le, sink, total_len
    )
    _require(
        merged.shape == (1, total_len, o.size(2), 128) and merged.dtype == o.dtype,
        "bad fused sink output",
    )
    ctx.v4_sink = getattr(ctx, "v4_sink", 0) + 1
    return merged


def _restore():
    global _active
    if _active is not None:
        for module, name, old in reversed(_active):
            setattr(module, name, old)
        _active = None


def apply(hybrid_module, variant):
    """Switch before profiling hooks are installed. Restore those hooks before switching again."""
    global _active
    _restore()
    if variant == "baseline":
        return
    if variant not in ("direct", "sink"):
        raise ValueError("Expected baseline, direct or sink")
    hybrid = hybrid_module
    _require(
        hybrid.CHUNK == 8 and hybrid.SAMPLES == 32 and hybrid.BETA == 1.35,
        "expected the pinned 8-head chunk, 32 probes and beta=1.35",
    )

    def video_4bit(q, k, v, op):
        return _direct(hybrid, q, k, v, op)

    edits = [(hybrid, "video_4bit", video_4bit)]
    if variant == "sink":
        import experiment
        import sol_attn2

        from sglang.multimodal_gen.runtime.layers.attention.backends import (
            magi2_sol_attn as backend,
        )
        from sglang.multimodal_gen.runtime.models.dits import magi2_layers as layers

        _require(
            layers._TRITON_AVAILABLE
            and callable(layers.magi2_merge_modality_attn_sink_pad),
            "SGLang 5dce72f Triton modality merge required",
        )
        _require(
            backend.try_magi2_cuda_sol_attend.__globals__.get(
                "apply_attention_sink_and_pad"
            )
            is backend.apply_attention_sink_and_pad,
            "sink dispatch is not patchable",
        )

        def run(q, k, v, sink, mask, scale, fa, step, layer):
            ctx = experiment.ACTIVE
            parts = _parts(
                hybrid, q, k, v, sink, mask, scale, fa, sol_attn2.attention, ctx
            )
            ctx.sol2_calls.append((step, layer))
            return parts, None

        def apply_attention_sink_and_pad(out, lse, sinks, total_seqlen):
            return _finish(layers, out, lse, sinks, total_seqlen)

        edits.extend(
            (
                (hybrid, "run", run),
                (backend, "apply_attention_sink_and_pad", apply_attention_sink_and_pad),
            )
        )
    _active = [(module, name, getattr(module, name)) for module, name, new in edits]
    try:
        for module, name, new in edits:
            setattr(module, name, new)
    except BaseException:
        _restore()
        raise
