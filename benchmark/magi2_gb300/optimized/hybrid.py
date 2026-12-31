"""MAGI-2 T2VA adapter for Sana 03bd0029 Full4. No fallback in timed sparse layers.

The Sol2 state isn't an absolute log-normalizer. Calibrate the unknown log
offset per head with a small number of FA queries. Never estimate attention
to non-video tokens with the four-bit path. Apply learned sinks after merging.
"""

import math
import os

import torch

BETA = float(os.environ.get("SOL2_BETA", "1.35"))
SAMPLES = 32
CHUNK = int(os.environ.get("SOL2_HEAD_CHUNK", "8"))


def split_bounds(mask, n):
    if mask is None or mask.numel() != (n + 63) // 64:
        raise RuntimeError("Expected protected T2VA block mask")
    protected = mask.tolist()
    left = 0
    while left < len(protected) and protected[left]:
        left += 1
    right = len(protected)
    while right > left and protected[right - 1]:
        right -= 1
    if any(protected[left:right]):
        raise RuntimeError(
            "Discontiguous exact regions not supported by this experiment"
        )
    # Keep both sides of every protected block dense. Round the sparse region
    # inwards to 128 rows to avoid a partial tile and retain Q/K alignment.
    start = ((left + 1) // 2) * 128
    end = min(right * 64, n) // 128 * 128
    if end - start < 128 or (end == n and not start):
        raise RuntimeError("Invalid video/conditioning split")
    return start, end


def normalized_fa(fa, q, k, v):
    o, l = fa(q, k, v, return_softmax_lse=True)
    if l.shape != (1, q.shape[2], q.shape[1]) or o.shape != q.shape:
        raise RuntimeError(f"Bad FA layout: {o.shape} {l.shape} {q.shape}")
    return o, l.float()


def video_4bit(q, k, v, op):
    import experiment as ex

    b, t, h, d = q.shape
    g = k.size(2)
    if b != 1 or h % g or d != 128 or q.shape[1] != k.shape[1] or k.shape != v.shape:
        raise RuntimeError("Expected aligned 128-dimensional GQA")
    ratio = h // g
    chunk = min(CHUNK, ratio)
    if ratio % chunk:
        raise RuntimeError("Head group not divisible by chunk")
    out = torch.empty_like(q, memory_format=torch.contiguous_format)
    logmass = torch.empty((1, h, t), device=q.device, dtype=torch.float32)
    for j in range(g):
        kk = k[:, :, j : j + 1].expand(1, t, chunk, d).contiguous()
        vv = v[:, :, j : j + 1].expand(1, t, chunk, d).contiguous()
        for i in range(j * ratio, (j + 1) * ratio, chunk):
            result, state = op(
                q[:, :, i : i + chunk].contiguous(),
                kk,
                vv,
                beta=BETA,
                return_state=True,
            )
            out[:, :, i : i + chunk].copy_(result)
            logmass[0, i : i + chunk].copy_(
                state.basis * math.log(2) + torch.log(state.denominator)
            )
            if ex.ACTIVE is not None:
                ex.ACTIVE.kernels += 1
                if ex.ACTIVE.route is None:
                    ex.ACTIVE.route = (state.words.clone(), t)
            del state, result
    return out, logmass


def hybrid(q, k, v, sink, mask, scale, fa, op, ctx):
    n = q.size(1)
    if not math.isclose(scale, 128**-0.5, rel_tol=1e-5) or k.shape[1] != n:
        raise RuntimeError("Only T2VA self-attention at default scale is supported")
    if ctx.bounds is None:
        ctx.bounds = split_bounds(mask, n)
        lo, hi = ctx.bounds
        ctx.probes = torch.arange(SAMPLES, device=q.device, dtype=torch.long) * (
            hi - lo
        ) // SAMPLES + (hi - lo) // (SAMPLES * 2)
    lo, hi = ctx.bounds

    def extra(x):
        if lo == 0:
            return x[:, hi:].contiguous()
        return torch.cat([x[:, :lo], x[:, hi:]], dim=1)

    qv, kv, vv = (x[:, lo:hi].contiguous() for x in (q, k, v))
    out, raw = video_4bit(qv, kv, vv, op)
    # Independent BF16 queries against all keys (including video). The first
    # SAMPLES rows provide exact reference LSE values for the same positions.
    qo = torch.cat((qv.index_select(1, ctx.probes), extra(q)), dim=1)
    ext, le = normalized_fa(fa, qo, k, v)
    tail, lt = normalized_fa(fa, qv, extra(k), extra(v))
    total = le[:, :, :SAMPLES]
    other = lt.index_select(2, ctx.probes)
    gap = (other - total).clamp(max=-1e-6)
    ref = total + torch.log(-torch.expm1(gap))
    estimates = raw.index_select(2, ctx.probes)
    # Fit on 16 positions only; do not fit the interleaved validation samples.
    fit = (ref - estimates)[:, :, ::2].median(dim=-1, keepdim=True).values
    video_mass = raw + fit
    merged = torch.logaddexp(video_mass, lt)
    gate = (lt - merged).exp().transpose(1, 2).unsqueeze(-1)
    # Gate in [0,1]. BF16 output, FP32 partition function, just like FA.
    out.lerp_(tail, gate.to(out.dtype))
    sampled = merged.index_select(2, ctx.probes)[:, :, 1::2]
    ref_lse = total[:, :, 1::2]
    z = sink.reshape(1, -1, 1).float()
    ctx.diagnostics.append(
        torch.stack(
            (
                (sampled - ref_lse).abs().mean(),
                (sampled - ref_lse).abs().amax(),
                (torch.sigmoid(sampled - z) - torch.sigmoid(ref_lse - z)).abs().mean(),
                (torch.sigmoid(sampled - z) - torch.sigmoid(ref_lse - z)).abs().amax(),
                fit.mean(),
                fit.abs().amax(),
            )
        )
    )
    ext = ext[:, SAMPLES:]
    le = le[:, :, SAMPLES:]
    out = torch.cat((ext[:, :lo], out, ext[:, lo:]), dim=1)
    merged = torch.cat((le[:, :, :lo], merged, le[:, :, lo:]), dim=2)
    return out, merged


def run(q, k, v, sink, mask, scale, fa, step, layer):
    import experiment as ex
    import sol_attn2

    ctx = ex.ACTIVE
    if ctx is None:
        raise RuntimeError("Missing benchmark context")
    out, lse = hybrid(q, k, v, sink, mask, scale, fa, sol_attn2.attention, ctx)
    ctx.sol2_calls.append((step, layer))
    return out, lse
