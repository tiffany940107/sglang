"""Opt-in, serial MAGI-2 FA4 split-KV experiment for SGLang 5dce72f.

Call apply(1|4|8|16) before experiment4.configure(), with profiler hooks absent.
Calling apply(1) restores the original callables. No changes to S5, D3, Sol2,
FA precision, the protected key set, output layout or the sink calculation.

For the pinned 250-frame run, every rank should see 340 BF16 probe/extra calls
and 180 S5 cached-video calls. Count only completed, static FP32 combines.
"""

from functools import wraps
from threading import local

_active = None
_trace = local()


def _need(value, message):
    if not value:
        raise RuntimeError("FA4 SplitKV: " + message)


def _restore():
    global _active
    if _active is not None:
        for module, name, original in reversed(_active):
            setattr(module, name, original)
        _active = None


def _selected(ctx, q, k, v):
    if ctx is None or not (3 <= getattr(ctx, "step", -1) < 16):
        return False
    return (
        q.ndim == k.ndim == v.ndim == 4
        and q.size(0) == k.size(0) == 1
        and 0 < q.size(1) <= 2048
        and k.size(1) >= 200000
        and (q.size(2), k.size(2)) in ((8, 1), (16, 2))
        and q.size(3) == k.size(3) == 128
        and v.shape == k.shape
    )


def apply(num_splits):
    """Install at the LSE op boundary and verify the combine, or restore at 1."""
    global _active
    _need(getattr(_trace, "pending", None) is None, "cannot switch inside a call")
    _restore()
    if type(num_splits) is not int or num_splits not in (1, 4, 8, 16):
        raise ValueError("num_splits must be 1, 4, 8 or 16")
    if num_splits == 1:
        return

    import experiment
    import torch

    from sglang.kernels.ops.attention import flash_attention_v4 as api
    from sglang.kernels.ops.attention.flash_attn.cute import interface as native
    from sglang.multimodal_gen.runtime.layers.attention.backends import flash_attn as fa

    _need(torch.cuda.get_device_capability() == (10, 3), "expected SM103")
    _need(
        fa.fa_ver == 4 and api.is_flash_attention_v4_available(),
        "expected FA4 after baseline warmup",
    )
    _need(
        api._flash_attn_varlen_func is native._flash_attn_fwd
        and native._flash_attn_fwd.__globals__.get("_flash_attn_fwd_combine")
        is native._flash_attn_fwd_combine,
        "unexpected FA4 implementation",
    )
    _need(
        fa.FlashAttentionImpl.forward.__globals__.get("flash_attn_varlen_func_op_lse")
        is fa.flash_attn_varlen_func_op_lse,
        "install before profiler hooks",
    )
    original = fa.flash_attn_varlen_func_op_lse
    combine = native._flash_attn_fwd_combine
    _need(hasattr(combine, "compile_cache"), "missing vendored FA4 compile cache")

    # The native function references its global name to get the cache.
    # functools.wraps copies that attribute by identity.
    @wraps(combine)
    def checked_combine(out_partial, lse_partial, out, lse=None, *args, **kwargs):
        pending = getattr(_trace, "pending", None)
        if pending is not None:
            shape, device, seen = pending
            _need(not seen, "multiple combines for one call")
            _need(
                kwargs.get("num_splits_dynamic_ptr") is None
                and (len(args) < 3 or args[2] is None),
                "dynamic split count not verified",
            )
            _need(
                tuple(out_partial.shape) == (num_splits, *shape)
                and tuple(lse_partial.shape) == (num_splits, *shape[:-1])
                and lse is not None
                and tuple(lse.shape) == shape[:-1]
                and tuple(out.shape) == shape,
                "actual FP32 partial count or combine layout differs from request",
            )
            _need(
                out_partial.dtype == lse_partial.dtype == lse.dtype == torch.float32
                and out.dtype == torch.bfloat16
                and all(
                    t.device == device for t in (out_partial, lse_partial, out, lse)
                ),
                "wrong combine precision or device",
            )
        result = combine(out_partial, lse_partial, out, lse, *args, **kwargs)
        if pending is not None:
            pending[2] += 1
        return result

    def requested_lse(*args, **kwargs):
        ctx = experiment.ACTIVE
        if ctx is None:
            return original(*args, **kwargs)
        q, k, v = (
            args[i] if len(args) > i else kwargs[key]
            for i, key in enumerate(("q", "k", "v"))
        )
        if not _selected(ctx, q, k, v):
            return original(*args, **kwargs)
        _need(
            len(args) <= 3
            and fa.fa_ver == 4
            and kwargs.get("ver", 4) == 4
            and kwargs.get("num_splits", 1) == 1
            and kwargs.get("return_softmax_lse", True)
            and not kwargs.get("causal", False)
            and not kwargs.get("softcap", 0)
            and tuple(kwargs.get("window_size") or (-1, -1)) == (-1, -1)
            and all(
                kwargs.get(k) is None
                for k in (
                    "cu_seqlens_q",
                    "cu_seqlens_k",
                    "seqused_q",
                    "seqused_k",
                    "page_table",
                    "qv",
                    "sinks",
                    "q_descale",
                    "k_descale",
                    "v_descale",
                )
            ),
            "unexpected FA4 call options",
        )
        _need(
            q.is_cuda
            and q.device == k.device == v.device
            and q.dtype == k.dtype == v.dtype == torch.bfloat16
            and not torch.is_grad_enabled()
            and not torch.cuda.is_current_stream_capturing(),
            "expected eager, inference-only BF16",
        )
        _need(getattr(_trace, "pending", None) is None, "nested split-KV call")
        pending = [tuple(q.shape), q.device, 0]
        _trace.pending = pending
        try:
            kwargs["num_splits"] = num_splits
            o, lse = original(*args, **kwargs)
        finally:
            _trace.pending = None
        _need(
            pending[2] == 1,
            "no verified FA4 combine (split count ignored or backend changed)",
        )
        _need(
            o.shape == q.shape
            and o.dtype == q.dtype
            and lse.shape == (1, q.size(2), q.size(1))
            and lse.dtype == torch.float32,
            "wrong output or LSE",
        )
        if not hasattr(ctx, "v4_splitkv_steps"):
            ctx.v4_splitkv_steps = [0] * 16
            ctx.v4_splitkv_shapes = {}
        ctx.v4_splitkv = getattr(ctx, "v4_splitkv", 0) + 1
        ctx.v4_splitkv_steps[ctx.step] += 1
        tag = f"q{q.size(1)}_k{k.size(1)}_h{q.size(2)}_kv{k.size(2)}_s{num_splits}"
        ctx.v4_splitkv_shapes[tag] = ctx.v4_splitkv_shapes.get(tag, 0) + 1
        return o, lse

    _need(checked_combine.compile_cache is combine.compile_cache, "lost FA4 JIT cache")
    _active = [
        (fa, "flash_attn_varlen_func_op_lse", original),
        (native, "_flash_attn_fwd_combine", combine),
    ]
    try:
        native._flash_attn_fwd_combine = checked_combine
        fa.flash_attn_varlen_func_op_lse = requested_lse
    except BaseException:
        _restore()
        raise
