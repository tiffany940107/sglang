"""Opt-in MAGI-2 NVFP4 adapter. Load only with the pinned Longcheng module.

Retain SGLang W4A16 for the early steps and protected spans. Only the other
rows share one per-rank input gain. No checkpoint keys or routing state are
changed. The independent CUDA stream is per thread and device.
"""

import os
import threading
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import torch
import torch.distributed as dist

enabled = os.getenv("SGLANG_MAGI2_LONGCHENG", "0") == "1"
schedule = os.getenv("SGLANG_MAGI2_MOE_SCHEDULE", "nccl")
_layers = os.getenv("SGLANG_MAGI2_LONGCHENG_LAYERS", "all")
# c43f6ca: fused routing includes quantize + dispatch. N256 v3 requires its own
# interleaved FC1 layout and already selects the fast SwiGLU implementation.
_flags = frozenset({"fast-route", "scratch", "n256-expert"})
_state = threading.local()
_counts = Counter()


def reset_stats():
    _counts.clear()


def stats():
    return {
        **dict(_counts),
        **{
            k: _counts[k]
            for k in (
                "dense_mlp",
                "dense_spec",
                "dense_spec_aux",
                "routed",
                "protected",
                "serial",
                "parallel",
                "nccl",
                "video_rows",
                "protected_rows",
                "split_fused",
                "merge_fused",
                "fast_route",
                "n256_expert",
                "n256_v3",
            )
        },
    }


def selected(index):
    return enabled and (
        _layers == "all" or int(index) in {int(k) for k in _layers.split(",")}
    )


def clear(moe):
    moe._lc_prepared = None


def _stamp(w):
    return (id(w), w.data_ptr(), w.device, None if w.is_inference() else w._version)


@torch.no_grad()
def prepare(moe):
    """Pack once on load, before SGLang releases its interleaved BF16 parameters."""
    from ._m2lc import routed

    clear(moe)
    e, r = moe.experts, moe.router
    h = moe.local_num_heads
    w, d = e.w13_weight, e.w2
    if not (
        (moe.ep_size, h) in ((4, 4), (8, 2))
        and r.top_k == 8
        and r.route_norm
        and r.score_func == "sigmoid"
        and abs(r.route_scale - 5.16) < 1e-6
        and w.is_cuda
        and torch.cuda.get_device_capability(w.device) in ((10, 0), (10, 3))
        and w.dtype == d.dtype == torch.bfloat16
        and w.shape == (h * 256, 4096, 512)
        and d.shape == (h * 256, 512, 2048)
        and r.gate.shape == (h * 256, 512)
        and r.gate.dtype == torch.float32
        and d.device == r.gate.device == r.expert_bias.device == w.device
    ):
        raise ValueError(
            "Longcheng expects the loaded BF16 MAGI-2 Base HP4/8 block on SM100/103"
        )
    # The checkpoint uses contiguous halves. SGLang has already interleaved them.
    with torch.cuda.device(w.device):
        state = routed.prepare(
            dict(
                router=r.gate.view(h, 256, 512),
                bias=r.expert_bias.view(h, 256),
                gate=w[:, 0::2].transpose(1, 2).contiguous(),
                up=w[:, 1::2].transpose(1, 2).contiguous(),
                down=d.transpose(1, 2).contiguous(),
            ),
            "nvfp4",
            flags=_flags,
        )
        # Only the independent FlashInfer oracle needs the original two-head banks.
        state = replace(state, weights=(SimpleNamespace(quantization="nvfp4"),))
        moe._lc_prepared = (state, _stamp(r.gate), _stamp(r.expert_bias))


def _data(moe):
    entry = getattr(moe, "_lc_prepared", None)
    if entry is None:
        return None
    plan, gate, bias = entry
    if gate != _stamp(moe.router.gate) or bias != _stamp(moe.router.expert_bias):
        clear(moe)
        return None
    return plan


def _video(plan, x, *, return_routing=False, dest=None):
    from ._m2lc.routed import Routed

    # Bind private writable scratch per execution stream, not 36 copies.
    # Bound argument lists include the weight pointers. Rebind after a layer
    # change and never hand a reusable output buffer to another caller.
    x = x.contiguous()
    stream = torch.cuda.current_stream(x.device)
    key = (x.device, stream.cuda_stream, tuple(x.shape), plan.flags)
    current = getattr(_state, "workspace", None)
    if current is None or current[0] != key:
        run = Routed(plan, len(x))
        _state.workspace = (key, run)
    else:
        run = current[1]
        if run.plan is not plan.plan:
            run.router, run.bias, run.bound = plan.router, plan.bias, plan.bound
            run.plan, run.backend, run.gather = plan.plan, plan.backend, plan.gather
            run.experts = plan.plan.bind(
                run.q, run.sf, run.ends, run.gain, transient_output=True
            )
        if dest is None:
            run.out = torch.empty_like(x)
    if dest is not None:
        if (
            dest.shape != x.shape
            or dest.device != x.device
            or dest.dtype != x.dtype
            or not dest.is_contiguous()
            or dest.data_ptr() % 16
        ):
            raise ValueError("Invalid combine destination")
        run.out = dest
    try:
        if not (
            plan.flags == _flags
            and run.fast_route
            and run.gather is None
            and not run.encode
            and run.plan.nv
            and run.plan.n256
            and run.plan.fast_oai
            and run.experts.experts is plan.plan
        ):
            raise RuntimeError(
                "c43f6ca requires fast-route and a bound N256 NVFP4 expert plan"
            )
        launches = run.experts._lc_v3_calls
        stages = []

        def marker(stage):
            stages.append(stage)
            if (
                stage == "quantize_dispatch"
                and getattr(_state, "join_shared", None) is not None
            ):
                _state.join_shared()
                _counts["defer_in"] += 1

        result = run(x, return_routing=return_routing, mark=marker)
        if run.experts._lc_v3_calls != launches + 1 or stages != [
            "route_plan",
            "gain_ends",
            "quantize_dispatch",
            "experts",
        ]:
            raise RuntimeError(
                "Expected fast NVFP4 route, gain, dispatch and one N256 v3 launch"
            )
        _counts["routed"] += 1
        _counts["fast_route"] += 1
        _counts["n256_expert"] += 1
        _counts["n256_v3"] += 1
        import experiment

        if experiment.ACTIVE is not None:
            experiment.ACTIVE.lc_video[experiment.ACTIVE.step] += 1
        _counts["video_rows"] += len(x)
        return result
    finally:
        run.out = None


def route_for_test(moe, owned):
    """Untimed diagnostics. The returned IDs are relative to each head."""
    plan = _data(moe)
    if plan is None:
        raise ValueError("Call prepare first")
    _, ids, probs = _video(plan, owned, return_routing=True)
    return ids, probs


def partition(n, protected):
    video, cursor = [], 0
    for lo, hi in protected:
        if cursor < lo:
            video.append((cursor, lo))
        cursor = hi
    if cursor < n:
        video.append((cursor, n))
    return video


def run_local(moe, owned, tail_start, ranges, step):
    if not enabled or not len(owned) or torch.is_grad_enabled() or not owned.is_cuda:
        return None
    fp4 = moe.experts._blackwell_fp4
    mode = moe.nvfp4_activation
    if mode not in ("w4a4", "mixed") or (
        mode == "mixed" and step is not None and 0 <= step < fp4.w4a16_early_steps
    ):
        return None
    plan = _data(moe)
    if (
        plan is None
        or owned.dtype != torch.bfloat16
        or plan.bias.device != owned.device
        or owned.shape[1:] != (moe.local_num_heads, 512)
    ):
        return None
    n = len(owned)
    protected = (
        fp4._normalize_nonvideo_ranges(n, tail_start or 0, ranges)
        if mode == "mixed"
        else ()
    )
    if not protected:
        return _video(plan, owned).view(-1, 512)
    if protected == ((0, n),):
        return None
    # Keep reference rounding and route selection on every protected region.
    # A single concatenated video invocation preserves one destination-wide gain.
    out = torch.empty_like(owned, memory_format=torch.contiguous_format)
    for spans, video in ((partition(n, protected), True), (protected, False)):
        x = (
            owned[slice(*spans[0])]
            if len(spans) == 1
            else torch.cat([owned[a:b] for a, b in spans])
        )
        x = x.contiguous()
        if video:
            if len(spans) == 1:
                target = out[slice(*spans[0])]
                actual = _video(plan, x, dest=target)
                if actual.data_ptr() != target.data_ptr():
                    raise RuntimeError("The video epilogue ignored the destination")
                _counts["direct_video"] += 1
                continue
            y = _video(plan, x)
            _counts["multi_span"] += 1
        else:
            rr = moe.router.route_ranked(x, with_ranks=False)
            ids, probs = moe.router(x) if rr is None else rr
            y = fp4(x.view(-1, 512), ids, probs, early_step=True).view_as(x)
            _counts["protected"] += 1
            _counts["protected_rows"] += len(x)
        cursor = 0
        for a, b in spans:
            out[a:b].copy_(y[cursor : cursor + b - a])
            cursor += b - a
    return out.view(-1, 512)


def _simple_schedule(moe, x, shared_fn, specific_fn, tail_start, tail_ranges):
    """An alternative to NCCL-only overlap, preserving the three mHC addends."""
    if schedule not in ("serial", "nccl", "parallel"):
        raise ValueError(f"Unknown MAGI-2 MoE schedule {schedule!r}")
    _counts[schedule] += 1
    if schedule == "nccl":
        return None

    def exchange(send):
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send, group=moe.ep_group)
        return recv

    main = torch.cuda.current_stream(x.device)
    aux = None
    if schedule == "parallel":
        streams = getattr(_state, "streams", None)
        if streams is None:
            _state.streams = streams = {}
        if x.device not in streams:
            streams[x.device] = torch.cuda.Stream(device=x.device)
        aux = streams[x.device]
        aux.wait_stream(main)
    try:
        if aux is not None:
            with torch.cuda.stream(aux):
                shared, specific = shared_fn(), specific_fn()
        recv = exchange(moe._pack_gather(x))
        if aux is None:
            shared = shared_fn()
        out = moe._run_local_experts(
            moe._unpack_gather(recv),
            _resolved_tail_start=tail_start,
            _resolved_tail_ranges=tail_ranges,
        )
        del recv
        recv = exchange(moe._pack_scatter(out))
        del out
        if aux is None:
            specific = specific_fn()
        result = moe._unpack_scatter(recv, len(x))
    finally:
        if aux is not None:
            main.wait_stream(aux)
    if aux is not None:
        shared.record_stream(main)
        specific.record_stream(main)
    return result, shared, specific


# Shared and modality MLPs use BF16 even
# when the routed experts use NVFP4, including their W4A16 protected spans.
_lc_dense_enabled = os.environ.get("SGLANG_MAGI2_LC_DENSE", "1") == "1"


def _dense_workspace(dev, kernels):
    # Within a stream the kernels serialize. Do not share writable counters
    # between main, the MoE overlap stream, or the modality side stream.
    key = (dev, torch.cuda.current_stream(dev).cuda_stream)
    if not hasattr(_state, "dense_workspaces"):
        _state.dense_workspaces = {}
    ctx = _state.dense_workspaces.get(key)
    if ctx is None:
        from ._m2lc.experiment.flashmoe.dense_opt import _gate_lut

        _gate_lut(dev.index, 1.702, 7.0)
        ctx = SimpleNamespace(
            shared=kernels.make_counter(dev),
            specific=kernels.make_counter(dev),
            minor=None,
            aux=None,
        )
        _state.dense_workspaces[key] = ctx
    return ctx


def _dense_branch(layer, x, ids, *, specific):
    # None means the caller must use the original SGLang branch. Any error
    # after dispatch propagates so a broken launch cannot pass as a hit.
    if not (
        _lc_dense_enabled
        and enabled
        and layer.tp_size == 1
        and x.is_cuda
        and x.ndim == 2
        and x.shape[1] == 6144
        and len(x)
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and x.device.index == torch.cuda.current_device()
        and x.data_ptr() % 32 == 0
    ):
        return None
    from .magi2_layers import Magi2ModalityLinear, modality_runs
    from .magi2_moe import _is_graph_mode

    moe = layer.moe_mlp
    if not (
        (moe.ep_size, moe.local_num_heads, moe.head_dim) in ((4, 4, 512), (8, 2, 512))
        and moe.experts._blackwell_fp4 is not None
        and not _is_graph_mode()
        and _data(moe) is not None
    ):
        return None
    if specific:
        up, down, nmods = layer.modality_gate_up_proj, layer.modality_down_proj, 3
    else:
        up, down, nmods = layer.shared_gate_up_proj, layer.shared_down_proj, 1
    for proj, shape in ((up, (nmods * 4096, 6144)), (down, (nmods * 6144, 2048))):
        if (
            type(proj) is not Magi2ModalityLinear
            or proj.num_modality != nmods
            or proj._w_fp8 is not None
            or proj._npu_quant_scheme is not None
            or "forward" in proj.__dict__
            or proj._forward_hooks
            or proj._forward_pre_hooks
        ):
            return None
        w = proj.weight
        if not (
            w.shape == shape
            and w.device == x.device
            and w.dtype == torch.bfloat16
            and w.is_contiguous()
            and w.data_ptr() % 32 == 0
        ):
            return None

    from ._m2lc.experiment.flashmoe import dense_fused_mlp as kernels
    from ._m2lc.experiment.flashmoe.dense_opt import fast_swiglu7

    rows = len(x)
    if not specific:
        if rows < kernels._MIN_FUSED_ROWS:
            return down(fast_swiglu7(up(x, ids)), ids)
        ctx = _dense_workspace(x.device, kernels)
        act = kernels.fused_gate_up_swiglu7(x, up.weight, counter=ctx.shared)
        result = down(act, ids)
        _counts["dense_mlp"] += 1
        return result

    if ids is None or ids.numel() not in (1, rows):
        return None
    runs = modality_runs(ids)
    if ids.numel() == 1 and len(runs) == 1:
        # SGLang broadcasts a single modality ID to every row.
        runs = [(0, rows, runs[0][2])]
    end = 0
    fused = False
    for start, count, mod in runs:
        if start != end or count <= 0 or not 0 <= mod < nmods:
            return None
        end += count
        fused = fused or count >= kernels._MIN_FUSED_ROWS
    if end != rows:
        return None
    ctx = _dense_workspace(x.device, kernels)
    overlap = len(runs) > 1 and rows <= kernels._AUX_STREAM_MAX_ROWS
    if overlap and ctx.aux is None:
        aux = torch.cuda.Stream(device=x.device)
        if aux.cuda_stream == torch.cuda.current_stream(x.device).cuda_stream:
            raise RuntimeError("Longcheng dense-spec requires distinct streams")
        ctx.minor = kernels.make_counter(x.device)
        ctx.aux = aux
    # fast_specific_mlp fuses Gate/Up/SwiGLU7 per qualifying run, and uses
    # independent cuBLAS Down GEMMs. Its residual path would change mHC.
    result = kernels.fast_specific_mlp(
        up.weight.view(3, 4096, 6144),
        down.weight.view(3, 6144, 2048),
        x,
        runs,
        cnt_up=ctx.specific,
        cnt_aux_up=ctx.minor if overlap else None,
        aux_stream=ctx.aux if overlap else None,
        residual=None,
        swiglu_fn=fast_swiglu7,
    )
    if fused:
        _counts["dense_spec"] += 1
    if overlap:
        _counts["dense_spec_aux"] += 1
    return result


# Outer projections run on the original stream, after the native pre-norm.
_lc_outer_enabled = os.environ.get("SGLANG_MAGI2_LC_OUTER", "0") == "1"


def _outer_supported(layer, x, unchunked):
    if not (
        _lc_outer_enabled
        and enabled
        and schedule == "parallel"
        and os.environ.get("SGLANG_MAGI2_LC_DEFER", "1") == "1"
        and "_simple_schedule" in globals()
        and (unchunked or layer.unchunked)
        and layer.tp_size == 1
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim == 2
        and len(x) > 0
        and x.shape[1] == 6144
        and x.is_contiguous()
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and not getattr(_state, "fused_outer", False)
    ):
        return False
    from .magi2_layers import Magi2ModalityLinear
    from .magi2_moe import _is_graph_mode

    moe = layer.moe_mlp
    if not (
        (moe.ep_size, moe.local_num_heads, moe.head_dim) in ((4, 4, 512), (8, 2, 512))
        and moe.experts._blackwell_fp4 is not None
        and moe.nvfp4_activation == "mixed"
        and x.device.index == torch.cuda.current_device()
        and x.data_ptr() % 16 == 0
        and torch.cuda.get_device_capability(x.device) in ((10, 0), (10, 3))
        and not _is_graph_mode()
        and moe._can_overlap_nccl(x.device)
        and _data(moe) is not None
    ):
        return False
    # Respect replaced/quantized projections and any registered hooks.
    if (
        torch.nn.modules.module._global_forward_hooks
        or torch.nn.modules.module._global_forward_pre_hooks
    ):
        return False
    for proj, shape in (
        (layer.split_linear, (8192, 6144)),
        (layer.merge_linear, (6144, 8192)),
    ):
        if (
            type(proj) is not Magi2ModalityLinear
            or proj.num_modality != 1
            or proj._w_fp8 is not None
            or "forward" in proj.__dict__
            or proj._forward_hooks
            or proj._forward_pre_hooks
            or proj.weight.shape != shape
            or proj.weight.device != x.device
            or proj.weight.dtype != torch.bfloat16
            or not proj.weight.is_contiguous()
            or proj.weight.data_ptr() % 16
        ):
            return False
    return True


def _outer_counters(device):
    # Do not share the two self-resetting queues with any concurrent caller.
    from ._m2lc.experiment.flashmoe.fused_outer import make_counter

    key = (device, torch.cuda.current_stream(device).cuda_stream)
    cache = getattr(_state, "outer_counters", None)
    if cache is None:
        _state.outer_counters = cache = {}
    if key not in cache:
        cache[key] = (make_counter(device), make_counter(device))
    return cache[key]


def _outer_split(layer, x):
    from ._m2lc.experiment.flashmoe.fused_outer import fused_split_pack

    send = fused_split_pack(
        x,
        layer.split_linear.weight,
        layer.moe_mlp.ep_size,
        counter=_outer_counters(x.device)[0],
    )
    _counts["split_fused"] += 1
    # Keep len(hidden_states) == T_local for the native video-tail and
    # nonvideo-spans calculation. Never treat this view as token-major data.
    return send.view(len(x), 8192)


def _outer_forward_parts(
    layer, split, gather, scatter, video_prefix_len, nonvideo_spans
):
    from ._m2lc.experiment.flashmoe.fused_outer import fused_unpack_merge

    moe = layer.moe_mlp
    rows = len(split)
    _state.fused_outer = True
    try:
        raw, shared, specific = moe.forward_beside(
            split,
            gather_beside=gather,
            scatter_beside=scatter,
            chunk_size=None,
            w8a16_tail_start=video_prefix_len,
            nonvideo_spans=nonvideo_spans,
            return_fp8_routed=False,
        )
    finally:
        _state.fused_outer = False
    if raw.shape != (moe.ep_size, rows * moe.local_num_heads * 512):
        raise RuntimeError(
            "Expected the raw peer-major scatter result from the LC scheduler"
        )
    recv = raw.view(moe.ep_size, rows, moe.local_num_heads * 512)
    # Native mHC consumes the three addends separately, including in-place mode.
    merged = fused_unpack_merge(
        recv, layer.merge_linear.weight, counter=_outer_counters(recv.device)[1]
    )
    _counts["merge_fused"] += 1
    return merged, shared, specific


def scheduled(moe, x, shared_fn, specific_fn, tail_start, tail_ranges):
    packed = getattr(_state, "fused_outer", False)
    if schedule != "parallel" or os.getenv("SGLANG_MAGI2_LC_DEFER", "1") != "1":
        if packed:
            raise RuntimeError("LC fused outer requires the deferred exchange")
        return _simple_schedule(moe, x, shared_fn, specific_fn, tail_start, tail_ranges)
    if os.getenv("SGLANG_MAGI2_LC_RING_CE", "0") != "0":
        raise ValueError("The eight-GPU recipe uses NCCL all-to-all")
    main = torch.cuda.current_stream(x.device)
    streams = getattr(_state, "pair", None)
    if streams is None or streams[0] != x.device:
        _state.pair = streams = (
            x.device,
            torch.cuda.Stream(device=x.device),
            torch.cuda.Stream(device=x.device),
        )
    _, aux, comm = streams
    if len({s.cuda_stream for s in (main, aux, comm)}) != 3:
        raise RuntimeError("Missing independent streams")
    if getattr(_state, "join_shared", None) is not None:
        raise RuntimeError("Nested MoE dispatch")
    _counts["parallel"] += 1

    def launch(send):
        recv = torch.empty_like(send)
        task = dist.all_to_all_single(recv, send, group=moe.ep_group, async_op=True)
        _counts["v3_nccl"] += 1
        return recv, task

    def join(task):
        task.wait()

    send = x.view(moe.ep_size, -1) if packed else moe._pack_gather(x)
    recv, task = launch(send)
    aux.wait_stream(main)
    try:
        with torch.cuda.stream(aux):
            shared = shared_fn()
    except BaseException:
        main.wait_stream(aux)
        raise
    finally:
        join(task)
    del send, task

    def join_shared():
        main.wait_stream(aux)
        shared.record_stream(main)
        _state.join_shared = None
        _counts["joined"] += 1

    _state.join_shared = join_shared
    try:
        out = moe._run_local_experts(
            moe._unpack_gather(recv),
            _resolved_tail_start=tail_start,
            _resolved_tail_ranges=tail_ranges,
        )
    finally:
        if _state.join_shared is not None:
            # Early protection has no video quantization callback.
            join_shared()
            _counts["early_join"] += 1
    del recv
    send = moe._pack_scatter(out)
    recv, task = launch(send)
    try:
        specific = specific_fn()
    finally:
        join(task)
    del send, task, out
    result = recv if packed else moe._unpack_scatter(recv, len(x))
    return result, shared, specific
