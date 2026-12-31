"""Per-rank synchronized measurement including decode, excluding HTTP and MP4."""

import functools
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

ACTIVE = None


def attach(cls):
    old = cls.forward

    @functools.wraps(old)
    def timed(self, batch, *args, **kwargs):
        global ACTIVE
        import torch
        import torch.distributed as dist

        if getattr(batch, "is_warmup", False):
            return old(self, batch, *args, **kwargs)
        if ACTIVE is not None:
            raise RuntimeError("serial benchmark only")
        model = self.get_module("transformer")
        rank = dist.get_rank()
        frames = int(batch.num_frames)
        stats = model.sol_attn_stats
        stats.reset()
        ctx = SimpleNamespace(
            sol2_calls=[],
            sol1_calls=[],
            diagnostics=[],
            bounds=None,
            kernels=0,
            route=None,
            step=-1,
            steps=[],
            asym=set(),
            fp4_calls=0,
        )
        ctx.overlaps = 0
        ctx.fp8_heads = {}
        ctx.fa = [0] * 40
        lc_enabled = os.environ.get("SGLANG_MAGI2_LONGCHENG") == "1"
        if lc_enabled:
            from sglang.multimodal_gen.runtime.models.dits import magi2_longcheng as lc

            lc.reset_stats()
        if dist.get_world_size() != 8:
            raise RuntimeError("Expected 8 visible pipeline ranks")
        dist.barrier()
        ACTIVE = ctx
        try:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t = time.perf_counter()
            result = old(self, batch, *args, **kwargs)
            torch.cuda.synchronize()
            sec = time.perf_counter() - t
            peak = torch.cuda.max_memory_allocated() / 2**30
            fmt = []
            for layer in model.blocks[2:38]:
                expert = layer.mlp.moe_mlp.experts
                fmt.append(
                    "nvfp4"
                    if expert._blackwell_fp4 is not None
                    else expert._ranked_backend()
                )
            row = dict(
                seconds=sec,
                frames=frames,
                rank=rank,
                world=dist.get_world_size(),
                gpu=torch.cuda.get_device_name(),
                peak_allocated_gib=peak,
                sol=stats.as_dict(),
                steps=ctx.steps,
                cache_steps=sorted(ctx.asym),
                formats=fmt,
                sol1=ctx.sol1_calls,
                sol2=ctx.sol2_calls,
                sol2_kernels=ctx.kernels,
                nvfp4_calls=ctx.fp4_calls,
                video_span=ctx.bounds,
            )
            row.update(
                fa_by_layer=ctx.fa,
                fp8_heads=[
                    ctx.fp8_heads.get(id(b.mlp.moe_mlp.experts), 0)
                    for b in model.blocks[2:38]
                ],
                grouped_fp8=[
                    bool(b.mlp.moe_mlp.experts.grouped_fp8) for b in model.blocks[2:38]
                ],
                router_bf16x3=[
                    bool(b.mlp.moe_mlp.router.use_bf16x3) for b in model.blocks[2:38]
                ],
                sol_beta=[b.attention._resolved_sol_attn_beta() for b in model.blocks],
            )
            row.update(
                node=int(os.environ["GB8_NODE"]),
                local_device=torch.cuda.current_device(),
                host=os.uname().nodename,
                ep8_overlap_calls=ctx.overlaps,
                local_heads=[b.mlp.moe_mlp.local_num_heads for b in model.blocks[2:38]],
                ep_size=[b.mlp.moe_mlp.ep_size for b in model.blocks[2:38]],
                mhc_packed=sum(
                    getattr(getattr(b, k), "_mhc_packed", None) is not None
                    for b in model.blocks
                    for k in ("mhc_attn", "mhc_mlp")
                ),
            )
            if lc_enabled:
                row["longcheng"] = lc.stats()
            if ctx.diagnostics:
                d = torch.stack(ctx.diagnostics)
                row["calibration"] = {
                    "mean_abs_lse": d[:, 0].mean().item(),
                    "max_abs_lse": d[:, 1].max().item(),
                    "mean_abs_sink_gate": d[:, 2].mean().item(),
                    "max_abs_sink_gate": d[:, 3].max().item(),
                    "mean_shift": d[:, 4].mean().item(),
                    "max_abs_shift": d[:, 5].max().item(),
                }
                words, length = ctx.route
                blocks = (length + 63) // 64
                # Only one early head group is sampled; never report as global sparsity.
                selected = sum(
                    int(x).bit_count() for x in words.cpu().view(-1).tolist()
                )
                row["sample_route_density"] = selected / (
                    words.shape[0] * words.shape[1] * blocks
                )
            fpath = Path(os.environ["BENCH_OUT"]) / f"rank-{rank}.jsonl"
            with fpath.open("a") as f:
                print(json.dumps(row, allow_nan=False), file=f, flush=True)
            if rank == 0:
                print(
                    "[M2BENCH]",
                    frames,
                    sec,
                    stats.as_dict(),
                    sorted(ctx.asym),
                    set(fmt),
                    ctx.fp4_calls,
                    flush=True,
                )
            return result
        finally:
            ACTIVE = None

    cls.forward = timed
