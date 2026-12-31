"""Serial, rank-symmetric sweep. Switch the video early-step policy before the timed region."""

import json
from pathlib import Path

ORD = -1


def configure(model, ctx, rank, frames):
    global ORD
    ORD += 1
    name, ps, variant, case = json.loads(
        Path(__file__).with_name("plan.json").read_text()
    )[ORD]
    if (frames == 50) != (name == "short"):
        raise RuntimeError("Unexpected order")
    import attention
    import hybrid
    import splitkv

    splitkv.apply(
        1
        if variant == "baseline"
        else (4 if model.blocks[2].mlp.moe_mlp.ep_size == 4 else 8)
    )
    attention.apply(hybrid, "baseline" if variant == "split" else variant)
    ctx.v4 = dict(name=name, protect=ps, variant=variant, case=case)
    for b in model.blocks[2:38]:
        moe = b.mlp.moe_mlp
        fp4 = moe.experts._blackwell_fp4
        if moe.nvfp4_activation != "mixed" or (ORD == 0 and fp4.w4a16_early_steps != 2):
            raise RuntimeError("Expected two protected steps and mixed token policy")
        fp4.w4a16_early_steps = ps
    ctx.w4a16 = [0] * 16
    ctx.w4a16_rows = [0] * 16
    ctx.w4a4 = [0] * 16
    ctx.fi_video = [0] * 16
    ctx.fi_rows = 0
    ctx.fi_protected_rows = 0


def annotate(ctx, row):
    from sglang.multimodal_gen.runtime.models.dits.magi2_flashinfer import REVISION

    row.update(
        flashinfer_revision=REVISION,
        fi_rows=ctx.fi_rows,
        fi_protected_rows=ctx.fi_protected_rows,
        v4=ctx.v4,
        splitkv=getattr(ctx, "v4_splitkv", 0),
        splitkv_shapes=getattr(ctx, "v4_splitkv_shapes", {}),
        splitkv_steps=getattr(ctx, "v4_splitkv_steps", [0] * 16),
        fi_video=ctx.fi_video,
        w4a16=ctx.w4a16,
        w4a16_rows=ctx.w4a16_rows,
        native_w4a4=ctx.w4a4,
        direct=getattr(ctx, "v4_direct", 0),
        sink=getattr(ctx, "v4_sink", 0),
    )
