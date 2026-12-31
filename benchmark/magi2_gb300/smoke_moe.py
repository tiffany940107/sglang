"""Check MAGI-2 EP8 weight conversion and time one SM103 rank on synthetic data."""

import json
import statistics

import torch
from optimized.magi2_flashinfer import REVISION, pack, video


@torch.inference_mode()
def main():
    from flashinfer.fused_moe.multi_head_latent_moe import (
        multi_head_latent_moe,
        prepare_multi_head_latent_moe_weights,
    )

    torch.manual_seed(73)
    device = torch.device("cuda", torch.cuda.current_device())
    print("GPU", torch.cuda.get_device_name(), "FlashInfer", REVISION, flush=True)
    router = torch.randn(2, 256, 512, device=device) / 512**0.5
    bias = torch.randn(2, 256, device=device) * 0.01
    gate, up, down = [
        (torch.randn(512, d, k, device=device) * (d**-0.5)).bfloat16()
        for d, k in ((512, 2048), (512, 2048), (2048, 512))
    ]
    w13 = torch.stack([gate, up], dim=2).permute(0, 3, 2, 1)
    w13 = w13.flatten(1, 2).contiguous()
    weights = pack(w13, down.transpose(1, 2).contiguous(), router)
    reference = prepare_multi_head_latent_moe_weights(gate, up, down, router)
    x = torch.randn(129, 2, 512, device=device).bfloat16()
    expected, ids, probs = multi_head_latent_moe(
        x, reference, bias, top_k=8, route_scale=5.16, return_routing=True
    )
    actual, chosen, scores = video(x, weights, bias, return_routing=True)
    torch.testing.assert_close(ids, chosen, rtol=0, atol=0)
    torch.testing.assert_close(probs, scores, rtol=0, atol=0)
    err = (actual.float() - expected.float()).norm() / expected.float().norm()
    print("Exact routing, relative L2 vs BF16", err.item(), flush=True)
    if not err.item() < 0.35:
        raise RuntimeError("Exceeded the upstream NVFP4 synthetic error tolerance")
    del reference, gate, up, down, w13
    for n in (46800, 226800):
        x = torch.randn(n, 2, 512, device=device, dtype=torch.bfloat16)
        for _ in range(3):
            out = video(x, weights, bias)
        if not torch.isfinite(out).all().item():
            raise RuntimeError("Non-finite output")
        events = [torch.cuda.Event(enable_timing=True) for _ in range(13)]
        events[0].record()
        for event in events[1:]:
            video(x, weights, bias)
            event.record()
        events[-1].synchronize()
        ms = [a.elapsed_time(b) for a, b in zip(events, events[1:])]
        print(
            json.dumps(dict(tokens=n, median_ms=statistics.median(ms), samples_ms=ms))
        )


if __name__ == "__main__":
    main()
