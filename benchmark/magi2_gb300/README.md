# MAGI-2 on 8× GB300 with FlashInfer routed experts

This experiment connects [FlashInfer PR #11630](https://github.com/flashinfer-ai/flashinfer/pull/11630) to MAGI-2 Base in SGLang. Both profiles start from SGLang `5dce72faae8ccc236e8cbea3a1d1f7075f953e1b`. Preparation patches two independent copies. The installed SGLang server stays unchanged.

| Profile | Video routed experts | Attention | Cache |
| --- | --- | --- | --- |
| `baseline` | [SGLang grouped FP8 with the EP8 port](baseline/sglang.patch) | Sol 1 | Cache-DiT S5 |
| `optimized` | [FlashInfer NVFP4](optimized/magi2_flashinfer.py) from step 0 on the timed requests | Sol 2 with fused sink and Split-KV 8 | Cache-DiT S5 |

The [previous V5 experiment](https://github.com/tiffany940107/sglang/tree/fc7b27b7dce961522e4b6138f3284645a9c641ab/benchmark/magi2_gb300) used separate expert, outer projection and dense kernels. Its 29.05 s measurement belongs to that implementation. Collect fresh rank logs for this branch. The FP8 versus NVFP4 comparison includes both the attention and MoE changes.

## What runs on each rank

- **Routing and weights.** EP8 assigns two whole heads to each GPU. Each head selects eight of 256 experts with normalized sigmoid routing and scale 5.16. The adapter separates interleaved BF16 gate and up weights, transposes the three projections and prepares the FlashInfer NVFP4 layout before BF16 release. The public API uses `sm100` for the Blackwell family and selects the SM103 K96 gather kernel on GB300.
- **Token selection.** All video spans of a layer enter a single FlashInfer call for a common activation gain. SGLang runs protected text and audio rows in W4A16. Both outputs return to the original token order. The native W4A16 path retains its own packed weights, which adds memory pressure alongside FlashInfer's banks.
- **Communication.** The [integration patch](optimized/sglang.patch) enables the native EP8 NCCL overlap path for SM103. Shared and modality expert work runs alongside the two all-to-all exchanges. SGLang handles split/merge projections and the dense branches. The private expert library and its reference sources are unnecessary.
- **Step schedule.** Cache-DiT skips the video path in blocks 2–37 on steps 8, 10, 11, 13 and 14. The two timed requests use zero early MoE protection steps. Each rank must report 36 × 11 = 396 FlashInfer calls, 180 cached-step native calls, and W4A16 coverage on all 16 steps. Attention keeps three initial dense steps and runs 340 Sol 2 calls for a 250-frame request.

## Set up FlashInfer

Use an SM103 worker with a compatible FlashInfer installation, CUDA, Triton and CuTe DSL 4.8. The version string alone cannot identify the PR. Use the pinned source in an isolated environment or mount its MoE package and trace template over the corresponding files of a compatible container. Keep the checkout on a path the workers can read.

```bash
B=benchmark/magi2_gb300
# WORK is an absolute shared path outside this checkout.
FI="$WORK/flashinfer"
git init "$FI"
git -C "$FI" remote add origin https://github.com/flashinfer-ai/flashinfer.git
git -C "$FI" fetch --depth=1 --no-tags origin 09d7b8cda95d53a1cdbcbba37bad7186979c3125
git -C "$FI" checkout --detach FETCH_HEAD
```

For a Pyxis container with FlashInfer already installed, replace `SITE` with the package path inside the container. Mount both paths read-only on each worker. Use the same environment for the operator check and the full run.

```bash
SITE=/usr/local/lib/python3.12/dist-packages/flashinfer
M=fused_moe/multi_head_latent_moe
T=trace/templates/multi_head_latent_moe.py
FI_MOUNTS="$FI/flashinfer/$M:$SITE/$M:ro,$FI/flashinfer/$T:$SITE/$T:ro"
# Add --container-mounts="$FI_MOUNTS" to the container launch along with model and work mounts.
```

Before allocating eight GPUs, run `python3 benchmark/magi2_gb300/smoke_moe.py` inside the configured environment on a single SM103. It uses synthetic tensors with the release model's dimensions. The script checks exact selected IDs and routing scores against BF16, tests relative L2 against the [upstream tolerance](https://github.com/flashinfer-ai/flashinfer/blob/09d7b8cda95d53a1cdbcbba37bad7186979c3125/tests/moe/test_multi_head_latent_moe.py#L401-L424), then times 46,800 and 226,800 video rows. These CUDA event timings cover the local routed operator only. The adapter verifies the Python sources of the entire MoE package and its fused dispatch before packing weights.

## End-to-end deployment

Use two four-GPU GB300 trays in one NVLink domain, a shared filesystem, a working SGLang Diffusion environment compatible with the pinned revision, CUDA with SM103a support, NCCL, FA4, Triton, PyAV, Ninja and the MAGI-2 release checkpoint. Run preparation on a system with Python and Git. The worker environment must have the `sglang` executable on PATH. Keep the staged sources and output directories outside this checkout.

1. Follow the [MAGI-2 cookbook](../../docs/cookbook/diffusion/SandAI/MAGI-2.mdx) to install Sol 0.5 from NVlabs/Sana `a95ad62f8ef298a4fab78476f7258751d7c3516e` and enable its CuTe LSE return. Set `SOL1` to the resulting `sol_attn` package directory. Both profiles need it for SGLang's backend checks.
2. For FlashInfer, set `SOL2` to `techniques/sparse_backends/sol_attn2` from NVlabs/Sana `03bd0029455e1295cd9055352c7ea67bc2adfb9d`.

```bash
B=benchmark/magi2_gb300
# WORK is a fresh shared location. SOL1 and SOL2 point at package directories.
python3 "$B/prepare.py" baseline "$WORK/fp8" --sol1 "$SOL1"
python3 "$B/prepare.py" optimized "$WORK/fi" \
  --sol1 "$SOL1" --sol2 "$SOL2"
```

Add `--compact` to the optimized preparation command to stage five requests. The full sweep stages 31 requests. Both include the two unprotected `sink0` requests. Record the schedule used because the warmup history differs.

## Run the matched pair

Set `HOST0` and `HOST1` to the two allocated hostnames in rank order. Set `MODEL` to the absolute checkpoint directory. Use a fresh output directory per profile. The following example uses Slurm with one task per tray in an existing two-node allocation. Each task must see four GPUs. The launcher checks for a common fabric domain.

```bash
set -eu
export HOST0 HOST1 MODEL WORK
for profile in fp8 fi; do
  export PROFILE="$profile"
  srun -N2 -n2 --ntasks-per-node=1 --gpus-per-node=4 --distribution=block \
    --nodelist="$HOST0,$HOST1" --kill-on-bad-exit=1 \
    bash -c 'exec bash "$WORK/$PROFILE/launch.sh" "$SLURM_PROCID" \
      "$HOST0" "$HOST1" "$MODEL" "$WORK/results/$PROFILE"'
done
python3 benchmark/magi2_gb300/summarize.py \
  --baseline "$WORK/results/fp8" --optimized "$WORK/results/fi"
```

The launcher binds HTTP to loopback. Rank zero submits serial requests and downloads the MP4s. Do not send concurrent traffic because the request schedule controls the per-worker hooks. The runner checks the actual expert and attention calls, cache steps, topology, frame count and audio format. The summary cross-checks both sets of request fields and all eight rank logs. To inspect the measured outputs, open `fp8/repeat1.mp4` and `fi/sink0_a.mp4` under the results directory. Keep execution logs and staged dependency trees local.

## Timing and interpretation

Both profiles use the [airport prompt](request.json), seed 42, 1280×720, 250 frames at 25 fps, 16 inference steps, guidance 1, quality high and 44.1 kHz stereo. Each sample uses the slowest synchronized pipeline time across eight ranks. The comparison averages two warm requests per profile. Prompt processing, denoising and both decoders are included. Repeated prompts may reuse conditioning. Model loading, warmup, transport, MP4 encoding and file writes are excluded. Inspect both clips before making any quality claim.
