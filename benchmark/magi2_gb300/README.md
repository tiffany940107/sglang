# MAGI-2 on 8× GB300

The measured V5 run generated **10 seconds of 720p video with stereo audio in 29.05 seconds**. This directory contains the two SGLang integration patches, request schedule, runner, runtime checks and per-rank timings. Both profiles start at SGLang `5dce72faae8ccc236e8cbea3a1d1f7075f953e1b`. The patches apply in separate working directories so the default SGLang server stays unchanged.

| Warm pipeline time | Run 1 | Run 2 | Mean | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Cache-DiT S5 + FP8 MoE + Sol 1 | 59.840 s | 59.948 s | **59.894 s** | 1.00× |
| Cache-DiT S5 + NVFP4 MoE + Sol 2, V5 | 29.060 s | 29.048 s | **29.054 s** | **2.06×** |

Across these two samples per profile, the optimized pipeline saves 30.84 seconds on average (51.49%). These are separate eight-GPU jobs in the same hardware class. The FP8 baseline includes our [EP8 port](baseline/sglang.patch) of the Blackwell FP8 path and communication overlap. Upstream at this revision restricts that path to EP4. The speedup covers all changes together. Attention and MoE precision differ, so this timing comparison alone cannot establish quality parity.

## Check the numbers locally

Run from the repository root with Python 3.10 or newer. This command uses the standard library and the [stored rank times](results.json).

```bash
B=benchmark/magi2_gb300
python3 "$B/summarize.py"
```

Each request uses the longest synchronized `Magi2BasePipeline.forward` time across eight workers. The reported time is the arithmetic mean of two warm requests. It includes prompt processing, 16 denoising steps and both video and audio decoding. Repeated prompts can reuse conditioning. Model loading, initial warmups, transport, MP4 encoding and file writes are outside the measurement. The HTTP service time is a separate metric.

Both profiles use [the same airport prompt](request.json), seed 42, 1280×720, 250 frames at 25 fps, guidance 1, quality high and 44.1 kHz stereo. The reference samples are `repeat1` and `repeat2`. The V5 samples are `sink0_a` and `sink0_b` in the [original 31-request sweep](optimized/plan.json). Short requests, first full-length requests and other configurations do not enter either mean.

## What V5 changes

- **Cache and attention.** On zero-based steps 8, 10, 11, 13 and 14 the video path skips layers 2–37 while non-video tokens continue to update. The first three attention steps stay dense. This leaves 120 early dense calls and 340 post-protection calls per rank.
- **Experts.** [The adapter](optimized/magi2_longcheng.py) uses an N256 NVFP4 kernel for video rows on every recomputed step, including step 0. Non-video rows retain W4A16. The `0` in `sink0` counts early video MoE protection steps. It does not change the three dense attention steps. Across 36 MoE layers and 11 video updates this gives 396 fast routed expert calls per rank.
- **Overlap and projections.** EP8 assigns two of the 16 latent MoE heads to each rank. Asynchronous NCCL all-to-all exchanges overlap with shared and modality-specific expert work. The input projection packs the outgoing layout and the output projection consumes the incoming layout. Each rank records 792 all-to-all calls. The run uses the original mHC path.
- **Sol 2.** The [attention integration](optimized/attention.py) expands grouped K/V for eight query heads and runs SM103 Full4 on the aligned video region with β = 1.35. BF16 attention protects the remaining tokens. Of 32 sample queries, 16 estimate a per-head log-normalizer offset and 16 check the estimate. The output merge includes the learned sink and rounds once to BF16. [Fixed eight-way Split-KV](optimized/splitkv.py) handles 340 short probe queries and 180 cached-video queries. Later shared-K/V and CLC changes are outside V5.

## Prepare a deployment

Use two four-GPU GB300 trays in one NVLink domain, a shared filesystem, a working SGLang Diffusion environment compatible with the pinned revision, CUDA with SM103a support, NCCL, FA4, Triton, PyAV, Ninja and the MAGI-2 release checkpoint. Run preparation on a system with Python and Git. The worker environment must have the `sglang` executable on PATH. Keep the staged sources and output directories outside this checkout.

1. Follow the [MAGI-2 cookbook](../../docs/cookbook/diffusion/SandAI/MAGI-2.mdx) to install Sol 0.5 from NVlabs/Sana `a95ad62f8ef298a4fab78476f7258751d7c3516e` and enable its CuTe LSE return. Set `SOL1` to the resulting `sol_attn` package directory. Both profiles need it for SGLang's backend checks.
2. For V5, set `SOL2` to `techniques/sparse_backends/sol_attn2` from NVlabs/Sana `03bd0029455e1295cd9055352c7ea67bc2adfb9d`.
3. V5 also requires an authorized checkout of the external `magi2-moe-module` at `c43f6ca8ffe23df2d08e78634aeb1a3d72b47e69`. Set `MOE` to its root and `REFS` to the output of its `tools/prepare_refs.py --output "$REFS"`. It must contain `ref/flashinfer`. The module source, reference kernels and model weights are separate dependencies. The FP8 baseline runs without this module. [Source hashes](dependencies.json) pin the builds used here.

```bash
B=benchmark/magi2_gb300
# WORK is a fresh shared location. SOL1 and SOL2 point at package directories.
python3 "$B/prepare.py" baseline "$WORK/fp8" --sol1 "$SOL1"
python3 "$B/prepare.py" optimized "$WORK/v5" \
  --sol1 "$SOL1" --sol2 "$SOL2" --moe-source "$MOE" --moe-refs "$REFS"
```

By default V5 replays the original sweep. Add `--compact` to stage five requests for a smoke run with a different warmup history. Both schedules measure the two `sink0` requests. The [V5 patch](optimized/sglang.patch) connects the supplied MoE module and Sol 2 to the SGLang pipeline. All source preparation takes place before serving.

## Run the matched pair

Set `HOST0` and `HOST1` to the two allocated hostnames in rank order. Set `MODEL` to the absolute checkpoint directory. Use a fresh output directory per profile. The following example uses Slurm with one task per tray in an existing two-node allocation. Each task must see four GPUs. The launcher checks for a common fabric domain.

```bash
set -eu
export HOST0 HOST1 MODEL WORK
for profile in fp8 v5; do
  export PROFILE="$profile"
  srun -N2 -n2 --ntasks-per-node=1 --gpus-per-node=4 --distribution=block \
    --nodelist="$HOST0,$HOST1" --kill-on-bad-exit=1 \
    bash -c 'exec bash "$WORK/$PROFILE/launch.sh" "$SLURM_PROCID" \
      "$HOST0" "$HOST1" "$MODEL" "$WORK/results/$PROFILE"'
done
python3 benchmark/magi2_gb300/summarize.py \
  --baseline "$WORK/results/fp8" --optimized "$WORK/results/v5"
```

The launcher binds HTTP to loopback. Rank zero submits serial requests and downloads the MP4s. Do not send concurrent traffic because the request schedule controls the per-worker hooks. The runner checks the actual expert and attention calls, cache steps, topology, frame count and audio format. The summary cross-checks both sets of request fields and all eight rank logs. To inspect the measured outputs, open `fp8/repeat1.mp4` and `v5/sink0_a.mp4` under the results directory. Keep execution logs and staged dependency trees local.
