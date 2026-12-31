"""Compare two warm MAGI-2 pipeline runs per configuration on eight GB300 GPUs."""

import argparse
import json
import math
import statistics
from pathlib import Path

CACHE = [8, 10, 11, 13, 14]
VIDEO_CALLS = [0 if step in CACHE else 36 for step in range(16)]
# S5 skips video attention in the 36 expert blocks on cached steps.
SPARSE = [
    [step, layer]
    for step in range(3, 16)
    for layer in range(40)
    if step not in CACHE or layer < 2 or layer >= 38
]
BASELINE = "fp8_moe_sol1"
OPTIMIZED = "flashinfer_nvfp4_sol2"
FULL_SWEEP = (
    "short first p2_a split_first split_a split_b p2_b p0_a p0_b direct_first "
    "direct2_a direct0_a direct1_a direct1_b direct0_b direct2_b sink_first "
    "sink2_a sink0_a sink1_a sink1_b sink0_b sink2_b cafe_p2 cafe_p0 cafe_opt2 "
    "cafe_opt0 anime_p2 anime_p0 anime_opt2 anime_opt0"
).split()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def check_rank(row, rank, name, optimized):
    label = f"{name} rank {rank}"
    require(
        row["rank"] == rank
        and row["world"] == 8
        and row["gpu"] == "NVIDIA GB300"
        and (row["node"], row["local_device"]) == divmod(rank, 4)
        and row["ep_size"] == [8] * 36
        and row["local_heads"] == [2] * 36
        and row["ep8_overlap_calls"] > 0,
        f"{label} unexpected EP8 configuration",
    )
    require(
        row["frames"] == 250
        and row["steps"] == list(range(16))
        and row["cache_steps"] == CACHE
        and row["sol"]["dense_calls"] == 120
        and row["sol"]["sparse_calls"] == 340
        and sorted(row["sol2" if optimized else "sol1"]) == SPARSE
        and not row["sol1" if optimized else "sol2"],
        f"{label} unexpected attention or cache schedule",
    )
    if optimized:
        require(
            row["formats"] == ["nvfp4"] * 36
            and row["flashinfer_revision"] == "09d7b8cda95d53a1cdbcbba37bad7186979c3125"
            and row["ep8_overlap_calls"] == 396
            and row["fi_rows"] == 396 * 226800
            and row["fi_video"] == VIDEO_CALLS
            and row["w4a16"] == [36] * 16
            and row["nvfp4_calls"] == 180
            and row["native_w4a4"] == [0] * 16
            and row["sol2_kernels"] == row["direct"] == row["sink"] == 340
            and row["splitkv"] == sum(row["splitkv_shapes"].values()) == 520
            and all(key.endswith("_s8") for key in row["splitkv_shapes"]),
            f"{label} expected NVFP4, unprotected video, Sol2 and fused sink",
        )
    else:
        require(
            row["formats"] == ["fp8"] * 36
            and row["grouped_fp8"] == [True] * 36
            and row["router_bf16x3"] == [True] * 36
            and len(row["fp8_heads"]) == 36
            and min(row["fp8_heads"]) >= 22
            and row["nvfp4_calls"] == row["sol2_kernels"] == 0,
            f"{label} expected grouped FP8 and Sol1",
        )


def samples(folder, request, *, optimized):
    records = read(folder / "requests.json")
    names = [record["name"] for record in records]
    if optimized:
        repeats = ["sink0_a", "sink0_b"]
        plans = [FULL_SWEEP, ["short", "first", "sink_first", *repeats]]
    else:
        repeats = ["repeat1", "repeat2"]
        plans = [["short", "first", *repeats]]
    require(names in plans, f"Unexpected request order in {folder}")
    logs = [
        (folder / f"rank-{rank}.jsonl").read_bytes().splitlines() for rank in range(8)
    ]
    # The baseline may append two independent prompts after writing requests.json.
    lengths = {len(log) for log in logs}
    require(
        lengths == {len(names)} or (not optimized and lengths == {6}),
        "Unexpected number of records in rank logs",
    )
    matrix = []
    for name in repeats:
        idx = names.index(name)
        record = records[idx]
        fields = read(folder / f"{name}.request.json")
        require(fields == request, f"{name} input differs")
        require(
            record["media"]
            == dict(width=1280, height=720, frames=250, fps=25, rate=44100, channels=2),
            f"{name} unexpected output format",
        )
        if optimized:
            require(
                record["protect"] == 0 and record["variant"] == "sink",
                f"{name} wrong optimization settings",
            )
        rows = [json.loads(log[idx]) for log in logs]
        for rank, row in enumerate(rows):
            check_rank(row, rank=rank, name=name, optimized=optimized)
        times = [row["seconds"] for row in rows]
        require(
            record["rank_s"] == times and record["pipeline_s"] == max(times),
            f"{name} inconsistent rank timing",
        )
        matrix.append(times)
    return matrix


def timing(matrix):
    require(
        len(matrix) == 2
        and all(len(times) == 8 for times in matrix)
        and all(
            type(t) in (float, int) and math.isfinite(t) and t > 0
            for times in matrix
            for t in times
        ),
        "Expected two complete, positive EP8 timing samples",
    )
    maxima = [max(times) for times in matrix]
    return dict(
        warm_rank_s=matrix,
        warm_max_rank_s=maxima,
        mean_s=statistics.mean(maxima),
        median_s=statistics.median(maxima),
    )


def summarize(baseline, optimized):
    ref, candidate = timing(baseline), timing(optimized)
    a, b = ref["mean_s"], candidate["mean_s"]
    return {
        "workload": dict(
            gb300_gpus=8,
            width=1280,
            height=720,
            frames=250,
            fps=25,
            seed=42,
            inference_steps=16,
            cache_dit_s5_steps=CACHE,
            initial_dense_attention_steps=3,
            warm_repeats=2,
        ),
        BASELINE: ref,
        OPTIMIZED: dict(
            initial_video_expert_w4a16_steps=0,
            split_kv_factor=8,
            direct_output_calls_per_rank=340,
            fused_sink_calls_per_rank=340,
            **candidate,
        ),
        "mean_latency_comparison": dict(
            speedup=a / b, saved_s=a - b, reduction_pct=100 * (1 - b / a)
        ),
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Omit both directories to recheck the stored timings.",
    )
    parser.add_argument("--baseline", type=Path, help="FP8 Sol1 output directory")
    parser.add_argument(
        "--optimized",
        type=Path,
        help="FlashInfer NVFP4 Sol2 output directory",
    )
    args = parser.parse_args()
    if bool(args.baseline) != bool(args.optimized):
        parser.error("Supply both log directories or omit both")
    if args.baseline is None:
        saved = read(Path(__file__).with_name("results.json"))
        result = summarize(
            saved[BASELINE]["warm_rank_s"], saved[OPTIMIZED]["warm_rank_s"]
        )
        require(saved == result, "Stored statistics disagree with the rank timings")
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    request = read(args.baseline / "repeat1.request.json")
    require(
        request["prompt"].strip()
        and request["size"] == "1280x720"
        and request["num_frames"] == 250
        and request["fps"] == 25
        and request["num_inference_steps"] == 16
        and request["guidance_scale"] == 1
        and request["quality"] == "high"
        and request["seed"] == 42
        and request["enable_cache_dit"] is True
        and request["cache_dit_params"] == {"scm_preset": "magi2_s5"},
        "Unexpected benchmark request",
    )
    result = summarize(
        baseline=samples(args.baseline, request, optimized=False),
        optimized=samples(args.optimized, request, optimized=True),
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
