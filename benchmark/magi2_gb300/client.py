"""Measure a single active server. Keep short warmup and first full run separate."""

import hashlib
import json
import math
import os
import statistics
import sys
from pathlib import Path
from urllib import request

from transport import NoRedirect, generate, validate


def write(path, data):
    scratch = path.with_suffix(".tmp")
    scratch.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    scratch.replace(path)


def validate_timing(root, n, mode, fmt, idx, frames):
    rows = []
    for rank in range(n):
        data = [
            json.loads(x)
            for x in (root / f"rank-{rank}.jsonl").read_text().splitlines()
        ]
        validate(len(data) == idx + 1, "missing or duplicate rank timing")
        x = data[-1]
        validate(
            (x["world"], x["rank"], x["frames"]) == (n, rank, frames), "rank mismatch"
        )
        validate(
            x["steps"] == list(range(16)) and "B300" in x["gpu"], "wrong hardware/steps"
        )
        validate(x["seconds"] > 0 and math.isfinite(x["seconds"]), "invalid timer")
        validate(x["formats"] == [fmt] * 36, "unintended expert precision")
        if fmt == "nvfp4":
            validate(x["nvfp4_calls"] > 0, "no NVFP4 dispatch")
        if frames == 250:
            validate(
                x["cache_steps"] == [8, 10, 11, 13, 14],
                "asymmetric Cache-DiT steps mismatch",
            )
            calls = x["sol2" if mode == "sol2" else "sol1"]
            validate(
                bool(calls) and len(calls) == x["sol"]["sparse_calls"],
                "Sol backend was not active",
            )
            validate(
                not x["sol1" if mode == "sol2" else "sol2"], "unintended Sol backend"
            )
            validate(all(step >= 3 for step, layer in calls), "early sparse attention")
            validate(
                {s for s, l in calls} >= set([3, 4, 5, 6, 7, 9, 12, 15]),
                "missing sparse update steps",
            )
            validate(
                not any(s in x["cache_steps"] and 2 <= l < 38 for s, l in calls),
                "video cache conflict",
            )
            validate(
                not (
                    set(x["sol"]["fallback_reasons"])
                    - {"dense_step", "dense_layer", "short_seq"}
                ),
                "unexpected FA fallback",
            )
            if mode == "sol2":
                validate(
                    x["sol2_kernels"] >= len(calls) and "calibration" in x,
                    "missing Full4 diagnostics",
                )
        rows.append(x)
    return dict(
        pipeline_s=max(x["seconds"] for x in rows),
        rank_s=[x["seconds"] for x in rows],
        peak_gib=max(x["peak_allocated_gib"] for x in rows),
        calls=[x["sol"] for x in rows],
        nvfp4_calls=[x["nvfp4_calls"] for x in rows],
        cache_steps=rows[0]["cache_steps"],
        calibration=[x.get("calibration") for x in rows],
        sample_density=rows[0].get("sample_route_density"),
    )


def probe(path, frames):
    import av

    with av.open(str(path)) as container:
        vs = container.streams.video[0]
        ad = container.streams.audio[0]
        details = dict(
            width=vs.width,
            height=vs.height,
            fps=float(vs.average_rate),
            rate=ad.codec_context.sample_rate,
            channels=ad.codec_context.channels,
            frames=sum(1 for _ in container.decode(video=0)),
        )
    validate(
        details
        == dict(
            width=1280, height=720, fps=25.0, rate=44100, channels=2, frames=frames
        ),
        "unexpected output " + str(details),
    )
    return details


def main():
    root = Path(os.environ["BENCH_OUT"])
    port, n, mode, fmt = sys.argv[1:5]
    n = int(n)
    api = "http://127.0.0.1:" + str(int(port)) + "/v1/videos"
    opener = request.build_opener(request.ProxyHandler({}), NoRedirect())
    base = json.loads(Path(__file__).with_name("request.json").read_text())
    rows = []
    for idx, frames in enumerate([50, 250, 250, 250]):
        name = ["short", "first", "repeat1", "repeat2"][idx]
        fields = dict(base, num_frames=frames)
        write(root / (name + ".request.json"), fields)
        print("START", name, flush=True)
        meta, clip = generate(api, opener, fields, 1800)
        path = root / (name + ".mp4")
        path.write_bytes(clip)
        row = dict(
            name=name,
            sha256=hashlib.sha256(clip).hexdigest(),
            **meta,
            **validate_timing(root, n, mode, fmt, idx, frames),
        )
        row["media"] = probe(path, frames)
        rows.append(row)
        write(root / "requests.json", rows)
        print("COMPLETED", name, row["pipeline_s"], row["calls"][0], flush=True)
    repeats = rows[2:]
    secs = statistics.median(r["pipeline_s"] for r in repeats)
    result = dict(
        profile=root.name,
        num_gpus=n,
        attention=mode,
        experts=fmt,
        short_s=rows[0]["pipeline_s"],
        first_250_s=rows[1]["pipeline_s"],
        second_250_s=rows[2]["pipeline_s"],
        repeats_s=[r["pipeline_s"] for r in repeats],
        warm_median_s=secs,
        gpu_s=n * secs,
    )
    write(root / "result.json", result)
    print("RESULT", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
