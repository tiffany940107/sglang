"""One serial client on rank zero. Verify every rank and MP4 before advancing."""

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from urllib import request

from client import probe
from transport import NoRedirect, generate, validate

here = Path(__file__).parent


def put(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=1))
    temp.replace(path)


def check(row, i, n, frames, arm):
    name, ps, variant, case = arm
    expect = lambda x, msg: validate(x, f"{name}/{i} {msg}")
    expect(
        row["v4"] == dict(name=name, protect=ps, variant=variant, case=case),
        "rank order",
    )
    expect(
        (row["rank"], row["world"], row["frames"]) == (i, n, frames)
        and "GB300" in row["gpu"],
        "EP",
    )
    if n == 8:
        expect(
            row["node"] == i // 4
            and row["local_device"] == i % 4
            and row["ep8_overlap_calls"] > 0,
            "two trays",
        )
    expect(
        row["formats"] == ["nvfp4"] * 36
        and row["ep_size"] == [n] * 36
        and row["local_heads"] == [16 // n] * 36,
        "NVFP4",
    )
    mask = [8, 10, 11, 13, 14]
    expect(row["cache_steps"] == mask and row["steps"] == list(range(16)), "S5")
    video = [36 * int(j not in mask and j >= ps) for j in range(16)]
    times = sum(video)
    expect(
        row["fi_video"] == video and row["nvfp4_calls"] == 576 - times,
        "per-step video W4A4 count",
    )
    expect(
        row["flashinfer_revision"] == "09d7b8cda95d53a1cdbcbba37bad7186979c3125"
        and row["fi_rows"] == times * (226800 if frames == 250 else 46800),
        "FlashInfer revision and token count",
    )
    expect(row["ep8_overlap_calls"] == 396, "EP8 NCCL overlap")
    expect(
        row["w4a16"] == [36] * 16
        and min(row["w4a16_rows"]) > 0
        and not any(row["native_w4a4"]),
        "nonvideo",
    )
    expect(
        sum(sz for sz, x in zip(row["w4a16_rows"], video) if x)
        == row["fi_protected_rows"],
        "W4A16 rows",
    )
    s = row["sol"]
    if frames == 250:
        expect(
            s["sparse_calls"] == 340 and s["dense_calls"] == 120 and not row["sol1"],
            "Sol2",
        )
        expect(
            sorted(map(tuple, row["sol2"]))
            == [
                (j, b)
                for j in range(3, 16)
                for b in range(40)
                if not (j in mask and 2 <= b < 38)
            ],
            "Sol2 mask",
        )
        expect(
            row["sol2_kernels"]
            == (680 if n == 4 and variant in ("baseline", "split") else 340)
            and "calibration" in row,
            "Full4",
        )
        if variant not in ("baseline", "split"):
            expect(row["direct"] == 340, "direct")
        if variant != "baseline":
            expect(
                300 <= row["splitkv"] <= 520 and sum(row["splitkv_steps"][:3]) == 0,
                "long-KV query coverage",
            )
            expect(
                all(
                    key.endswith("_s" + str(4 if n == 4 else 8))
                    for key in row["splitkv_shapes"]
                ),
                "FA4 split factor",
            )
        else:
            expect(row["splitkv"] == 0, "split on baseline")
        if variant == "sink":
            expect(row["sink"] == 340, "sink")
    expect(0 < row["seconds"] < 1800, "time")


def measure(out, port, n):
    root = Path(out)
    api = "http://127.0.0.1:" + str(int(port)) + "/v1/videos"
    opener = request.build_opener(request.ProxyHandler({}), NoRedirect())
    req = json.loads((here / "request.json").read_text())
    cases = {
        x["key"]: x["prompt"] for x in json.loads((here / "cases.json").read_text())
    }
    validate(cases["airport"] == req["prompt"], "airport prompt")
    res = []
    for idx, arm in enumerate(json.loads((here / "plan.json").read_text())):
        name, ps, variant, case = arm
        frames = 50 if name == "short" else 250
        fields = dict(req, prompt=cases[case], num_frames=frames)
        put(root / (name + ".request.json"), fields)
        print("START", idx, arm, flush=True)
        meta, clip = generate(api, opener, fields, 1800)
        path = root / (name + ".mp4")
        path.write_bytes(clip)
        data = []
        for i in range(n):
            deadline = time.monotonic() + 60
            while True:
                try:
                    x = (root / f"rank-{i}.jsonl").read_text().splitlines()
                    if len(x) > idx:
                        break
                except FileNotFoundError:
                    pass
                validate(time.monotonic() < deadline, "rank log missing")
                time.sleep(0.3)
            validate(len(x) == idx + 1, "extra row")
            row = json.loads(x[-1])
            check(row, i, n, frames, arm)
            data.append(row)
        rank_s = [r["seconds"] for r in data]
        item = dict(
            name=name,
            protect=ps,
            variant=variant,
            case=case,
            sha256=hashlib.sha256(clip).hexdigest(),
            bytes=len(clip),
            rank_s=rank_s,
            pipeline_s=max(rank_s),
            media=probe(path, frames),
            peak_gib=max(r["peak_allocated_gib"] for r in data),
            fi_video=data[0]["fi_video"],
            w4a16_rows=data[0]["w4a16_rows"],
        )
        res.append(item)
        put(root / "requests.json", res)
        print("VERIFIED", name, item["pipeline_s"], item["sha256"], flush=True)
    result = dict(n=n, verified=True, requests=len(res))
    put(root / "result.json", result)


if __name__ == "__main__":
    measure(os.environ["BENCH_OUT"], sys.argv[1], int(sys.argv[2]))
