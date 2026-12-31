"""Two cooperative SGLang processes, one per GB300 tray. Rank zero owns the client."""

import inspect
import json
import os
import re
import shlex
import signal
import socket
import subprocess
import time
from pathlib import Path
from urllib import request


def require(condition, msg):
    if not condition:
        raise RuntimeError(msg)


def write(p, obj):
    tmp = p.with_name("." + p.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(p)


def read(p):
    return json.loads(p.read_text())


def parse_smi(log):
    """Support the text labels used by different nvidia-smi driver versions."""

    def field(name):
        values = re.findall(r"^\s*" + name + r"\s*:\s*(\S+)\s*$", log, re.M | re.I)
        return [v for v in values if v.lower() not in ("n/a", "none", "unknown", "not")]

    return dict(
        gpu_uuid=field("GPU UUID"),
        cluster=field("Cluster UUID"),
        clique=field("Clique ID"),
    )


def domain(nodes):
    """Do not silently publish a cross-rack allocation as a single NVL72 run."""
    require(
        len(nodes) == 2 and nodes[0]["host"] != nodes[1]["host"],
        "two different compute trays required",
    )
    for i, n in enumerate(nodes):
        require(
            n["node"] == i and len(n["gpu_uuid"]) == 4 and len(n["names"]) == 4,
            "incorrect GPU or node count",
        )
    require(
        len(set(nodes[0]["gpu_uuid"] + nodes[1]["gpu_uuid"])) == 8,
        "non-unique GPU UUIDs",
    )
    cluster = nodes[0]["cluster"] + nodes[1]["cluster"]
    clique = nodes[0]["clique"] + nodes[1]["clique"]
    require(len(set(cluster)) <= 1 and len(set(clique)) <= 1, "fabric domain mismatch")
    names = [re.match(r"^(nvl72d[0-9]+)-t[0-9]+(?:\.|$)", n["host"]) for n in nodes]
    if all(names):
        require(names[0][1] == names[1][1], "NVL72 rack mismatch")
    if len(cluster) == 8 and len(clique) == 8 and cluster[0].strip("0-"):
        return dict(verified_by="nvidia-smi", cluster=cluster[0], clique=clique[0])
    require(all(names), "missing NVLink domain evidence")
    return dict(verified_by="matching tray prefix only", rack=names[0][1])


def free_port(exclude=()):
    for _ in range(32):
        with socket.socket() as sock:
            sock.bind(("0.0.0.0", 0))
            port = sock.getsockname()[1]
            if port not in exclude:
                return port
    raise RuntimeError("no local port")


def prepare(out, node, hosts):
    import experiment
    import sol_attn
    import torch

    from sglang.multimodal_gen.runtime.models.dits import magi2_base as base

    require(
        Path(base.__file__)
        .resolve()
        .is_relative_to((Path(__file__).parent / "src/sglang").resolve()),
        "wrong SGLang source",
    )
    require(
        Path(experiment.__file__).resolve()
        == (Path(__file__).parent / "src/experiment.py").resolve(),
        "missing EP8 instrumentation",
    )
    require(
        "exact_block_mask" in inspect.signature(sol_attn.sol_attn).parameters
        and Path(sol_attn.__file__)
        .resolve()
        .is_relative_to((Path(__file__).parent / "src/sol_attn")),
        "wrong Sol build",
    )
    require(
        torch.cuda.device_count() == 4 and torch.distributed.is_nccl_available(),
        "four local GPUs and NCCL required",
    )
    names = [torch.cuda.get_device_name(i) for i in range(4)]
    require(
        all(
            "B300" in names[i] and torch.cuda.get_device_capability(i) == (10, 3)
            for i in range(4)
        ),
        "expected SM103 GB300 trays",
    )
    base.resolve_magi2_base_tier(os.environ["SGLANG_MAGI2_BASE_TIER"]).validate(
        torch.device("cuda:0"), ep_size=8, top_k=8
    )
    root = out / f"node-{node}"
    actual = hosts[node]
    require(
        actual.split(".")[0] == socket.gethostname().split(".")[0],
        "node rank does not match hostname",
    )
    cfg = dict(
        node=node,
        host=actual,
        hostname=socket.gethostname(),
        names=names,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        **parse_smi((root / "gpu.txt").read_text()),
    )
    if node == 0:
        cfg["port"] = free_port()
        cfg["http"] = free_port([cfg["port"]])
    write(root / "fabric.json", cfg)
    deadline = time.monotonic() + 300
    while not (out / f"node-{1 - node}" / "fabric.json").is_file():
        require(time.monotonic() < deadline, "timeout waiting for peer preflight")
        time.sleep(1)
    nodes = [read(out / f"node-{i}" / "fabric.json") for i in range(2)]
    fabric = domain(nodes)
    if node == 0:
        write(out / "topology.json", dict(nodes=nodes, domain=fabric))
    return nodes[0]["port"], nodes[0]["http"]


def validate_row(row, rank, overlap, lc, mhc):
    require(
        row["node"] == rank // 4 and row["local_device"] == rank % 4,
        "node/rank mapping mismatch",
    )
    require(
        row["ep_size"] == [8] * 36 and row["local_heads"] == [2] * 36,
        "not HP8 across all 36 MoE layers",
    )
    require((row["ep8_overlap_calls"] > 0) == overlap, "unexpected NCCL overlap path")
    require(
        all(row["router_bf16x3"]) and all(row["grouped_fp8"]), "FP8 grouped dispatch"
    )
    require(
        len(row["fp8_heads"]) == 36
        and min(row["fp8_heads"]) >= 22
        and row["nvfp4_calls"] == 0,
        "FP8 expert count",
    )
    if row["frames"] == 250:
        require(
            row["sol"]["sparse_calls"] == 340 and row["sol"]["dense_calls"] == 120,
            "D3 + S5 calls",
        )
    if lc:
        require(
            row.get("longcheng", {}).get("routed", 0) > 0, "no Longcheng expert call"
        )
    if mhc:
        require(row["mhc_packed"] > 0, "mHC pack not used")


def wait_records(root, idx, timeout=90):
    # Rank 0 may return the HTTP response before the last Lustre writer closes.
    deadline = time.monotonic() + timeout
    while True:
        try:
            logs = [
                [
                    json.loads(line)
                    for line in (root / f"rank-{i}.jsonl").read_text().splitlines()
                ]
                for i in range(8)
            ]
            if all(len(rows) >= idx + 1 for rows in logs):
                require(
                    all(len(rows) == idx + 1 for rows in logs), "duplicate timing rows"
                )
                return [rows[idx] for rows in logs]
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        require(time.monotonic() < deadline, "incomplete EP8 rank files")
        time.sleep(0.5)


def measure_baseline(out, port):
    mode = "sol"
    import sys

    import client

    overlap = os.environ["GB8_OVERLAP"] == "1"
    lc = os.environ["SGLANG_MAGI2_LONGCHENG"] == "1"
    mhc = os.environ["SGLANG_MAGI2_MHC_PREPACK"] == "1"
    original = client.validate_timing

    def validate(root, n, mode, fmt, idx, frames):
        rows = wait_records(root, idx)
        for i, row in enumerate(rows):
            validate_row(row, i, overlap, lc, mhc)
        return original(root, n, mode, fmt, idx, frames)

    client.validate_timing = validate
    sys.argv = ["client.py", str(port), "8", mode, "fp8"]
    client.main()


def main():
    out = Path(os.environ["BENCH_OUT"])
    node = int(os.environ["GB8_NODE"])
    mode = os.environ["GB8_MODE"]
    hosts = [os.environ["GB8_MASTER"], os.environ["GB8_SECOND"]]
    port, http = prepare(out, node, hosts)
    host = read(out / "node-0" / "fabric.json")["host"]
    socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    argv = [
        "sglang",
        "serve",
        "--model-path",
        os.environ["MODEL_PATH"],
        "--num-gpus",
        "8",
        "--nnodes",
        "2",
        "--node-rank",
        str(node),
        "--dist-init-addr",
        f"{host}:{port}",
        "--dist-timeout",
        "1500",
        "--ulysses-degree",
        "8",
        "--attention-backend",
        "sol_attn",
        "--attention-backend-config",
        '{"tau":1.0,"dense_steps":3,"kv_splits":"auto"}',
        "--use-fsdp-inference",
        "false",
        "--warmup-mode",
        "off",
        "--enable-breakable-cuda-graph",
        "false",
        "--component-residency",
        "all=component-offload",
        "text_encoder=layerwise-offload",
        "dit=resident",
        "--host",
        "127.0.0.1",
        "--port",
        str(http),
    ]
    log = out / f"node-{node}"
    (log / "command.txt").write_text(shlex.join(argv) + "\n")
    done = out / "client.done"
    print("node", node, "launching", shlex.join(argv), flush=True)

    def terminate(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminate)
    with (log / "server.log").open("w") as f:
        p = subprocess.Popen(
            argv, stdout=f, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            if node == 1:
                while not done.is_file():
                    if p.poll() is not None:
                        time.sleep(2)
                        require(
                            done.is_file(),
                            f"node 1 server exited early ({p.returncode})",
                        )
                    time.sleep(0.5)
                return
            deadline = time.monotonic() + 2100
            opener = request.build_opener(request.ProxyHandler({}))
            while True:
                require(
                    p.poll() is None, f"rank 0 server exited early ({p.returncode})"
                )
                require(time.monotonic() < deadline, "HTTP startup timeout")
                try:
                    with opener.open(
                        f"http://127.0.0.1:{http}/openapi.json", timeout=4
                    ) as response:
                        if response.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(4)
            if mode == "sol":
                measure_baseline(out, http)
            else:
                from sweep import measure

                measure(out, http, 8)
            done.write_text("verified\n")
        finally:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                p.wait(timeout=10)
            if not done.is_file():
                subprocess.run(["tail", "-50", str(log / "server.log")], check=False)


if __name__ == "__main__":
    main()
