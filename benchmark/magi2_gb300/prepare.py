"""Stage a MAGI-2 EP8 recipe outside the checkout without changing installed packages."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
RUNTIME = Path("sglang/multimodal_gen/runtime/models/dits")
FAST_PLAN = ["short", "first", "sink_first", "sink0_a", "sink0_b"]
IGNORE = shutil.ignore_patterns(".git", "__pycache__", "*.pyc", "*.so")


def verify(path, files):
    for name, expected in files.items():
        file = path / name
        if hashlib.sha256(file.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected source at {file}. Check dependencies.json.")


def copy(source, dest):
    shutil.copytree(source, dest, ignore=IGNORE)


def stage_optimized(args, source, deps):
    from optimized.moe_dependency import install

    verify(args.sol2, deps["sol2"])
    verify(args.moe_source, deps["moe"])
    copy(args.sol2, source / "sol_attn2")
    install(source / RUNTIME, args.moe_source, args.moe_refs)
    shutil.copyfile(
        ROOT / "optimized/magi2_longcheng.py", source / RUNTIME / "magi2_longcheng.py"
    )
    for file in (
        "attention.py",
        "hybrid.py",
        "experiment4.py",
        "splitkv.py",
        "sweep.py",
        "cases.json",
    ):
        shutil.copyfile(ROOT / "optimized" / file, source / file)
    plan = json.loads((ROOT / "optimized/plan.json").read_text())
    if args.compact:
        plan = [entry for entry in plan if entry[0] in FAST_PLAN]
        if [entry[0] for entry in plan] != FAST_PLAN:
            raise ValueError("Wrong V5 request order")
    (source / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")


def stage(args, target):
    deps = json.loads((ROOT / "dependencies.json").read_text())
    verify(args.sol1, deps["sol1"])
    profile = ROOT / args.profile
    source = target / "src"
    copy(REPO / "python/sglang", source / "sglang")
    subprocess.run(
        ["git", "apply", "--no-index", str(profile / "sglang.patch")],
        cwd=source,
        check=True,
    )
    copy(args.sol1, source / "sol_attn")
    shutil.copyfile(profile / "experiment.py", source / "experiment.py")
    for name in ("request.json", "client.py", "transport.py"):
        shutil.copyfile(ROOT / name, source / name)
    if args.profile == "optimized":
        stage_optimized(args, source, deps)
    for name in ("launch.sh", "driver.py"):
        shutil.copy(ROOT / name, target / name)
    (target / "profile").write_text(args.profile + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("profile", choices=("baseline", "optimized"))
    p.add_argument("output", type=Path, help="New directory outside the Git checkout")
    p.add_argument(
        "--sol1",
        type=Path,
        required=True,
        help="Path to Sol 0.5 sol_attn package with LSE support",
    )
    p.add_argument("--sol2", type=Path, help="Path to the sol_attn2 package")
    p.add_argument("--moe-source", type=Path, help="Authorized NVFP4 module checkout")
    p.add_argument(
        "--moe-refs", type=Path, help="Prepared directory containing ref/flashinfer"
    )
    p.add_argument(
        "--compact",
        action="store_true",
        help="Use five V5 requests instead of the historical sweep",
    )
    args = p.parse_args()
    extra = (args.sol2, args.moe_source, args.moe_refs)
    if args.profile == "optimized" and not all(extra):
        p.error("V5 needs --sol2, --moe-source and --moe-refs")
    if args.profile == "baseline" and (any(extra) or args.compact):
        p.error("Only --sol1 is used for the FP8 baseline")
    dest = args.output.resolve()
    if dest.exists() or dest.is_relative_to(REPO):
        p.error("Use a new output directory outside the source repository")
    os.umask(0o077)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        target = Path(tmp) / "stage"
        stage(args, target)
        target.rename(dest)
    print(f"Staged {args.profile} in {dest}")


if __name__ == "__main__":
    main()
