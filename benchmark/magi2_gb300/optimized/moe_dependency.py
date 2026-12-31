"""Stage authorized external MoE sources and isolate their FlashInfer imports."""

import hashlib
import shutil

REV = "c43f6ca8ffe23df2d08e78634aeb1a3d72b47e69"


def once(s, a, b):
    if s.count(a) != 1:
        raise ValueError("SGLang source mismatch at " + a[:60])
    return s.replace(a, b)


def install(dst, src, refs):
    lib = dst / "_m2lc"
    for row in (src / "tools/refs.sha256").read_text().splitlines():
        digest, filename = row.split("  ")
        if (
            filename.startswith("ref/")
            and hashlib.sha256((refs / filename).read_bytes()).hexdigest() != digest
        ):
            raise RuntimeError("Bad reference source " + filename)
    lib.mkdir()
    (lib / "__init__.py").write_text("# Longcheng magi2-moe-module " + REV + "\n")
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    shutil.copytree(src / "experiment", lib / "experiment", ignore=ignore)
    shutil.copytree(refs / "ref", lib / "ref", ignore=ignore)
    (lib / "ref/__init__.py").touch()
    routed = (src / "routed.py").read_text()
    if (
        routed.count("from experiment.") != 2
        or routed.count("from flashinfer.fused_moe.") != 2
    ):
        raise RuntimeError("Unexpected private import layout in routed.py")
    routed = routed.replace("from experiment.", "from .experiment.").replace(
        "from flashinfer.fused_moe.", "from .ref.flashinfer.fused_moe."
    )
    latent = lib / "experiment/flashmoe/benchmark_latent.py"
    text = latent.read_text()
    if text.count("from flashinfer.fused_moe.") != 2:
        raise RuntimeError("Unexpected private import layout in benchmark_latent.py")
    # Keep the upstream default explicit. Only the 2-CTA router is timed.
    text = once(
        text,
        "idx, probs, route_scale=_ROUTE_SCALE",
        "idx, probs, route_scale=_ROUTE_SCALE, cluster=2",
    )
    latent.write_text(
        text.replace("from flashinfer.fused_moe.", "from ...ref.flashinfer.fused_moe.")
    )
    interface = latent.with_name("interface.py")
    # Tie the receipt to the actual compiled callable, not the optimization flag.
    # The launch counter advances after return of the nonempty NVFP4 kernel call.
    text = once(
        interface.read_text(),
        "_LOG = logging.getLogger(__name__)",
        "_LOG = logging.getLogger(__name__)\n_lc_v3_compiled = {}",
    )
    text = once(
        text,
        "    return fn, x_align",
        """    if n256:
        if not (nv and isinstance(kernel, GroupedNvfp4N256)
                and kernel.n == 256 and kernel.cluster == 2 and kernel.stages == 6
                and kernel.strict_z_acquire):
            raise RuntimeError("Expected c43f6ca GroupedNvfp4N256 v3")
        _lc_v3_compiled[id(fn)] = fn
    return fn, x_align""",
    )
    text = once(
        text,
        "        self.experts = experts",
        "        self.experts = experts\n        self._lc_v3_calls = 0",
    )
    call = "                    self.experts.kernel(*self._args, output.view(-1), self.experts.sms)"
    text = once(
        text,
        call,
        call
        + """
                    if _lc_v3_compiled.get(id(self.experts.kernel)) is self.experts.kernel:
                        self._lc_v3_calls += 1""",
    )
    interface.write_text(text)
    (lib / "tools").mkdir()
    (lib / "tools/__init__.py").touch()
    for t in ("compare.py", "summarize.py"):
        (lib / "tools" / t).write_text(
            (src / "tools" / t)
            .read_text()
            .replace("from tools.summarize ", "from .summarize ")
        )
    routed = once(
        routed,
        "from tools.compare import validate_switches",
        "from .tools.compare import validate_switches",
    )
    (lib / "routed.py").write_text(routed)
    for f in lib.rglob("*.py"):
        compile(f.read_bytes(), str(f), "exec")
