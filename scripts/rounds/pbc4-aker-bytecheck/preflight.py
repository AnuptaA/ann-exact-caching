"""Library check before the runs of pbc4-aker-bytecheck. The runs must load the Aker library build of the p03 rounds
(marker b7b38698bdc1), not the vendored build of later commits (marker 85f7f6f4a74a).

Prints size, mtime, sha256 and the AKER_* names found in each shim and library. A shim newer than the old marker, or the
new marker present, means a later build replaced it: the shim of OLD_REV is then compiled into a new directory
($TP/aker_old_shims), linked against the existing old library; nothing is rebuilt in place. A library newer than the old
marker fails the check, except an aker_init rebuild whose source differs from the old clone only by the AKER_INIT_FRAC
patch (INIT_PATCH): that is accepted for the memory check and recorded as same_source_rebuild. Writes preflight.json (ok, per-mode shim_dir or null)."""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

OLD_REV = "8239f8a"
OLD_MARKER = "aker_filter_ef.b7b38698bdc1.built"
NEW_MARKER = "aker_filter_ef.85f7f6f4a74a.built"
REAL = Path("simulations/approximate_hits/aker_real")
SHIMS = {"aker": ("libakershim_init.so", "aker_init"), "prox": ("libakershim_prox.so", "aker_prox")}
SERIES_ENV = {b"AKER_FILTER_EF_SEARCH", b"AKER_FILTER_EF_CONSTRUCTION"}
VENDORED_ENV = {b"AKER_FILTER_EFS", b"AKER_FILTER_EFC", b"AKER_FILTER_M"}


INIT_PATCH = [
    "-        entry->thresh = entry->min_distance / 4.0f;",
    "+        // audit build: initial threshold = min_distance * AKER_INIT_FRAC (default 0.25 = the original / 4)",
    '+        static const float k_init_frac = [] { const char* e = std::getenv("AKER_INIT_FRAC"); '
    'return e ? static_cast<float>(std::atof(e)) : 0.25f; }();',
    "+        entry->thresh = entry->min_distance * k_init_frac;",
]
PATCHED_FILE = "src/core/ak_anns_cache.cc"


def is_init_patch_only(evidence: dict) -> bool:
    """True when the rebuilt tree differs from the old clone in one file and its changed lines are INIT_PATCH."""
    files, diff = evidence.get("vs_aker", []), evidence.get("full_diff_vs_aker", [])
    if len(files) != 1 or not files[0].endswith(f"{PATCHED_FILE} differ") or len(diff) >= 400:
        return False
    changed = [l for l in diff if l[:1] in "+-" and not l.startswith(("+++", "---"))]
    return changed == INIT_PATCH


def describe(path: Path) -> dict:
    data = path.read_bytes()
    names = sorted({m.decode() for m in re.findall(rb"AKER_[A-Z_]+", data)})
    return dict(path=str(path), size=len(data), mtime=path.stat().st_mtime, sha256=hashlib.sha256(data).hexdigest(),
                env_names=names)


def source_evidence(tp: Path, lib_dir: str) -> dict:
    """Recorded only: diff of the library source tree against the clone and against the old Proximity+ copy (not a gate)."""
    out = {}
    for name in ("aker", "aker_prox"):
        run = subprocess.run(["diff", "-rq", "-x", "build", "-x", ".git", str(tp / name), str(tp / lib_dir)], capture_output=True, text=True)
        out[f"vs_{name}"] = run.stdout.splitlines()
        full = subprocess.run(["diff", "-ru", "-x", "build", "-x", ".git", str(tp / name), str(tp / lib_dir)], capture_output=True, text=True)
        out[f"full_diff_vs_{name}"] = full.stdout.splitlines()[:400]
    patched = tp / lib_dir / "src/core/ak_anns_cache.cc"
    out["init_frac_lines"] = [l.strip() for l in patched.read_text().splitlines() if "k_init_frac" in l or "AKER_INIT_FRAC" in l] if patched.exists() else []
    return out


def compile_old_shim(tp: Path, mode: str, out_dir: Path) -> Path:
    name, lib_dir = SHIMS[mode]
    out_dir.mkdir(parents=True, exist_ok=True)
    src = out_dir / f"aker_shim_{OLD_REV}.cc"
    if not src.exists():
        src.write_text(subprocess.run(["git", "show", f"{OLD_REV}:{REAL}/aker_shim.cc"], check=True, capture_output=True,
                                      text=True).stdout)
    inc = tp / ("aker_init" if mode == "aker" else "aker") / "inc"
    lib = tp / lib_dir / "build" / "lib"
    target = out_dir / name
    cmd = ["g++", "-O2", "-std=c++17", "-shared", "-fPIC", "-DBOOST_LOG_DYN_LINK", f"-I{inc}", f"-I{tp}/boost-install/include",
           f"-I{tp}/faiss-install/include", str(src), f"-L{lib}", "-laker", f"-L{tp}/boost-install/lib", "-lboost_log",
           "-lboost_thread", f"-Wl,-rpath,{lib}", f"-Wl,-rpath,{tp}/boost-install/lib", "-o", f"{target}.tmp"]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    os.replace(f"{target}.tmp", target)
    return target


def loaded_libaker(shim: Path, lib_dir: Path, tp: Path) -> list[str]:
    """libaker paths mapped after loading the shim with the run's LD_LIBRARY_PATH (a subprocess, so nothing stays loaded here)."""
    code = ("import ctypes, sys\nctypes.CDLL(sys.argv[1])\n"
            "print('\\n'.join(sorted({l.split()[-1] for l in open('/proc/self/maps') if l.split()[-1].endswith('/libaker.so')})))")
    env = dict(os.environ, LD_LIBRARY_PATH=f"{lib_dir}:{tp}/boost-install/lib:{tp}/faiss-install/lib64")
    run = subprocess.run([sys.executable, "-c", code, str(shim.resolve())], capture_output=True, text=True, env=env)
    return run.stdout.split() if run.returncode == 0 else [f"load failed: {run.stderr.strip()[-300:]}"]


def check_mode(tp: Path, mode: str, old_time: float, new_marker_present: bool, out_dir: Path) -> dict:
    name, lib_dir = SHIMS[mode]
    shim, lib = REAL / name, tp / lib_dir / "build" / "lib" / "libaker.so"
    res = dict(mode=mode, shim=describe(shim), lib=describe(lib), shim_dir=None, ok=True)
    if lib.stat().st_mtime > old_time:
        evidence = source_evidence(tp, lib_dir)
        res["source_evidence"] = evidence
        res["same_source_rebuild"] = mode == "aker" and is_init_patch_only(evidence)
        if not res["same_source_rebuild"]:
            res.update(ok=False, why="library is newer than the old build marker")
            return res
    if shim.stat().st_mtime > old_time or new_marker_present:
        target = out_dir / name
        if not target.exists():
            compile_old_shim(tp, mode, out_dir)
        res.update(shim_dir=str(out_dir), old_shim=describe(target), rebuilt=True)
        shim_names = set(n.encode() for n in res["old_shim"]["env_names"])
    else:
        res["rebuilt"] = False
        shim_names = set(n.encode() for n in res["shim"]["env_names"])
    use = Path(res["shim_dir"]) / name if res["shim_dir"] else shim
    res["loaded_libaker"] = loaded_libaker(use, lib.parent, tp)
    if res["loaded_libaker"] != [str(lib.resolve())]:
        res.update(ok=False, why="the loaded libaker is not the expected one")
    lib_names = set(n.encode() for n in res["lib"]["env_names"])
    if not SERIES_ENV <= lib_names or (VENDORED_ENV & (shim_names | lib_names)):
        res.update(ok=False, why="filter env names are not the series names")
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--modes", default="aker,prox", help="modes whose check gates the runs; all are reported")
    args = ap.parse_args()
    out, gate = Path(args.out), args.modes.split(",")
    tp = Path(os.environ.get("TP", Path.home() / "third_party"))
    markers = {m.name: m.stat().st_mtime for m in REAL.glob("aker_filter_ef.*.built")}
    print("markers", json.dumps(markers, indent=1), flush=True)
    result = dict(markers=markers, modes={}, gate=gate, ok=OLD_MARKER in markers)
    if result["ok"]:
        for mode in SHIMS:
            result["modes"][mode] = check_mode(tp, mode, markers[OLD_MARKER], NEW_MARKER in markers, tp / "aker_old_shims")
            result["ok"] = result["ok"] and (mode not in gate or result["modes"][mode]["ok"])
    else:
        result["why"] = f"{OLD_MARKER} missing"
    out.mkdir(parents=True, exist_ok=True)
    print(json.dumps(result, indent=1), flush=True)
    (out / ("preflight.json" if result["ok"] else "preflight.failed.json")).write_text(json.dumps(result, indent=1))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
