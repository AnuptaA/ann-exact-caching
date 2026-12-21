import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CLEAN = ROOT / "scripts/rounds/c00-cleandry/clean.py"

DRY = [
    "qvcache_det_diskann_dry/c/b0.01/cell.json",
    "qvcache_det_diskann_dry_k5/c/b0.01/cell.json",
    "qvcache_det_diskann_dry7/c/b0.01/runs/TUNED",
    "baselines/aker_tune_diskann_dry/x.json",
    "baselines/tuned_dry/aker_c.json",
    "timing_v4/medrag/state_b0.001_R100_pq_k100.npz",
    "tuning_core/medrag/b0.001_R100_pq_k100.json",
    "timing_v4_dry7/c/state_b0.01.npz",
]
REAL = [
    "qvcache_det_diskann/c/b0.01/final.json",
    "qvcache_det_diskann_k5/c/b0.01/final.json",
    "qvcache_det/ok",
    "baselines/aker_tune_diskann/x.json",
    "baselines/tuned/aker_c.json",
    "baselines/tuned_settings.json",
    "timing_v4/medrag/state_b0.001_R100_pq.npz",
    "tuning_core/medrag/b0.001_R100_pq.json",
    "online/medrag/top500.npy",
    "backends/medrag-k100/diskann.npz",
    "backends/medrag/diskann.npz",
]


def build(root):
    for rel in DRY + REAL:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("x")


def run(res, runs, *extra):
    return subprocess.run([sys.executable, str(CLEAN), "--res", str(res), "--runs", str(runs), *extra],
                          capture_output=True, text=True, check=True).stdout


def test_listing_removes_nothing(tmp_path):
    res = tmp_path / "res"
    build(res)
    out = run(res, tmp_path / "runs")
    assert "WOULD REMOVE" in out and "REMOVE " not in out.replace("WOULD REMOVE", "")
    assert all((res / rel).exists() for rel in DRY + REAL)


def test_delete_removes_only_dry_outputs(tmp_path):
    res = tmp_path / "res"
    build(res)
    run(res, tmp_path / "runs", "--delete")
    assert not any((res / rel).exists() for rel in DRY)
    assert all((res / rel).exists() for rel in REAL)


def test_k100_files_kept_after_a_real_f03a_run(tmp_path):
    res = tmp_path / "res"
    build(res)
    (tmp_path / "runs/f03a-k100prep/medrag/x").mkdir(parents=True)
    (tmp_path / "runs/f03a-k100prep/medrag/x/DONE").write_text("")
    run(res, tmp_path / "runs", "--delete")
    assert (res / "timing_v4/medrag/state_b0.001_R100_pq_k100.npz").exists()
    assert not (res / "qvcache_det_diskann_dry/c/b0.01/cell.json").exists()
