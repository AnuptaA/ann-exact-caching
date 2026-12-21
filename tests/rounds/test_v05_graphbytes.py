import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ROUND = ROOT / "scripts/rounds/v05-graphbytes"
sys.path.insert(0, str(ROOT / "scripts/rounds"))


def _load(name):
    spec = importlib.util.spec_from_file_location(f"v05_{name}", ROUND / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_spacev_script_parses_and_names_the_round():
    assert subprocess.run(["bash", "-n", str(ROUND / "spacev.sh")]).returncode == 0
    assert "v05-graphbytes spacev" in (ROUND / "spacev.sh").read_text()
    assert (ROUND / "BRANCH").read_text().strip() == "recal"


def test_steps_cover_the_bisect_and_the_old_core_check():
    jobs_mod = _load("jobs")
    assert jobs_mod.cells("laion") == []
    assert jobs_mod.cells("spacev") == [("spacev-aker-0.6", 0.01)]
    assert jobs_mod.jobs("spacev", "spacev-aker-0.6", 0.01, 8) == []
    steps = jobs_mod.post("spacev", "spacev-aker-0.6", 0.01, 8)
    names = [s[0] for s in steps]
    assert names == [s[0] for s in jobs_mod.STEPS] + ["report"]
    assert len(set(names)) == len(names)
    by_name = {s[0]: s for s in steps}
    assert "--oldcore dfaef5a" in by_name["head_oldcore_0.6"][1]
    assert "--cell spacev-aker-0.99" in by_name["head_0.99"][1]
    for name, cmd, marker, keep in steps:
        assert "v05-graphbytes" in marker
        assert Path(marker).is_absolute()


def _step(p, cached, graph):
    return {"code": "abcdef1234", "core_hash": "0123456789", "oldcore": None, "p": p, "cached": cached, "entries": 2200,
            "hit": 0.15, "recall_labels": 0.92, "recall_exact": 0.91, "graph_b_per_element": graph}


def test_report_flags_the_step_where_p_moves(tmp_path):
    report = _load("report")
    for name, p in [("e818dfe_0.6", 0.55), ("f4f0b7a_0.6", 0.55), ("0e4c782_0.6", 1.0), ("head_0.6", 1.0)]:
        (tmp_path / name).mkdir()
        (tmp_path / name / "step.json").write_text(json.dumps(_step(p, 32000, 144.2)))
    rows = report.load(tmp_path)
    assert report.p_changes(rows) == [("f4f0b7a_0.6", "0e4c782_0.6", 0.55, 1.0)]
    assert "e818dfe_0.6" in report.table(rows)


def test_summarize_reads_a_run_log(tmp_path):
    step = _load("step")
    charged = {"graph": 4.5e6, "center_graph": 3e5, "samples": 6e5}
    log = [{"t": t, "n": 100, "served": 20, "served_retention_sum": 18.0, "served_retention_exact_sum": 17.0, "p": 0.5,
            "cached": 30000, "entries": 2000, "charged_bytes": charged, "memory": None} for t in (1, 2, 3, 4)]
    path = tmp_path / "ogreedy.json"
    path.write_text(json.dumps({"args": {"warmup": 1}, "log": log}))
    s = step.summarize(path)
    assert s["hit"] == 0.2
    assert s["recall_labels"] == 0.9
    assert s["recall_exact"] == 0.85
    assert s["graph_b_per_element"] == 150.0


def test_results_entries_are_linked_into_a_worktree_that_has_the_folder(tmp_path):
    step = _load("step")
    repo, tree = tmp_path / "repo", tmp_path / "tree"
    (repo / step.RESULTS / "tuning_core").mkdir(parents=True)
    (repo / step.RESULTS / "tuning_core" / "x.json").write_text("{}")
    (tree / step.RESULTS / "latest").mkdir(parents=True)
    step.link_results(repo, tree)
    step.link_results(repo, tree)
    assert (tree / step.RESULTS / "tuning_core" / "x.json").exists()
    assert (tree / step.RESULTS / "latest").is_dir() and not (tree / step.RESULTS / "latest").is_symlink()


def test_datasets_entries_are_linked_too(tmp_path):
    step = _load("step")
    repo, tree = tmp_path / "repo", tmp_path / "tree"
    (repo / "datasets" / "aker").mkdir(parents=True)
    (repo / "datasets" / "aker" / "base.npy").write_text("x")
    (tree / "datasets" / "esci").mkdir(parents=True)
    step.link_results(repo, tree)
    assert (tree / "datasets" / "aker" / "base.npy").exists()
