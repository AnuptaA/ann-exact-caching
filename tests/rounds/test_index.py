import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load():
    spec = importlib.util.spec_from_file_location("rounds_index", ROOT / "scripts/rounds/index.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_status_and_phase_from_the_round_name():
    index = _load()
    assert index.status("r09-diskannpq") == "legacy"
    assert index.status("d05-dry") == "dry"
    assert index.status("c00-cleandry") == "dry"
    assert index.status("v05-graphbytes") == "experiment"
    assert index.status("p01c-latency") == "final"
    assert index.status("zz-new") == "other"
    assert index.phase("p01c-latency") == "latency"
    assert index.phase("r09-diskannpq") == ""


def test_render_lists_every_round_folder_and_its_docstring(tmp_path):
    index = _load()
    a = tmp_path / "p02-headline"
    a.mkdir()
    (a / "jobs.py").write_text('"""Headline cells.\n\nMore text."""\n')
    (a / "spacev.sh").write_text("true\n")
    (a / "laion.sh").write_text("true\n")
    b = tmp_path / "p07-renamed"
    b.mkdir()
    (b / "BRANCH").write_text("recal\n")
    (tmp_path / "not-a-round").mkdir()
    text = index.render(tmp_path)
    assert "| p02-headline | headline | final | laion, spacev | Headline cells. |" in text
    assert "| p07-renamed | k and threshold sweeps | final |  |  |" in text
    assert "not-a-round" not in text

