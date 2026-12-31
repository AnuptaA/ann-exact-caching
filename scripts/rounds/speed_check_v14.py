"""Cache-path speed check: one stored timed ReCal run is rerun on this machine with its stored command (only --out changes; the
core block is this machine's) and compared with the stored recording (speed_compare.py). Timed: run alone on the machine."""
import json
import re
from pathlib import Path

import common

SPEC = json.loads((Path(__file__).parent / "speed_check_v14_cmds.json").read_text())
HERE = "scripts/rounds"


def export(ns, run, job, soft=False):
    e = SPEC[job]
    cell = re.match(r"(.+?)_b[0-9.]+_ours$", job).group(1)
    out_dir = common.RUNS / run / e["dataset"] / job

    def cells(dataset):
        return [(cell, 0.0)] if dataset == e["dataset"] else []

    def jobs(dataset, c, budget, threads):
        return []

    def post(dataset, c, budget, threads):
        lat = e["lat_file"]
        rel = lat.replace("/data/runs/final/", "runs/final/")
        fetch = f'[ -s {lat} ] || aws s3 cp "s3://$RECAL_BUCKET/{rel}" {lat} --only-show-errors || exit 1'
        cmd = e["command"].replace("@PY@", common.PY).replace("@OUT@", str(out_dir))
        cmd = common.pin_command(cmd, "recal")
        stored = f"runs/final/{e['stored_round']}/{e['s3_label']}/{job}/ogreedy.json"
        report = common.RUNS / run / dataset / f"{job}_speed" / "speed.json"
        compare = f"{common.PY} {HERE}/speed_compare.py --stored-s3 {stored} --new {out_dir / 'ogreedy.json'} --out {report}{' --soft' if soft else ''}"
        return [(job, f"bash -c '{fetch}; {cmd}'", str(out_dir / "ogreedy.json"), []), (f"{job}_speed", compare, str(report), [])]

    def expected(dataset, c, budget):
        return [f"{job}/ogreedy.json", f"{job}_speed/speed.json"]

    ns.update(cells=cells, jobs=jobs, post=post, expected=expected, STOP_ON_FAILURE=not soft)
