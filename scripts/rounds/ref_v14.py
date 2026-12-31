"""DiskANN alone re-timed in a cell's base point and compared with its p01e-latency timing (more than 3% apart stops the round).
Timed: the machine runs nothing else."""
import common

DRIVER = "scripts/rounds/p01e-latency/driver.py"
HERE = "scripts/rounds"


def export(ns, run, dataset, cells, s3_label=None):
    label = s3_label or dataset

    def paths(cell):
        root = common.RUNS / run / dataset
        return root / f"{cell}_nodes_check" / "nodes_check.json", root / f"{cell}_base_old", root / f"{cell}_base_ref", root / f"{cell}_reference" / "reference.json"

    def cells_of(ds):
        return [(cells[0], 0.0)] if ds == dataset else []

    def jobs(ds, cell, budget, threads):
        return []

    def post(ds, cell, budget, threads):
        steps = []
        for c in cells:
            check, old, new, report = paths(c)
            p01e = common.RUNS / "p01e-latency" / ds / f"{c}_nodes_check" / "nodes_check.json"
            node = f"mkdir -p {check.parent}; if [ -s {p01e} ]; then cp {p01e} {check}; else {common.PY} {DRIVER} check --cell {c} --out {check} --budget-list 0.003; fi"
            steps.append((f"{c}_nodes_check", f"bash -c '{node}'", str(check), []))
            rel = f"runs/final/p01e-latency/{label}/{c}_base/backend_s50.json"
            local = common.RUNS / "p01e-latency" / ds / f"{c}_base" / "backend_s50.json"
            fetch = f'mkdir -p {old}; if [ -s {local} ]; then cp {local} {old}/; else aws s3 cp "s3://$RECAL_BUCKET/{rel}" {old}/ --only-show-errors; fi'
            steps.append((f"{c}_base_old", f"bash -c '{fetch}'", str(old / "backend_s50.json"), []))
            steps.append((f"{c}_base_ref", f"{common.PY} {DRIVER} point --cell {c} --out {new} --check {check}", str(new / "throughput.json"), []))
            steps.append((f"{c}_reference", f"{common.PY} {HERE}/reference_v14.py {old} {new} {report} enforce", str(report), []))
        return steps

    def expected(ds, cell, budget):
        return [f"{c}_reference/reference.json" for c in cells] + [f"{c}_base_ref/throughput.json" for c in cells]

    ns.update(RUN=run, STOP_ON_FAILURE=True, cells=cells_of, jobs=jobs, post=post, expected=expected)
