#!/usr/bin/env python3
"""Print the online_sim command line that reproduces a result JSON's run (its recorded args), with overrides
(doc 9as: timed recordings for the throughput replay from earlier untimed or sampled runs).

  python3 simulations/approximate_hits/rerun_cmd.py RESULT.json --set timing_every=1 --set out=DIR [--set k=v ...]
"""
import sys
import json
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))


def command(args, python=".venv-core/bin/python"):
    """The online_sim command line for an args dict: every option that differs from the parser's own defaults."""
    from simulations.approximate_hits.online_sim import make_parser
    args = dict(args)
    args.pop("preset", None)           # every option is listed explicitly
    p = make_parser()
    # 11-27: options whose default changed after runs were recorded without them: a result file that lacks the option ran with the
    # old default, so rebuild its command with that (otherwise a rerun would silently use the new default)
    OLD_DEFAULTS = {"og_credit_age": False}
    for k_, v_ in OLD_DEFAULTS.items():
        args.setdefault(k_, v_)
    out = ["--preset none"]      # the listed options are relative to the parser's own defaults
    for act in p._actions:
        if not act.option_strings or act.dest == "help" or act.dest == "preset" or act.dest not in args:
            continue
        v = args[act.dest]
        flag = max(act.option_strings, key=len)
        if act.nargs == 0:                      # store_true / store_false / BooleanOptionalAction
            if isinstance(v, str):              # --set values arrive as strings
                v = v.strip().lower() in ("1", "true", "yes")
            if bool(v) != bool(act.default):
                if isinstance(act, argparse.BooleanOptionalAction):
                    # 11-27: '--x' / '--no-x': the longest option string is the negative one, pick by the value
                    flag = next(s for s in act.option_strings if s.startswith("--no-") == (not bool(v)))
                out.append(flag)
            continue
        if v is None or v == "":
            continue
        if isinstance(v, (list, tuple)):
            if act.nargs == "*" and not v:
                out.append(flag)                 # an empty list (e.g. --detect with no tests)
                continue
            out.append(flag + " " + " ".join(str(x) for x in v))
        else:
            out.append(f"{flag} {v}")
    return f"PYTHONPATH=. {python} -u simulations/approximate_hits/online_sim.py " + " ".join(out)


def apply_sets(args, sets):
    """--set dest=value overrides: 'none' drops the option, '[]' is an empty list."""
    args = dict(args)
    for kv in sets:
        k, v = kv.split("=", 1)
        args[k] = None if v == "none" else [] if v == "[]" else v
    return args


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result")
    ap.add_argument("--set", action="append", default=[], help="dest=value (value 'none' drops the option, '[]' is an empty list)")
    ap.add_argument("--python", default=".venv-core/bin/python")
    a = ap.parse_args()
    args = json.loads(Path(a.result).read_text())["args"]
    print(command(apply_sets(args, a.set), a.python))


if __name__ == "__main__":
    main()
