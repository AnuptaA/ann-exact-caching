"""Table of the v03-graphbytes steps: commit -> p, cached vectors, entries, hit rate, recall and charged graph bytes per element.

  report.py ROOT [--out FILE]

ROOT holds one folder per step with a step.json. Prints which step first moves p (relative change above 5%)."""
import argparse
import json
from pathlib import Path

ORDER = ["e818dfe_0.6", "f4f0b7a_0.6", "0e4c782_0.6", "5b2daf6_0.6", "dfaef5a_0.6", "ca03df9_0.6", "head_0.6",
         "head_oldcore_0.6", "head_0.99"]
P_CHANGE = 0.05


def load(root):
    rows = {}
    for p in sorted(Path(root).glob("*/step.json")):
        rows[p.parent.name] = json.loads(p.read_text())
    return rows


def table(rows):
    head = "| step | code | core source | p | cached | entries | hit % | recall (labels) | recall (exact) | graph B/element |"
    lines = [head, "|" + "---|" * 10]
    for name in [n for n in ORDER if n in rows] + [n for n in rows if n not in ORDER]:
        r = rows[name]
        lines.append(f"| {name} | {r['code'][:7]} | {r['core_hash'][:8]}{'*' if r.get('oldcore') else ''} | {r['p']:.2f} | {r['cached']} | "
                     f"{r['entries']} | {r['hit'] * 100:.2f} | {r['recall_labels']:.4f} | {r['recall_exact']:.4f} | "
                     f"{r['graph_b_per_element']:.1f} |")
    return "\n".join(lines)


def p_changes(rows, tol=P_CHANGE):
    """Consecutive pairs of the 0.6 steps (in commit order) where p moves by more than tol, relative."""
    seq = [n for n in ORDER if n in rows and n.endswith("_0.6") and "oldcore" not in n]
    out = []
    for a, b in zip(seq, seq[1:]):
        pa, pb = rows[a]["p"], rows[b]["p"]
        if abs(pb - pa) > tol * max(pa, 1e-9):
            out.append((a, b, pa, pb))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out")
    a = ap.parse_args()
    rows = load(a.root)
    if not rows:
        raise SystemExit(f"no step.json under {a.root}")
    text = [table(rows), "", "* cachecore.cpp of another commit than the code (head code with the pre-36-byte core)."]
    moves = p_changes(rows)
    text.append("")
    text += [f"p changes between {x} and {y}: {px:.2f} -> {py:.2f}" for x, y, px, py in moves] or ["p does not change between steps"]
    old, new = rows.get("head_oldcore_0.6"), rows.get("head_0.6")
    if old and new:
        text.append(f"head code: p {new['p']:.2f} with its own core, {old['p']:.2f} with the pre-36-byte core")
    out = "\n".join(text) + "\n"
    print(out)
    if a.out:
        Path(a.out).write_text(out)


if __name__ == "__main__":
    main()
