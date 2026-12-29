"""Run a driver replay command with only the --arm recordings that exist (a missing or empty recording is left out and noted)."""
import json
import shlex
import subprocess
import sys
from pathlib import Path


def usable(path: Path) -> bool:
    if not path.exists():
        return False
    data = json.loads(path.read_text())
    return not (isinstance(data, dict) and data.get("no_setting"))


def main(argv: list[str]) -> int:
    parts = shlex.split(" ".join(argv))
    out, skip = [], False
    for i, tok in enumerate(parts):
        if skip:
            skip = False
            continue
        if tok == "--arm" and i + 1 < len(parts) and "=" in parts[i + 1]:
            name, path = parts[i + 1].split("=", 1)
            skip = True
            if not usable(Path(path)):
                print(f"arm {name} left out: {path} missing or without a setting", flush=True)
                continue
            out += [tok, parts[i + 1]]
            continue
        out.append(tok)
    return subprocess.run(out).returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
