"""python scripts/rounds/run.py <round> <dataset>: run that round's jobs for one dataset (see common.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import common

if __name__ == "__main__":
    sys.exit(common.main(sys.argv[1], sys.argv[2]))
