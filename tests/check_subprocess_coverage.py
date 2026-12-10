"""Fail if the framework CLI's subprocess-only entry point was not measured."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
source = ROOT / "src/protection_eval/models/run_model.py"
lines = source.read_text().splitlines()
entry = next(i for i, line in enumerate(lines, 1) if line == 'if __name__ == "__main__":')
main_line = next(i for i in range(entry + 1, len(lines) + 1) if lines[i - 1].strip() == "main()")
data = json.loads(Path(sys.argv[1]).read_text())
covered = next((value for path, value in data["files"].items()
                if path.endswith("src/protection_eval/models/run_model.py")), None)
assert covered is not None, "model entry point is absent from the coverage report"
assert main_line in covered["executed_lines"], "CLI subprocess execution was not measured"
