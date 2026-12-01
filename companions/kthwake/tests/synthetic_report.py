"""A failed later workload must not replace a completed JSONL report."""
from pathlib import Path
import subprocess
import sys
import tempfile

runner = Path(__file__).resolve().parents[1] / "bench" / "run.py"
with tempfile.TemporaryDirectory() as directory:
    report = Path(directory) / "results.jsonl"
    previous = b'{"kind":"metadata"}\n{"previous":true}\n'
    report.write_bytes(previous)
    result = subprocess.run(
        [sys.executable, runner, "--sizes", "8", "--reps", "1", "--steps", "4",
         "--shapes", "duplicates", "unknown", "--out", report],
        capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "duplicates" in result.stdout and "unsupported shape" in result.stderr, result
    assert report.read_bytes() == previous
