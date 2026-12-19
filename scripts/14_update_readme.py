"""Step 14: paste results/parity_report.md into README.md between the AUTO markers.
Run after 10_gate.py. Safe to rerun: only the text between the markers changes."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BEGIN, END = "<!-- BEGIN AUTO: gate-report -->", "<!-- END AUTO: gate-report -->"

readme = (ROOT / "README.md").read_text()
report = (ROOT / "results" / "parity_report.md").read_text().strip()
if BEGIN not in readme or END not in readme:
    sys.exit("README.md has no AUTO markers for the gate report.")
head, rest = readme.split(BEGIN, 1)
_, tail = rest.split(END, 1)
(ROOT / "README.md").write_text(f"{head}{BEGIN}\n{report}\n{END}{tail}")
print("README.md updated from results/parity_report.md")
