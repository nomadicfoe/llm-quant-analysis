"""Step 10: the parity gate. CPU only, reads the committed CSVs, no model needed.

Prints a before/after table, writes results/parity_report.md, and exits 1 if a
required variant breaks a threshold in configs/*.yaml. CI runs this on every push.

  python scripts/10_gate.py                              # required list from the config
  python scripts/10_gate.py --require finetuned_int4     # show the gate failing
  python scripts/10_gate.py --strict                     # metrics missing from parity.csv fail
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.gate import run_gate  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=str(ROOT / "configs/qwen0.5b.yaml"))
ap.add_argument("--results", default=str(ROOT / "results"))
ap.add_argument("--require", nargs="*", default=None, help="override the required variants")
ap.add_argument("--strict", action="store_true", default=None)
args = ap.parse_args()

code, report, results = run_gate(args.config, args.results, args.require, args.strict)
print(report)
(Path(args.results) / "parity_report.md").write_text(report + "\n")
failed = [n for n, r in results.items() if not r["verdict"]["passed"]]
print(f"\nfailing variants: {', '.join(failed) if failed else 'none'}")
print("GATE: FAIL" if code else "GATE: PASS")
sys.exit(code)
