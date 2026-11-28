"""Reproduce the numerical experiments in Sections 5.1–5.3.

Run ``python run_experiments.py`` for all three, or specify one section,
for example ``python run_experiments.py 5.3``. Results are written to
``output/`` beside this file. Use the same Python interpreter for all steps.
"""

import argparse
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
SCRIPTS = {
    "5.1": ("plot_shared_routes.py",),
    "5.2": ("theorem.py", "plot_section52.py", "measure_table52.py"),
    "5.3": ("run_voltage.py",),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("section", nargs="?", choices=("all", *SCRIPTS), default="all")
    section = parser.parse_args().section
    sections = SCRIPTS if section == "all" else (section,)
    for number in sections:
        for script in SCRIPTS[number]:
            print(f"Section {number} | {script}", flush=True)
            subprocess.run([sys.executable, str(ROOT / script)], cwd=ROOT, check=True)
    print(f"Results: {ROOT / 'output'}", flush=True)


if __name__ == "__main__":
    main()
