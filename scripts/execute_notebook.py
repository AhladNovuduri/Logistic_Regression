"""Execute the checked-in analysis in a fresh Python kernel; never overwrite it."""
import argparse
from pathlib import Path
import os
import sys
import subprocess
import tempfile
import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true", help="Use a synthetic fixture (CI).")
    parser.add_argument("--plain-python", action="store_true", help="Execute cells in a fresh Python process without Jupyter transport (not a kernel test).")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        if args.synthetic:
            from tests.fixtures import synthetic_data
            path = Path(tmp) / "synthetic.csv"
            synthetic_data().to_csv(path, index=False)
            os.environ["LOAN_DATA_PATH"] = str(path)
        nb = nbformat.read(ROOT / "notebooks/logistic_regression.ipynb", as_version=4)
        nbformat.validate(nb)
        if args.plain_python:
            # The curated notebook has no special magics. Execute each cell in
            # shared scope but a fresh Python process; no messaging sockets.
            script = Path(tmp) / "cells.py"
            code = ["from IPython.display import display", "import matplotlib",
                    "matplotlib.use('Agg')"]
            for i, cell in enumerate(nb.cells):
                if cell.cell_type == "code":
                    code.append(f"exec(compile({cell.source!r}, 'notebook-cell-{i}', 'exec'))")
            script.write_text("\n".join(code), encoding="utf-8")
            subprocess.run([sys.executable, str(script)], cwd=ROOT, check=True)
        else:
            NotebookClient(nb, timeout=180, kernel_name="python3",
                           resources={"metadata": {"path": str(ROOT)}}).execute()
        mode = "plain Python process (not Jupyter kernel)" if args.plain_python else "fresh Jupyter kernel"
        print(f"Executed {sum(c.cell_type == 'code' for c in nb.cells)} code cells successfully "
              f"({'synthetic' if args.synthetic else 'local data'}, {mode}); source notebook remains output-free.")


if __name__ == "__main__":
    main()
