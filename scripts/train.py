"""Run the same pipeline as the Streamlit UI and emit measured JSON metrics."""
import argparse
import json
from pathlib import Path
import sys
from dataclasses import asdict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.loan_model import Config, notebook_config, read_dataset, train_model, evaluate, matrix, predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/loan_data.csv")
    parser.add_argument("--mode", choices=["research", "notebook"], default="research")
    args = parser.parse_args()
    config = Config() if args.mode == "research" else notebook_config()
    data = read_dataset(args.data)
    run = train_model(data, config)
    scored, _ = predict(run["X_test"].head(5), run)
    assert len(scored) == 5
    print(json.dumps({
        "config": asdict(config), "raw_rows": len(data), "retained_rows": len(run["df"]),
        "train_rows": len(run["X_train"]), "test_rows": len(run["X_test"]),
        "test_class_counts": run["y_test"].value_counts().sort_index().to_dict(),
        "metrics": evaluate(run), "training_majority_baseline": run["baseline"],
        "confusion_matrix": matrix(run).tolist(), "convergence_warnings": run["warnings"],
        "inference_smoke_rows": len(scored),
    }, indent=2))


if __name__ == "__main__":
    main()
