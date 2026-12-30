# Credit Decision Classifier

A reproducible **logistic regression classification workbench** for exploring loan-related tabular data, fitting a preprocessing/model pipeline, evaluating held-out predictions, and experimenting with anonymous feature vectors.

This is a **portfolio research project**, not a loan-approval tool. The supplied data does not establish what encoded classes 0 and 1 mean; outputs are model scores, not approval, default risk or recommendations. Do not use for real lending decisions.

## Quick start

Use Python 3.12. From the extracted repository root:

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell instead: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -c constraints-tested.txt
```

**Data:** Copy your authorized original `loan_data(1).csv` into `data/loan_data.csv` (the CSV inside your original Studio ZIP is identical). The release contains no raw records, fitted models or original notebook outputs. See [data/README.md](data/README.md) for schema and access instructions.

```bash
python scripts/train.py
python scripts/train.py --mode notebook
python -m streamlit run app.py
```

Open <http://localhost:8501>. Alternatively, use `--data PATH` for the CLI or set the `LOAN_DATA_PATH` environment variable for the app/notebook. Training is local and requires no service credentials. Do not upload confidential application records.

## Workbench

| View | Purpose |
|---|---|
| Overview | Dataset profile, class distribution and held-out metrics |
| Data explorer | Distributions, relationships, quality review and filtered export |
| Model training | Configurable split, regularization, feature inclusion and notebook reproduction |
| Evaluation | Confusion matrix, ranking, calibration and exploratory threshold trade-offs |
| Model interpretation | Coefficients, retrospective demographic subgroup diagnostics |
| Scenario lab | Anonymous single-vector scoring with warnings |
| Batch scoring | Local CSV scoring, schema validation and prediction export |
| Exports & guide | Pipeline bundle and evaluation artifacts |

The model is trained once per session and refitted when the authorized data bytes change or the user retrains. Scoring and binary model export are disabled in age/gender-inclusive mode. Downloaded joblib bundles may execute code when loaded; load only artifacts you trust using matching dependencies. Do not commit them.

## Methodology

```mermaid
flowchart LR
 A[Authorized CSV] --> B[Validate schema and age filter]
 B --> C[60/40 split]
 C --> D[Training rows]
 C --> E[Held-out rows]
 D --> F[Fit one-hot encoding and scaling]
 F --> G[Fit logistic regression]
 E --> H[Transform and predict with fitted pipeline]
 G --> H
 H --> I[Metrics and diagnostics]
```

13 candidate features, one encoded binary target. Numerical fields are standardized; categorical fields are one-hot encoded (unknown levels ignored with a warning during scoring). Transformers and classifier are fitted on training rows only. Both modes use seed 42, L2 regularization and C=1. The default research model uses stratification, excludes age and gender, and allows 1,000 solver iterations. The notebook reproduction uses all 13 features, the original unstratified 60/40 split, and 100 iterations. The majority baseline is trained on the training labels only.

The input validation preserves the notebook's age cutoff, rejects malformed or duplicate feature vectors, and checks for identical model feature vectors crossing the train/test boundary. Inference aligns columns by name, uses the fitted preprocessing pipeline and warns about unseen categories and out-of-training-range values.

## Verified held-out performance

Measured locally on the user-provided 45,000-row CSV (44,991 retained). Both modes train on 26,994 rows and evaluate 17,997 held-out rows at threshold 0.50.

| Metric | Default research model | Notebook reproduction |
|---|---:|---:|
| Accuracy | 89.60% | 89.74% |
| Training-majority accuracy | 77.77% | 77.52% |
| Balanced accuracy | 84.10% | 84.32% |
| Precision (class 1) | 77.96% | 78.75% |
| Recall (class 1) | 74.20% | 74.47% |
| F1 (class 1) | 0.7603 | 0.7655 |
| ROC-AUC (probabilities) | 0.9540 | 0.9555 |
| Average precision | 0.8543 | 0.8606 |
| Brier score (lower is better) | 0.0718 | 0.0711 |

Default confusion matrix (rows actual 0/1, columns predicted 0/1): `[[13158, 839], [1032, 2968]]`. Notebook reproduction: `[[13138, 813], [1033, 3013]]`, exactly matching the supplied notebook output.

The original notebook calculated ROC-AUC on hard labels (0.8432) and later failed when passing both probability columns. Here ROC-AUC uses class-1 probabilities. The two modes have different splits and features; do not interpret differences as a controlled ablation or evidence of fairness. No solver convergence warnings in either measured run.

## Development and validation

```bash
python -m pip install -r requirements-dev.txt -c constraints-tested.txt
python -m pip check
python scripts/quality.py
python -m unittest discover -s tests -v
python scripts/execute_notebook.py --synthetic
# With your authorized CSV in place:
python scripts/execute_notebook.py
```

The checked-in notebook is output-free and shares the production preprocessing/model code. The default notebook command uses a fresh kernel without modifying the saved source; where messaging sockets are unavailable, append `--plain-python` to execute the pure-Python cells in a fresh process (not a Jupyter kernel test). CI tests use deterministic **synthetic fixtures** and do not require redistribution of the dataset. Real-data performance is documented separately above. See [VALIDATION.md](VALIDATION.md) for actual QA and remaining publication gates.

## Repository layout

```text
Logistic_Regression/
├── app.py                       # Streamlit workbench
├── src/loan_model.py             # Shared validation, training, inference, evaluation
├── notebooks/logistic_regression.ipynb
├── data/README.md                # Local CSV instructions and schema
├── scripts/                      # CLI training, static gate, notebook runner
├── tests/                        # Synthetic model and app checks
├── .github/workflows/ci.yml
├── requirements.txt
├── requirements-dev.txt
├── constraints-tested.txt
├── README.md
└── VALIDATION.md
```

## Limitations and data rights

Provenance, dataset license, label definition, currency, data collection and temporal ordering are unknown. Predictive availability of interest rate and prior default fields is not established; potential leakage, selection bias and proxy effects require further investigation. There is no external validation or fairness determination. Threshold exploration uses held-out scores for illustration; selecting a production threshold requires a separate validation set. The project's own code license is also unspecified; no license has been assumed.

## Sources and technical references

- Supplied `Loan_Model_Studio.zip`, `loan_data(1).csv`, and `Logistic_Regressor(1).ipynb`; see the validation report for SHA-256 provenance.
- [scikit-learn: common pitfalls and data leakage](https://scikit-learn.org/stable/common_pitfalls.html)
- [scikit-learn: ROC-AUC](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html)
- [Streamlit: application testing](https://docs.streamlit.io/develop/concepts/app-testing)
- [Python: unittest](https://docs.python.org/3/library/unittest.html)
- [GitHub Actions](https://docs.github.com/en/actions)
