# Credit Decision Classifier — validation report

**Build date:** 2026-12-29 (Asia/Kolkata)  
**Status:** Local implementation and app checks pass; **not release-ready under all acceptance gates**. Full Jupyter kernel execution is blocked by the execution sandbox, remote CI has not run, and publication permissions/data rights require confirmation. The ZIP is suitable for local testing with the user's authorized CSV.

This is the original local-build validation snapshot. The repository has since been published and the [initial GitHub Actions run](https://github.com/AhladNovuduri/Logistic_Regression/actions/runs/52586012176) passed, including synthetic fresh-kernel execution. Original source filenames are preserved for provenance.

## Source intake

Original inputs unchanged; extracted selected reviewed source into a separate staging repository. The reusable kit archive itself was not attached; its supplied text templates were applied equivalently. No external repository writes.

| Upload | Bytes | SHA-256 |
|---|---:|---|
| Loan_Model_Studio.zip | 769841 | `6064f48d96ce14c0257b94fc6b72c9c6b089361f7a59810f3e07b1a8f8bf6023` |
| Logistic_Regressor(1).ipynb | 220695 | `fd31995b3a5ace6b8c03a1ba26db90bec85b89aefd9f2a45b322d22f0f856d20` |
| loan_data(1).csv | 3610978 | `67cca604cd71cbd605014f721d078d20d44d726d625945591450733535f9868a` |

The Studio ZIP's `data/loan_data.csv` is byte-identical to the separate CSV. Its internal notebook has a different SHA-256 (`004ce9564bdc667399a021e46393122364a9316f79101fa82de09805a5509821`); the separately uploaded notebook is used as the analytical source, as the latest explicitly supplied notebook. The app and original shared model were reviewed from the archive. No uploaded serialized models were present or loaded. Visible notebook outputs included aggregate metrics, Windows paths, embedded plots and a final ROC-AUC error; none of those outputs is included in the release.

## Engineering decisions and changes

- Retained the existing eight-page Streamlit UI and both logistic regression configurations rather than replace it with a new app. Moved model logic from `model.py` to `src/loan_model.py`; training CLI, app and notebook share this module.
- Replaced the original dtype inference and 2D target (which produced a conversion warning) with explicit feature definitions and a one-dimensional binary target. Preserved the age ≤ 80 rule, seed 42, original 60/40 split and all-feature unstratified reproduction mode. Default research mode retains the Studio's 11-feature stratified model excluding age and gender.
- Corrected hard-label ROC-AUC and the two-column probability error; compute probability-based ROC-AUC using encoded class 1. Added a training-only majority classifier benchmark; holdout metrics are not used to fit the model.
- Validated schema, malformed/blank/nonfinite and invalid-domain values, duplicate CSV headers, duplicate training feature vectors and cross-split identical model features. No imputation or undisclosed row removal. Unexpected categories and out-of-range values are flagged for inference, with column order enforced.
- Content-based data cache; retrains on exact CSV byte changes. Explicit missing/invalid-data states; batch input validation and scenario minimum values aligned with the pipeline. Default session values follow active configuration.
- Rewrote analytical notebook with no saved outputs. Original raw files, model binaries and private staging are excluded from the curated ZIP; users must supply their licensed local CSV. No fabricated screenshots or CI badges.
- Configured least-privilege GitHub Actions, pinned direct/dev dependencies and captured full clean-install constraints, and replaced original data-dependent tests with tests using deterministic synthetic fixtures. Measured actual dataset checks separately.

## Actual measured model results

Python 3.12.16 on Linux x86_64; pandas 2.2.3, numpy 2.3.5, scikit-learn 1.8.0, scipy 1.17.0, Streamlit 1.69.0, Altair 6.4.0, joblib 1.5.3, matplotlib 3.10.8, nbclient 0.11.0, nbformat 5.11.1 and ipykernel 7.4.0. See `constraints-tested.txt` for transitive versions. The tests used single-thread BLAS/OMP for predictable runtimes.

Reviews found 45,000 rows, 14 columns, no missing cells, no duplicate rows or feature vectors, 35,000 class 0 and 10,000 class 1. Excluding 9 age > 80 rows gives 44,991; both modes use 26,994 train and 17,997 holdout rows.

| Held-out metric, threshold .50 | Default research | Notebook reproduction |
|---|---:|---:|
| Accuracy | 0.896038 | 0.897427 |
| Balanced accuracy | 0.841029 | 0.843205 |
| Precision, class 1 | 0.779616 | 0.787507 |
| Recall, class 1 | 0.742000 | 0.744686 |
| F1, class 1 | 0.760343 | 0.765498 |
| ROC-AUC | 0.953995 | 0.955517 |
| Average precision | 0.854298 | 0.860616 |
| Brier score | 0.071801 | 0.071112 |
| Majority baseline accuracy | 0.777741 | 0.775185 |
| Majority baseline ROC-AUC | 0.500000 | 0.500000 |
| Test class 0 / 1 counts | 13,997 / 4,000 | 13,951 / 4,046 |
| Confusion matrix (actual rows, predicted columns) | [[13158, 839], [1032, 2968]] | [[13138, 813], [1033, 3013]] |

The reproduction confusion matrix exactly matches the source notebook output; its reported hard-label ROC-AUC of 0.8432 was actually equivalent to balanced accuracy for this binary prediction. No convergence warnings; five CLI inference rows scored per mode. Synthetic fixture metrics are not included as dataset performance.

## QA results

| Gate | Actual command or method (repo root) | Result | Evidence |
|---|---|---|---|
| Intake/identity | sha256sum on original uploads; ZIP inventory and member hashes | PASS | Hashes above; duplicate CSV byte identity verified |
| Static syntax and notebook hygiene | `python scripts/quality.py` | PASS | Curated Python compiled, notebook cells parsed; no outputs retained; required files checked |
| Clean install | New isolated venv, `python -m pip install -r requirements-dev.txt`; freeze to constraints; `python -m pip install --dry-run -r requirements-dev.txt -c constraints-tested.txt` | PASS | Resolved and installed successfully; constraints dry run successful |
| Dependency health | `python -m pip check` | PASS | No broken requirements found |
| Automated model/UI tests | `python -m unittest discover -s tests -v` | PASS | 19 tests, 0 failures/errors/skips, 25.705s in clean env; 14 model, 5 app tests. All synthetic fixtures |
| Real data training/inference | `python scripts/train.py` and `python scripts/train.py --mode notebook` | PASS | Both configurations trained, metrics above, prediction output verified, no convergence warnings |
| Split, leakage and reproducibility | Actual data: repeat default run, compare indices and probabilities, compare fitted scaler means/categories to training data, compare shuffled-column inference output | PASS | All assertions succeeded; no overlap or duplicate model feature vectors crossing split. Conceptual/time leakage still unverified |
| Streamlit smoke, synthetic | AppTest all eight pages, scenario button, batch valid/invalid upload, notebook-mode block, missing/invalid dataset, changed-data cache | PASS | Included in 19 tests |
| Streamlit smoke, real data | AppTest from `app.py` with local CSV; navigate all eight pages and submit scenario | PASS | 45,000 raw records shown, all eight pages and scenario scoring passed; no app exceptions |
| Notebook syntax/schema | AST static check and nbformat validation | PASS | Output-free source valid |
| Notebook cells, real/synthetic | `python scripts/execute_notebook.py --plain-python`; same with `--synthetic` | PASS | All four code cells on each dataset completed in fresh Python processes; charts generated via noninteractive backend |
| Fresh Jupyter kernel | `python scripts/execute_notebook.py` (TCP and IPC attempted) | BLOCKED | Kernel messaging socket creation denied by sandbox (operation not permitted). Fresh-process alternative passed; not equivalent to a kernel test. CI still runs the true kernel command |
| Browser/visual and hosted deployment | No browser renderer or deployment used | NOT RUN | AppTest validates functionality, not pixel-level appearance |
| Secret/privacy review | Basic scanner and curated archive member inspection; notebook output removal; raw CSV and original staging excluded | PASS (limited) | No identified credential patterns or private raw files in release; regex scan not proof of security |
| Data/code license and provenance | Inspect supplied README, source files, CSV | BLOCKED | No license, authoritative data source or semantic label mapping provided |
| Remote CI | CI workflow included; no remote writes | NOT RUN | No remote Actions results; no passing badge claimed |
| Publication approval | User authorized local build only | BLOCKED | Need destination repo, branch, visibility, explicit publication permission and rights confirmation |

## Remaining risks and verification

- Data collection, currency, event timing, label meaning, consent, feature availability and licensing are undocumented. Income/loan ratios and prior defaults are not guaranteed to be available before the outcome. Statistical split checks cannot prove absence of semantic leakage.
- Default age/gender exclusion is not a fairness guarantee. Model scores are not real-world default probabilities or a lending decision. Subgroup metrics are retrospective. Do not supply actual confidential applications.
- A held-out threshold sweep is exploratory; threshold tuning should use a separate validation set. No external/temporal validation, calibrated deployment claim, security penetration testing or independent fairness assessment.
- Full notebook execution should be repeated locally or in GitHub Actions. No hosted browser visual inspection was performed. No public deployment or GitHub publication occurred.
- Local reproduction depends on obtaining the authorized CSV and a compatible Python 3.12 environment.

## Proposed GitHub release (pending approval)

- Project title: `Credit Decision Classifier`; published repository: `AhladNovuduri/Logistic_Regression`.
- Description: Reproducible logistic regression research workbench with Streamlit exploration, evaluation, interpretation and experimental scoring.
- Topics: `machine-learning`, `logistic-regression`, `streamlit`, `scikit-learn`, `data-science`, `classification`, `model-evaluation`.
- Recommended visibility: **private** until rights and use restrictions are resolved.
- Suggested meaningful commits: “Refactor shared loan classification pipeline and preserve Streamlit workbench”; “Add reproducible notebook, data contract and synthetic QA”; “Document held-out results and configure least-privilege CI”.
- For an existing remote, use a new branch (e.g. `build/credit-decision-classifier`) and PR after user confirmation; never force-push or overwrite. Confirm owner/repo, intended branch, visibility, publication authorization, data/asset and code licenses. Verify CI on the remote before a release.

## References

User-provided input files plus [scikit-learn common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html), [ROC-AUC](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html), [Streamlit AppTest](https://docs.streamlit.io/develop/concepts/app-testing), [Python unittest](https://docs.python.org/3/library/unittest.html), and [GitHub Actions](https://docs.github.com/en/actions).

Local build completed with explicitly documented blocked gates; there is no claim of zero defects or release readiness.
