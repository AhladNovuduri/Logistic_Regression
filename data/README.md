# Local dataset

Copy your own authorized `loan_data(1).csv` (or the identical `loan_data.csv` from the supplied Studio archive) to `data/loan_data.csv`. It is intentionally excluded from Git and the release ZIP. Do not upload confidential records.

Alternatively set `LOAN_DATA_PATH` to an authorized local CSV for the application and notebook, or pass `--data /path/to/loan_data.csv` to the CLI.

## Schema

| Field | Type / unit |
|---|---|
| person_age | Numeric, years (inferred); age > 80 excluded by default |
| person_gender | Categorical; excluded by default |
| person_education | Categorical |
| person_income | Positive numeric, annual income; currency unspecified |
| person_emp_exp | Nonnegative numeric; years inferred |
| person_home_ownership | Categorical |
| loan_amnt | Positive numeric; currency unspecified |
| loan_intent | Categorical |
| loan_int_rate | Nonnegative numeric, percentage points (inferred) |
| loan_percent_income | Nonnegative numeric, ratio (0.10 = 10%) |
| cb_person_cred_hist_length | Nonnegative numeric; years inferred |
| credit_score | Nonnegative numeric; scoring scale not documented |
| previous_loan_defaults_on_file | Categorical |
| loan_status | Binary integer label: 0 or 1; meaning unknown |

Verified on supplied data: 45,000 rows, 14 columns, no missing cells, no exact duplicate rows or feature vectors, 35,000 class 0 and 10,000 class 1. The notebook's age ≤ 80 filter retains 44,991 (34,991 class 0, 10,000 class 1). Age values as high as 144 occur before filtering. No data repair or imputation is performed. Numeric missing, nonfinite or negative values, nonpositive age/income/amount, blank categories, duplicate header names, duplicate training feature vectors, and malformed targets are rejected. Extra fields are ignored; unseen inference categories and out-of-range numeric inputs are flagged.

The age cutoff matches the source; it is an analytical choice, not an underwriting rule. Units are inferred from feature names where noted; no authoritative data source, license, class semantics, timing, or currency was supplied. Preserve original bytes and do not redistribute until permission is verified.
