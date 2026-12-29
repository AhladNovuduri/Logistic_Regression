"""Deterministic synthetic data for implementation tests only."""
import numpy as np
import pandas as pd
from src.loan_model import FEATURES, TARGET


def synthetic_data(n=240):
    rng = np.random.default_rng(819)
    income = rng.integers(25000, 120000, n)
    amount = rng.integers(1000, 25000, n)
    defaults = rng.choice(["Yes", "No"], n)
    score = rng.integers(450, 830, n)
    df = pd.DataFrame({
        "person_age": rng.integers(20, 65, n),
        "person_gender": rng.choice(["female", "male"], n),
        "person_education": rng.choice(["Bachelor", "Master", "High School"], n),
        "person_income": income,
        "person_emp_exp": rng.integers(0, 18, n),
        "person_home_ownership": rng.choice(["OWN", "RENT", "MORTGAGE"], n),
        "loan_amnt": amount,
        "loan_intent": rng.choice(["PERSONAL", "EDUCATION", "MEDICAL"], n),
        "loan_int_rate": rng.uniform(6, 18, n).round(2),
        "loan_percent_income": (amount / income).round(2),
        "cb_person_cred_hist_length": rng.integers(2, 15, n),
        "credit_score": score,
        "previous_loan_defaults_on_file": defaults,
        TARGET: ((score > 650) & (defaults == "No")).astype(int),
    })
    return df[FEATURES + [TARGET]]
