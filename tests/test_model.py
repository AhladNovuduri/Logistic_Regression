"""Synthetic contract tests; no synthetic metrics are claimed as real results."""
import io
import unittest
import numpy as np
import pandas as pd
import joblib
from src.loan_model import (
    Config, FEATURES, NUMERIC, TARGET, read_dataset, read_csv_frame,
    validate_dataset, train_model, notebook_config, evaluate, predict,
    coefficients, matrix, classification, subgroup_metrics, export_model,
)
from tests.fixtures import synthetic_data


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = synthetic_data()
        cls.run_ = train_model(cls.data)

    def test_schema_and_order(self):
        d = validate_dataset(self.data[self.data.columns[::-1]])
        self.assertEqual(list(d), FEATURES + [TARGET])
        self.assertEqual(d[TARGET].dtype.kind, "i")

    def test_validation_invalid(self):
        for col, value in [("person_income", 0), ("credit_score", np.inf),
                           ("loan_amnt", -1), ("person_education", " "),
                           ("person_gender", None), (TARGET, 2)]:
            with self.subTest(col=col):
                d = self.data.copy()
                d[col] = d[col].astype(object)
                d.loc[0, col] = value
                with self.assertRaises(ValueError):
                    validate_dataset(d)
        for d in [self.data.drop(columns="credit_score"), self.data.iloc[:0],
                  pd.concat([self.data, self.data.iloc[:1]]),
                  self.data.assign(loan_status=0)]:
            with self.assertRaises(ValueError):
                validate_dataset(d)

    def test_duplicate_csv_header(self):
        with self.assertRaises(ValueError):
            read_csv_frame(io.BytesIO(b"credit_score,credit_score\n1,2\n"))

    def test_read_csv_round_trip(self):
        data = read_dataset(io.BytesIO(self.data.to_csv(index=False).encode()))
        self.assertEqual(data.shape, self.data.shape)

    def test_filter_and_split(self):
        d = self.data.copy()
        d.loc[0, "person_age"] = 144
        r = train_model(d)
        self.assertEqual(len(r["df"]), len(d)-1)
        self.assertFalse(set(r["X_train"].index) & set(r["X_test"].index))
        self.assertNotIn("person_gender", r["features"])
        self.assertNotIn("person_age", r["features"])

    def test_preprocessor_is_fit_on_training_only(self):
        r = self.run_
        pre = r["pipeline"]["preprocessing"]
        cols = [f for f in r["features"] if f in NUMERIC]
        np.testing.assert_allclose(pre.named_transformers_["numeric"].mean_,
                                   r["X_train"][cols].mean().to_numpy())
        cat_cols = pre.transformers_[0][2]
        for col, observed in zip(cat_cols, pre.named_transformers_["categorical"].categories_):
            self.assertEqual(set(observed), set(r["X_train"][col]))

    def test_deterministic(self):
        r = train_model(self.data)
        self.assertEqual(list(r["X_test"].index), list(self.run_["X_test"].index))
        np.testing.assert_allclose(r["probability"], self.run_["probability"])

    def test_evaluation_and_baseline(self):
        r = self.run_
        scores = evaluate(r)
        self.assertEqual(matrix(r).sum(), len(r["y_test"]))
        self.assertEqual(evaluate(r, .3)["ROC-AUC"], evaluate(r, .7)["ROC-AUC"])
        self.assertEqual(classification(r).loc["0", "support"] +
                         classification(r).loc["1", "support"], len(r["y_test"]))
        self.assertEqual(r["baseline"]["ROC-AUC"], .5)
        self.assertTrue(0 <= scores["ROC-AUC"] <= 1)
        with self.assertRaises(ValueError):
            evaluate(r, 1.1)

    def test_reproduction_features(self):
        r = train_model(self.data, notebook_config())
        self.assertEqual(r["features"], FEATURES)
        self.assertFalse(r["config"].stratify)

    def test_predict_contract(self):
        r = self.run_
        x = r["X_test"].head(8)
        out, notes = predict(x[x.columns[::-1]].assign(unused="ignored"), r)
        np.testing.assert_allclose(out["probability_class_1"], r["probability"][:8])
        np.testing.assert_allclose(out["probability_class_0"]+out["probability_class_1"], 1)
        self.assertEqual(notes, predict(x, r)[1])
        self.assertFalse(predict(r['X_train'].head(3), r)[1])
        self.assertEqual(list(out.index), list(x.index))

    def test_prediction_validation(self):
        r = self.run_
        x = r["X_test"].head(1).copy()
        for bad in [x.drop(columns="credit_score"), x.assign(credit_score=np.nan),
                    x.assign(person_income=0), x.assign(loan_intent=""), x.iloc[:0]]:
            with self.assertRaises(ValueError):
                predict(bad, r)
        _, notes = predict(x.assign(loan_intent="UNSEEN_SYNTHETIC"), r)
        self.assertTrue(any("unseen" in n for n in notes))

    def test_export_round_trip_trusted_generated_model(self):
        r = self.run_
        # Only deserialize a model generated in this same test.
        bundle = joblib.load(io.BytesIO(export_model(r)))
        np.testing.assert_allclose(bundle["pipeline"].predict_proba(r["X_test"])[:, 1],
                                   r["probability"])

    def test_audit(self):
        r = self.run_
        self.assertEqual(subgroup_metrics(r, "person_gender")["n"].sum(), len(r["y_test"]))
        self.assertGreater(len(coefficients(r)), len(r["features"]))

    def test_malformed_config(self):
        with self.assertRaises(ValueError):
            train_model(self.data, Config(test_size=1))
        with self.assertRaises(ValueError):
            train_model(self.data, Config(max_age=1))


if __name__ == "__main__":
    unittest.main()
