"""Streamlit AppTest navigation, scoring, and failure-state checks (synthetic)."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from streamlit.testing.v1 import AppTest
from tests.fixtures import synthetic_data

ROOT = Path(__file__).resolve().parents[1]


class AppTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "synthetic.csv"
        synthetic_data().to_csv(self.path, index=False)
        self.env = patch.dict(os.environ, {"LOAN_DATA_PATH": str(self.path)})
        self.env.start()
        self.addCleanup(self.env.stop)

    def get_app(self):
        return AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()

    def test_workflow(self):
        app = self.get_app()
        self.assertFalse(app.exception)
        self.assertTrue(any("Credit Decision Classifier" in item.value for item in app.sidebar.markdown))
        for page in app.sidebar.radio[0].options:
            with self.subTest(page=page):
                app.sidebar.radio[0].set_value(page).run()
                self.assertFalse(app.exception)
                if page == "Scenario lab":
                    app.button[0].click().run()
                    self.assertFalse(app.exception)
                    self.assertEqual(len(app.metric), 3)
        app.sidebar.radio[0].set_value("Model training").run()
        app.radio[0].set_value("Reproduce source notebook").run()
        app.button[0].click().run()
        self.assertFalse(app.exception)
        app.sidebar.radio[0].set_value("Scenario lab").run()
        self.assertTrue(app.warning)
        self.assertFalse(app.exception)

    def test_missing_data(self):
        self.path.unlink()
        app = self.get_app()
        self.assertFalse(app.exception)
        self.assertIn("Dataset missing", app.error[0].value)

    def test_invalid_data(self):
        self.path.write_text("foo,bar\n1,2\n")
        app = self.get_app()
        self.assertFalse(app.exception)
        self.assertIn("Unable to load or train", app.error[0].value)

    def test_data_change_invalidates_trained_run(self):
        app = self.get_app()
        before = app.session_state["data_digest"]
        synthetic_data(260).to_csv(self.path, index=False)
        app.run()
        self.assertFalse(app.exception)
        self.assertNotEqual(before, app.session_state["data_digest"])
        self.assertEqual(len(app.session_state["run"]["df"]), 260)


    def test_batch_valid_and_invalid(self):
        app = self.get_app()
        app.sidebar.radio[0].set_value("Batch scoring").run()
        features = app.session_state["run"]["features"]
        csv_bytes = synthetic_data(4)[features].to_csv(index=False).encode()
        app.file_uploader[0].set_value(("synthetic.csv", csv_bytes, "text/csv")).run()
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, "4")
        app.file_uploader[0].set_value(("invalid.csv", b"foo,bar\n1,2\n", "text/csv")).run()
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertIn("Required columns missing", app.error[0].value)
