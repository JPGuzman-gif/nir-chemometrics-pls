"""API tests for NIR PLS deployment."""

import json
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

MANIFEST_PATH = ROOT / "models" / "manifest.json"
SPEC_PATH = ROOT / "data" / "diesel_spec.csv"


def _ensure_manifest() -> None:
    if not MANIFEST_PATH.exists():
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "build_manifest",
            ROOT / "scripts" / "build_manifest.py",
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        manifest = mod.build_manifest(
            ROOT / "models",
            SPEC_PATH,
            ROOT / "data" / "diesel_prop.csv",
            ROOT / "reports" / "model_summary.csv",
        )
        MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


@unittest.skipUnless(MANIFEST_PATH.exists() or SPEC_PATH.exists(), "models/data not available")
class TestAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _ensure_manifest()
        os.environ["MODELS_DIR"] = str(ROOT / "models")

        from fastapi.testclient import TestClient
        from nir_pls.api import app
        from nir_pls.io import load_spectra

        cls._client_ctx = TestClient(app)
        cls.client = cls._client_ctx.__enter__()

        cls.sample_ids, cls.wavelengths, cls.X = load_spectra(SPEC_PATH)

    @classmethod
    def tearDownClass(cls):
        cls._client_ctx.__exit__(None, None, None)

    def test_health(self):
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["status"], "ok")
        self.assertIn("VISC", body["deployable_properties"])

    def test_list_models(self):
        r = self.client.get("/models")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(len(r.json()), 7)

    def test_wavelengths(self):
        r = self.client.get("/wavelengths")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["n_wavelengths"], 401)

    def test_predict_single(self):
        spectrum = self.X[0].tolist()
        r = self.client.post("/predict", json={"spectrum": spectrum})
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertIn("predictions", body)
        self.assertIn("applicability", body)
        self.assertNotIn("CN", body["predictions"])

    def test_predict_include_weak(self):
        spectrum = self.X[0].tolist()
        r = self.client.post("/predict", json={"spectrum": spectrum, "include_weak": True})
        self.assertEqual(r.status_code, 200)
        self.assertIn("CN", r.json()["predictions"])

    def test_predict_bad_length(self):
        r = self.client.post("/predict", json={"spectrum": [1.0, 2.0]})
        self.assertEqual(r.status_code, 422)

    def test_predict_batch(self):
        r = self.client.post(
            "/predict/batch",
            json={
                "spectra": [self.X[0].tolist(), self.X[1].tolist()],
                "sample_ids": ["s1", "s2"],
            },
        )
        self.assertEqual(r.status_code, 200)
        self.assertEqual(len(r.json()), 2)


if __name__ == "__main__":
    unittest.main()
