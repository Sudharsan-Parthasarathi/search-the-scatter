"""
End-to-end audit regression test suite for ZeroText backend & API endpoints.
Tests security guards, error handling, input validation, edge cases, and core pipelines.
"""
import base64
import sys
import threading
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import faiss
import numpy as np
from fastapi.testclient import TestClient

import pipeline
import server


class TestAuditFixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(server.app)

    def test_01_benchmark_endpoint_returns_report(self):
        res = self.client.get("/api/benchmark")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        # Previously silently returned {"status": "not_run"} due to missing import json
        self.assertNotEqual(data.get("status"), "not_run", "Benchmark endpoint should load BENCHMARK_REPORT.json")
        self.assertIn("faiss_scaling", data)

    def test_02_status_vocabulary_sketches_and_images_endpoints(self):
        for endpoint in ("/", "/api/status", "/api/index/status", "/api/images", "/api/vocabulary", "/api/sketches"):
            res = self.client.get(endpoint)
            self.assertEqual(res.status_code, 200, f"GET {endpoint} failed with {res.status_code}")

        images_data = self.client.get("/api/images").json()
        self.assertIsInstance(images_data, list)
        self.assertGreater(len(images_data), 0)

        first_name = images_data[0]["filename"]
        img_res = self.client.get(f"/api/image/{first_name}")
        self.assertEqual(img_res.status_code, 200)
        self.assertTrue(img_res.headers.get("content-type", "").startswith("image/"))

    def test_03_path_traversal_and_missing_file_guards(self):
        for bad_path in (
            "/api/image/..%2Fpipeline.py",
            "/api/image/%2e%2e%5cserver.py",
            "/api/image/nonexistent_99999.png",
            "/api/sketches/..%2Fpipeline.py",
            "/api/sketches/missing_sketch_999.png",
        ):
            res = self.client.get(bad_path)
            self.assertIn(res.status_code, (400, 404), f"Unexpected status {res.status_code} for {bad_path}")

    def test_04_color_search_validation_and_success(self):
        bad = self.client.post("/api/search/color", json={"hex": "not-a-hex-color", "top_k": 5})
        self.assertEqual(bad.status_code, 400)

        good = self.client.post("/api/search/color", json={"hex": "#38bdf8", "top_k": 5})
        self.assertEqual(good.status_code, 200)
        self.assertIn("results", good.json())

    def test_05_hybrid_search_partial_weights_and_top_k_clamping(self):
        res = self.client.post(
            "/api/search/hybrid",
            json={
                "query": "rocket",
                "clip_weight": 0.7,
                "ocr_weight": None,
                "colour_weight": None,
                "auto_weights": False,
                "top_k": 9999,
            },
        )
        self.assertEqual(res.status_code, 200)
        payload = res.json()
        self.assertIn("results", payload)
        self.assertIn("recommendation", payload)
        self.assertLessEqual(len(payload["results"]), 200)

    def test_06_upload_and_directory_validation(self):
        b64_evil = base64.b64encode(b"print('pwned')").decode("ascii")
        bad_ext = self.client.post(
            "/api/index/upload",
            json={"files": [{"filename": "evil.py", "data": f"data:text/plain;base64,{b64_evil}"}]},
        )
        self.assertEqual(bad_ext.status_code, 400)

        b64_fake_png = base64.b64encode(b"this is not an image").decode("ascii")
        corrupt_png = self.client.post(
            "/api/index/upload",
            json={"files": [{"filename": "fake.png", "data": f"data:image/png;base64,{b64_fake_png}"}]},
        )
        self.assertEqual(corrupt_png.status_code, 400)

        empty_dir = self.client.post("/api/index/directory", json={"directory_path": "   ", "recursive": True})
        self.assertEqual(empty_dir.status_code, 400)

        missing_dir = self.client.post(
            "/api/index/directory",
            json={"directory_path": str(ROOT_DIR / "__nonexistent_dir_12345__"), "recursive": True},
        )
        self.assertIn(missing_dir.status_code, (400, 404))

    def test_07_sketch_endpoint_rejects_corrupt_base64(self):
        res = self.client.post(
            "/api/search/sketch",
            json={"sketch_data": "data:image/png;base64,!!!not_base64!!!", "top_k": 5},
        )
        self.assertEqual(res.status_code, 400)

    def test_08_hex_to_rgb_and_small_dataset_clustering_edge_cases(self):
        self.assertEqual(pipeline.hex_to_rgb("#fff"), (255, 255, 255))
        self.assertEqual(pipeline.hex_to_rgb("00F5D4"), (0, 245, 212))
        with self.assertRaises(ValueError):
            pipeline.hex_to_rgb("invalid")
        with self.assertRaises(ValueError):
            pipeline.hex_to_rgb("#12345")

        # Test isolated synthetic engine with 3 images (previously crashed UMAP spectral init)
        eng = pipeline.ZeroTextEngine.__new__(pipeline.ZeroTextEngine)
        eng._lock = threading.RLock()
        eng.log_callback = None
        eng.indexing_state = {"status": "idle", "progress": 0, "total": 0, "current_file": "", "logs": []}
        eng._smart_vocab_cache = None
        eng._smart_vocab_dirty = True
        eng.reducer_2d = None
        eng.reducer_3d = None
        eng.ocr_lookup = {}
        eng.colour_lookup = {}
        eng.cluster_lookup = {}
        eng.index = faiss.IndexFlatIP(pipeline.DIMENSIONS)
        rng = np.random.default_rng(42)
        vecs = rng.normal(size=(3, pipeline.DIMENSIONS)).astype("float32")
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        eng.index.add(vecs)
        eng.metadata = [
            {"id": i, "filename": f"img_{i}.png", "path": str(ROOT_DIR / "data" / "sample_images" / f"img_{i}.png")}
            for i in range(3)
        ]

        # Stub out _save_data on this synthetic instance so production JSON/FAISS files are untouched
        eng._save_data = lambda: None
        clusters = eng.run_clustering()
        self.assertEqual(len(clusters), 3)
        self.assertEqual(len(eng.cluster_lookup), 3)
        for c in clusters:
            for key in ("x", "y", "z", "x3d", "y3d", "z3d"):
                self.assertIn(key, c)
                self.assertIsInstance(c[key], float)


if __name__ == "__main__":
    unittest.main(verbosity=2)
