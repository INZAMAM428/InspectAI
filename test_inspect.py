import io
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient
from app import app, demo
from engine import sample, features, Model
from evaluate import evaluate


def upload(i, kind="normal"):
    buf = io.BytesIO()
    sample(i, kind)[0].save(buf, "PNG")
    return ("files", (str(i) + ".png", buf.getvalue(), "image/png"))


class InspectionTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_dashboard(self):
        self.assertIn("Visual inspection", self.client.get("/").text)
        self.assertEqual(self.client.get("/benchmark").json()["test"], 96)

    def test_examples(self):
        rows = self.client.get("/examples").json()
        self.assertEqual(len(rows), 6)
        self.assertTrue(rows[0]["review"])
        self.assertTrue(rows[0]["overlay"].startswith("data:image/png"))
        self.assertGreater(len(rows[0]["boxes"]), 0)
        self.assertTrue(any(not row["review"] for row in rows))

    def test_train_and_inspect(self):
        response = self.client.post("/train", files=[upload(i) for i in range(10)])
        m = response.json()
        self.assertEqual(m["training"] + m["calibration"], 10)
        r = self.client.post("/inspect", files=[upload(84), upload(85, "pit")],
                             data={"key": m["key"], "factor": 1.5}).json()
        self.assertEqual(len(r), 2)
        self.assertAlmostEqual(r[1]["threshold"], m["threshold"] * 1.5)
        self.assertTrue(r[1]["review"])

    def test_limits(self):
        self.assertEqual(self.client.post("/train", files=[upload(0)]).status_code, 400)
        self.assertEqual(self.client.post("/train", files=[upload(1)] * 6).status_code, 400)
        self.assertEqual(self.client.get("/examples?factor=10").status_code, 400)

    def test_invalid_image(self):
        r = self.client.post("/inspect", files={"files": ("bad.png", b"oops")})
        self.assertEqual(r.status_code, 400)

    def test_unknown_model(self):
        r = self.client.post("/inspect", files=[upload(4)], data={"key": "missing"})
        self.assertEqual(r.status_code, 404)

    def test_origin(self):
        r = self.client.post("/train", headers={"Origin": "https://other.invalid"})
        self.assertEqual(r.status_code, 403)

    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.npz"
            demo.save(path)
            x = features(sample(789)[0])
            self.assertAlmostEqual(Model.load(path).score(x)[0], demo.score(x)[0])

    def test_category(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for folder, count, kind in [("train/good", 9, "normal"), ("test/good", 3, "normal"), ("test/pit", 3, "pit")]:
                (root / folder).mkdir(parents=True)
                for n in range(count):
                    sample(100 * count + n, kind)[0].save(root / folder / f"{n}.png")
            report = evaluate(root)
            self.assertEqual(report["test"], 6)
            self.assertNotIn("patch_auroc", report)
