import unittest
from pathlib import Path

import numpy as np

from context_review import review_batch
from detector import analyze


class ContextReviewTests(unittest.TestCase):
    def setUp(self):
        folder = Path(__file__).with_name("examples_client_server")
        self.files = [dict(name=p.name, text=p.read_text()) for p in sorted(folder.glob("*.txt"))]

    @staticmethod
    def encode(texts):
        # Fixed vectors isolate aggregation, exclusions and evidence selection from model changes.
        return np.array([[0., 1.] if "laundry" in t.lower() else [1., 0.] for t in texts]), "fixture", 0.8

    def test_class_background_and_reference(self):
        batch = analyze(self.files)
        scores = [p["score"] for p in batch["pairs"]]
        report = review_batch(batch, encoder=self.encode)
        self.assertEqual(set(report["pairs"]), {(4, 5)})
        self.assertEqual(report["common_docs"], {0, 1, 2, 3})
        self.assertIn("47", report["pairs"][4, 5][0][3])
        taught = review_batch(batch, self.files[4]["text"], self.encode)
        self.assertFalse(taught["pairs"])
        self.assertEqual(taught["reference_docs"], {4, 5})
        self.assertEqual(scores, [p["score"] for p in batch["pairs"]])

    def test_excluded_prompt_and_small_batch(self):
        batch = analyze(self.files[:2])
        self.assertFalse(review_batch(batch, encoder=self.encode)["checked"])
        prompt = "Our mandatory hostel laundry case uses ticket 47 and a timeout."
        files = [dict(name=f["name"], text=prompt + " " + f["text"]) for f in self.files[:2]]
        result = review_batch(analyze(files, prompt), self.files[0]["text"], self.encode)
        self.assertTrue(result["checked"])
        self.assertFalse(result["pairs"])
        self.assertEqual(result["reference_docs"], {0, 1})

    def test_single_student_repetitions_do_not_count_as_class_consensus(self):
        self.files[4]["text"] = " ".join([self.files[4]["text"].strip()] * 3)
        result = review_batch(analyze(self.files), encoder=self.encode)
        self.assertNotIn(4, result["common_docs"])
