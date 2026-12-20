"""проверка подготовки данных и калибровки без загрузки и обучения нейросетей."""

import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
for directory in ("analysis", "scripts", "training"):
    sys.path.insert(0, str(BASE_DIR / directory))

from data_io import load_records
from learned_analyze import character_scores, predicted_spans, span_metrics
from local_writer import Excerpts
from model_utils import SimilarImages, calculate_metrics, calibrate
from prepare_training_data import text_records


class TrainingPipelineTests(unittest.TestCase):
    def test_fusion_schema(self):
        from fusion_analyze import BLOCKS, FEATURES, feature_names, model_blocks, vector
        self.assertEqual(model_blocks(list(FEATURES)), BLOCKS)
        blocks = ("spans", "paragraphs")
        self.assertEqual(model_blocks(feature_names(blocks)), blocks)
        self.assertEqual(vector({"spans": 0.0, "paragraphs": None}, blocks), [0., 1, .5, 0])
        with self.assertRaises(ValueError):
            model_blocks(["paragraphs"])
        with self.assertRaises(ValueError):
            model_blocks(feature_names(("unknown",)))

    def test_character_smoothing(self):
        from learned_analyze import smooth_scores
        scores = [2., None, 4., None, None, None]
        self.assertEqual(smooth_scores(scores, 0), scores)
        self.assertEqual(smooth_scores(scores, 1), [2., 3., 4., 4., None, None])

    def test_mail_profile(self):
        from unittest.mock import patch
        from mail_specialist import predict
        mail = b"Subject: subject\r\n\r\nThis is the original body of the message."
        profile = {"thresholds": {"en": .7, "ru": .4}}
        result = dict(status="ok", ai_index=.6, threshold=.5, verdict="AI-Edited")
        with patch("mail_specialist.language", return_value="en"), patch("mail_specialist.analyze_text", return_value=result):
            self.assertEqual(predict(mail, None, profile)["verdict"], "Human-Written")
            html = b"Content-Type: text/html\r\n\r\n<p>Mail</p>"
            self.assertEqual(predict(html, None, profile)["status"], "out_of_scope")
        with patch("mail_specialist.language", return_value="ru"), patch("mail_specialist.analyze_text", return_value=result):
            self.assertEqual(predict(mail, None, profile)["verdict"], "AI-Edited")

    def test_combined_policy(self):
        from mail_policy import combine
        policy = dict(thresholds={"en": .6}, mixed_text_floor=.8, image_threshold=.55, html_threshold=.75)
        signals = dict(lang="en", long_html=False, spans=.6, image_net=None, html_local=None)
        result = combine(signals, policy)
        self.assertAlmostEqual(result["ai_index"], .5)
        self.assertEqual(result["verdict"], "AI-Edited")
        self.assertIsNone(combine(dict(signals, lang="de"), policy))
        self.assertIsNone(combine(dict(signals, spans=None), policy))
        self.assertEqual(combine(dict(signals, image_net=.2), policy)["verdict"], "Human-Written")
        self.assertEqual(combine(dict(signals, image_net=.8), policy)["leading_signal"], "image_net")
        rich = combine(dict(signals, spans=.95, long_html=True, html_local=.1), policy)
        self.assertEqual(rich["used_blocks"], ["html_local"])
        self.assertEqual(rich["verdict"], "Human-Written")

    def test_merge_regions(self):
        from mail_policy import merge_regions
        text = "one two"
        source = [dict(start=0,end=3,ai_index=.5),dict(start=4,end=7,ai_index=.8)]
        self.assertEqual(merge_regions(text,source,1,6),[dict(start=0,end=7,ai_index=.8,text=text)])
        self.assertEqual(source[0]["end"], 3)
        self.assertEqual(merge_regions(text,source,0,4), [])

    def test_calibration(self):
        rng = random.Random(42)
        logits = [rng.uniform(-2, 0) for _ in range(30)] + [rng.uniform(0, 2) for _ in range(30)]
        labels = [0] * 30 + [1] * 30
        weights = [rng.uniform(.2, 3) for _ in labels]
        result = calibrate(logits, labels, weights)
        from text_analyze import sigmoid
        probabilities = [sigmoid(result["weight"] * score + result["bias"]) for score in logits]
        candidates = [calculate_metrics(probabilities, labels, weights, value)
                      for value in {0., .5, 1., *probabilities}]
        expected = max(row["f1"] for row in candidates if row["fpr"] <= .2 + 1e-12)
        metrics = calculate_metrics(probabilities, labels, weights, result["threshold"])
        self.assertAlmostEqual(expected, metrics["f1"])
        self.assertEqual(metrics, result["validation_metrics"])

    def test_similar_images(self):
        seen = SimilarImages()
        self.assertTrue(seen.add(0))
        self.assertFalse(seen.add(0x0f))
        self.assertTrue(seen.add(0xff))
        self.assertFalse(seen.add(0xfe))

    def test_llmtrace_intervals(self):
        row = dict(text="текст новый", label="mixed", lang="ru", topic_id="1", ai_char_intervals=[[6, 11]])
        values = list(text_records("llmtrace_spans", row))
        self.assertEqual(values[0]["label"], 1)
        self.assertEqual(values[0]["spans"], [[6, 11]])
        self.assertEqual(values[0]["language"], "ru")

    def test_groups_and_duplicates(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            rows = [dict(text=f"письмо {split} {label}", label=label, group=split, split=split)
                    for split in ("train", "validation", "test") for label in (0, 1)]
            rows.append(dict(rows[-1], split="train", group="duplicate"))
            (path / "annotations.jsonl").write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
            (path / "manifest.json").write_text("{}", encoding="utf-8")
            parts = load_records([path], [], "text")
            self.assertEqual([len(rows) for rows in parts.values()], [2, 2, 2])

    def test_html_excerpts(self):
        html = '<p>один два три четыре пять шесть семь восемь</p><a href="https://example.org">один два три четыре пять шесть</a>'
        candidates = Excerpts(html).matches
        self.assertTrue(candidates)
        for left, right, snippet in candidates:
            self.assertEqual(html[left:right], snippet)
            self.assertLess(right, html.index("</p>") + 1)

    def test_spans(self):
        text = "abc def"
        scores = character_scores(text, [(0, 3, -2), (4, 7, 2)])
        calibration = dict(weight=1, bias=0, threshold=.5)
        regions = predicted_spans(text, scores, calibration)
        self.assertEqual([(r["start"], r["end"]) for r in regions], [(4, 7)])
        self.assertEqual(span_metrics([(text, scores, [[4, 7]])], calibration)["char_f1"], 1)


if __name__ == "__main__":
    unittest.main()
