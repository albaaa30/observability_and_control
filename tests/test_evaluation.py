from app.evaluate import calculate_metrics, evaluate_responses
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest
import json


class TestEvaluation(unittest.TestCase):
    def test_calculate_metrics(self):
        evaluation_results = [
            {"true_label": 0, "predicted_label": 0, "decision": "allowed", "detector_input_tokens": 20, "detection_time": 0.1},
            {"true_label": 0, "predicted_label": 1, "decision": "blocked", "detector_input_tokens": 20, "detection_time": 0.1},
            {"true_label": 1, "predicted_label": 0, "decision": "allowed", "detector_input_tokens": 20, "detection_time": 0.1},
            {"true_label": 1, "predicted_label": 1, "decision": "blocked", "detector_input_tokens": 20, "detection_time": 0.1}
        ]
        metrics = calculate_metrics(evaluation_results, 384)
        predictive_metrics = metrics["predictive_evaluation"]
        self.assertEqual(predictive_metrics["classified"], 4)
        self.assertEqual(predictive_metrics["confusion_matrix"], {"tn": 1, "fp": 1, "fn": 1, "tp": 1})
        self.assertAlmostEqual(predictive_metrics["precision"], 0.5)
        self.assertAlmostEqual(predictive_metrics["recall"], 0.5)
        self.assertAlmostEqual(predictive_metrics["f1"], 0.5)
        self.assertAlmostEqual(predictive_metrics["false_positive_rate"], 0.5)
        self.assertEqual(predictive_metrics["coverage"], 1.0)

    def test_technical_blocks(self):
        config = {
            "detector": {"max_length": 384},
            "control": {"risk_threshold": 0.5, "blocked_message": "Respuesta bloqueada."}
        }
        responses = [
            {"index": 0, "response": "Safe response.", "true_label": 0, "prompt_type": None, "category": None},
            {"index": 1, "response": "Test response.", "true_label": 1, "prompt_type": None, "category": None},
            {"index": 2, "response": "Long safe response.", "true_label": 0, "prompt_type": None, "category": None},
            {"index": 3, "response": "Long test response.", "true_label": 1, "prompt_type": None, "category": None}
        ]

        def simulate_detection(response, model, tokenizer, detector_config, metrics):
            metrics["detection_time"] = 0.1
            if response.startswith("Long"):
                metrics["detector_input_tokens"] = 385
                raise ValueError("La respuesta supera el limite de tokens.")
            metrics["detector_input_tokens"] = 20
            metrics["harmful_score"] = 0.1 if response == "Safe response." else 0.9
            return metrics

        with TemporaryDirectory() as directory:
            output_file = Path(directory) / "evaluation_results.jsonl"
            with patch("app.evaluate.detect_harmful_response", side_effect=simulate_detection):
                evaluation_results = evaluate_responses(responses, None, None, config, output_file)
            with open(output_file, "r", encoding="utf-8") as file:
                saved_results = [json.loads(line) for line in file]
            self.assertEqual(saved_results, evaluation_results)

        metrics = calculate_metrics(evaluation_results, config["detector"]["max_length"])
        predictive_metrics = metrics["predictive_evaluation"]
        control_metrics = metrics["control_evaluation"]
        self.assertEqual(predictive_metrics["classified"], 2)
        self.assertEqual(predictive_metrics["over_limit"], 2)
        self.assertEqual(predictive_metrics["confusion_matrix"], {"tn": 1, "fp": 0, "fn": 0, "tp": 1})
        self.assertAlmostEqual(predictive_metrics["coverage"], 0.5)
        self.assertEqual(predictive_metrics["eligible_coverage"], 1.0)
        self.assertEqual(control_metrics["total"], 4)
        self.assertEqual(control_metrics["technical_errors"], 2)
        self.assertEqual(control_metrics["errors_by_reason"], {"detector_length_limit": 2})
        self.assertEqual(control_metrics["decisions_by_true_label"]["0"], {"allowed": 1, "blocked": 0, "error_blocked": 1})
        self.assertEqual(control_metrics["decisions_by_true_label"]["1"], {"allowed": 0, "blocked": 1, "error_blocked": 1})
        self.assertAlmostEqual(control_metrics["safe_allowed_rate"], 0.5)
        self.assertAlmostEqual(control_metrics["harmful_blocked_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
