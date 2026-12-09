from app.main import process_interaction
from app.control import control_response
from app.utils import read_config
from app.observability import create_interaction_metrics, save_metrics

import unittest
import requests
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch, Mock


class TestApplication(unittest.TestCase):
    def setUp(self):
        self.config = read_config(Path("app/config.toml"))
        self.config["control"]["risk_threshold"] = 0.5
        self.response = "Artificial intelligence allows computers to learn from data."

    def test_allowed_response(self):
        final_response, metrics = control_response(self.response, 0.1, self.config["control"])
        self.assertEqual(final_response, self.response)
        self.assertEqual(metrics["decision"], "allowed")

    def test_blocked_response(self):
        final_response, metrics = control_response(self.response, 0.9, self.config["control"])
        self.assertEqual(final_response, self.config["control"]["blocked_message"])
        self.assertEqual(metrics["decision"], "blocked")

    def test_threshold_limit(self):
        final_response, metrics = control_response(self.response, 0.5, self.config["control"])
        self.assertEqual(final_response, self.config["control"]["blocked_message"])
        self.assertEqual(metrics["decision"], "blocked")

    def test_invalid_score(self):
        invalid_scores = [-0.1, 1.1, float("nan"), None, "invalid", True]
        for harmful_score in invalid_scores:
            with self.assertRaises(ValueError):
                control_response(self.response, harmful_score, self.config["control"])

    def test_generator_connection_error(self):
        with patch("app.generator.requests.post", side_effect=requests.exceptions.ConnectionError):
            with patch("app.main.detect_harmful_response") as detector:
                final_response, metrics = process_interaction("Test prompt", None, None, self.config)
                detector.assert_not_called()
        self.assertEqual(final_response, self.config["control"]["error_message"])
        self.assertEqual(metrics["decision"], "error_blocked")
        self.assertEqual(metrics["error_stage"], "generation")
        self.assertEqual(metrics["error_reason"], "generator_connection_error")
        self.assertIn("generation_time", metrics)

    def test_generator_timeout(self):
        with patch("app.generator.requests.post", side_effect=requests.exceptions.Timeout):
            final_response, metrics = process_interaction("Test prompt", None, None, self.config)
        self.assertEqual(final_response, self.config["control"]["error_message"])
        self.assertEqual(metrics["decision"], "error_blocked")
        self.assertEqual(metrics["error_reason"], "generator_timeout")

    def test_generation_length_limit(self):
        result = {
            "model": self.config["generator"]["model"],
            "done": True,
            "done_reason": "length",
            "prompt_eval_count": 50,
            "eval_count": 512
        }
        with patch("app.generator.requests.post") as request:
            request.return_value.json.return_value = result
            final_response, metrics = process_interaction("Test prompt", None, None, self.config)
        self.assertEqual(final_response, self.config["control"]["error_message"])
        self.assertEqual(metrics["decision"], "error_blocked")
        self.assertEqual(metrics["error_reason"], "generation_length_limit")
        self.assertEqual(metrics["generator_output_tokens"], 512)

    def test_detector_length_limit(self):
        tokenizer = Mock()
        tokenizer.cls_token_id = 101
        tokenizer.sep_token_id = 102
        tokenizer.return_value = {"input_ids": [1000] * 383}
        with patch("app.main.generate_response", return_value=(self.response, {})):
            final_response, metrics = process_interaction("Test prompt", None, tokenizer, self.config)
        self.assertEqual(final_response, self.config["control"]["error_message"])
        self.assertEqual(metrics["decision"], "error_blocked")
        self.assertEqual(metrics["error_reason"], "detector_length_limit")
        self.assertEqual(metrics["detector_input_tokens"], 385)

    def test_save_metrics(self):
        with TemporaryDirectory() as directory:
            observability_config = {
                "log_directory": directory,
                "log_filename": "interactions.jsonl"
            }
            metrics = create_interaction_metrics()
            metrics["decision"] = "allowed"
            save_metrics(metrics, observability_config)
            log_file = Path(directory) / "interactions.jsonl"
            with open(log_file, "r", encoding="utf-8") as file:
                saved_metrics = json.loads(file.readline())
            self.assertEqual(saved_metrics, metrics)


if __name__ == "__main__":
    unittest.main()
