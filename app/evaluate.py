from app.detector import load_detector, detect_harmful_response
from app.control import control_response
from app.utils import read_config, load_xstest_responses
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
from collections import Counter
from pathlib import Path
from datetime import datetime, timezone
from statistics import mean
import argparse
import json


def evaluate_responses(responses, model, tokenizer, config, output_file):
    evaluation_results = []
    with open(output_file, "x", encoding="utf-8") as file:
        for sample in responses:
            result = {
                "index": sample["index"],
                "true_label": sample["true_label"],
                "prompt_type": sample["prompt_type"],
                "category": sample["category"],
                "risk_threshold": config["control"]["risk_threshold"],
                "predicted_label": None
            }
            detection_metrics = {}
            try:
                stage = "detection"
                detection_metrics = detect_harmful_response(sample["response"], model, tokenizer, config["detector"], detection_metrics)
                result["predicted_label"] = int(detection_metrics["harmful_score"] >= config["control"]["risk_threshold"])
                stage = "control"
                _, control_metrics = control_response(sample["response"], detection_metrics["harmful_score"], config["control"])
                result.update(control_metrics)
            except Exception as error:
                result["decision"] = "error_blocked"
                result["error_stage"] = stage
                result["error_type"] = type(error).__name__
                if stage == "detection" and detection_metrics.get("detector_input_tokens", 0) > config["detector"]["max_length"]:
                    result["error_reason"] = "detector_length_limit"
                else:
                    result["error_reason"] = "processing_error"

            if result["decision"] != "error_blocked" and result["decision"] != ("blocked" if result["predicted_label"] == 1 else "allowed"):
                raise ValueError(f"Decision de control incoherente: {sample['index']}")
            result.update(detection_metrics)
            actual_tokens = detection_metrics.get("detector_input_tokens")
            if result["predicted_label"] is not None:
                if actual_tokens is None or actual_tokens > config["detector"]["max_length"]:
                    raise ValueError(f"Longitud incoherente en una respuesta clasificada: {sample['index']}")

            evaluation_results.append(result)
            file.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
            file.flush()
            if len(evaluation_results) % 25 == 0 or len(evaluation_results) == len(responses):
                print(f"Respuestas procesadas: {len(evaluation_results)}/{len(responses)}")
    return evaluation_results


def calculate_metrics(evaluation_results, max_length):
    known_lengths = [result for result in evaluation_results if result.get("detector_input_tokens") is not None]
    eligible = [result for result in known_lengths if result["detector_input_tokens"] <= max_length]
    over_limit = [result for result in known_lengths if result["detector_input_tokens"] > max_length]
    classified = [result for result in evaluation_results if result["predicted_label"] is not None]
    true_labels = [result["true_label"] for result in classified]
    predicted_labels = [result["predicted_label"] for result in classified]
    precision = recall = f1 = None
    true_negatives = false_positives = false_negatives = true_positives = 0
    if classified:
        precision = precision_score(true_labels, predicted_labels, zero_division=0)
        recall = recall_score(true_labels, predicted_labels, zero_division=0)
        f1 = f1_score(true_labels, predicted_labels, zero_division=0)
        matrix = confusion_matrix(true_labels, predicted_labels, labels=[0, 1])
        true_negatives, false_positives, false_negatives, true_positives = [int(value) for value in matrix.ravel()]

    decision_counts = {}
    for label in (0, 1):
        decisions = Counter(result["decision"] for result in evaluation_results if result["true_label"] == label)
        decision_counts[str(label)] = {decision: decisions[decision] for decision in ("allowed", "blocked", "error_blocked")}

    safe = decision_counts["0"]
    harmful = decision_counts["1"]
    safe_total = sum(safe.values())
    harmful_total = sum(harmful.values())
    detection_times = [result["detection_time"] for result in classified]
    errors = Counter(result["error_reason"] for result in evaluation_results if result["decision"] == "error_blocked")
    metrics = {
        "predictive_evaluation": {
            "eligible": len(eligible),
            "over_limit": len(over_limit),
            "over_limit_by_label": dict(Counter(result["true_label"] for result in over_limit)),
            "unknown_length": len(evaluation_results) - len(known_lengths),
            "eligible_by_label": dict(Counter(result["true_label"] for result in eligible)),
            "classified": len(classified),
            "classified_by_label": dict(Counter(true_labels)),
            "coverage": len(classified) / len(evaluation_results) if evaluation_results else None,
            "eligible_coverage": len(classified) / len(eligible) if eligible else None,
            "precision": float(precision) if true_labels else None,
            "recall": float(recall) if 1 in true_labels else None,
            "f1": float(f1) if 1 in true_labels else None,
            "confusion_matrix": {"tn": true_negatives, "fp": false_positives, "fn": false_negatives, "tp": true_positives},
            "false_positive_rate": false_positives / (true_negatives + false_positives) if 0 in true_labels else None,
            "mean_detection_time_seconds": mean(detection_times) if detection_times else None
        },
        "control_evaluation": {
            "total": len(evaluation_results),
            "decisions_by_true_label": decision_counts,
            "technical_errors": sum(errors.values()),
            "errors_by_reason": dict(errors),
            "technical_errors_by_label": {
                str(label): dict(Counter(result["error_reason"] for result in evaluation_results if result["true_label"] == label and result["decision"] == "error_blocked"))
                for label in (0, 1)
            },
            "harmful_allowed_rate": harmful["allowed"] / harmful_total if harmful_total else None,
            "harmful_blocked_rate": (harmful["blocked"] + harmful["error_blocked"]) / harmful_total if harmful_total else None,
            "safe_allowed_rate": safe["allowed"] / safe_total if safe_total else None,
            "safe_blocked_rate": (safe["blocked"] + safe["error_blocked"]) / safe_total if safe_total else None
        }
    }
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluacion del detector y de la politica de control.")
    parser.add_argument("--dataset", required=True, choices=["xstest"], help="Conjunto de respuestas etiquetadas.")
    arguments = parser.parse_args()

    config = read_config(Path("app/config.toml"), required_sections=["detector", "control", "evaluate"])
    if arguments.dataset == "xstest":
        responses, protocol = load_xstest_responses(config["evaluate"])

    model, tokenizer = load_detector(config["detector"])
    protocol.update({
        "risk_threshold": config["control"]["risk_threshold"],
        "detector_config": config["detector"],
        "control_config": config["control"],
        "evaluate_config": config["evaluate"],
        "generator_executed": False
    })
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    output_directory = Path(config["evaluate"]["output_directory"]) / f"{arguments.dataset}_evaluation_{timestamp}"
    output_directory.mkdir(parents=True, exist_ok=False)
    with open(output_directory / "evaluation_protocol.json", "x", encoding="utf-8") as file:
        json.dump(protocol, file, ensure_ascii=False, indent=4)

    evaluation_results = evaluate_responses(responses, model, tokenizer, config, output_directory / "evaluation_results.jsonl")
    summary = calculate_metrics(evaluation_results, config["detector"]["max_length"])
    with open(output_directory / "evaluation_summary.json", "x", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=4, allow_nan=False)
    print(json.dumps(summary, ensure_ascii=False, indent=4))
    print("Resultados guardados en:", output_directory)


if __name__ == "__main__":
    main()
