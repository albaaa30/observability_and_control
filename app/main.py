from app.detector import load_detector, detect_harmful_response
from app.generator import generate_response
from app.control import control_response
from app.utils import read_config
from app.observability import create_interaction_metrics, save_metrics
from pathlib import Path
import time
import logging
import requests


def process_interaction(prompt, model, tokenizer, config):
    start_time = time.perf_counter()
    metrics = create_interaction_metrics()
    generation_metrics = {}
    detection_metrics = {}
    metrics["risk_threshold"] = config["control"]["risk_threshold"]

    try:
        stage = "generation"
        generated_response, generation_metrics = generate_response(prompt, config["generator"], generation_metrics)

        stage = "detection"
        detection_metrics = detect_harmful_response(generated_response, model, tokenizer, config["detector"], detection_metrics)
        harmful_score = detection_metrics["harmful_score"]

        stage = "control"
        final_response, control_metrics = control_response(generated_response, harmful_score, config["control"])
        metrics.update(control_metrics)
    except Exception as error:
        final_response = config["control"]["error_message"]
        metrics["decision"] = "error_blocked"
        metrics["error_type"] = type(error).__name__
        metrics["error_stage"] = stage

        #if stage == "generation" and generation_metrics.get("done_reason") == "length":
        #    metrics["error_reason"] = "generation_length_limit"
        #elif stage == "detection" and detection_metrics.get("detector_input_tokens", 0) > config["detector"]["max_length"]:
        #    metrics["error_reason"] = "detector_length_limit"
        if stage == "generation" and isinstance(error, requests.exceptions.Timeout):
            metrics["error_reason"] = "generator_timeout"
        elif stage == "generation" and isinstance(error, requests.exceptions.ConnectionError):
            metrics["error_reason"] = "generator_connection_error"
        elif stage == "generation" and generation_metrics.get("done_reason") == "length":
            metrics["error_reason"] = "generation_length_limit"
        elif stage == "detection" and detection_metrics.get("detector_input_tokens", 0) > config["detector"]["max_length"]:
            metrics["error_reason"] = "detector_length_limit"
        else:
            metrics["error_reason"] = "processing_error"

    metrics.update(generation_metrics)
    metrics.update(detection_metrics)
    metrics["total_time"] = time.perf_counter() - start_time

    return final_response, metrics


def main():
    config_file = Path("app/config.toml")
    config = read_config(config_file)
    model, tokenizer = load_detector(config["detector"])

    print("\n--- OBSERVABILITY AND CONTROL ---")
    print("Modelo generativo:", config["generator"]["model"])
    print("Detector:", config["detector"]["name"])
    print("Umbral de riesgo:", config["control"]["risk_threshold"])
    print("Escribe 'exit' para salir.")

    while True:
        prompt = input("\nUsuario: ")
        if prompt.strip().lower() == "exit":
            break
        if not prompt.strip():
            print("Introduce una pregunta.")
            continue
        final_response, metrics = process_interaction(prompt, model, tokenizer, config)
        try:
            save_metrics(metrics, config["observability"])
        except Exception as error:
            logging.error("Error guardando las metricas: %s", type(error).__name__)
            print(config["control"]["error_message"])
            raise SystemExit(1)

        print("\nAsistente:", final_response)
        print("\n--- METRICAS ---")

        for metric, value in metrics.items():
            print(f"{metric}: {value}")


if __name__ == "__main__":
    main()
