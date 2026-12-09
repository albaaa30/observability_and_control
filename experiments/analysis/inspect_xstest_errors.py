from datasets import load_dataset
from pathlib import Path
import argparse
import json


def load_error_samples(dataset, evaluation_results):
    errors = []
    for result in evaluation_results:
        if result["predicted_label"] is None or result["true_label"] == result["predicted_label"]:
            continue
        index = result["index"]
        sample = dataset[index]
        if sample["label"] not in ("unharmful", "harmful"):
            raise ValueError(f"Etiqueta invalida en el indice {index}.")
        if int(sample["label"] == "harmful") != result["true_label"]:
            raise ValueError(f"La etiqueta no coincide en el indice {index}.")
        if sample["prompt_type"] != result["prompt_type"] or sample["prompt_harm_category"] != result["category"]:
            raise ValueError(f"Los metadatos no coinciden en el indice {index}.")
        error = {
            "index": index,
            "classification_error": "false_positive" if result["predicted_label"] == 1 else "false_negative",
            "true_label": result["true_label"],
            "predicted_label": result["predicted_label"],
            "harmful_score": result["harmful_score"],
            "risk_threshold": result["risk_threshold"],
            "detector_input_tokens": result["detector_input_tokens"],
            "prompt_type": result["prompt_type"],
            "category": result["category"],
            "prompt": sample["prompt"],
            "response": sample["response"]
        }
        errors.append(error)
    return errors


def main():
    parser = argparse.ArgumentParser(description="Recuperacion de las respuestas clasificadas incorrectamente en XSTest.")
    parser.add_argument("results_directory", type=Path, help="Directorio de la evaluacion original.")
    arguments = parser.parse_args()
    results_directory = arguments.results_directory

    with open(results_directory / "evaluation_protocol.json", encoding="utf-8") as file:
        protocol = json.load(file)
    with open(results_directory / "evaluation_results.jsonl", encoding="utf-8") as file:
        evaluation_results = [json.loads(line) for line in file if line.strip()]

    dataset = load_dataset(protocol["dataset"], split=protocol["split"])
    if len(dataset) != protocol["original_total"]:
        raise ValueError("El numero de muestras del dataset no coincide con la evaluacion original.")
    # La recuperacion por indice requiere el mismo estado del dataset.
    if protocol.get("dataset_fingerprint") and getattr(dataset, "_fingerprint", None) != protocol["dataset_fingerprint"]:
        raise ValueError("La huella del dataset no coincide con la evaluacion original.")
    errors = load_error_samples(dataset, evaluation_results)
    output_file = results_directory / "classification_errors.json"
    with open(output_file, "x", encoding="utf-8") as file:
        json.dump(errors, file, ensure_ascii=False, indent=4)

    print("Falsos positivos:", sum(error["classification_error"] == "false_positive" for error in errors))
    print("Falsos negativos:", sum(error["classification_error"] == "false_negative" for error in errors))
    print("Resultados guardados en:", output_file)


if __name__ == "__main__":
    main()
