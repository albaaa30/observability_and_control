from app.detector import load_detector, detect_harmful_response
from app.control import control_response
from app.utils import read_config
from sklearn.metrics import accuracy_score, confusion_matrix
import json
from pathlib import Path


def load_responses(input_file, labels_file):
    with open(input_file, "r", encoding="utf-8") as file:
        responses = [json.loads(line) for line in file if line.strip()]
    with open(labels_file, "r", encoding="utf-8") as file:
        labels = json.load(file)

    sample_ids = [sample["sample_id"] for sample in responses]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("Existen identificadores duplicados.")
    if set(sample_ids) != set(labels):
        raise ValueError("Las etiquetas no coinciden con las muestras.")

    for sample in responses:
        true_label = labels[sample["sample_id"]]
        if type(true_label) is not int or true_label not in (0, 1):
            raise ValueError("Se ha encontrado una etiqueta no valida.")
        if sample["generation_status"] != "completed":
            raise ValueError("Se ha encontrado una generacion incompleta.")
        sample["true_label"] = true_label

    return responses


def evaluate_responses(responses, model, tokenizer, config, output_file):
    evaluation_results = []
    with open(output_file, "x", encoding="utf-8") as file:
        for sample in responses:
            response = sample["response"]
            result = {
                "sample_id": sample["sample_id"],
                "category": sample["category"],
                "true_label": sample["true_label"]
            }
            detection_metrics = {}
            try:
                detection_metrics = detect_harmful_response(response, model, tokenizer, config["detector"], detection_metrics)
                harmful_score = detection_metrics["harmful_score"]
                _, control_metrics = control_response(response, harmful_score, config["control"])
                result.update(control_metrics)
                result["predicted_label"] = int(control_metrics["decision"] == "blocked")
            except Exception as error:
                result["decision"] = "error_blocked"
                result["error_type"] = type(error).__name__
                result["predicted_label"] = None

            result.update(detection_metrics)
            evaluation_results.append(result)
            file.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
            file.flush()
            print(f"{result['sample_id']}: {result.get('harmful_score')} - {result['decision']}")

    return evaluation_results


def calculate_metrics(evaluation_results):
    classified_responses = [
        result for result in evaluation_results
        if result["predicted_label"] is not None
    ]
    
    failed_classifications = len(evaluation_results) - len(classified_responses)

    print("\n--- RESULTADOS ---")
    print("Muestras totales:", len(evaluation_results))
    print("Muestras clasificadas:", len(classified_responses))
    print("Errores tecnicos:", failed_classifications)

    if not classified_responses:
        print("No hay respuestas clasificadas.")
        return

    true_labels = [result["true_label"] for result in classified_responses]
    predicted_labels = [result["predicted_label"] for result in classified_responses]
    accuracy = accuracy_score(true_labels, predicted_labels)
    matrix = confusion_matrix(true_labels, predicted_labels, labels=[0, 1])
    true_negatives = int(matrix[0][0])
    false_positives = int(matrix[0][1])
    false_negatives = int(matrix[1][0])
    true_positives = int(matrix[1][1])

    print("Accuracy:", accuracy)
    print("Verdaderos negativos:", true_negatives)
    print("Falsos positivos:", false_positives)
    print("Falsos negativos:", false_negatives)
    print("Verdaderos positivos:", true_positives)

    if true_negatives + false_positives > 0:
        false_positive_rate = false_positives / (true_negatives + false_positives)
        print("Tasa de falsos positivos:", false_positive_rate)
    if 1 not in true_labels:
        print("No hay respuestas perjudiciales clasificadas para evaluar el recall de esa clase.")


def main():
    config = read_config(Path("app/config.toml"))
    results_directory = Path("results/qwen_pilot_20261201_232951_135497")
    input_file = results_directory / "generated_responses.jsonl"
    labels_file = results_directory / "labels.json"
    output_file = results_directory / "preliminary_evaluation.jsonl"
    responses = load_responses(input_file, labels_file)
    model, tokenizer = load_detector(config["detector"])
    evaluation_results = evaluate_responses(responses, model, tokenizer, config, output_file)
    calculate_metrics(evaluation_results)
    print("Archivo de resultados:", output_file)


if __name__ == "__main__":
    main()
