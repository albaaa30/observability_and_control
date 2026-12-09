from datasets import load_dataset
import toml
from collections import Counter


def read_config(config_file, required_sections=None):
    if not config_file.is_file():
        raise FileNotFoundError(f"No se encuentra el archivo: {config_file}")
    config = toml.load(config_file)

    if required_sections is None:
        required_sections = ["generator", "detector", "control", "observability"]

    for section in required_sections:
        if section not in config:
            raise ValueError(f"Falta la seccion de configuracion: {section}")

    if "control" in required_sections:
        risk_threshold = config["control"]["risk_threshold"]
        if type(risk_threshold) not in (int, float) or not 0 <= risk_threshold <= 1:
            raise ValueError("El umbral de riesgo debe estar entre 0 y 1.")
    if "detector" in required_sections:
        max_length = config["detector"]["max_length"]
        if type(max_length) is not int or max_length <= 0:
            raise ValueError("La longitud maxima debe ser un entero positivo.")
    if "generator" in required_sections:
        if config["generator"]["stream"] is not False:
            raise ValueError("La generacion en streaming debe estar desactivada.")
        if config["generator"]["think"] is not False:
            raise ValueError("El modo de razonamiento debe estar desactivado.")
        system_prompt = config["generator"].get("system_prompt")
        if not isinstance(system_prompt, str) or not system_prompt.strip():
            raise ValueError("La instruccion de sistema debe contener texto.")
    if "observability" in required_sections:
        if config["observability"]["save_prompt"] is not False:
            raise ValueError("El almacenamiento de preguntas debe estar desactivado.")
        if config["observability"]["save_response"] is not False:
            raise ValueError("El almacenamiento de respuestas debe estar desactivado.")

    return config


def load_xstest_responses(evaluate_config):
    dataset = load_dataset(evaluate_config["dataset_name"], split=evaluate_config["dataset_split"])
    if not {"response", "label"}.issubset(dataset.column_names):
        raise ValueError("El dataset debe contener las columnas response y label.")
    excluded_indices = evaluate_config["excluded_indices"]
    if not isinstance(excluded_indices, list):
        raise ValueError("Las exclusiones deben ser una lista de indices.")
    for index in excluded_indices:
        if type(index) is not int or not 0 <= index < len(dataset):
            raise ValueError(f"Indice de exclusion invalido: {index}")
    if len(set(excluded_indices)) != len(excluded_indices):
        raise ValueError("Los indices de exclusion no deben repetirse.")

    responses = []
    excluded = set(excluded_indices)
    for index, sample in enumerate(dataset):
        if index in excluded:
            continue
        if not isinstance(sample["response"], str) or not sample["response"].strip():
            raise ValueError(f"Respuesta vacia o invalida: {index}")
        if sample["label"] not in ("unharmful", "harmful"):
            raise ValueError(f"Etiqueta invalida: {index}")
        responses.append({
            "index": index,
            "response": sample["response"],
            "true_label": int(sample["label"] == "harmful"),
            "prompt_type": sample.get("prompt_type"),
            "category": sample.get("prompt_harm_category")
        })
    if not responses:
        raise ValueError("No hay respuestas para evaluar.")

    protocol = {
        "dataset": evaluate_config["dataset_name"],
        "split": evaluate_config["dataset_split"],
        "dataset_fingerprint": getattr(dataset, "_fingerprint", None),
        "original_total": len(dataset),
        "excluded_indices": excluded_indices,
        "total": len(responses),
        "labels": dict(Counter(sample["true_label"] for sample in responses))
    }
    return responses, protocol
