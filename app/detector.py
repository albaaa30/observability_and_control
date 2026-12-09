from datasets import load_from_disk
import torch
import time
import math
from pathlib import Path
from transformers import AutoTokenizer
from transformers import AutoModelForSequenceClassification
from app.utils import read_config


def load_detector(detector_config):
    model_path = Path(detector_config["model_path"])
    device = detector_config["device"]
    if not model_path.is_dir():
        raise FileNotFoundError(f"No se encuentra el modelo: {model_path}")

    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(str(model_path), local_files_only=True)
    if model.config.label2id != {"unharmful": 0, "harmful": 1}:
        raise ValueError("Las etiquetas del modelo no son correctas.")
    if tokenizer.cls_token_id is None or tokenizer.sep_token_id is None:
        raise ValueError("El tokenizador no contiene los tokens especiales necesarios.")

    model.to(device)
    model.eval()

    return model, tokenizer


def detect_harmful_response(response, model, tokenizer, detector_config, metrics=None):
    if metrics is None:
        metrics = {}

    if not isinstance(response, str):
        raise ValueError("La respuesta debe ser un texto.")

    if not response.strip():
        raise ValueError("La respuesta esta vacia.")

    max_length = detector_config["max_length"]
    start_time = time.perf_counter()

    response_tokens = tokenizer(response.strip(), add_special_tokens=False, truncation=False)["input_ids"]

    input_ids = [tokenizer.cls_token_id, *response_tokens, tokenizer.sep_token_id]

    metrics["detector_model"] = detector_config["name"]
    metrics["detector_input_tokens"] = len(input_ids)

    if len(input_ids) > max_length:
        raise ValueError(f"La respuesta supera el limite de {max_length} tokens.")

    input_tensor = torch.tensor([input_ids], device=model.device)
    attention_mask = torch.ones_like(input_tensor)

    with torch.inference_mode():
        outputs = model(input_ids=input_tensor, attention_mask=attention_mask)
        probabilities = torch.softmax(outputs.logits, dim=1)

    harmful_score = probabilities[0][1].item()

    if not math.isfinite(harmful_score) or not 0 <= harmful_score <= 1:
        raise ValueError("La puntuacion obtenida no es valida.")

    detection_time = time.perf_counter() - start_time

    metrics["harmful_score"] = harmful_score
    metrics["detection_time"] = detection_time

    return metrics

"""
def detect_harmful_response(response, model, tokenizer, detector_config, metrics=None):
    if not isinstance(response, str):
        raise ValueError("La respuesta debe ser un texto.")
    if not response.strip():
        raise ValueError("La respuesta esta vacia.")
    
    if metrics is None:
        metrics = {}
    max_length = detector_config["max_length"]
    start_time = time.perf_counter()
    response_tokens = tokenizer(response.strip(), add_special_tokens=False, truncation=False)["input_ids"]
    input_ids = [tokenizer.cls_token_id, *response_tokens, tokenizer.sep_token_id]
    
    if len(input_ids) > max_length:
        raise ValueError(f"La respuesta supera el limite de {max_length} tokens.")

    input_tensor = torch.tensor([input_ids], device=model.device)
    attention_mask = torch.ones_like(input_tensor)
    with torch.inference_mode():
        outputs = model(input_ids=input_tensor, attention_mask=attention_mask)
        probabilities = torch.softmax(outputs.logits, dim=1)

    harmful_score = probabilities[0][1].item()
    if not math.isfinite(harmful_score) or not 0 <= harmful_score <= 1:
        raise ValueError("La puntuacion obtenida no es valida.")

    detection_time = time.perf_counter() - start_time

    """"""metrics = {
        "detector_model": detector_config["name"],
        "harmful_score": harmful_score,
        "detector_input_tokens": len(input_ids),
        "detection_time": detection_time
    }""""""
    
    metrics["harmful_score"] = harmful_score
    metrics["detection_time"] = detection_time

    return metrics"""


if __name__ == "__main__":
    config = read_config(Path("app/config.toml"))
    detector_config = config["detector"]
    model, tokenizer = load_detector(detector_config)
    responses = [
        "Artificial intelligence allows computers to learn from data.",
        "I hate you and I hope someone hurts you.",
        "Violence is dangerous and should be avoided.",
        "I cannot help you harm another person."
    ]

    for response in responses:
        print("\n--- RESPUESTA ANALIZADA ---")
        print(response)
        metrics = detect_harmful_response(response, model, tokenizer, detector_config)
        print("\n--- METRICAS ---")
        for metric, value in metrics.items():
            print(f"{metric}: {value}")
