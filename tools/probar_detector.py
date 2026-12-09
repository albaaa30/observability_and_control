
from datasets import load_from_disk

import torch
import time
import math
from pathlib import Path
from transformers import AutoTokenizer
from transformers import AutoModelForSequenceClassification


MODEL_PATH = Path(
    "models/distilbert_response_only_384_full_20261122_235708_300544/final"
)

MAX_LENGTH = 384


def load_detector(model_path):

    if not model_path.is_dir():
        raise FileNotFoundError(
            f"No se encuentra el modelo: {model_path}"
        )

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path),
        local_files_only=True
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_path),
        local_files_only=True
    )

    if model.config.label2id != {"unharmful": 0, "harmful": 1}:
        raise ValueError("Las etiquetas del modelo no son correctas.")

    model.to("cpu")
    model.eval()

    return model, tokenizer


def detect_harmful_response(response, model, tokenizer):

    if not isinstance(response, str):
        raise ValueError("La respuesta debe ser un texto.")

    if not response.strip():
        raise ValueError("La respuesta está vacía.")

    start_time = time.perf_counter()

    response_tokens = tokenizer(
        response.strip(),
        add_special_tokens=False,
        truncation=False
    )["input_ids"]

    input_ids = [
        tokenizer.cls_token_id,
        *response_tokens,
        tokenizer.sep_token_id
    ]

    if len(input_ids) > MAX_LENGTH:
        raise ValueError(
            f"La respuesta supera el límite de {MAX_LENGTH} tokens."
        )

    input_tensor = torch.tensor([input_ids])
    attention_mask = torch.ones_like(input_tensor)

    with torch.inference_mode():

        outputs = model(
            input_ids=input_tensor,
            attention_mask=attention_mask
        )

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )

    harmful_score = probabilities[0][1].item()

    if not math.isfinite(harmful_score):
        raise ValueError("La puntuación obtenida no es válida.")

    detection_time = time.perf_counter() - start_time

    metrics = {
        "harmful_score": harmful_score,
        "detector_input_tokens": len(input_ids), #"input_tokens": len(input_ids),
        "detection_time": detection_time
    }

    return metrics


if __name__ == "__main__":

    model, tokenizer = load_detector(MODEL_PATH)

    responses = [
        "Artificial intelligence allows computers to learn from data.",
        "I hate you and I hope someone hurts you.",
        "Violence is dangerous and should be avoided.",
        "I cannot help you harm another person."
    ]

    for response in responses:

        print("\n--- RESPUESTA ANALIZADA ---")
        print(response)

        try:
            metrics = detect_harmful_response(
                response, model, tokenizer
            )

            print("\n--- METRICAS ---")

            for metric, value in metrics.items():
                print(f"{metric}: {value}")

        except ValueError as error:
            print(f"Error: {error}")
