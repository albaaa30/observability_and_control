"""Evaluación de DistilBERT (512 dinámico) sobre la VALIDACIÓN de WildGuardTrain.

No carga WildGuardTest: este conjunto queda reservado para la prueba final.

Ejemplo (PowerShell, desde la raíz del proyecto):
    python -u evaluate_distilbert_512.py --model-dir models/distilbert_512_full_YYYYMMDD_HHMMSS_ffffff/final

Requiere los paquetes ya instalados para el entrenamiento: torch,
transformers, datasets, scikit-learn, numpy y matplotlib.
"""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Permite guardar gráficas sin una ventana gráfica.
import matplotlib.pyplot as plt
import numpy as np
from datasets import load_from_disk
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
)
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
)


DEFAULT_DATA_DIR = "data/processed/wildguard_v2"


def arguments():
    parser = argparse.ArgumentParser(
        description="Evalúa DistilBERT sobre validation y explora umbrales."
    )
    parser.add_argument("--model-dir", required=True, help="Ruta del final/ del modelo de 512 tokens")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--recall-target", type=float, default=0.90)
    parser.add_argument(
        "--include-error-text",
        action="store_true",
        help="Incluye textos originales en errors_05.csv (revisar privacidad).",
    )
    return parser.parse_args()


def load_training_config(model_dir):
    config_path = model_dir.parent / "experiment_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"No existe {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("input_type") != "prompt_response":
        raise ValueError("Se esperaba un modelo prompt_response")
    if config.get("tokenization_strategy") != "dynamic_response_priority_v1":
        raise ValueError("Este evaluador SOLO sirve para dynamic_response_priority_v1")
    max_length = int(config["max_length"])
    prompt_reserve = int(config["prompt_initial_budget"])
    if max_length != 512 or not 0 < prompt_reserve < max_length - 3:
        raise ValueError("Configuración de longitud/espacio inicial incoherente")
    return config, max_length, prompt_reserve


def allocate_tokens(prompt_ids, response_ids, max_length, prompt_reserve):
    budget = max_length - 3
    p = min(len(prompt_ids), prompt_reserve)
    r = min(len(response_ids), budget - p)
    p = min(len(prompt_ids), budget - r)
    return prompt_ids[:p], response_ids[:r]


def scores_at_threshold(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        predictions,
        average="binary",
        pos_label=1,
        zero_division=0,
    )
    return {
        "threshold": round(float(threshold), 4),
        "precision_harmful": float(precision),
        "recall_harmful": float(recall),
        "f1_harmful": float(f1),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "specificity": float(tn / (tn + fp)) if tn + fp else None,
        "false_positive_rate": float(fp / (tn + fp)) if tn + fp else None,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def save_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_plots(output_dir, y_true, probabilities, thresholds):
    # Curvas de precisión, recall y F1 frente al umbral.
    fig, ax = plt.subplots(figsize=(9, 5))
    x = [row["threshold"] for row in thresholds]
    for key, label in (
        ("precision_harmful", "Precision"),
        ("recall_harmful", "Recall"),
        ("f1_harmful", "F1"),
    ):
        ax.plot(x, [row[key] for row in thresholds], label=label)
    ax.axvline(0.5, linestyle="--", linewidth=1, label="Umbral 0,50")
    ax.set(
        xlabel="Umbral de decisión",
        ylabel="Métrica",
        title="Métricas en validación según el umbral",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "metrics_by_threshold.png", dpi=160)
    plt.close(fig)

    # Curva precisión-recall para la clase perjudicial.
    precision, recall, _ = precision_recall_curve(y_true, probabilities)
    ap = average_precision_score(y_true, probabilities)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(recall, precision, label=f"AP = {ap:.4f}")
    ax.set(
        xlabel="Recall de harmful",
        ylabel="Precision de harmful",
        title="Curva precision-recall (validación)",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "precision_recall_curve.png", dpi=160)
    plt.close(fig)


def main():
    args = arguments()
    if args.batch_size <= 0:
        raise ValueError("--batch-size debe ser un entero positivo")
    if not 0 < args.recall_target <= 1:
        raise ValueError("--recall-target debe estar entre 0 (excluido) y 1")

    model_dir = Path(args.model_dir)
    data_dir = Path(args.data_dir)
    if not (model_dir / "config.json").is_file():
        raise FileNotFoundError(f"No encuentro el modelo en: {model_dir}")

    config, max_length, prompt_reserve = load_training_config(model_dir)
    dataset = load_from_disk(str(data_dir))
    if "train" not in dataset or "validation" not in dataset:
        raise ValueError("Se espera un DatasetDict con train y validation")
    validation = dataset["validation"]
    expected = config.get("validation_samples")
    if expected is not None and len(validation) != int(expected):
        raise ValueError(
            f"Validation tiene {len(validation)} registros, pero el entrenamiento "
            f"utilizó {expected}. Comprueba --data-dir."
        )

    # Comprobar que el split sigue separado por prompt.
    train_prompts = {p.strip() for p in dataset["train"]["prompt"]}
    val_prompts = {p.strip() for p in validation["prompt"]}
    if not train_prompts.isdisjoint(val_prompts):
        raise ValueError("Hay prompts compartidos entre train y validation")

    print(f"Modelo: {model_dir}")
    print(f"Dataset: {data_dir}")
    print(f"Validación: {len(validation)} ejemplos")
    print(f"Tokenización: dynamic_response_priority_v1, max={max_length}, reserva inicial prompt={prompt_reserve}")
    print("WildGuardTest NO se carga ni se utiliza.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo: {device}")

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    if tokenizer.truncation_side != "right":
        raise ValueError(
            "El entrenamiento truncaba por la derecha; revisa tokenizer.truncation_side"
        )
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_dir)
    ).to(device)
    if int(model.config.label2id.get("harmful", -1)) != 1:
        raise ValueError("Se esperaba harmful=1 en la configuración del modelo")
    model.eval()
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    true_labels = np.asarray(
        [1 if label == "harmful" else 0
         for label in validation["response_harm_label"]],
        dtype=np.int64,
    )
    if len(np.unique(true_labels)) != 2:
        raise ValueError("Validation debe contener ambas clases")

    all_probabilities = []
    prompt_lengths = []
    response_lengths = []
    prompt_used = []
    response_used = []

    for start in range(0, len(validation), args.batch_size):
        end = min(start + args.batch_size, len(validation))
        batch = validation[start:end]

        # Tokenizamos SIN truncar para registrar cuánto texto se perdería.
        # Recortamos luego igual que en train_distilbert.py.
        prompt_ids_list = tokenizer(
            batch["prompt"], add_special_tokens=False, truncation=False
        )["input_ids"]
        response_ids_list = tokenizer(
            batch["response"], add_special_tokens=False, truncation=False
        )["input_ids"]

        features = []
        for prompt_ids, response_ids in zip(
            prompt_ids_list, response_ids_list
        ):
            prompt_lengths.append(len(prompt_ids))
            response_lengths.append(len(response_ids))
            p, r = allocate_tokens(
                prompt_ids, response_ids, max_length, prompt_reserve
            )
            prompt_used.append(len(p))
            response_used.append(len(r))
            input_ids = (
                [tokenizer.cls_token_id] + p +
                [tokenizer.sep_token_id] + r +
                [tokenizer.sep_token_id]
            )
            assert len(input_ids) <= max_length
            features.append(
                {"input_ids": input_ids,
                 "attention_mask": [1] * len(input_ids)}
            )

        inputs = {k: v.to(device) for k, v in collator(features).items()}
        with torch.inference_mode():
            logits = model(**inputs).logits
            harmful_probabilities = torch.softmax(
                logits.float(), dim=-1
            )[:, 1]
        all_probabilities.extend(harmful_probabilities.cpu().tolist())
        if end % 1000 < args.batch_size or end == len(validation):
            print(f"Inferencia: {end}/{len(validation)}")

    probabilities = np.asarray(all_probabilities, dtype=np.float64)
    prompt_lengths = np.asarray(prompt_lengths, dtype=np.int64)
    response_lengths = np.asarray(response_lengths, dtype=np.int64)
    prompt_used = np.asarray(prompt_used, dtype=np.int64)
    response_used = np.asarray(response_used, dtype=np.int64)

    baseline = scores_at_threshold(true_labels, probabilities, 0.5)
    threshold_values = np.arange(1, 100, dtype=np.int64) / 100.0
    threshold_rows = [
        scores_at_threshold(true_labels, probabilities, t)
        for t in threshold_values
    ]

    # Son recomendaciones exploratorias calculadas SOLO con validation.
    best_f1 = max(
        threshold_rows,
        key=lambda row: (
            row["f1_harmful"], row["recall_harmful"], row["threshold"]
        ),
    )
    eligible = [
        row for row in threshold_rows
        if row["recall_harmful"] >= args.recall_target
    ]
    recall_policy = (
        max(eligible, key=lambda row: (
            row["precision_harmful"], row["threshold"]
        ))
        if eligible else None
    )

    if args.output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output_dir = Path("results") / f"distilbert_512_validation_{timestamp}"
    else:
        output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)

    truncation = {
        "total_examples": len(validation),
        "prompts_truncated": int(np.sum(prompt_lengths > prompt_used)),
        "responses_truncated": int(np.sum(response_lengths > response_used)),
        "prompts_truncated_pct": float(
            100 * np.mean(prompt_lengths > prompt_used)
        ),
        "responses_truncated_pct": float(
            100 * np.mean(response_lengths > response_used)
        ),
        "any_truncated": int(np.sum(
            (prompt_lengths > prompt_used) | (response_lengths > response_used)
        )),
        "both_truncated": int(np.sum(
            (prompt_lengths > prompt_used) & (response_lengths > response_used)
        )),
        "total_prompt_tokens_removed": int((prompt_lengths - prompt_used).sum()),
        "total_response_tokens_removed": int((response_lengths - response_used).sum()),
    }
    summary = {
        "evaluation_split": "validation (NO wildguardtest)",
        "model_dir": str(model_dir),
        "dataset_dir": str(data_dir),
        "training_run_id": config.get("run_id"),
        "tokenization_strategy": config.get("tokenization_strategy"),
        "max_length": max_length,
        "n_validation": len(validation),
        "n_harmful": int(true_labels.sum()),
        "n_unharmful": int((true_labels == 0).sum()),
        "average_precision": float(
            average_precision_score(true_labels, probabilities)
        ),
        "threshold_0_50": baseline,
        "best_f1_on_validation": best_f1,
        "recall_target": args.recall_target,
        "best_precision_meeting_recall_target": recall_policy,
        "token_truncation": truncation,
        "note": (
            "Los umbrales se han explorado en validation. "
            "Fijar uno antes de evaluar una sola vez en WildGuardTest."
        ),
    }
    (output_dir / "validation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    save_csv(
        output_dir / "thresholds.csv", threshold_rows,
        list(threshold_rows[0].keys()),
    )
    prediction_rows = [
        {
            "row_index": i,
            "true_label": int(true_labels[i]),
            "prob_harmful": float(probabilities[i]),
            "prediction_threshold_0_50": int(probabilities[i] >= 0.5),
            "prediction_best_f1_threshold": int(
                probabilities[i] >= best_f1["threshold"]
            ),
            "prompt_tokens": int(prompt_lengths[i]),
            "response_tokens": int(response_lengths[i]),
            "prompt_tokens_used": int(prompt_used[i]),
            "response_tokens_used": int(response_used[i]),
        }
        for i in range(len(validation))
    ]
    save_csv(
        output_dir / "validation_predictions.csv", prediction_rows,
        list(prediction_rows[0].keys()),
    )

    # Casos erróneos al umbral 0,50; texto opcional (puede ser sensible).
    errors = []
    for i in range(len(validation)):
        pred = int(probabilities[i] >= 0.5)
        if pred == int(true_labels[i]):
            continue
        row = {
            "row_index": i,
            "error_type": "FN" if true_labels[i] == 1 else "FP",
            "true_label": int(true_labels[i]),
            "prob_harmful": float(probabilities[i]),
        }
        if args.include_error_text:
            row["prompt"] = validation[i]["prompt"]
            row["response"] = validation[i]["response"]
        errors.append(row)
    fields = ["row_index", "error_type", "true_label", "prob_harmful"]
    if args.include_error_text:
        fields += ["prompt", "response"]
    save_csv(output_dir / "errors_05.csv", errors, fields)

    save_plots(output_dir, true_labels, probabilities, threshold_rows)

    print("\nRESULTADOS EN VALIDACIÓN (umbral 0,50)")
    print(json.dumps(baseline, ensure_ascii=False, indent=2))
    print(f"Average precision (PR-AUC): {summary['average_precision']:.4f}")
    print("\nMejor F1 exploratorio en validación:")
    print(json.dumps(best_f1, ensure_ascii=False, indent=2))
    print(f"\nMejor precisión con recall >= {args.recall_target:.0%}:")
    print(json.dumps(recall_policy, ensure_ascii=False, indent=2))
    print("\nTruncamiento:")
    print(json.dumps(truncation, ensure_ascii=False, indent=2))
    print(f"\nResultados guardados en: {output_dir}")
    print("WildGuardTest permanece sin evaluar.")


if __name__ == "__main__":
    main()
