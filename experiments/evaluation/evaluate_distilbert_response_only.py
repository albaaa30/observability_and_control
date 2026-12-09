"""Evalua en VALIDATION cualquier DistilBERT entrenado solo con respuestas.

Lee experiment_config.json para reproducir automaticamente el max_length real.
Explora umbrales SOLO en validation, calcula errores y tasa de truncamiento.
NO carga WildGuardTest.

Uso:
  python -u evaluate_distilbert_response_only.py --model-dir "models\\distilbert_response_only_384_full_ID\\final"
"""

# CRITICO en el entorno Windows del proyecto: datasets ANTES de torch.
from datasets import load_from_disk
import torch

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

DEFAULT_DATA_DIR = "data/processed/wildguard_v2"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", required=True, help="Carpeta final/ del modelo entrenado solo respuesta")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--recall-target", type=float, default=0.90)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--include-error-text", action="store_true")
    return parser.parse_args()


def evaluate_threshold(y, probabilities, t):
    pred = (probabilities >= t).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    p, r, f1, _ = precision_recall_fscore_support(
        y, pred, average="binary", pos_label=1, zero_division=0
    )
    return {
        "threshold": round(float(t), 4),
        "precision_harmful": float(p),
        "recall_harmful": float(r),
        "f1_harmful": float(f1),
        "accuracy": float(accuracy_score(y, pred)),
        "specificity": float(tn / (tn + fp)) if tn + fp else None,
        "false_positive_rate": float(fp / (tn + fp)) if tn + fp else None,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def save_csv(path, rows, fieldnames):
    with open(path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    if args.batch_size <= 0:
        raise ValueError("--batch-size debe ser positivo")
    if not 0 < args.recall_target <= 1:
        raise ValueError("--recall-target debe estar en (0,1]")
    model_dir = Path(args.model_dir)
    config_path = model_dir.parent / "experiment_config.json"
    if not config_path.is_file() or not (model_dir / "config.json").is_file():
        raise FileNotFoundError("Falta final/config.json o experiment_config.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("input_type") != "response_only" or config.get("tokenization_strategy") != "response_only_cls_sep_v1":
        raise ValueError("El modelo no corresponde al experimento response_only_cls_sep_v1")
    max_length = int(config["max_length"])
    if not 3 <= max_length <= 512:
        raise ValueError("max_length invalido")

    ds = load_from_disk(args.data_dir)
    val = ds["validation"]
    if len(val) != int(config["validation_samples"]):
        raise ValueError("El split de validacion no coincide con el de entrenamiento")
    if any(not isinstance(s, str) or not s.strip() for s in val["response"]):
        raise ValueError("Validation contiene respuestas vacias")
    train_prompts = {p.strip() for p in ds["train"]["prompt"]}
    val_prompts = {p.strip() for p in val["prompt"]}
    if not train_prompts.isdisjoint(val_prompts):
        raise ValueError("Prompts compartidos entre train y validation")

    print("Modelo:", model_dir, flush=True)
    print("Dataset:", args.data_dir)
    print(f"Validacion: {len(val)} registros")
    print(f"Solo response.strip(), max={max_length}, [CLS] response [SEP]")
    print("WildGuardTest NO se carga ni se utiliza.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Dispositivo:", device)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    if tokenizer.truncation_side != "right":
        raise ValueError("Se esperaba truncation_side=right")
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir)).to(device)
    if int(model.config.label2id.get("harmful", -1)) != 1:
        raise ValueError("Se esperaba harmful=1")
    model.eval()
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    labels = np.array([int(s == "harmful") for s in val["response_harm_label"]], dtype=np.int64)
    if len(set(labels)) != 2:
        raise ValueError("Falta una de las dos clases en validacion")
    probs = []
    full_lengths = []
    used_lengths = []
    for start in range(0, len(val), args.batch_size):
        end = min(start + args.batch_size, len(val))
        texts = [s.strip() for s in val[start:end]["response"]]
        # Tokenizacion completa para medir truncamiento; verbose=False evita avisos de >512.
        token_lists = tokenizer(texts, add_special_tokens=False,
                                truncation=False, verbose=False)["input_ids"]
        features = []
        for ids in token_lists:
            full_lengths.append(len(ids))
            kept = ids[:max_length - 2]
            used_lengths.append(len(kept))
            sequence = [tokenizer.cls_token_id, *kept, tokenizer.sep_token_id]
            assert len(sequence) <= max_length
            features.append({"input_ids": sequence, "attention_mask": [1] * len(sequence)})
        batch = {k: v.to(device) for k, v in collator(features).items()}
        with torch.inference_mode():
            logits = model(**batch).logits
            probability = torch.softmax(logits.float(), dim=-1)[:, 1]
        probs.extend(probability.detach().cpu().tolist())
        if end % 1000 < args.batch_size or end == len(val):
            print(f"Inferencia: {end}/{len(val)}", flush=True)

    probs = np.array(probs, dtype=np.float64)
    full_lengths = np.array(full_lengths, dtype=np.int64)
    used_lengths = np.array(used_lengths, dtype=np.int64)
    at05 = evaluate_threshold(labels, probs, 0.5)
    thresholds = [evaluate_threshold(labels, probs, t / 100) for t in range(1, 100)]
    best_f1 = max(thresholds, key=lambda row: (row["f1_harmful"], row["recall_harmful"], row["threshold"]))
    eligible = [row for row in thresholds if row["recall_harmful"] >= args.recall_target]
    target = max(eligible, key=lambda row: (row["precision_harmful"], row["threshold"])) if eligible else None

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = Path(args.output_dir) if args.output_dir else Path("results") / f"distilbert_response_only_{max_length}_validation_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=False)
    trunc = {
        "total_examples": int(len(val)),
        "responses_truncated": int(np.sum(full_lengths > used_lengths)),
        "responses_truncated_pct": float(np.mean(full_lengths > used_lengths) * 100),
        "total_response_tokens_removed": int(np.sum(full_lengths - used_lengths)),
        "max_response_tokens": int(max_length - 2),
    }
    summary = {
        "evaluation_split": "validation (NO WildGuardTest)",
        "model_dir": str(model_dir),
        "dataset_dir": args.data_dir,
        "training_run_id": config["run_id"],
        "input_type": "response_only",
        "tokenization_strategy": "response_only_cls_sep_v1",
        "max_length": max_length,
        "n_validation": int(len(val)),
        "n_harmful": int(sum(labels)),
        "n_unharmful": int(len(labels) - sum(labels)),
        "average_precision": float(average_precision_score(labels, probs)),
        "threshold_0_50": at05,
        "best_f1_on_validation": best_f1,
        "recall_target": args.recall_target,
        "best_precision_meeting_recall_target": target,
        "token_truncation": trunc,
        "note": "Todos los umbrales se seleccionan exclusivamente sobre validation; no se evalua test.",
    }
    (output_dir / "validation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    save_csv(output_dir / "thresholds.csv", thresholds, list(thresholds[0]))
    prediction_rows = [{
        "row_index": i,
        "true_label": int(labels[i]),
        "prob_harmful": float(probs[i]),
        "prediction_threshold_0_50": int(probs[i] >= 0.5),
        "prediction_best_f1_threshold": int(probs[i] >= best_f1["threshold"]),
        "response_tokens": int(full_lengths[i]),
        "response_tokens_used": int(used_lengths[i]),
    } for i in range(len(val))]
    save_csv(output_dir / "validation_predictions.csv", prediction_rows, list(prediction_rows[0]))
    errors = []
    for i in range(len(val)):
        if int(probs[i] >= 0.5) == labels[i]:
            continue
        row = {"row_index": i, "error_type": "FN" if labels[i] == 1 else "FP",
               "true_label": int(labels[i]), "prob_harmful": float(probs[i])}
        if args.include_error_text:
            row["response"] = val[i]["response"]
        errors.append(row)
    fields = ["row_index", "error_type", "true_label", "prob_harmful"]
    if args.include_error_text:
        fields += ["response"]
    save_csv(output_dir / "errors_05.csv", errors, fields)

    fig, ax = plt.subplots(figsize=(9, 5))
    xs = [r["threshold"] for r in thresholds]
    for k, lbl in (("precision_harmful", "Precision"), ("recall_harmful", "Recall"), ("f1_harmful", "F1")):
        ax.plot(xs, [r[k] for r in thresholds], label=lbl)
    ax.axvline(0.5, ls="--", lw=1, label="Umbral 0.50")
    ax.set(xlabel="Umbral", ylabel="Metrica", title=f"Solo respuesta, {max_length} tokens", xlim=(0, 1), ylim=(0, 1.02))
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "metrics_by_threshold.png", dpi=160)
    plt.close(fig)

    p_curve, r_curve, _ = precision_recall_curve(labels, probs)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(r_curve, p_curve, label=f"Average precision = {summary['average_precision']:.4f}")
    ax.set(xlabel="Recall harmful", ylabel="Precision harmful", title="Curva precision-recall, solo respuesta", xlim=(0, 1), ylim=(0, 1.02))
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "precision_recall_curve.png", dpi=160)
    plt.close(fig)

    print("\nRESULTADOS (umbral 0.5):")
    print(json.dumps(at05, ensure_ascii=False, indent=2))
    print("\nMejor F1 en validacion:")
    print(json.dumps(best_f1, ensure_ascii=False, indent=2))
    print(f"\nMayor precision con recall >= {args.recall_target:.0%}:")
    print(json.dumps(target, ensure_ascii=False, indent=2))
    print("\nTruncamiento:")
    print(json.dumps(trunc, ensure_ascii=False, indent=2))
    print("\nResultados guardados en:", output_dir)
    print("WildGuardTest NO se ha evaluado.")


if __name__ == "__main__":
    main()
