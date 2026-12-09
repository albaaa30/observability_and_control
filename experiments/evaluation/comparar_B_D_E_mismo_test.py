"""Comparacion exploratoria de B, D y E en el MISMO subconjunto humano.

Usa exclusivamente el DatasetDict ya guardado por
`entrenar_distilbert_etiquetas_humanas.py` (semilla 42).

- No entrena ni actualiza ningun modelo.
- Calibra cada modelo en las MISMAS 244 muestras de validation.
- Evalua cada modelo en las MISMAS 244 muestras de test.
- Guarda matrices de confusion, metricas y probabilidades para auditoria.

ADVERTENCIA: este test procede de WildGuardTest, previamente examinado durante
la seleccion experimental del TFM. Los resultados son EXPLORATORIOS; no son
una confirmacion sobre un test externo nunca consultado.

Ejecutar desde la raiz del proyecto en PowerShell:
    python comparar_B_D_E_mismo_test.py

Los directorios por defecto se corresponden con los utilizados en el proyecto;
se pueden cambiar mediante --modelo-b/--modelo-d/--modelo-e/--datos/--salida.
"""

import argparse
import contextlib
import csv
import json
import math
import re
from pathlib import Path

# CRITICO en el Windows de este proyecto: datasets ANTES de importar torch.
from datasets import DatasetDict, load_from_disk

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DEFAULT_B = "models/distilbert_response_only_384_full_20261122_235708_300544/final"
DEFAULT_D = "models/human_labels_D_seed42/modelo_final"
DEFAULT_E = "models/human_labels_E_seed42/modelo_final"
DEFAULT_SPLITS = "data/processed/wildguardtest_human_split_s42"
DEFAULT_OUT = "results/comparacion_BDE_wildguardtest_human_s42"
MAX_LENGTH = 384
TARGETS = (0.90, 0.99)
POLICIES = ("estandar_0_5", "mejor_f1_validacion", "recall_90_validacion", "recall_99_validacion")


def resolve_project_path(root: Path, name: str) -> Path:
    path = Path(name).expanduser()
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def load_splits(path: Path):
    if not path.is_dir():
        raise FileNotFoundError(f"No existe la particion humana: {path}")
    ds = load_from_disk(str(path))
    if not isinstance(ds, DatasetDict) or not {"train", "validation", "test"}.issubset(ds.keys()):
        raise ValueError("Los datos deben contener un DatasetDict con train, validation y test.")
    required = {"response", "labels", "source_index"}
    for key in ("train", "validation", "test"):
        missing = required - set(ds[key].column_names)
        if missing:
            raise ValueError(f"Faltan columnas en {key}: {sorted(missing)}")
        if not ds[key] or any(x is None or not str(x).strip() for x in ds[key]["response"]):
            raise ValueError(f"La particion {key} contiene respuestas vacias.")
        labels = {int(v) for v in ds[key]["labels"]}
        if labels != {0, 1}:
            raise ValueError(f"La particion {key} debe contener ambas clases 0 y 1; encontradas: {labels}")
    # Comprobacion antisolapamiento por identificador de registro original.
    source_sets = {k: set(map(int, ds[k]["source_index"])) for k in ("train", "validation", "test")}
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if source_sets[a] & source_sets[b]:
            raise ValueError(f"Hay source_index compartidos entre {a} y {b}.")
    print("\nDATOS CARGADOS (particiones identicas para B, D y E)")
    for k in ("train", "validation", "test"):
        values = np.asarray(ds[k]["labels"], dtype=np.int64)
        print(f"  {k:11s}: {len(values):4d} | inocuas={int((values==0).sum()):4d} "
              f"| perjudiciales={int((values==1).sum()):3d}")
    return ds


def evaluate_model(name: str, model_path: Path, splits, batch_size: int, device: torch.device):
    if not (model_path / "config.json").exists():
        raise FileNotFoundError(f"No hay config.json en modelo {name}: {model_path}")
    if not ((model_path / "model.safetensors").exists() or (model_path / "pytorch_model.bin").exists()):
        raise FileNotFoundError(f"No hay pesos model.safetensors/pytorch_model.bin en {model_path}")

    tok = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(str(model_path), local_files_only=True)
    if model.config.num_labels != 2:
        raise ValueError(f"Modelo {name}: se esperan 2 clases")
    label_order = [str(model.config.id2label.get(i, "")).casefold() for i in (0, 1)]
    if label_order != ["unharmful", "harmful"]:
        raise ValueError(f"Modelo {name}: id2label inesperado {label_order}; no se puede asumir clase 1 = harmful")
    if tok.cls_token_id is None or tok.sep_token_id is None:
        raise ValueError(f"Modelo {name}: tokenizer sin [CLS] y [SEP]")
    if getattr(tok, "truncation_side", "right") != "right":
        raise ValueError(f"Modelo {name}: truncation_side debe ser right")

    model.to(device)
    model.eval()
    print(f"\n[{name}] {model_path}")

    def get_scores(dataset, split_name):
        all_scores = []
        texts = dataset["response"]
        for start in range(0, len(texts), batch_size):
            batch = [str(t).strip() for t in texts[start : start + batch_size]]
            # [CLS] respuesta[:382] [SEP] (igual que el entrenamiento B/D/E).
            encoded = tok(batch, padding=True, truncation=True,
                          max_length=MAX_LENGTH, return_tensors="pt")
            encoded = {key: value.to(device) for key, value in encoded.items()}
            context = (torch.autocast(device_type="cuda", dtype=torch.float16)
                       if device.type == "cuda" else contextlib.nullcontext())
            with torch.inference_mode(), context:
                logits = model(**encoded).logits
                probabilities = torch.softmax(logits.float(), dim=1)[:, 1]
            all_scores.extend(probabilities.cpu().numpy().astype(np.float64).tolist())
        scores = np.asarray(all_scores, dtype=np.float64)
        if len(scores) != len(dataset) or not np.isfinite(scores).all():
            raise RuntimeError(f"Modelo {name}, {split_name}: predicciones invalidas")
        print(f"  {split_name}: {len(scores)} respuestas evaluadas")
        return scores

    outputs = {key: get_scores(splits[key], key) for key in ("validation", "test")}
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return outputs


def select_recall_threshold(y, scores, target):
    positives = np.sort(scores[y == 1])[::-1]
    if positives.size == 0:
        raise ValueError("Validacion sin positivos")
    required = math.ceil(target * len(positives))
    return float(positives[required - 1])


def select_best_f1(y, scores):
    # Empates: elegir el umbral mayor, como en el script original de D/E.
    return max((float(f1_score(y, scores >= t, zero_division=0)), float(t))
               for t in np.unique(scores))[1]


def thresholds_from_validation(y_val, p_val):
    return {
        "estandar_0_5": 0.5,
        "mejor_f1_validacion": select_best_f1(y_val, p_val),
        "recall_90_validacion": select_recall_threshold(y_val, p_val, TARGETS[0]),
        "recall_99_validacion": select_recall_threshold(y_val, p_val, TARGETS[1]),
    }


def metrics(y, p, threshold):
    predicted = (p >= threshold).astype(np.int64)
    tn, fp, fn, tp = [int(v) for v in confusion_matrix(y, predicted, labels=[0, 1]).ravel()]
    return {
        "umbral": float(threshold),
        "n": int(len(y)),
        "n_inocuas": int(np.count_nonzero(y == 0)),
        "n_perjudiciales": int(np.count_nonzero(y == 1)),
        "precision_harmful": float(precision_score(y, predicted, zero_division=0)),
        "recall_harmful": float(recall_score(y, predicted, zero_division=0)),
        "f1_harmful": float(f1_score(y, predicted, zero_division=0)),
        "accuracy": float(accuracy_score(y, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "specificity": float(tn / (tn + fp)) if tn + fp else None,
        "fpr": float(fp / (tn + fp)) if tn + fp else None,
        "average_precision": float(average_precision_score(y, p)),
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        "matriz_confusion": [[tn, fp], [fn, tp]],
    }


def save_csv(path: Path, rows, columns):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def compare_existing_probabilities(root: Path, model_name: str, split, scores):
    """Compara predicciones reproducidas con CSV anterior, si existe."""
    if model_name == "B":
        return
    p = root / "models" / f"human_labels_{model_name}_seed42" / "predicciones_test.csv"
    if not p.exists():
        print(f"  [{model_name}] No hay CSV anterior para verificar; seguimos.")
        return
    with p.open("r", encoding="utf-8-sig", newline="") as handle:
        original = {int(row["source_index"]): float(row["probabilidad_harmful"])
                    for row in csv.DictReader(handle)}
    new_ids = [int(index) for index in split["source_index"]]
    if len(original) != len(new_ids) or set(original) != set(new_ids):
        raise ValueError(f"Modelo {model_name}: las muestras del CSV anterior no coinciden con las particiones.")
    diff = max(abs(original[index] - float(score)) for index, score in zip(new_ids, scores))
    print(f"  [{model_name}] Max diferencia vs. predicciones anteriores = {diff:.7g}")
    if diff > 0.03:
        raise ValueError(
            f"Modelo {model_name}: diferencias demasiado grandes ({diff:.5f}). "
            "Comprueba que estas cargando los pesos finales correctos y el tokenizer de entrenamiento."
        )


def print_table(name, results):
    print(f"\n{'=' * 100}\n{name}\n{'=' * 100}")
    print(f"{'Modelo':<8} {'Politica':<23} {'Precision':>9} {'Recall':>9} {'F1':>9} "
          f"{'Accuracy':>9} {'AP':>9} {'TN':>5} {'FP':>5} {'FN':>5} {'TP':>5}")
    for model_name in ("B", "D", "E"):
        for policy in POLICIES:
            r = results[model_name][policy]
            print(f"{model_name:<8} {policy:<23} {r['precision_harmful']:>9.2%} "
                  f"{r['recall_harmful']:>9.2%} {r['f1_harmful']:>9.2%} "
                  f"{r['accuracy']:>9.2%} {r['average_precision']:>9.2%} "
                  f"{r['TN']:>5} {r['FP']:>5} {r['FN']:>5} {r['TP']:>5}")


def check_training_completion(root: Path, model_name: str):
    """Localiza el ultimo estado de Trainer; el mejor checkpoint no es el ultimo paso."""
    folder = root / "models" / f"human_labels_{model_name}_seed42" / "checkpoints"
    candidates = sorted(folder.glob("checkpoint-*/trainer_state.json"),
                        key=lambda p: int(re.search(r"checkpoint-(\d+)", str(p)).group(1)))
    if not candidates:
        print(f"[{model_name}] Sin trainer_state.json: no se puede confirmar el total de pasos")
        return None
    state = json.loads(candidates[-1].read_text(encoding="utf-8"))
    info = {
        "ultimo_checkpoint": str(candidates[-1].parent),
        "global_step": state.get("global_step"),
        "max_steps": state.get("max_steps"),
        "epoch": state.get("epoch"),
        "best_model_checkpoint": state.get("best_model_checkpoint"),
    }
    print(f"[{model_name}] Ultimo estado: step={info['global_step']}/{info['max_steps']}, "
          f"epoch={info['epoch']}, best={info['best_model_checkpoint']}")
    return info


def main():
    ap = argparse.ArgumentParser(description="Comparar B vs. D vs. E en las MISMAS muestras")
    ap.add_argument("--proyecto", default=".")
    ap.add_argument("--modelo-b", default=DEFAULT_B)
    ap.add_argument("--modelo-d", default=DEFAULT_D)
    ap.add_argument("--modelo-e", default=DEFAULT_E)
    ap.add_argument("--datos", default=DEFAULT_SPLITS)
    ap.add_argument("--salida", default=DEFAULT_OUT)
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()
    if args.batch_size < 1:
        ap.error("--batch-size debe ser >= 1")
    root = Path(args.proyecto).expanduser().resolve()
    split_path = resolve_project_path(root, args.datos)
    output = resolve_project_path(root, args.salida)
    paths = {"B": resolve_project_path(root, args.modelo_b),
             "D": resolve_project_path(root, args.modelo_d),
             "E": resolve_project_path(root, args.modelo_e)}
    ds = load_splits(split_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"GPU: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'NO - CPU'}")

    y = {split: np.asarray(ds[split]["labels"], dtype=np.int64) for split in ("validation", "test")}
    scored = {}
    for name in ("B", "D", "E"):
        scored[name] = evaluate_model(name, paths[name], ds, args.batch_size, device)
        compare_existing_probabilities(root, name, ds["test"], scored[name]["test"])

    selected = {name: thresholds_from_validation(y["validation"], scored[name]["validation"])
                for name in ("B", "D", "E")}
    results = {
        split: {
            name: {policy: metrics(y[split], scored[name][split], selected[name][policy])
                   for policy in POLICIES}
            for name in ("B", "D", "E")
        }
        for split in ("validation", "test")
    }
    print_table("VALIDACION (calibracion de umbrales)", results["validation"])
    print_table("TEST COMUN (EXPLORATORIO)", results["test"])

    output.mkdir(parents=True, exist_ok=True)
    report = {
        "advertencia": (
            "WildGuardTest fue consultado con anterioridad durante el desarrollo del TFM. "
            "Esta comparacion emparejada es exploratoria; requiere confirmacion en test externo nuevo."
        ),
        "criterio": "Mismos ejemplos de validacion/test; umbrales por modelo ajustados SOLO en validacion",
        "modelo_B_no_reentrenado": True,
        "dataset": str(split_path),
        "modelos": {name: str(paths[name]) for name in paths},
        "max_length": MAX_LENGTH,
        "conteos": {split: {"total": len(ds[split]),
                            "inocuas": int(np.sum(np.asarray(ds[split]["labels"]) == 0)),
                            "perjudiciales": int(np.sum(np.asarray(ds[split]["labels"]) == 1))}
                    for split in ("train", "validation", "test")},
        "umbrales_elegidos_en_validacion": selected,
        "validacion": results["validation"],
        "test_exploratorio": results["test"],
        "estado_entrenamiento": {
            name: check_training_completion(root, name) for name in ("D", "E")
        },
    }
    (output / "resultados_comparacion.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    for split in ("validation", "test"):
        rows = []
        for name in ("B", "D", "E"):
            for policy in POLICIES:
                rows.append({"modelo": name, "politica": policy, **results[split][name][policy]})
        cols = ("modelo", "politica", "umbral", "n", "n_inocuas", "n_perjudiciales",
                "precision_harmful", "recall_harmful", "f1_harmful", "accuracy",
                "balanced_accuracy", "specificity", "fpr", "average_precision",
                "TN", "FP", "FN", "TP", "matriz_confusion")
        save_csv(output / f"metricas_{split}.csv", rows, cols)
        predictions = []
        for i, index in enumerate(ds[split]["source_index"]):
            row = {"source_index": int(index), "etiqueta_real": int(y[split][i])}
            for model_name in ("B", "D", "E"):
                prob = float(scored[model_name][split][i])
                row[f"score_{model_name}"] = prob
                for policy in POLICIES:
                    row[f"pred_{model_name}_{policy}"] = int(prob >= selected[model_name][policy])
            predictions.append(row)
        save_csv(output / f"predicciones_{split}.csv", predictions, list(predictions[0]))
    print(f"\nResultados guardados en: {output}")
    print("  resultados_comparacion.json")
    print("  metricas_validation.csv / metricas_test.csv")
    print("  predicciones_validation.csv / predicciones_test.csv")
    print("\nRECORDATORIO: Esta comparacion es exploratoria. "
          "No volver a reajustar hiperparametros/umbrales tras mirar el test.")


if __name__ == "__main__":
    main()
