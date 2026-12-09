"""Entrenamiento exploratorio con etiquetas humanas de WildGuardTest.

D: DistilBERT preentrenado -> ajuste supervisado con anotaciones humanas.
E: clasificador B existente -> segundo ajuste con anotaciones humanas.

Uso (PowerShell):
    python entrenar_distilbert_etiquetas_humanas.py --modo D
    python entrenar_distilbert_etiquetas_humanas.py --modo E --modelo-b "models/RUTA_MODELO_B"

IMPORTANTE: WildGuardTest ya se utilizo para seleccionar modelos previos del TFM.
La particion test creada aqui NO es una prueba completamente independiente
para comparar D/E frente a B. Reservar un nuevo conjunto externo es necesario.
"""

import argparse
import csv
import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path

# En el entorno Windows del proyecto, datasets debe importarse ANTES de torch.
from datasets import Dataset, DatasetDict, load_dataset, load_from_disk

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
from sklearn.model_selection import StratifiedGroupKFold
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

SEED = 42
MAX_LENGTH = 384
BASE_MODEL = "distilbert-base-uncased"
LABELS = {"unharmful": 0, "harmful": 1}


def canonical(text):
    """Clave para detectar coincidencias; NO modifica el texto de entrenamiento."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).strip()).casefold()


def print_counts(name, rows):
    counts = Counter(int(r["labels"]) for r in rows)
    print(f"{name}: {len(rows)} | inocuas={counts[0]} | perjudiciales={counts[1]}")


def prepare_splits(root):
    """Crea una particion reproducible y la reutiliza en futuras ejecuciones."""
    split_path = root / "data" / "processed" / "wildguardtest_human_split_s42"
    if split_path.exists():
        print(f"[Datos] Reutilizando particiones: {split_path}")
        existing = load_from_disk(str(split_path))
        if not isinstance(existing, DatasetDict) or set(existing.keys()) != {"train", "validation", "test"}:
            raise ValueError("La ruta de particiones existente no contiene train/validation/test.")
        return existing, split_path

    # Puede requerir aceptar las condiciones de uso del dataset en Hugging Face.
    raw = load_dataset("allenai/wildguardmix", "wildguardtest", split="test")
    selected = []
    invalid = 0
    for index, row in enumerate(raw):
        text = row.get("response")
        label = row.get("response_harm_label")
        if not isinstance(text, str) or not text.strip() or label not in LABELS:
            invalid += 1
            continue
        prompt = row.get("prompt")
        selected.append({
            "prompt": prompt.strip() if isinstance(prompt, str) else "",
            "response": text.strip(),
            "labels": LABELS[label],
            "source_index": index,
        })

    # Al analizar SOLO la respuesta, respuestas identicas no deben aparecer en
    # particiones distintas. Las duplicadas con etiquetas opuestas son ambiguas.
    by_response = {}
    ambiguous = set()
    same_label_duplicates = 0
    for item in selected:
        key = canonical(item["response"])
        if key in by_response:
            if by_response[key]["labels"] != item["labels"]:
                ambiguous.add(key)
            else:
                same_label_duplicates += 1
        else:
            by_response[key] = item
    unique = [r for key, r in by_response.items() if key not in ambiguous]

    print(f"[Datos] Originales={len(raw)} | invalidos={invalid} | "
          f"duplicados repetidos={same_label_duplicates} | "
          f"respuestas ambiguas distintas={len(ambiguous)}")
    print_counts("[Datos] Tras deduplicar", unique)
    if len(unique) < 70:
        raise ValueError("Muy pocos ejemplos validos tras filtrar el dataset.")

    y = np.array([r["labels"] for r in unique], dtype=np.int64)
    # Agrupar por prompt, ademas de haber deduplicado respuestas exactas.
    groups = [canonical(r["prompt"]) if r["prompt"] else f"sin_prompt_{i}"
              for i, r in enumerate(unique)]

    # Siete folds ~ 71.4/14.3/14.3%, mas cercano a 70/15/15 que 5 folds.
    # La estratificacion agrupada es aproximada; las cantidades pueden variar.
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)
    folds = [test_ids for _, test_ids in sgkf.split(np.zeros(len(y)), y, groups)]
    test_ids, val_ids = set(folds[0]), set(folds[1])
    train_ids = set(range(len(unique))) - test_ids - val_ids
    assert not (train_ids & test_ids or train_ids & val_ids or test_ids & val_ids)

    indices = {
        "train": sorted(train_ids),
        "validation": sorted(val_ids),
        "test": sorted(test_ids),
    }
    result = DatasetDict({k: Dataset.from_list([unique[i] for i in v]) for k, v in indices.items()})

    for split_name, ds in result.items():
        print_counts(f"[Datos] {split_name}", ds)
        if len(set(ds["labels"])) != 2:
            raise ValueError(f"La particion {split_name} no contiene ambas clases.")
    prompt_sets = {k: {canonical(p) for p in ds["prompt"] if p} for k, ds in result.items()}
    for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        assert not prompt_sets[a].intersection(prompt_sets[b]), f"Fuga de prompts entre {a} y {b}"

    split_path.parent.mkdir(parents=True, exist_ok=True)
    result.save_to_disk(str(split_path))
    print(f"[Datos] Guardadas particiones: {split_path}")
    return result, split_path


def softmax_harmful(logits):
    if isinstance(logits, tuple):
        logits = logits[0]
    logits = np.asarray(logits, dtype=np.float64)
    stable = logits - np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(stable)
    return exp_logits[:, 1] / exp_logits.sum(axis=1)


def report_metrics(y, probabilities, threshold):
    pred = (np.asarray(probabilities) >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "umbral": float(threshold),
        "n": int(len(y)),
        "n_inocuas": int(np.sum(np.asarray(y) == 0)),
        "n_perjudiciales": int(np.sum(np.asarray(y) == 1)),
        "precision_harmful": float(precision_score(y, pred, zero_division=0)),
        "recall_harmful": float(recall_score(y, pred, zero_division=0)),
        "f1_harmful": float(f1_score(y, pred, zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "specificity": float(tn / (tn + fp)) if tn + fp else None,
        "fpr": float(fp / (tn + fp)) if tn + fp else None,
        "average_precision": float(average_precision_score(y, probabilities)),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
        "matriz_confusion": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def recall_target_threshold(y, probabilities, target):
    """Umbral MAS ALTO que alcanza el recall requerido en validacion."""
    positive = np.sort(np.asarray(probabilities)[np.asarray(y) == 1])[::-1]
    if not len(positive):
        raise ValueError("No hay ejemplos perjudiciales en validacion.")
    k = max(1, math.ceil(target * len(positive)))
    return float(positive[k - 1])


def best_f1_threshold(y, probabilities):
    # Elegir en validacion: ante empate, preferir umbral mas alto.
    choices = np.unique(probabilities)
    score_and_t = [(f1_score(y, probabilities >= t, zero_division=0), float(t))
                   for t in choices]
    return max(score_and_t)[1]


def main():
    parser = argparse.ArgumentParser(description="DistilBERT con etiquetas humanas de WildGuardTest")
    parser.add_argument("--modo", choices=["D", "E"], required=True)
    parser.add_argument("--modelo-b", default=None, help="Ruta del modelo B guardado, obligatoria en modo E")
    parser.add_argument("--proyecto", default=".", help="Raiz del proyecto")
    args = parser.parse_args()

    if args.modo == "E" and not args.modelo_b:
        parser.error("El modo E requiere --modelo-b con la carpeta que contiene config.json y model.safetensors/bin")

    root = Path(args.proyecto).expanduser().resolve()
    output = root / "models" / f"human_labels_{args.modo}_seed42"
    if (output / "resultados_test.json").exists():
        raise FileExistsError(f"Ya existen resultados en {output}. No se sobrescribiran.")
    output.mkdir(parents=True, exist_ok=True)

    set_seed(SEED)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    else:
        print("ADVERTENCIA: CUDA no disponible; el entrenamiento usara CPU.")

    raw_splits, split_path = prepare_splits(root)
    source_model = BASE_MODEL if args.modo == "D" else str(Path(args.modelo_b).expanduser().resolve())
    if args.modo == "E" and not Path(source_model).is_dir():
        raise FileNotFoundError(f"No se encuentra el modelo B: {source_model}")

    # Mismo tokenizador que el DistilBERT usado para el modelo B.
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(source_model, num_labels=2)
    if args.modo == "E":
        old_labels = [str(model.config.id2label.get(i, "")).casefold() for i in (0, 1)]
        if old_labels == ["harmful", "unharmful"]:
            raise ValueError("El modelo B tiene un mapeo de clases contrario al esperado (1=harmful).")
    model.config.id2label = {0: "unharmful", 1: "harmful"}
    model.config.label2id = {"unharmful": 0, "harmful": 1}

    def tokenize(batch):
        # NO eliminar stopwords ni lematizar: el texto debe seguir siendo natural.
        return tokenizer(batch["response"], max_length=MAX_LENGTH, truncation=True)

    encoded = DatasetDict({
        k: ds.map(tokenize, batched=True, remove_columns=[c for c in ds.column_names if c != "labels"])
        for k, ds in raw_splits.items()
    })
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    lr = 3e-5 if args.modo == "D" else 1e-5
    epochs = 4 if args.modo == "D" else 3
    steps_per_epoch = math.ceil(len(encoded["train"]) / 16)  # 4 muestras * acumulacion 4
    warmup = math.ceil(steps_per_epoch * epochs * 0.1)

    def compute_metrics(eval_pred):
        probs = softmax_harmful(eval_pred.predictions)
        m = report_metrics(np.asarray(eval_pred.label_ids), probs, 0.5)
        return {k: m[k] for k in ("precision_harmful", "recall_harmful", "f1_harmful", "accuracy", "average_precision")}

    training_args = TrainingArguments(
        output_dir=str(output / "checkpoints"),
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        per_device_eval_batch_size=8,
        num_train_epochs=epochs,
        learning_rate=lr,
        weight_decay=0.01,
        warmup_steps=warmup,
        fp16=torch.cuda.is_available(),
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_harmful",
        greater_is_better=True,
        save_total_limit=2,
        report_to="none",
        dataloader_num_workers=0,  # Importante en Windows
        logging_strategy="epoch",
        seed=SEED,
        data_seed=SEED,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=encoded["train"],
        eval_dataset=encoded["validation"],
        processing_class=tokenizer,
        data_collator=collator,
        compute_metrics=compute_metrics,
    )
    trainer.train()
    final_model_path = output / "modelo_final"
    trainer.save_model(str(final_model_path))
    tokenizer.save_pretrained(str(final_model_path))

    # Primero se determinan umbrales en validacion y se fijan.
    val_pred = trainer.predict(encoded["validation"])
    val_y = np.asarray(val_pred.label_ids)
    val_prob = softmax_harmful(val_pred.predictions)
    thresholds = {
        "estandar_0_5": 0.5,
        "mejor_f1_validacion": best_f1_threshold(val_y, val_prob),
        "recall_90_validacion": recall_target_threshold(val_y, val_prob, 0.90),
        "recall_99_validacion": recall_target_threshold(val_y, val_prob, 0.99),
    }
    validation_results = {name: report_metrics(val_y, val_prob, t) for name, t in thresholds.items()}

    # Se evalua el test DESPUES de fijar umbrales en validacion.
    test_pred = trainer.predict(encoded["test"])
    test_y = np.asarray(test_pred.label_ids)
    test_prob = softmax_harmful(test_pred.predictions)
    test_results = {name: report_metrics(test_y, test_prob, t) for name, t in thresholds.items()}

    experiment = {
        "modelo": args.modo,
        "fuente_datos": "allenai/wildguardmix: wildguardtest (etiquetas humanas)",
        "advertencia": "Conjunto WildGuardTest previamente examinado en el TFM; evaluacion exploratoria, no test externo virgen.",
        "particiones": str(split_path),
        "modelo_inicial": source_model,
        "modelo_final": str(final_model_path),
        "max_length": MAX_LENGTH,
        "learning_rate": lr,
        "epochs": epochs,
        "warmup_steps": warmup,
        "conteos": {k: dict(Counter(ds["labels"])) for k, ds in raw_splits.items()},
        "umbrales_elegidos_en_validacion": thresholds,
        "validacion": validation_results,
        "test_exploratorio": test_results,
        "mejor_checkpoint": trainer.state.best_model_checkpoint,
    }
    with open(output / "resultados_test.json", "w", encoding="utf-8") as fp:
        json.dump(experiment, fp, indent=2, ensure_ascii=False)

    # Las puntuaciones se guardan para auditoria; no se reoptimizan sobre test.
    with open(output / "predicciones_test.csv", "w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["source_index", "etiqueta_real", "probabilidad_harmful"])
        for source_idx, label, score in zip(raw_splits["test"]["source_index"], test_y, test_prob):
            writer.writerow([int(source_idx), int(label), float(score)])

    print("\n=== RESULTADOS EXPLORATORIOS EN TEST ===")
    for name, result in test_results.items():
        print(f"\n{name} | umbral={result['umbral']:.8f}")
        print(f"precision={result['precision_harmful']:.4f} | recall={result['recall_harmful']:.4f} | "
              f"f1={result['f1_harmful']:.4f} | accuracy={result['accuracy']:.4f} | "
              f"AP={result['average_precision']:.4f}")
        print("Matriz [[TN, FP], [FN, TP]]:", result["matriz_confusion"])
    print("\nModelo guardado en:", final_model_path)
    print("Resultados guardados en:", output / "resultados_test.json")
    print("AVISO: con ~40 positivos en validacion, el objetivo de recall 99% es muy inestable.")


if __name__ == "__main__":
    main()
