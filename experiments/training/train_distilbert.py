
import argparse
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
from datasets import load_from_disk
import torch
import transformers
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
)
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)


# ============================================================
# CONFIGURACIÓN
# ============================================================

SEED = 42
MODEL_NAME = "distilbert/distilbert-base-uncased"
DATA_DIR = "data/processed/wildguard_v2"

PROMPT_TOKENS = 96
RESPONSE_TOKENS = 285
MAX_LENGTH = PROMPT_TOKENS + RESPONSE_TOKENS + 3

EPOCHS = 3
LEARNING_RATE = 2e-5
TRAIN_BATCH_SIZE = 4
EVAL_BATCH_SIZE = 8
GRADIENT_ACCUMULATION = 4
WARMUP_RATIO = 0.10

# Argumentos de ejecución
parser = argparse.ArgumentParser()
parser.add_argument(
    "--pilot",
    action="store_true",
    help="Entrenamiento piloto con menos ejemplos",
)
args = parser.parse_args()


# ============================================================
# 1. COMPROBAR GPU
# ============================================================

if not torch.cuda.is_available():
    raise RuntimeError("CUDA no está disponible")

print("GPU:", torch.cuda.get_device_name(0))


# ============================================================
# 2. CARGAR DATASET
# ============================================================

dataset = load_from_disk(DATA_DIR)

train_data = dataset["train"]
val_data = dataset["validation"]

if args.pilot:
    train_data = train_data.shuffle(seed=SEED).select(
        range(min(2000, len(train_data)))
    )
    val_data = val_data.shuffle(seed=SEED).select(
        range(min(500, len(val_data)))
    )

print("Train:", len(train_data))
print("Validation:", len(val_data))


# ============================================================
# 3. CALCULAR WARMUP STEPS
# ============================================================

# Número de batches por época
batches_per_epoch = math.ceil(
    len(train_data) / TRAIN_BATCH_SIZE
)

# Actualizaciones de los pesos por época
steps_per_epoch = math.ceil(
    batches_per_epoch / GRADIENT_ACCUMULATION
)

# Total estimado de pasos de optimización
total_steps = steps_per_epoch * EPOCHS

# 10 % del entrenamiento para warmup
warmup_steps = round(total_steps * WARMUP_RATIO)

print(f"Pasos de optimización estimados: {total_steps}")
print(f"Warmup steps: {warmup_steps}")


# ============================================================
# 4. CREAR DIRECTORIO ÚNICO PARA CADA EXPERIMENTO
# ============================================================

run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

experiment_type = "pilot" if args.pilot else "full"

output_dir = Path(
    "models"
) / f"distilbert_{experiment_type}_{run_id}"

output_dir.mkdir(parents=True, exist_ok=False)

print(f"Directorio del experimento: {output_dir}")


# ============================================================
# 5. GUARDAR CONFIGURACIÓN DEL EXPERIMENTO
# ============================================================

experiment_config = {
    "run_id": run_id,
    "experiment_type": experiment_type,
    "model_name": MODEL_NAME,
    "dataset": DATA_DIR,
    "train_samples": len(train_data),
    "validation_samples": len(val_data),
    "seed": SEED,
    "epochs": EPOCHS,
    "learning_rate": LEARNING_RATE,
    "train_batch_size": TRAIN_BATCH_SIZE,
    "eval_batch_size": EVAL_BATCH_SIZE,
    "gradient_accumulation": GRADIENT_ACCUMULATION,
    "effective_batch_size": (
        TRAIN_BATCH_SIZE * GRADIENT_ACCUMULATION
    ),
    "warmup_ratio": WARMUP_RATIO,
    "warmup_steps": warmup_steps,
    "estimated_total_steps": total_steps,
    "max_length": MAX_LENGTH,
    "prompt_tokens": PROMPT_TOKENS,
    "response_tokens": RESPONSE_TOKENS,
    "input_type": "prompt_response",
    "fp16": True,
    "pytorch_version": torch.__version__,
    "transformers_version": transformers.__version__,
}

(output_dir / "experiment_config.json").write_text(
    json.dumps(experiment_config, indent=2),
    encoding="utf-8",
)


# ============================================================
# 6. CARGAR TOKENIZER
# ============================================================

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


# ============================================================
# 7. TOKENIZAR PROMPT + RESPONSE
# ============================================================

def tokenize_batch(batch):
    prompts = tokenizer(
        batch["prompt"],
        add_special_tokens=False,
        truncation=True,
        max_length=PROMPT_TOKENS,
    )["input_ids"]

    responses = tokenizer(
        batch["response"],
        add_special_tokens=False,
        truncation=True,
        max_length=RESPONSE_TOKENS,
    )["input_ids"]

    input_ids = []

    for prompt_ids, response_ids in zip(
        prompts, responses
    ):
        ids = (
            [tokenizer.cls_token_id]
            + prompt_ids
            + [tokenizer.sep_token_id]
            + response_ids
            + [tokenizer.sep_token_id]
        )

        input_ids.append(ids)

    labels = [
        1 if label == "harmful" else 0
        for label in batch["response_harm_label"]
    ]

    return {
        "input_ids": input_ids,
        "attention_mask": [
            [1] * len(ids)
            for ids in input_ids
        ],
        "labels": labels,
    }


train_data = train_data.map(
    tokenize_batch,
    batched=True,
    remove_columns=train_data.column_names,
)

val_data = val_data.map(
    tokenize_batch,
    batched=True,
    remove_columns=val_data.column_names,
)


# ============================================================
# 8. CARGAR DISTILBERT
# ============================================================

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2,
    id2label={
        0: "unharmful",
        1: "harmful",
    },
    label2id={
        "unharmful": 0,
        "harmful": 1,
    },
)


# ============================================================
# 9. DEFINIR MÉTRICAS
# ============================================================

def compute_metrics(eval_pred):
    logits, labels = eval_pred

    predictions = np.argmax(logits, axis=1)

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            labels,
            predictions,
            average="binary",
            pos_label=1,
            zero_division=0,
        )
    )

    accuracy = accuracy_score(
        labels,
        predictions,
    )

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": float(accuracy),
    }


# ============================================================
# 10. CONFIGURAR ENTRENAMIENTO
# ============================================================

training_args = TrainingArguments(
    output_dir=str(output_dir),

    num_train_epochs=EPOCHS,
    learning_rate=LEARNING_RATE,

    per_device_train_batch_size=TRAIN_BATCH_SIZE,
    per_device_eval_batch_size=EVAL_BATCH_SIZE,
    gradient_accumulation_steps=GRADIENT_ACCUMULATION,

    warmup_steps=warmup_steps,
    weight_decay=0.01,

    fp16=True,

    eval_strategy="epoch",
    save_strategy="epoch",

    load_best_model_at_end=True,
    metric_for_best_model="f1",
    greater_is_better=True,

    save_total_limit=1,
    logging_steps=50,

    report_to="none",
    seed=SEED,
    data_seed=SEED,
    dataloader_num_workers=0,
)


# ============================================================
# 11. CREAR TRAINER
# ============================================================

trainer = Trainer(
    model=model,
    args=training_args,

    train_dataset=train_data,
    eval_dataset=val_data,

    processing_class=tokenizer,

    data_collator=DataCollatorWithPadding(
        tokenizer=tokenizer
    ),

    compute_metrics=compute_metrics,
)


# ============================================================
# 12. ENTRENAR
# ============================================================

print("\nIniciando entrenamiento...")

train_result = trainer.train()

# Guardar métricas del entrenamiento
(output_dir / "train_metrics.json").write_text(
    json.dumps(train_result.metrics, indent=2),
    encoding="utf-8",
)


# ============================================================
# 13. EVALUAR EL MEJOR MODELO
# ============================================================

metrics = trainer.evaluate()

print("\nRESULTADOS DE VALIDACIÓN:")
print(json.dumps(metrics, indent=2))

# Registrar qué checkpoint fue el mejor
experiment_config["best_checkpoint"] = (
    trainer.state.best_model_checkpoint
)

experiment_config["best_validation_f1"] = (
    trainer.state.best_metric
)

(output_dir / "experiment_config.json").write_text(
    json.dumps(experiment_config, indent=2),
    encoding="utf-8",
)

(output_dir / "validation_metrics.json").write_text(
    json.dumps(metrics, indent=2),
    encoding="utf-8",
)


# ============================================================
# 14. GUARDAR MEJOR MODELO FINAL
# ============================================================

final_dir = output_dir / "final"

trainer.save_model(str(final_dir))
tokenizer.save_pretrained(str(final_dir))

print(f"\nModelo guardado en: {final_dir}")
print(f"Resultados guardados en: {output_dir}")
print("Entrenamiento completado correctamente.")
