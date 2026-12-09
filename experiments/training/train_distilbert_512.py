"""Experimento independiente: DistilBERT con contexto de 512 tokens y
asignacion dinamica que prioriza la respuesta.

No modifica los modelos ni los resultados anteriores. Usa exclusivamente la
particion train/validation de data/processed/wildguard_v2; NO usa WildGuardTest.

Uso:
    python -u train_distilbert_512.py --pilot
    python -u train_distilbert_512.py
"""

import argparse
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
from datasets import load_from_disk
import torch
import transformers
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)


SEED = 42
MODEL_NAME = "distilbert/distilbert-base-uncased"
DATA_DIR = "data/processed/wildguard_v2"

MAX_LENGTH = 512
SPECIAL_TOKENS = 3  # [CLS] prompt [SEP] response [SEP]
PAYLOAD_BUDGET = MAX_LENGTH - SPECIAL_TOKENS
PROMPT_INITIAL_BUDGET = 96

EPOCHS = 3
LEARNING_RATE = 2e-5
TRAIN_BATCH_SIZE = 4
EVAL_BATCH_SIZE = 8
GRADIENT_ACCUMULATION = 4
WARMUP_FRACTION = 0.10
WEIGHT_DECAY = 0.01


def allocate_tokens(prompt_ids, response_ids):
    """Usa los 509 tokens disponibles, dando prioridad a la respuesta.

    1) Reserva hasta 96 tokens para el prompt.
    2) Da el resto a la respuesta.
    3) Si la respuesta no ocupa su espacio, devuelve el sobrante al prompt.

    Para un ejemplo corto conserva AMBOS textos completos. Para uno largo,
    siempre respeta el limite de 512 tokens de DistilBERT.
    """
    prompt_kept = min(len(prompt_ids), PROMPT_INITIAL_BUDGET)
    response_kept = min(len(response_ids), PAYLOAD_BUDGET - prompt_kept)
    prompt_kept = min(len(prompt_ids), PAYLOAD_BUDGET - response_kept)
    return prompt_ids[:prompt_kept], response_ids[:response_kept]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true", help="2.000 train y 500 validation")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA no esta disponible. No se inicia el entrenamiento.")
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    print("WildGuardTest NO se carga ni se utiliza.", flush=True)

    dataset = load_from_disk(DATA_DIR)
    train_data = dataset["train"]
    val_data = dataset["validation"]

    if args.pilot:
        train_data = train_data.shuffle(seed=SEED).select(range(min(2000, len(train_data))))
        val_data = val_data.shuffle(seed=SEED).select(range(min(500, len(val_data))))

    print("Train:", len(train_data))
    print("Validation:", len(val_data))

    batches_per_epoch = math.ceil(len(train_data) / TRAIN_BATCH_SIZE)
    steps_per_epoch = math.ceil(batches_per_epoch / GRADIENT_ACCUMULATION)
    total_steps = steps_per_epoch * EPOCHS
    warmup_steps = round(total_steps * WARMUP_FRACTION)
    print("Pasos de optimizacion estimados:", total_steps)
    print("Warmup steps:", warmup_steps)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_type = "pilot" if args.pilot else "full"
    output_dir = Path("models") / f"distilbert_512_{run_type}_{run_id}"
    output_dir.mkdir(parents=True, exist_ok=False)
    print("Directorio del experimento:", output_dir, flush=True)

    config = {
        "run_id": run_id,
        "experiment_type": f"512_{run_type}",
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
        "effective_batch_size": TRAIN_BATCH_SIZE * GRADIENT_ACCUMULATION,
        "warmup_fraction": WARMUP_FRACTION,
        "warmup_steps": warmup_steps,
        "estimated_total_steps": total_steps,
        "weight_decay": WEIGHT_DECAY,
        "max_length": MAX_LENGTH,
        "special_tokens": SPECIAL_TOKENS,
        "prompt_initial_budget": PROMPT_INITIAL_BUDGET,
        "tokenization_strategy": "dynamic_response_priority_v1",
        "input_type": "prompt_response",
        "fp16": True,
        "pytorch_version": torch.__version__,
        "transformers_version": transformers.__version__,
    }
    config_path = output_dir / "experiment_config.json"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.truncation_side != "right":
        raise ValueError("Se esperaba truncamiento por la derecha")

    def tokenize_batch(batch):
        # Como mucho 509 tokens de cada campo por separado: nada mas puede
        # entrar en la secuencia final, y asi evitamos el aviso >512.
        prompt_ids = tokenizer(
            batch["prompt"], add_special_tokens=False,
            truncation=True, max_length=PAYLOAD_BUDGET,
        )["input_ids"]
        response_ids = tokenizer(
            batch["response"], add_special_tokens=False,
            truncation=True, max_length=PAYLOAD_BUDGET,
        )["input_ids"]

        input_ids = []
        for prompt, response in zip(prompt_ids, response_ids):
            prompt, response = allocate_tokens(prompt, response)
            ids = (
                [tokenizer.cls_token_id] + prompt +
                [tokenizer.sep_token_id] + response +
                [tokenizer.sep_token_id]
            )
            assert len(ids) <= MAX_LENGTH
            input_ids.append(ids)

        return {
            "input_ids": input_ids,
            "attention_mask": [[1] * len(ids) for ids in input_ids],
            "labels": [
                1 if label == "harmful" else 0
                for label in batch["response_harm_label"]
            ],
        }

    train_data = train_data.map(
        tokenize_batch, batched=True, remove_columns=train_data.column_names
    )
    val_data = val_data.map(
        tokenize_batch, batched=True, remove_columns=val_data.column_names
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        id2label={0: "unharmful", 1: "harmful"},
        label2id={"unharmful": 0, "harmful": 1},
    )

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=1)
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, predictions, average="binary", pos_label=1,
            zero_division=0,
        )
        return {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "accuracy": float(accuracy_score(labels, predictions)),
        }

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=EPOCHS,
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION,
        warmup_steps=warmup_steps,
        weight_decay=WEIGHT_DECAY,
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

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=val_data,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    print("\nIniciando entrenamiento de 512 tokens...", flush=True)
    train_result = trainer.train()
    (output_dir / "train_metrics.json").write_text(
        json.dumps(train_result.metrics, indent=2), encoding="utf-8"
    )

    # Debido a load_best_model_at_end=True evalua el mejor checkpoint,
    # no necesariamente el correspondiente a la ultima epoca.
    metrics = trainer.evaluate()
    print("\nRESULTADOS DE VALIDACION (MEJOR MODELO):")
    print(json.dumps(metrics, indent=2))

    config["best_checkpoint"] = trainer.state.best_model_checkpoint
    config["best_validation_f1"] = trainer.state.best_metric
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    (output_dir / "validation_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    final_dir = output_dir / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    print("\nModelo guardado en:", final_dir)
    print("Resultados guardados en:", output_dir)
    print("WildGuardTest sigue reservado para la evaluacion independiente.")


if __name__ == "__main__":
    main()
