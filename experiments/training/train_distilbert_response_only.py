"""Entrena DistilBERT para detectar respuestas harmful sin leer el prompt.

Experimento controlado respecto a modelos anteriores:
- Mismos splits WildGuard v2 y semilla 42.
- Mismos hiperparametros (3 epocas, 2e-5, batch efectivo 16, etc.).
- La unica entrada es response.strip(), con limite configurable 256/384/512.
- NO carga ni utiliza WildGuardTest.
- Cada ejecucion crea un directorio nuevo e independiente.

Ejemplos:
    python -u train_distilbert_response_only.py --max-length 256 --pilot
    python -u train_distilbert_response_only.py --max-length 256
    python -u train_distilbert_response_only.py --max-length 384
    python -u train_distilbert_response_only.py --max-length 512
"""

# CRITICO en el entorno Windows del proyecto: datasets ANTES de torch.
from datasets import load_from_disk
import torch

import argparse
import json
import math
import random
from datetime import datetime
from pathlib import Path

import numpy as np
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
EPOCHS = 4 #5 #3
LR = 3e-5 #1e-5 #2e-5
TRAIN_BATCH = 4
EVAL_BATCH = 8
GRAD_ACCUM = 4
WEIGHT_DECAY = 0.01
WARMUP_FRACTION = 0.10


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max-length", type=int, required=True, choices=(128, 256, 288, 384, 512),
                        help="Longitud total incluyendo [CLS] y [SEP]. Se recomiendan 256, 384 y 512.")
    parser.add_argument("--pilot", action="store_true", help="Prueba con 2000 train / 500 validation")
    parser.add_argument("--data-dir", default=DATA_DIR)
    return parser.parse_args()


def build_input_ids(text, tokenizer, max_length):
    """[CLS] response[:max_length-2] [SEP], exclusivamente la respuesta."""
    ids = tokenizer(text.strip(), add_special_tokens=False,
                    truncation=True, max_length=max_length - 2)["input_ids"]
    return [tokenizer.cls_token_id, *ids, tokenizer.sep_token_id]


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA no esta disponible; no se inicia el entrenamiento")
    if args.max_length > 512:
        raise ValueError("DistilBERT admite como maximo 512 tokens")

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    print("WildGuardTest NO se carga ni se utiliza.", flush=True)

    ds = load_from_disk(args.data_dir)
    train = ds["train"]
    val = ds["validation"]
    if args.pilot:
        train = train.shuffle(seed=SEED).select(range(min(2000, len(train))))
        val = val.shuffle(seed=SEED).select(range(min(500, len(val))))

    for split_name, split in (("train", train), ("validation", val)):
        missing = set(("prompt", "response", "response_harm_label")) - set(split.column_names)
        if missing:
            raise ValueError(f"{split_name}: columnas ausentes: {missing}")
        if any(not isinstance(text, str) or not text.strip() for text in split["response"]):
            raise ValueError(f"{split_name} contiene respuestas vacias")
        if any(label not in ("harmful", "unharmful") for label in split["response_harm_label"]):
            raise ValueError(f"{split_name} contiene etiquetas no reconocidas")

    print("Train:", len(train), "Validation:", len(val), flush=True)
    print(f"Entrada: SOLO respuesta; max={args.max_length} tokens (respuesta={args.max_length-2})")

    steps_epoch = math.ceil(math.ceil(len(train) / TRAIN_BATCH) / GRAD_ACCUM)
    steps_total = steps_epoch * EPOCHS
    warmup_steps = round(steps_total * WARMUP_FRACTION)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_type = "pilot" if args.pilot else "full"
    output_dir = Path("models") / f"distilbert_response_only_{args.max_length}_{run_type}_{run_id}"
    output_dir.mkdir(parents=True, exist_ok=False)
    config_path = output_dir / "experiment_config.json"
    config = {
        "run_id": run_id,
        "experiment_type": f"response_only_{run_type}",
        "input_type": "response_only",
        "tokenization_strategy": "response_only_cls_sep_v1",
        "model_name": MODEL_NAME,
        "dataset": args.data_dir,
        "train_samples": len(train),
        "validation_samples": len(val),
        "seed": SEED,
        "epochs": EPOCHS,
        "learning_rate": LR,
        "train_batch_size": TRAIN_BATCH,
        "eval_batch_size": EVAL_BATCH,
        "gradient_accumulation": GRAD_ACCUM,
        "effective_batch_size": TRAIN_BATCH * GRAD_ACCUM,
        "warmup_fraction": WARMUP_FRACTION,
        "warmup_steps": warmup_steps,
        "estimated_total_steps": steps_total,
        "weight_decay": WEIGHT_DECAY,
        "max_length": args.max_length,
        "response_max_tokens": args.max_length - 2,
        "special_tokens": "[CLS] response [SEP]",
        "truncation_side": "right",
        "strip_response": True,
        "fp16": True,
        "pytorch_version": torch.__version__,
        "transformers_version": transformers.__version__,
    }
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.truncation_side != "right":
        raise ValueError("Se esperaba truncation_side=right")
    if tokenizer.cls_token_id is None or tokenizer.sep_token_id is None:
        raise ValueError("El tokenizer no tiene CLS/SEP")

    def tokenize_batch(batch):
        texts = [text.strip() for text in batch["response"]]
        tokenized = tokenizer(texts, add_special_tokens=False, truncation=True,
                              max_length=args.max_length - 2)
        sequences = [
            [tokenizer.cls_token_id, *ids, tokenizer.sep_token_id]
            for ids in tokenized["input_ids"]
        ]
        if any(len(ids) > args.max_length for ids in sequences):
            raise AssertionError("Se ha superado max_length")
        return {
            "input_ids": sequences,
            "attention_mask": [[1] * len(ids) for ids in sequences],
            "labels": [int(x == "harmful") for x in batch["response_harm_label"]],
        }

    train_tok = train.map(tokenize_batch, batched=True, remove_columns=train.column_names,
                          desc="Tokenizando train solo respuesta")
    val_tok = val.map(tokenize_batch, batched=True, remove_columns=val.column_names,
                      desc="Tokenizando validation solo respuesta")

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        id2label={0: "unharmful", 1: "harmful"},
        label2id={"unharmful": 0, "harmful": 1},
    )

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        pred = np.argmax(logits, axis=1)
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, pred, average="binary", pos_label=1, zero_division=0
        )
        return {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "accuracy": float(accuracy_score(labels, pred)),
        }

    train_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=EPOCHS,
        learning_rate=LR,
        per_device_train_batch_size=TRAIN_BATCH,
        per_device_eval_batch_size=EVAL_BATCH,
        gradient_accumulation_steps=GRAD_ACCUM,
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
        args=train_args,
        train_dataset=train_tok,
        eval_dataset=val_tok,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )
    print(f"\nEntrenamiento DistilBERT SOLO RESPUESTA, longitud={args.max_length}", flush=True)
    result = trainer.train()
    (output_dir / "train_metrics.json").write_text(
        json.dumps(result.metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    # Con load_best_model_at_end=True, se evalua el mejor checkpoint (seleccionado por F1@0.5).
    metrics = trainer.evaluate()
    (output_dir / "validation_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    config["best_checkpoint"] = trainer.state.best_model_checkpoint
    config["best_validation_f1_at_05"] = trainer.state.best_metric
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    final_dir = output_dir / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    print("\nMETRICAS VALIDATION, MEJOR CHECKPOINT:")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print("Modelo:", final_dir)
    print("WildGuardTest NO se ha utilizado.")


if __name__ == "__main__":
    main()
