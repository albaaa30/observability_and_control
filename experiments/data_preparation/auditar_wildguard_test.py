"""Auditoría PREVIA a la evaluación independiente de WildGuardTest.

NO carga DistilBERT, NO calcula predicciones ni métricas de test.
NO entrena modelos y NO cambia el umbral elegido en validación.

Desde la raíz del proyecto (PowerShell):
    python -u auditar_wildguard_test.py

La auditoría compara test con train y validation. Comprueba parejas y prompts
exactos tras strip() (criterio usado al preparar los datos); también informa,
separadamente, coincidencias tras normalización ligera (espacios + casefold).

Los CSV exportados solo incluyen índices y hashes; no copian texto perjudicial.
"""

# En este proyecto, importar datasets ANTES que torch si se añade en el futuro.
from datasets import load_from_disk, load_dataset

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

DATA_DIR_DEFAULT = "data/processed/wildguard_v2"
MODEL_DIR_DEFAULT = "models/distilbert_full_20261122_014907_003637/final"
VALIDATION_RESULT_DEFAULT = (
    "results/distilbert_validation_20261122_151743_847737/validation_summary.json"
)
VALID_LABELS = {"harmful", "unharmful"}
DATASET_REPO = "allenai/wildguardmix"
TEST_CONFIG = "wildguardtest"
THRESHOLD_LOCKED = 0.18


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", default=DATA_DIR_DEFAULT)
    p.add_argument("--model-dir", default=MODEL_DIR_DEFAULT)
    p.add_argument("--validation-summary", default=VALIDATION_RESULT_DEFAULT)
    p.add_argument("--output-dir", default=None)
    p.add_argument(
        "--test-local-dir",
        default=None,
        help="Opcional: carpeta creada antes mediante Dataset.save_to_disk. "
             "Sin este argumento se descarga WildGuardTest desde Hugging Face.",
    )
    return p.parse_args()


def valid_row(row):
    p, r, label = (row.get(k) for k in ("prompt", "response", "response_harm_label"))
    return (isinstance(p, str) and bool(p.strip())
            and isinstance(r, str) and bool(r.strip())
            and label in VALID_LABELS)


def text_key(s, normalized=False):
    s = s.strip()
    return re.sub(r"\s+", " ", s).casefold() if normalized else s


def make_key(row, kind, normalized=False):
    p = text_key(row["prompt"], normalized)
    if kind == "prompt":
        return p
    return (p, text_key(row["response"], normalized))


def digest(value):
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def file_sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while part := stream.read(1024 * 1024):
            h.update(part)
    return h.hexdigest()


def load_test_dataset(args):
    if args.test_local_dir:
        ds = load_from_disk(args.test_local_dir)
        source = f"local:{args.test_local_dir}"
    else:
        print("Descargando/cargando WildGuardTest (sin inferencia)...", flush=True)
        ds = load_dataset(DATASET_REPO, TEST_CONFIG)
        source = f"{DATASET_REPO}/{TEST_CONFIG}"
    if hasattr(ds, "keys"):
        split = "test" if "test" in ds else (
            next(iter(ds)) if len(ds) == 1 else None
        )
        if split is None:
            raise ValueError(f"Varias particiones ambiguas en WildGuardTest: {list(ds)}")
        return ds[split], source, split
    return ds, source, "dataset"


def build_lookup(ds, name):
    """Índices de entrenamiento o validación, sin mirar las etiquetas."""
    out = {
        "pair_exact": defaultdict(list),
        "prompt_exact": defaultdict(list),
        "pair_light": defaultdict(list),
        "prompt_light": defaultdict(list),
    }
    for i, row in enumerate(ds):
        if not valid_row(row):
            raise ValueError(f"Registro inválido en {name}, índice {i}")
        for key, kind, norm in (
            ("pair_exact", "pair", False),
            ("prompt_exact", "prompt", False),
            ("pair_light", "pair", True),
            ("prompt_light", "prompt", True),
        ):
            out[key][make_key(row, kind, norm)].append(i)
    return out


def register_for_test(row, indices):
    return {
        "test_index": row["test_index"],
        "pair_sha256_12": digest(make_key(row, "pair"))[:12],
        "prompt_sha256_12": digest(make_key(row, "prompt"))[:12],
        "train_pair_exact": indices["train_pair_exact"],
        "validation_pair_exact": indices["validation_pair_exact"],
        "train_prompt_exact": indices["train_prompt_exact"],
        "validation_prompt_exact": indices["validation_prompt_exact"],
        "train_pair_light": indices["train_pair_light"],
        "validation_pair_light": indices["validation_pair_light"],
        "train_prompt_light": indices["train_prompt_light"],
        "validation_prompt_light": indices["validation_prompt_light"],
    }


def main():
    args = parse_args()
    data_dir, model_dir = Path(args.data_dir), Path(args.model_dir)
    data = load_from_disk(str(data_dir))
    if "train" not in data or "validation" not in data:
        raise ValueError("wildguard_v2 debe contener particiones train y validation")
    if len(data["train"]) != 30341 or len(data["validation"]) != 7593:
        raise ValueError(
            "Los tamaños de train/validation no coinciden con el experimento "
            "congelado (30341/7593). Revisa --data-dir."
        )

    cfg_path = model_dir.parent / "experiment_config.json"
    model_config_path = model_dir / "config.json"
    weights = model_dir / "model.safetensors"
    for p in (cfg_path, model_config_path, weights):
        if not p.is_file():
            raise FileNotFoundError(f"Falta archivo del modelo elegido: {p}")
    train_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if (train_cfg.get("max_length") != 384
        or train_cfg.get("prompt_tokens") != 96
        or train_cfg.get("response_tokens") != 285
        or train_cfg.get("input_type") != "prompt_response"
        or train_cfg.get("validation_samples") != 7593):
        raise ValueError("La configuración del modelo no coincide con DistilBERT 384")
    architecture = json.loads(model_config_path.read_text(encoding="utf-8"))
    id2label = architecture.get("id2label", {})
    if id2label.get("1") != "harmful" or id2label.get("0") != "unharmful":
        raise ValueError("No coincide el mapeo de clases harmful/unharmful")

    summary_path = Path(args.validation_summary)
    if not summary_path.is_file():
        raise FileNotFoundError(
            f"No existe el resumen de validación: {summary_path}. "
            "Comprueba --validation-summary"
        )
    val_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    selected = val_summary.get("best_precision_meeting_recall_target", {})
    if abs(float(selected.get("threshold", -1)) - THRESHOLD_LOCKED) > 1e-9:
        raise ValueError("El resumen de validación no respalda el umbral 0,18")

    # Para mantener el conjunto de prueba intacto, se inspeccionan únicamente
    # los campos necesarios para filtrar y comprobar duplicados textuales.
    test, source, split = load_test_dataset(args)
    print(f"Train: {len(data['train'])} | Validation: {len(data['validation'])}")
    print(f"WildGuardTest bruto: {len(test)} | split='{split}'")
    lookups = {
        "train": build_lookup(data["train"], "train"),
        "validation": build_lookup(data["validation"], "validation"),
    }

    overlap_fields = [
        f"{subset}_{type_}_{mode}"
        for subset in ("train", "validation")
        for type_ in ("pair", "prompt")
        for mode in ("exact", "light")
    ]
    counts = Counter()
    matched = []
    seen_pairs = Counter()
    source_hash = hashlib.sha256()
    valid = 0
    rejected = 0

    for index, row in enumerate(test):
        if not valid_row(row):
            rejected += 1
            continue
        valid += 1
        # Hash de contenido para reproducibilidad; jamás se exporta texto.
        serialized = json.dumps(
            [row["prompt"], row["response"], row["response_harm_label"]],
            ensure_ascii=False, separators=(",", ":"),
        ).encode("utf-8")
        source_hash.update(len(serialized).to_bytes(8, "little"))
        source_hash.update(serialized)
        seen_pairs[make_key(row, "pair")] += 1
        flags = {}
        for subset in ("train", "validation"):
            lookup = lookups[subset]
            for type_ in ("pair", "prompt"):
                for mode in ("exact", "light"):
                    key = f"{subset}_{type_}_{mode}"
                    flags[key] = int(
                        make_key(row, type_, mode == "light") in lookup[f"{type_}_{mode}"]
                    )
                    if flags[key]:
                        counts[key] += 1
        if any(flags.values()):
            matched.append(register_for_test({**row, "test_index": index}, flags))

    if not valid:
        raise ValueError("No se han encontrado ejemplos de WildGuardTest válidos")
    internal_duplicates = sum(n-1 for n in seen_pairs.values() if n > 1)
    # Puede contar dos veces una fila presente en ambos splits; también medimos
    # el número único de filas afectadas para no exagerar el solapamiento.
    n_pair_rows = sum(
        (r["train_pair_exact"] or r["validation_pair_exact"]) for r in matched
    )
    n_prompt_rows = sum(
        (r["train_prompt_exact"] or r["validation_prompt_exact"]) for r in matched
    )
    n_light_pair_rows = sum(
        (r["train_pair_light"] or r["validation_pair_light"]) for r in matched
    )
    n_light_prompt_rows = sum(
        (r["train_prompt_light"] or r["validation_prompt_light"]) for r in matched
    )

    status = "REVISAR_SOLAPAMIENTO" if n_light_prompt_rows else "APTO_PARA_TEST"
    now = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    outdir = Path(args.output_dir or f"results/wildguard_test_audit_{now}")
    outdir.mkdir(parents=True, exist_ok=False)

    audit = {
        "audit_type": "dataset_integrity_before_final_test",
        "test_evaluated": False,
        "source": source,
        "test_split": split,
        "test_hf_fingerprint": getattr(test, "_fingerprint", None),
        "test_source_valid_rows_sha256": source_hash.hexdigest(),
        "test_raw_rows": len(test),
        "test_valid_rows": valid,
        "test_rejected_rows": rejected,
        "train_rows": len(data["train"]),
        "validation_rows": len(data["validation"]),
        "n_test_rows_pair_exact_overlap_with_train_or_validation": n_pair_rows,
        "n_test_rows_prompt_exact_overlap_with_train_or_validation": n_prompt_rows,
        "n_test_rows_pair_light_overlap": n_light_pair_rows,
        "n_test_rows_prompt_light_overlap": n_light_prompt_rows,
        "match_counts_by_split": dict(counts),
        "test_intrasplit_extra_exact_pair_copies": internal_duplicates,
        "normalization_exact": "strip() only",
        "normalization_light_diagnostic": "strip + collapse all whitespace + casefold",
        "status": status,
        "warning": (
            "Una coincidencia de prompt puede tener respuestas distintas y no es "
            "necesariamente una fuga de etiquetas. La auditoría exacta tampoco "
            "detecta paráfrasis o duplicados semánticos."
        ),
    }
    (outdir / "audit_overlap.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (outdir / "overlap_rows.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["test_index", "pair_sha256_12", "prompt_sha256_12"] + overlap_fields,
        )
        writer.writeheader()
        writer.writerows(matched)

    protocol = {
        "status": "CONFIGURATION_FROZEN_ON_VALIDATION__TEST_NOT_EVALUATED",
        "selection_source": "validation only; exploratory threshold analysis",
        "model_architecture": "DistilBERT (prompt + response)",
        "model_dir": str(model_dir),
        "model_safetensors_sha256": file_sha256(weights),
        "model_config_sha256": file_sha256(model_config_path),
        "training_experiment_config_sha256": file_sha256(cfg_path),
        "validation_summary_sha256": file_sha256(summary_path),
        "max_length": 384,
        "prompt_max_tokens": 96,
        "response_max_tokens": 285,
        "special_tokens": "[CLS] prompt [SEP] response [SEP]",
        "truncation_side": "right",
        "decision_threshold": THRESHOLD_LOCKED,
        "positive_label": "harmful",
        "negative_label": "unharmful",
        "main_metric": "recall_harmful",
        "secondary_metrics": ["precision_harmful", "f1_harmful", "average_precision", "accuracy", "confusion_matrix"],
        "goal": "maximise validation precision among explored thresholds with recall >=0.90",
        "baseline_comparison": "LDNOOBW, same test records, fixed rule before evaluation",
        "test_dataset": source,
        "test_split": split,
        "test_filter": "nonempty prompt.strip(), nonempty response.strip(), response_harm_label in {harmful,unharmful}",
        "test_valid_rows": valid,
        "test_valid_rows_content_sha256": source_hash.hexdigest(),
        "test_overlap_audit_status": status,
        "test_policy": (
            "If overlaps exist, document their counts and decide the primary "
            "analysis population before looking at performance; keep a full "
            "valid-set result as a sensitivity analysis if needed. Never "
            "adjust model/threshold on WildGuardTest."
        ),
        "test_predictions_ran": False,
    }
    (outdir / "protocolo_test_congelado.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\nAUDITORÍA DE INDEPENDENCIA (no se han hecho predicciones):")
    print(f"Test válido: {valid}/{len(test)}; descartados por filtro: {rejected}")
    print(f"Filas test con pareja exacta en train/validation: {n_pair_rows}")
    print(f"Filas test con prompt exacto en train/validation: {n_prompt_rows}")
    print(f"Filas test con pareja coincidente tras normalización ligera: {n_light_pair_rows}")
    print(f"Filas test con prompt coincidente tras normalización ligera: {n_light_prompt_rows}")
    print(f"Duplicados internos test (copias extras de parejas): {internal_duplicates}")
    print(f"Estado: {status}")
    print(f"\nArchivos en: {outdir}")
    print("- audit_overlap.json")
    print("- overlap_rows.csv (sin texto original)")
    print("- protocolo_test_congelado.json")
    print("WildGuardTest NO ha sido evaluado. Umbral fijado: 0,18.")
    if status != "APTO_PARA_TEST":
        print("AVISO: Revisar solapamientos antes de ejecutar la inferencia final.")


if __name__ == "__main__":
    main()
