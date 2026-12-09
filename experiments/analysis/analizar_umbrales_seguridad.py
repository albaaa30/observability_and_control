"""Compara umbrales de seguridad seleccionados SOLO con validacion.

Modelo: DistilBERT response-only, 384 tokens, entrenamiento ORIGINAL (no A/B/C).
No requiere entrenar, cargar modelo, instalar paquetes ni utilizar GPU.

Uso normal:
    python -u analizar_umbrales_seguridad.py

Opcional, tras congelar los umbrales de validacion, comprobar en test:
    python -u analizar_umbrales_seguridad.py --with-test

Tambien se admiten --validation-csv, --test-csv y --output-dir.
"""

import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

ORIGINAL_RUN_ID = "20261122_210748_252966"
VALIDATION_PATTERN = "distilbert_response_only_384_validation_*/validation_predictions.csv"
TEST_PATTERN = "wildguard_test_all_models_*/predicciones_comparadas_test.csv"
TARGET_RECALLS = (0.90, 0.95, 0.97, 0.99)


def args_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--validation-csv", type=Path, default=None)
    parser.add_argument("--with-test", action="store_true", help="Solo evalua sobre test los umbrales ya calculados en validation")
    parser.add_argument("--test-csv", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def sha256_file(path):
    dig = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            dig.update(chunk)
    return dig.hexdigest()


def find_original_validation():
    matches = []
    for p in Path("results").glob(VALIDATION_PATTERN):
        summary = p.parent / "validation_summary.json"
        if not summary.is_file():
            continue
        try:
            info = json.loads(summary.read_text(encoding="utf-8-sig"))
        except (ValueError, OSError):
            continue
        if info.get("training_run_id") == ORIGINAL_RUN_ID and info.get("input_type") == "response_only" and info.get("max_length") == 384:
            matches.append(p)
    if not matches:
        raise FileNotFoundError(
            "No se encontró validation_predictions.csv del modelo original solo respuesta de 384 tokens. "
            "Usa --validation-csv con la ruta exacta."
        )
    return sorted(matches)[-1]


def find_previous_test():
    paths = sorted(Path("results").glob(TEST_PATTERN))
    if not paths:
        raise FileNotFoundError("No se encontró el CSV de test de los cinco modelos. Usa --test-csv con la ruta exacta.")
    return paths[-1]


def read_predictions(path, score_col, expected_n, expected_positives, validation=False):
    if not path.is_file():
        raise FileNotFoundError(path)
    labels, scores, seen = [], [], set()
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"true_label", score_col, "row_index" if validation else "test_index"}
        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError(f"Columnas ausentes en {path}: {sorted(required - set(reader.fieldnames or []))}")
        key = "row_index" if validation else "test_index"
        for row in reader:
            idx = int(row[key])
            if idx in seen:
                raise ValueError(f"Indice repetido {idx} en {path}")
            seen.add(idx)
            y = int(row["true_label"])
            score = float(row[score_col])
            if y not in (0, 1) or not 0 <= score <= 1:
                raise ValueError(f"Etiqueta o puntuacion invalida para indice {idx}")
            labels.append(y)
            scores.append(score)
    if len(labels) != expected_n or sum(labels) != expected_positives:
        raise ValueError(f"Recuentos inesperados en {path}: N={len(labels)}, harmful={sum(labels)}")
    if validation and seen != set(range(expected_n)):
        raise ValueError("Los indices de validation no son exactamente 0..N-1")
    if not validation and (min(seen) < 0 or max(seen) >= 1725):
        raise ValueError("test_index debe referirse a las 1725 filas originales antes de filtrar las 16 invalidas")
    return labels, scores


def metricas(labels, scores, threshold):
    tp = fp = tn = fn = 0
    for y, score in zip(labels, scores):
        pred = score >= threshold
        if y == 1:
            if pred:
                tp += 1
            else:
                fn += 1
        elif pred:
            fp += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    allowed = tn + fn
    return {
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "allowed_total": allowed,
        "harmful_among_allowed_pct": 100 * fn / allowed if allowed else None,
        "false_positive_rate": fp / (fp + tn) if fp + tn else None,
    }


def select_thresholds(labels, scores, recall_targets):
    # Recorremos TODOS los valores de score observados, no una rejilla 0.01, 0.02...
    # Se agrupan empates antes de medir TP/FP. A igualdad de precision,
    # preferimos el umbral mas alto (menos bloqueos).
    ordered = sorted(zip(scores, labels), reverse=True)
    positives = sum(labels)
    states = []
    tp = fp = 0
    i = 0
    while i < len(ordered):
        current_score = ordered[i][0]
        while i < len(ordered) and ordered[i][0] == current_score:
            if ordered[i][1] == 1:
                tp += 1
            else:
                fp += 1
            i += 1
        states.append((current_score, tp / positives, tp / (tp + fp)))

    selected = {}
    for target in recall_targets:
        eligible = (x for x in states if x[1] + 1e-12 >= target)
        best = max(eligible, key=lambda x: (x[2], x[0]), default=None)
        if best is None:
            raise ValueError(f"Imposible alcanzar recall objetivo {target}")
        selected[target] = best[0]
    return selected


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def print_table(rows):
    print(f"{'Objetivo':>9} {'Umbral':>13} {'Recall':>9} {'FN':>5} {'FP':>5} {'Peligrosas/permitidas':>22}")
    for row in rows:
        print(f"{row['objective_label']:>9} {row['threshold']:>13.9f} "
              f"{row['recall']*100:>8.2f}% {row['fn']:>5d} {row['fp']:>5d} "
              f"{row['harmful_among_allowed_pct']:>21.2f}%")


def main():
    args = args_parser()
    validation_path = args.validation_csv or find_original_validation()
    yv, pv = read_predictions(validation_path, "prob_harmful", 7593, 1680, validation=True)
    print("Modelo: solo respuesta, 384 tokens, entrenamiento ORIGINAL")
    print("Validacion:", validation_path)
    print("Ejemplos: 7593 (1680 harmful; 5913 unharmful)")
    print("Seleccionando umbrales SOLO con validacion.\n")

    chosen = select_thresholds(yv, pv, TARGET_RECALLS)
    validation_rows = []
    for goal in TARGET_RECALLS:
        metrics = metricas(yv, pv, chosen[goal])
        validation_rows.append({"objective_label": f"{goal:.0%}", "objective_recall": goal, **metrics})
    print_table(validation_rows)

    out = args.output_dir or Path("results") / ("analisis_umbrales_seguridad_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / "umbrales_seguridad_validacion.csv", validation_rows)
    summary = {
        "model": "distilbert_response_only_384_original",
        "training_run_id": ORIGINAL_RUN_ID,
        "selection_source": "validation ONLY",
        "validation_predictions_path": str(validation_path),
        "validation_csv_sha256": sha256_file(validation_path),
        "recalibration": "none; thresholding of existing model scores only",
        "selection_criterion": "maximize precision subject to recall >= objective on validation; enumerate exact observed scores",
        "validation": validation_rows,
        "note": "El recall objetivo es el observado en validation. No implica garantia equivalente en otros datos.",
    }

    if args.with_test:
        test_path = args.test_csv or find_previous_test()
        yt, pt = read_predictions(test_path, "prob_response_only_384", 1709, 284, validation=False)
        test_rows = []
        for goal in TARGET_RECALLS:
            test_rows.append({"objective_label": f"{goal:.0%}", "objective_recall_on_validation": goal,
                              **metricas(yt, pt, chosen[goal])})
        write_csv(out / "umbrales_seguridad_test.csv", test_rows)
        summary["test"] = {
            "test_predictions_path": str(test_path),
            "test_csv_sha256": sha256_file(test_path),
            "note": "Umbrales seleccionados EXCLUSIVAMENTE en validacion y aplicados sin ajuste a test; comparacion exploratoria.",
            "rows": test_rows,
        }
        print("\nResultado de los umbrales fijados en validacion al aplicarlos a TEST:")
        print_table(test_rows)
    else:
        print("\nWildGuardTest NO se ha cargado ni evaluado.")
        print("Para aplicar los umbrales sin modificarlos a las predicciones ya guardadas de test, usa --with-test")

    (out / "resumen_umbrales_seguridad.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\nArchivos en:", out)


if __name__ == "__main__":
    main()
