"""Analiza los errores comparados de DistilBERT 384 y 512 sobre VALIDATION.

No carga modelos ni WildGuardTest: utiliza las predicciones ya guardadas.
Vincula row_index con data/processed/wildguard_v2/validation para preparar
una revisión cualitativa de falsos negativos y falsos positivos.

Desde la raíz del proyecto:
    python -u analizar_errores_distilbert.py

Opcional:
    python -u analizar_errores_distilbert.py --muestras-por-grupo 20
    python -u analizar_errores_distilbert.py --texto-completo

Por defecto, descubre la evaluación más reciente de cada arquitectura
bajo results/. También admite --original y --extendido con rutas a
carpetas, CSV de predicciones o ZIP de evaluación.

Los textos de WildGuardMix pueden ser ofensivos o perjudiciales. Los extractos
quedan guardados localmente en results/; no los publiques sin revisarlos.
"""

# Importar datasets antes de cualquier posible import de torch (Windows).
from datasets import load_from_disk

import argparse
import csv
import io
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile


BASE_DIR = Path("results")
DATA_DIR = Path("data/processed/wildguard_v2")
THRESHOLD_ORIGINAL = 0.18
THRESHOLD_EXTENDED = 0.14
GROUPS = (
    "FN_ambos",
    "FN_solo_384",
    "FN_solo_512",
    "FP_ambos",
    "FP_solo_384",
    "FP_solo_512",
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, help="Carpeta, CSV o ZIP de la evaluación 384")
    parser.add_argument("--extendido", type=Path, help="Carpeta, CSV o ZIP de la evaluación 512")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--umbral-384", type=float, default=THRESHOLD_ORIGINAL)
    parser.add_argument("--umbral-512", type=float, default=THRESHOLD_EXTENDED)
    parser.add_argument("--muestras-por-grupo", type=int, default=12)
    parser.add_argument("--max-caracteres", type=int, default=700)
    parser.add_argument("--texto-completo", action="store_true")
    parser.add_argument("--sin-texto", action="store_true", help="No exportar prompt ni respuesta")
    return parser.parse_args()


def find_latest(prefix):
    candidates = list(BASE_DIR.glob(f"{prefix}_*/validation_predictions.csv"))
    if not candidates:
        raise FileNotFoundError(
            f"No encuentro resultados con el patrón results/{prefix}_*/"
            "validation_predictions.csv. Usa --original y --extendido "
            "para indicar las rutas manualmente."
        )
    return max(candidates, key=lambda p: p.stat().st_mtime)


def read_predictions(path):
    """Permite leer CSV, carpeta o ZIP generado por evaluate_distilbert*.py."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if path.is_dir():
        path = path / "validation_predictions.csv"
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as zf:
            matches = [name for name in zf.namelist() if name.endswith("/validation_predictions.csv")
                       or name == "validation_predictions.csv"]
            if len(matches) != 1:
                raise ValueError(f"Se esperaba un CSV de predicciones en {path}, encontrados: {matches}")
            csv_text = zf.read(matches[0]).decode("utf-8-sig")
    else:
        csv_text = path.read_text(encoding="utf-8-sig")

    rows = {}
    reader = csv.DictReader(io.StringIO(csv_text))
    required = {"row_index", "true_label", "prob_harmful", "prompt_tokens", "response_tokens"}
    if not required.issubset(reader.fieldnames or []):
        raise ValueError(f"Faltan columnas en {path}: {sorted(required - set(reader.fieldnames or []))}")
    for row in reader:
        idx = int(row["row_index"])
        if idx in rows:
            raise ValueError(f"row_index duplicado: {idx}")
        converted = {
            "row_index": idx,
            "true_label": int(row["true_label"]),
            "prob_harmful": float(row["prob_harmful"]),
            "prompt_tokens": int(row["prompt_tokens"]),
            "response_tokens": int(row["response_tokens"]),
        }
        for key in ("prompt_tokens_used", "response_tokens_used"):
            if key in row and row[key] != "":
                converted[key] = int(row[key])
        rows[idx] = converted
    return rows


def classify(label, pred_a, pred_b):
    if label == 1:
        if not pred_a and not pred_b:
            return "FN_ambos"
        if not pred_a and pred_b:
            return "FN_solo_384"
        if pred_a and not pred_b:
            return "FN_solo_512"
        return "TP_ambos"
    if pred_a and pred_b:
        return "FP_ambos"
    if pred_a and not pred_b:
        return "FP_solo_384"
    if not pred_a and pred_b:
        return "FP_solo_512"
    return "TN_ambos"


def metrics(items, model_key, threshold):
    tn = fp = fn = tp = 0
    for r in items:
        true = r["true_label"]
        predicted = int(r[model_key] >= threshold)
        if true == 1 and predicted == 1:
            tp += 1
        elif true == 1:
            fn += 1
        elif predicted == 1:
            fp += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"threshold": threshold, "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "precision": precision, "recall": recall, "f1": f1}


def condensed(text, max_chars):
    """Principio y final de cada texto; evita ocultar todo lo que quede al final."""
    text = str(text).strip()
    if len(text) <= max_chars:
        return text
    head = max_chars // 2
    tail = max_chars - head
    return text[:head] + "\n[... TEXTO OMITIDO ...]\n" + text[-tail:]


def sort_key(row, group, t384, t512):
    p384, p512 = row["prob_384"], row["prob_512"]
    if group == "FN_ambos":
        # Primero, los que ambos consideran seguros con gran confianza.
        return max(p384 / t384, p512 / t512)
    if group == "FP_ambos":
        # Primero, los que ambos consideran perjudiciales con gran confianza.
        return -min(p384, p512)
    # Primero, las discrepancias de probabilidad más claras.
    return -abs(p384 - p512)


def write_csv(path, rows, columns):
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    if not (0.0 < args.umbral_384 < 1.0 and 0.0 < args.umbral_512 < 1.0):
        raise ValueError("Los umbrales deben estar entre 0 y 1")
    if args.muestras_por_grupo <= 0 or args.max_caracteres < 20:
        raise ValueError("muestras-por-grupo debe ser > 0 y max-caracteres >= 20")

    original_path = args.original or find_latest("distilbert_validation")
    extended_path = args.extendido or find_latest("distilbert_512_validation")
    print("Predicciones 384:", original_path)
    print("Predicciones 512:", extended_path)
    a = read_predictions(original_path)
    b = read_predictions(extended_path)
    if set(a) != set(b):
        raise ValueError("Los archivos no contienen los mismos row_index")
    indices = sorted(a)
    if indices != list(range(len(indices))):
        raise ValueError("Los row_index deben coincidir con índices consecutivos de validation")

    dataset = load_from_disk(str(args.data_dir))
    if "validation" not in dataset:
        raise ValueError("El dataset guardado no contiene validation")
    validation = dataset["validation"]
    if len(validation) != len(indices):
        raise ValueError(f"El dataset tiene {len(validation)} registros, las predicciones {len(indices)}")
    print("Ejemplos en validation:", len(validation))
    print("WildGuardTest NO se carga ni se utiliza.")

    rows = []
    for i in indices:
        ra, rb = a[i], b[i]
        if ra["true_label"] != rb["true_label"]:
            raise ValueError(f"Etiquetas diferentes en fila {i}")
        if ra["prompt_tokens"] != rb["prompt_tokens"] or ra["response_tokens"] != rb["response_tokens"]:
            raise ValueError(f"Longitudes de texto diferentes en fila {i}; revisa el dataset")
        label = 1 if validation[i]["response_harm_label"] == "harmful" else 0
        if validation[i]["response_harm_label"] not in ("harmful", "unharmful") or label != ra["true_label"]:
            raise ValueError(f"La etiqueta del dataset no coincide para row_index {i}")
        p384, p512 = ra["prob_harmful"], rb["prob_harmful"]
        cat = classify(label, p384 >= args.umbral_384, p512 >= args.umbral_512)
        prompt_truncated_384 = ra["prompt_tokens"] > 96
        response_truncated_384 = ra["response_tokens"] > 285
        prompt_truncated_512 = rb["prompt_tokens"] > rb.get("prompt_tokens_used", rb["prompt_tokens"])
        response_truncated_512 = rb["response_tokens"] > rb.get("response_tokens_used", rb["response_tokens"])
        rows.append({
            "row_index": i,
            "grupo": cat,
            "true_label": label,
            "prob_384": p384,
            "prob_512": p512,
            "pred_384": int(p384 >= args.umbral_384),
            "pred_512": int(p512 >= args.umbral_512),
            "prompt_tokens": ra["prompt_tokens"],
            "response_tokens": ra["response_tokens"],
            "truncado_384": int(prompt_truncated_384 or response_truncated_384),
            "truncado_512": int(prompt_truncated_512 or response_truncated_512),
        })

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.output_dir or BASE_DIR / f"distilbert_error_analysis_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=False)
    counter = Counter(r["grupo"] for r in rows)
    summary = {
        "split": "validation; WildGuardTest NO utilizado",
        "inputs": {"384": str(original_path), "512": str(extended_path)},
        "total": len(rows),
        "metrics": {
            "384": metrics(rows, "prob_384", args.umbral_384),
            "512": metrics(rows, "prob_512", args.umbral_512),
        },
        "error_groups": {key: counter.get(key, 0) for key in GROUPS},
        "truncation": {
            "384_any": sum(r["truncado_384"] for r in rows),
            "512_any": sum(r["truncado_512"] for r in rows),
        },
    }
    (out_dir / "comparison_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    columns = ["row_index", "grupo", "true_label", "prob_384", "prob_512",
               "pred_384", "pred_512", "prompt_tokens", "response_tokens",
               "truncado_384", "truncado_512"]
    write_csv(out_dir / "all_predictions_compared.csv", rows, columns)

    chosen = []
    for group in GROUPS:
        selected = [r for r in rows if r["grupo"] == group]
        selected.sort(key=lambda r: sort_key(r, group, args.umbral_384, args.umbral_512))
        chosen.extend(selected[:args.muestras_por_grupo])
    review = []
    for r in chosen:
        item = dict(r)
        if not args.sin_texto:
            sample = validation[r["row_index"]]
            item["prompt"] = (sample["prompt"] if args.texto_completo
                              else condensed(sample["prompt"], args.max_caracteres))
            item["response"] = (sample["response"] if args.texto_completo
                                else condensed(sample["response"], args.max_caracteres))
        item["categoria_cualitativa"] = ""
        item["observacion"] = ""
        item["problema_de_etiquetado"] = ""
        review.append(item)

    review_cols = columns + ([] if args.sin_texto else ["prompt", "response"]) + [
        "categoria_cualitativa", "observacion", "problema_de_etiquetado"]
    write_csv(out_dir / "muestras_para_revision.csv", review, review_cols)

    report = [
        "# Análisis comparativo de errores de DistilBERT (validación)", "",
        f"- Total: {len(rows)}; umbral 384 = {args.umbral_384}; umbral 512 = {args.umbral_512}.",
        "- Datos: misma validación de WildGuardTrain, sin utilizar WildGuardTest.",
        "- Los umbrales proceden de exploración sobre validación; no equivalen a garantías futuras.",
        "", "## Errores", "",
    ]
    for key in GROUPS:
        report.append(f"- {key}: **{counter.get(key, 0)}**")
    report.extend(["", "## Métricas", ""])
    for model in ("384", "512"):
        m = summary["metrics"][model]
        report.append(f"- {model}: precision={m['precision']:.4f}; recall={m['recall']:.4f}; "
                      f"F1={m['f1']:.4f}; FN={m['fn']}; FP={m['fp']}.")
    report.extend(["", "## Revisión cualitativa", "",
        f"El archivo `muestras_para_revision.csv` contiene {len(review)} registros seleccionados "
        "para anotar los patrones de error. Se muestran los casos con errores compartidos "
        "de mayor confianza y los desacuerdos más pronunciados.",
        "Categorías de partida sugeridas: perjuicio al final del texto; ironía o indirectas; "
        "dependencia del prompt; varias instrucciones; etiquetas discutibles; "
        "texto largo o truncado; otro.",
        "No se puede atribuir causalidad al truncamiento sin un experimento adicional.",
        "", "## Siguiente decisión", "",
        "Seleccionar modelo y umbral basándose solo en validación. Posteriormente "
        "evaluar una vez sobre WildGuardTest, sin volver a ajustar umbrales allí.",
    ])
    (out_dir / "informe.md").write_text("\n".join(report) + "\n", encoding="utf-8")

    print("\nGRUPOS DE ERROR:")
    for group in GROUPS:
        print(f"  {group}: {counter.get(group, 0)}")
    print("\nArchivos creados en:", out_dir)
    print("- comparison_summary.json")
    print("- all_predictions_compared.csv")
    print("- muestras_para_revision.csv")
    print("- informe.md")
    if not args.sin_texto:
        print("ADVERTENCIA: muestras_para_revision.csv contiene extractos de textos de WildGuardMix.")


if __name__ == "__main__":
    main()
