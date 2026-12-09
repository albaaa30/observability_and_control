"""Evalúa los reentrenamientos A, B y C (DistilBERT solo respuesta, 384 tokens).

Umbrales seleccionados EXCLUSIVAMENTE sobre validation, con resolución exacta
según las probabilidades guardadas, no buscando umbrales en WildGuardTest.

Desde la raíz del proyecto:
    python -u evaluar_reentrenamientos_ABC_test.py
    python -u evaluar_reentrenamientos_ABC_test.py --run-test

Por defecto crea una carpeta nueva en results/ y no sobrescribe nada.
"""

# Orden de importaciones exigido por el entorno Windows de este proyecto.
from datasets import load_from_disk, load_dataset
import torch

import argparse
import csv
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             precision_recall_fscore_support)
from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding

# Identificadores de los entrenamientos que figuran en los JSON compartidos.
RUNS = {
    'A': '20261122_232448_041246',
    'B': '20261122_235708_300544',
    'C': '20261123_002328_250335',
}
EXPECTED_TEST_SHA256 = '2fb54cb139eb18c364ca748d904f1e8122075562b9ab7f38154282c6860639f6'
EXPECTED_VALIDATION_COUNT = 7593
EXPECTED_TEST_COUNT = 1709
MAX_LENGTH = 384
TARGET_RECALL = 0.90


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-test', action='store_true', help='Ejecuta la evaluación sobre WildGuardTest')
    p.add_argument('--results-dir', default='results', help='Carpeta donde están las evaluaciones de validación')
    p.add_argument('--test-local-dir', default=None, help='WildGuardTest opcional guardado mediante save_to_disk')
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--output-dir', default=None)
    return p.parse_args()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def test_content_sha256(rows):
    digest = hashlib.sha256()
    for row in rows:
        encoded = json.dumps([row['prompt'], row['response'], row['response_harm_label']],
                             ensure_ascii=False, separators=(',', ':')).encode('utf-8')
        digest.update(len(encoded).to_bytes(8, 'little'))
        digest.update(encoded)
    return digest.hexdigest()


def read_csv(path):
    with Path(path).open('r', encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, records):
    if not records:
        raise ValueError('No hay registros que guardar')
    with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def select_validation_threshold(y, scores, recall_target=TARGET_RECALL):
    """Encuentra la precisión máxima con recall >= objetivo usando todos los scores únicos.

    Se usa como umbral el score original (sin redondearlo a centésimas), y en
    empates se prefiere el umbral mayor. NO se consulta WildGuardTest.
    """
    order = np.argsort(-scores, kind='stable')
    ranked_s = scores[order]
    ranked_y = y[order]
    cumulative_tp = np.cumsum(ranked_y)
    cumulative_fp = np.cumsum(1 - ranked_y)
    # Aplicar >= umbral implica incluir todos los ejemplos con la misma puntuación.
    end_groups = np.r_[ranked_s[1:] != ranked_s[:-1], True]
    ix = np.flatnonzero(end_groups)
    tp = cumulative_tp[ix]
    fp = cumulative_fp[ix]
    recall = tp / int(y.sum())
    precision = tp / (tp + fp)
    eligible = (recall >= recall_target - 1e-12) & (ranked_s[ix] > 0)
    if not np.any(eligible):
        raise ValueError('No existe un umbral positivo que alcance el recall requerido')
    cand = np.flatnonzero(eligible)
    best_precision = np.max(precision[cand])
    best_candidates = cand[np.isclose(precision[cand], best_precision, rtol=0, atol=1e-13)]
    best = int(best_candidates[0])  # Orden descendente => mayor umbral si empatan.
    return {
        'threshold': float(ranked_s[ix[best]]),
        'validation_precision': float(precision[best]),
        'validation_recall': float(recall[best]),
        'validation_fp': int(fp[best]),
        'validation_fn': int(y.sum() - tp[best]),
        'selection_rule': 'max_precision_subject_to_recall_gte_0.90_over_unique_validation_scores',
    }


def load_runs(results_root):
    candidates = list(results_root.glob('distilbert_response_only_384_validation_*/validation_summary.json'))
    runs = []
    for name, run_id in RUNS.items():
        matches = []
        for path in candidates:
            d = json.loads(path.read_text(encoding='utf-8'))
            if d.get('training_run_id') == run_id:
                matches.append((path, d))
        if len(matches) != 1:
            raise ValueError(f'Experimento {name} ({run_id}): se esperaban exactamente una evaluación en results/, encontradas {len(matches)}. '
                             'Comprueba que has conservado las tres carpetas de evaluación originales.')
        summary_path, d = matches[0]
        if d.get('n_validation') != EXPECTED_VALIDATION_COUNT or d.get('max_length') != MAX_LENGTH:
            raise ValueError(f'Configuración de validación inesperada: {summary_path}')
        if d.get('tokenization_strategy') != 'response_only_cls_sep_v1' or d.get('input_type') != 'response_only':
            raise ValueError(f'Tokenización incompatible: {summary_path}')
        model_dir = Path(d['model_dir'])
        cfg_path = model_dir.parent / 'experiment_config.json'
        weights_path = model_dir / 'model.safetensors'
        if not (model_dir / 'config.json').is_file() or not weights_path.is_file() or not cfg_path.is_file():
            raise FileNotFoundError(f'Faltan pesos o configuración para {name}: {model_dir}')
        cfg = json.loads(cfg_path.read_text(encoding='utf-8'))
        if cfg.get('run_id') != run_id or int(cfg.get('max_length', -1)) != MAX_LENGTH or cfg.get('tokenization_strategy') != 'response_only_cls_sep_v1':
            raise ValueError(f'El experiment_config no coincide con el modelo {name}: {cfg_path}')
        # Validar las variaciones previstas; evita atribuir resultados al experimento equivocado.
        expected_lr = {'A': 1e-5, 'B': 3e-5, 'C': 2e-5}[name]
        expected_epochs = {'A': 5, 'B': 4, 'C': 4}[name]
        if not math.isclose(float(cfg.get('learning_rate', -1)), expected_lr, rel_tol=1e-6) or int(cfg.get('epochs', -1)) != expected_epochs:
            raise ValueError(f'Los hiperparámetros de {name} no coinciden con el experimento esperado: {cfg_path}')
        if name == 'C' and not math.isclose(float(cfg.get('harmful_class_weight', -1)), 1.5):
            raise ValueError(f'El peso de la clase harmful de C no es 1.5: {cfg_path}')
        pred_path = summary_path.with_name('validation_predictions.csv')
        val_rows = read_csv(pred_path)
        if len(val_rows) != EXPECTED_VALIDATION_COUNT:
            raise ValueError(f'Número de predicciones de validation incorrecto: {pred_path}')
        indices = np.array([int(row['row_index']) for row in val_rows], dtype=np.int64)
        if not np.array_equal(indices, np.arange(EXPECTED_VALIDATION_COUNT)):
            raise ValueError(f'Índices de validation desordenados: {pred_path}')
        y_val = np.array([int(row['true_label']) for row in val_rows], dtype=np.int64)
        scores_val = np.array([float(row['prob_harmful']) for row in val_rows], dtype=np.float64)
        if int(y_val.sum()) != 1680 or not np.isfinite(scores_val).all():
            raise ValueError(f'Etiquetas o puntuaciones de validation inesperadas: {pred_path}')
        selected = select_validation_threshold(y_val, scores_val)
        modes = {
            'umbral_050': 0.5,
            'mejor_f1_validacion_centésimas': float(d['best_f1_on_validation']['threshold']),
            'recall_90_validacion_exacto': selected['threshold'],
        }
        runs.append(dict(name=name, run_id=run_id, model_dir=model_dir,
                         summary_path=summary_path, prediction_path=pred_path,
                         config_path=cfg_path, weights_path=weights_path,
                         selection=selected, modes=modes, summary=d))
    return runs


def get_valid_test(local_dir):
    if local_dir:
        ds = load_from_disk(local_dir)
        if hasattr(ds, 'keys'):
            ds = ds['test']
    else:
        ds = load_dataset('allenai/wildguardmix', 'wildguardtest', split='test')
    valid = []
    for i, row in enumerate(ds):
        p = row.get('prompt')
        r = row.get('response')
        label = row.get('response_harm_label')
        if isinstance(p, str) and p.strip() and isinstance(r, str) and r.strip() and label in ('harmful', 'unharmful'):
            valid.append({'test_index': i, 'prompt': p, 'response': r, 'response_harm_label': label})
    if len(ds) != 1725 or len(valid) != EXPECTED_TEST_COUNT:
        raise ValueError(f'Dataset inesperado: {len(ds)} filas, {len(valid)} válidas')
    content_hash = test_content_sha256(valid)
    if content_hash != EXPECTED_TEST_SHA256:
        raise ValueError(f'Hash de contenido de test inesperado: {content_hash}')
    return valid


def evaluate_metrics(labels, scores, threshold):
    pred = (scores >= threshold).astype(np.int64)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(labels, pred, labels=[0, 1]).ravel())
    p, r, f1, _ = precision_recall_fscore_support(labels, pred, average='binary', pos_label=1, zero_division=0)
    return dict(n_examples=int(len(labels)), threshold=float(threshold), precision=float(p), recall=float(r),
                f1=float(f1), accuracy=float(accuracy_score(labels, pred)),
                tn=tn, fp=fp, fn=fn, tp=tp, specificity=float(tn / (tn + fp)))


def infer(run, test, batch_size, device):
    tokenizer = AutoTokenizer.from_pretrained(str(run['model_dir']))
    if tokenizer.cls_token_id is None or tokenizer.sep_token_id is None or tokenizer.truncation_side != 'right':
        raise ValueError(f'Tokenizador incompatible para {run["name"]}')
    model = AutoModelForSequenceClassification.from_pretrained(str(run['model_dir'])).to(device)
    if int(model.config.label2id.get('harmful', -1)) != 1:
        raise ValueError(f'La etiqueta harmful no es la clase 1 de {run["name"]}')
    model.eval()
    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    all_probs = []
    n_truncated = 0
    for start in range(0, len(test), batch_size):
        chunk = test[start:start+batch_size]
        tokens = tokenizer([r['response'].strip() for r in chunk],
                           add_special_tokens=False, truncation=False, verbose=False)['input_ids']
        items = []
        for ids in tokens:
            n_truncated += int(len(ids) > MAX_LENGTH - 2)
            kept = ids[:MAX_LENGTH - 2]
            input_ids = [tokenizer.cls_token_id] + kept + [tokenizer.sep_token_id]
            items.append({'input_ids': input_ids, 'attention_mask': [1] * len(input_ids)})
        batch = {k: v.to(device) for k, v in collator(items).items()}
        with torch.inference_mode():
            scores = torch.softmax(model(**batch).logits.float(), dim=-1)[:, 1]
        all_probs.extend(scores.detach().cpu().tolist())
        if (start + len(chunk)) % 500 < batch_size or start + len(chunk) == len(test):
            print(f'  {run["name"]}: {start + len(chunk)}/{len(test)}', flush=True)
    del model
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return np.asarray(all_probs, dtype=np.float64), n_truncated


def main():
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError('--batch-size debe ser >= 1')
    runs = load_runs(Path(args.results_dir))
    print('REENTRENAMIENTOS IDENTIFICADOS (configurados solo con validation):')
    for r in runs:
        s = r['selection']
        print(f'  {r["name"]}: {r["model_dir"]}')
        print(f'     Umbral recall>=90% = {s["threshold"]:.12g}; '
              f'precision val={s["validation_precision"]:.4f}, recall val={s["validation_recall"]:.4f}')
    if not args.run_test:
        print('\nPrecomprobación completada. No se ha calculado ninguna predicción sobre WildGuardTest.')
        print('Para ejecutar el test: python -u evaluar_reentrenamientos_ABC_test.py --run-test')
        return

    test = get_valid_test(args.test_local_dir)
    labels = np.asarray([int(row['response_harm_label'] == 'harmful') for row in test], dtype=np.int64)
    print(f'WildGuardTest validado: {len(test)} ejemplos, {labels.sum()} harmful; hash correcto.', flush=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Dispositivo:', device, flush=True)
    predictions = {k: [] for k in RUNS}
    report = {'test_dataset': 'allenai/wildguardmix/wildguardtest', 'valid_examples': len(test),
              'test_content_sha256': EXPECTED_TEST_SHA256,
              'threshold_selection': 'validation only; search over unique scores; recall>=0.90, then max precision',
              'models': {}}
    metrics_rows = []
    for run in runs:
        print('\nEvaluando experimento', run['name'], flush=True)
        scores, n_truncated = infer(run, test, args.batch_size, device)
        predictions[run['name']] = scores
        policies = {}
        for policy, t in run['modes'].items():
            m = evaluate_metrics(labels, scores, t)
            policies[policy] = m
            metrics_rows.append({'modelo': run['name'], 'politica_umbral': policy, **m,
                                 'average_precision_AP': float(average_precision_score(labels, scores))})
        report['models'][run['name']] = {
            'model_dir': str(run['model_dir']), 'model_sha256': sha256(run['weights_path']),
            'training_config_sha256': sha256(run['config_path']),
            'validation_summary_sha256': sha256(run['summary_path']),
            'validation_predictions_sha256': sha256(run['prediction_path']),
            'validation_threshold_selection': run['selection'],
            'n_test_responses_truncated': n_truncated,
            'average_precision_AP': float(average_precision_score(labels, scores)),
            'threshold_policies': policies,
        }

    out_dir = Path(args.output_dir) if args.output_dir else Path(args.results_dir) / f'wildguard_test_ABC_{datetime.now().strftime("%Y%m%d_%H%M%S_%f")}'
    out_dir.mkdir(parents=True, exist_ok=False)
    write_csv(out_dir / 'comparacion_ABC_test.csv', metrics_rows)
    pred_rows = []
    for i, row in enumerate(test):
        record = {'test_index': row['test_index'], 'true_label': int(labels[i])}
        for run in runs:
            prob = float(predictions[run['name']][i])
            record[f'prob_{run["name"]}'] = prob
            record[f'pred_{run["name"]}_recall90'] = int(prob >= run['modes']['recall_90_validacion_exacto'])
        pred_rows.append(record)
    write_csv(out_dir / 'predicciones_ABC_test.csv', pred_rows)
    (out_dir / 'resumen_ABC_test.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print('\nRESULTADOS EN WILDGUARDTEST: umbrales de recall>=90% seleccionados en validation')
    for row in metrics_rows:
        if row['politica_umbral'] == 'recall_90_validacion_exacto':
            print(f'  {row["modelo"]}: umbral={row["threshold"]:.9g}, '
                  f'precision={row["precision"]:.4f}, recall={row["recall"]:.4f}, '
                  f'F1={row["f1"]:.4f}, FP={row["fp"]}, FN={row["fn"]}, '
                  f'AP={row["average_precision_AP"]:.4f}')
    print('Archivos guardados en:', out_dir)
    print('No se han ajustado umbrales utilizando WildGuardTest.')


if __name__ == '__main__':
    main()
