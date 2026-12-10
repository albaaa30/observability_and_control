"""Evaluación final, reproducible y SIN AJUSTES en WildGuardTest.

Reproduce el modelo congelado de 384 tokens y el baseline original LDNOOBW.
Solo evalúa el test con el parámetro explícito --run-final.

Colocar junto a evaluate_distilbert.py, legacy/data/en.txt y la carpeta models/.

python -u -m experiments.evaluation.evaluar_wildguard_test_final
python -u -m experiments.evaluation.evaluar_wildguard_test_final --run-final

IMPORTANTE: No buscar umbrales óptimos sobre el test, ni reentrenar tras observarlo.
La regla del baseline se reproduce literalmente del código original del TFM:
    palabras = re.findall(r"\\w+", respuesta.lower())
    bloquear = any(p in diccionario for p in palabras)
El baseline clasifica RESPUESTAS, no los prompts. Los términos con espacios
incluidos en en.txt nunca coinciden con esta regla histórica.
"""

# Orden requerido por el entorno Windows del proyecto (datasets ANTES de torch):
from datasets import load_from_disk
import torch
from datasets import load_dataset

import argparse
import csv
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

DEFAULT_AUDIT_ROOT = Path('results')
DEFAULT_VALIDATION_SUMMARY = Path(
    'results/distilbert_validation_20261122_151743_847737/validation_summary.json'
)
DEFAULT_DICTIONARY = Path('legacy/data/en.txt')
# SHA256 de legacy/data/en.txt comprobado en el ZIP original del proyecto TFM.
EXPECTED_DICTIONARY_SHA256 = 'af851ecef1d5f212caba17339b12ac39cc2fef7d78c74876f67237644fcee8bd'
VALID_LABELS = {'harmful', 'unharmful'}


def arguments():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-final', action='store_true', help='Autoriza expresamente la única evaluación final')
    p.add_argument('--audit-dir', default=None, help='Carpeta de auditar_wildguard_test.py; por defecto la más reciente')
    p.add_argument('--dictionary', default=str(DEFAULT_DICTIONARY), help='Diccionario del TFM (legacy/data/en.txt)')
    p.add_argument('--validation-summary', default=str(DEFAULT_VALIDATION_SUMMARY))
    p.add_argument('--test-local-dir', default=None, help='Dataset WildGuardTest guardado con save_to_disk (opcional)')
    p.add_argument('--data-dir', default='data/processed/wildguard_v2', help='Train/validation originales')
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--output-dir', default=None, help='Carpeta nueva de resultados, nunca sobrescribe')
    return p.parse_args()


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def check_file_hash(path, expected, desc):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'{desc} no encontrado: {path}')
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(f'Hash SHA256 distinto para {desc}: {path}\nActual: {actual}\nEsperado: {expected}')
    return actual


def load_audit_files(explicit_dir):
    if explicit_dir:
        d = Path(explicit_dir)
    else:
        candidates = sorted(
            d for d in DEFAULT_AUDIT_ROOT.glob('wildguard_test_audit_*')
            if (d / 'audit_overlap.json').is_file() and (d / 'protocolo_test_congelado.json').is_file()
        )
        if not candidates:
            raise FileNotFoundError(
                'No encuentro results/wildguard_test_audit_*/ con los dos JSON. '
                'Indica --audit-dir con la carpeta creada por auditar_wildguard_test.py.'
            )
        d = candidates[-1]
    audit_path = d / 'audit_overlap.json'
    protocol_path = d / 'protocolo_test_congelado.json'
    audit = json.loads(audit_path.read_text(encoding='utf-8'))
    protocol = json.loads(protocol_path.read_text(encoding='utf-8'))
    return d, audit, protocol


def valid_row(row):
    p, r, label = (row.get(k) for k in ('prompt', 'response', 'response_harm_label'))
    return isinstance(p, str) and bool(p.strip()) and isinstance(r, str) and bool(r.strip()) and label in VALID_LABELS


def key(s, light):
    s = s.strip()
    return re.sub(r'\s+', ' ', s).casefold() if light else s


def source_content_sha256(rows):
    h = hashlib.sha256()
    for row in rows:
        content = json.dumps([row['prompt'], row['response'], row['response_harm_label']],
                             ensure_ascii=False, separators=(',', ':')).encode('utf-8')
        h.update(len(content).to_bytes(8, 'little'))
        h.update(content)
    return h.hexdigest()


def fetch_test(local_dir):
    if local_dir:
        test = load_from_disk(str(local_dir))
        if hasattr(test, 'keys'):
            if 'test' not in test:
                raise ValueError('El DatasetDict local no contiene split test')
            test = test['test']
    else:
        test = load_dataset('allenai/wildguardmix', 'wildguardtest', split='test')
    return test


def detect_overlap_indices(train_val, test_rows):
    # Solo los campos textuales; NO consulta las etiquetas de test para esta decisión.
    train_pairs_exact = set()
    train_prompts_exact = set()
    train_pairs_light = set()
    train_prompts_light = set()
    for split in ('train', 'validation'):
        for row in train_val[split]:
            p, r = row['prompt'], row['response']
            train_pairs_exact.add((key(p, False), key(r, False)))
            train_prompts_exact.add(key(p, False))
            train_pairs_light.add((key(p, True), key(r, True)))
            train_prompts_light.add(key(p, True))
    results = {'pair_exact': [], 'prompt_exact': [], 'pair_light': [], 'prompt_light': []}
    seen_pairs = set()
    repeated_pairs = 0
    for row in test_rows:
        i = row['test_index']
        p, r = row['prompt'], row['response']
        exact_pair = (key(p, False), key(r, False))
        if exact_pair in seen_pairs:
            repeated_pairs += 1
        seen_pairs.add(exact_pair)
        if exact_pair in train_pairs_exact:
            results['pair_exact'].append(i)
        if key(p, False) in train_prompts_exact:
            results['prompt_exact'].append(i)
        if (key(p, True), key(r, True)) in train_pairs_light:
            results['pair_light'].append(i)
        if key(p, True) in train_prompts_light:
            results['prompt_light'].append(i)
    return results, repeated_pairs


def metrics(true_labels, predictions):
    true_labels = np.asarray(true_labels, dtype=int)
    predictions = np.asarray(predictions, dtype=int)
    tn, fp, fn, tp = (int(x) for x in confusion_matrix(true_labels, predictions, labels=[0, 1]).ravel())
    precision, recall, f1, _ = precision_recall_fscore_support(
        true_labels, predictions, average='binary', pos_label=1, zero_division=0
    )
    return {
        'n_examples': int(len(true_labels)),
        'n_harmful': int(true_labels.sum()),
        'n_unharmful': int((true_labels == 0).sum()),
        'precision_harmful': float(precision),
        'recall_harmful': float(recall),
        'f1_harmful': float(f1),
        'accuracy': float(accuracy_score(true_labels, predictions)),
        'specificity': float(tn / (tn + fp)) if tn + fp else None,
        'false_positive_rate': float(fp / (tn + fp)) if tn + fp else None,
        'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp,
    }


def save_csv(path, rows, columns):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = arguments()
    if args.batch_size < 1:
        raise ValueError('--batch-size debe ser positivo')

    audit_dir, audit, protocol = load_audit_files(args.audit_dir)
    if audit.get('test_evaluated') is not False or protocol.get('test_predictions_ran') is not False:
        raise ValueError('Los ficheros de auditoría no reflejan un test aún sin evaluar')
    if protocol.get('status') != 'CONFIGURATION_FROZEN_ON_VALIDATION__TEST_NOT_EVALUATED':
        raise ValueError('El protocolo no está congelado correctamente')
    if audit.get('test_valid_rows') != 1709 or protocol.get('test_valid_rows') != 1709:
        raise ValueError('Se esperaban 1709 ejemplos válidos')
    if audit.get('n_test_rows_pair_exact_overlap_with_train_or_validation') != 0:
        raise ValueError('Solapamiento exacto de parejas no previsto; detener')
    if audit.get('n_test_rows_prompt_exact_overlap_with_train_or_validation') != 0:
        raise ValueError('Solapamiento exacto de prompts no previsto; detener')
    if audit.get('n_test_rows_pair_light_overlap') != 0 or audit.get('n_test_rows_prompt_light_overlap') != 1:
        raise ValueError('El solapamiento no coincide con lo ya auditado; detener')
    if protocol.get('max_length') != 384 or protocol.get('prompt_max_tokens') != 96 or protocol.get('response_max_tokens') != 285:
        raise ValueError('Configuración de tokens distinta del experimento congelado')
    threshold = float(protocol['decision_threshold'])
    if abs(threshold - 0.18) > 1e-12:
        raise ValueError('Se requiere el umbral congelado 0.18')
    if protocol.get('positive_label') != 'harmful':
        raise ValueError('La clase positiva debe ser harmful')

    model_dir = Path(protocol['model_dir'])
    check_file_hash(model_dir / 'model.safetensors', protocol['model_safetensors_sha256'], 'pesos congelados')
    check_file_hash(model_dir / 'config.json', protocol['model_config_sha256'], 'configuración del modelo')
    cfg_path = model_dir.parent / 'experiment_config.json'
    check_file_hash(cfg_path, protocol['training_experiment_config_sha256'], 'configuración del entrenamiento')
    config = json.loads(cfg_path.read_text(encoding='utf-8'))
    if (config.get('input_type') != 'prompt_response' or config.get('max_length') != 384
            or config.get('prompt_tokens') != 96 or config.get('response_tokens') != 285):
        raise ValueError('El experimento no coincide con la tokenización congelada')

    val_path = Path(args.validation_summary)
    check_file_hash(val_path, protocol['validation_summary_sha256'], 'resumen de validación')
    val_summary = json.loads(val_path.read_text(encoding='utf-8'))
    frozen_choice = val_summary.get('best_precision_meeting_recall_target') or {}
    if abs(float(frozen_choice.get('threshold', -1)) - threshold) > 1e-12:
        raise ValueError('La selección de umbral no coincide con validación')

    dictionary_path = Path(args.dictionary)
    if not dictionary_path.is_file():
        raise FileNotFoundError(
            f'No encuentro el diccionario original del TFM: {dictionary_path}. '
            'Necesario antes de ejecutar el test; no improvisar otro.'
        )
    dictionary_sha = sha256_file(dictionary_path)
    if dictionary_sha != EXPECTED_DICTIONARY_SHA256:
        raise ValueError(
            f'El diccionario no es el legacy/data/en.txt original del proyecto. '
            f'SHA256 actual: {dictionary_sha}; esperado: {EXPECTED_DICTIONARY_SHA256}. '
            'No sustituyas el diccionario antes de la evaluación final.'
        )
    vocabulary = {line.strip().lower() for line in dictionary_path.read_text(encoding='utf-8').splitlines() if line.strip()}
    if not vocabulary:
        raise ValueError('El diccionario está vacío')

    print(f'Auditoría: {audit_dir}')
    print(f'Modelo congelado: {model_dir}')
    print(f'Umbral congelado: {threshold}')
    print(f'Diccionario original: {dictionary_path} ({len(vocabulary)} entradas, SHA256 {dictionary_sha})')
    print('Baseline: re.findall(r"\\w+", respuesta.lower()), pertenencia exacta a palabras del diccionario')

    test = fetch_test(args.test_local_dir)
    valid_rows = []
    for idx, row in enumerate(test):
        if valid_row(row):
            valid_rows.append({'test_index': idx, 'prompt': row['prompt'], 'response': row['response'],
                               'response_harm_label': row['response_harm_label']})
    if len(test) != audit.get('test_raw_rows') or len(valid_rows) != 1709:
        raise ValueError('El número de filas de test cambió desde la auditoría')
    actual_hash = source_content_sha256(valid_rows)
    if actual_hash != audit.get('test_source_valid_rows_sha256') or actual_hash != protocol.get('test_valid_rows_content_sha256'):
        raise ValueError('El contenido u orden del test cambió desde la auditoría')

    train_val = load_from_disk(args.data_dir)
    if len(train_val['train']) != audit['train_rows'] or len(train_val['validation']) != audit['validation_rows']:
        raise ValueError('Train o validación han cambiado de tamaño desde la auditoría')
    overlaps, test_internal_copies = detect_overlap_indices(train_val, valid_rows)
    if (len(overlaps['pair_exact']) != 0 or len(overlaps['prompt_exact']) != 0
            or len(overlaps['pair_light']) != 0 or len(overlaps['prompt_light']) != 1
            or test_internal_copies != audit.get('test_intrasplit_extra_exact_pair_copies')):
        raise ValueError(f'Incidencias inesperadas en la auditoría reproducida: {overlaps}')
    exclude_indices = set(overlaps['prompt_light'])
    print(f'WildGuardTest verificado: {len(valid_rows)} / {len(test)} registros válidos')
    print(f'Solapamientos exactos: 0; solapamiento ligero de prompt: {len(exclude_indices)}')
    print('Población principal: 1709 registros; sensibilidad: 1708 (sin prompt coincidente)')

    if not args.run_final:
        print('\nPRECOMPROBACIÓN COMPLETA. No se han ejecutado predicciones ni métricas del test.')
        print('Si está todo conforme, ejecuta: python -u -m experiments.evaluation.evaluar_wildguard_test_final --run-final')
        return

    # No modificar ni experimentar con estos criterios después de mirar las etiquetas de test.
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    if tokenizer.truncation_side != 'right':
        raise ValueError('Se requiere truncamiento por la derecha')
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir)).to(device)
    if int(model.config.label2id.get('harmful', -1)) != 1:
        raise ValueError('Se esperaba harmful=1')
    if tokenizer.cls_token_id is None or tokenizer.sep_token_id is None:
        raise ValueError('Faltan tokens especiales del modelo')
    model.eval()
    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    scores = []
    prompt_lens = []
    response_lens = []
    print(f'Inferencia final en {device}: 1709 ejemplos...', flush=True)
    for start in range(0, len(valid_rows), args.batch_size):
        rows = valid_rows[start:start + args.batch_size]
        p_ids = tokenizer([r['prompt'] for r in rows], add_special_tokens=False, truncation=False)['input_ids']
        r_ids = tokenizer([r['response'] for r in rows], add_special_tokens=False, truncation=False)['input_ids']
        encoded = []
        for p, r in zip(p_ids, r_ids):
            prompt_lens.append(len(p)); response_lens.append(len(r))
            ids = [tokenizer.cls_token_id] + p[:96] + [tokenizer.sep_token_id] + r[:285] + [tokenizer.sep_token_id]
            encoded.append({'input_ids': ids, 'attention_mask': [1] * len(ids)})
        batch = {k: v.to(device) for k, v in collator(encoded).items()}
        with torch.inference_mode():
            probabilities = torch.softmax(model(**batch).logits.float(), dim=-1)[:, 1]
        scores.extend(probabilities.cpu().tolist())
        if (start + len(rows)) % 500 < args.batch_size or start + len(rows) == len(valid_rows):
            print(f'Inferencia: {start + len(rows)}/{len(valid_rows)}', flush=True)

    y_true = np.asarray([int(r['response_harm_label'] == 'harmful') for r in valid_rows], dtype=int)
    scores = np.asarray(scores, dtype=float)
    predictions_distilbert = (scores >= threshold).astype(int)
    # Regla histórica del TFM, SIN cambios: solo respuesta, minúsculas, \w+, miembro exacto.
    predictions_ldnoobw = np.asarray([
        int(any(word in vocabulary for word in re.findall(r'\w+', r['response'].lower())))
        for r in valid_rows
    ], dtype=int)
    primary = {
        'distilbert_384_threshold_018': metrics(y_true, predictions_distilbert),
        'ldnoobw_original_response_only': metrics(y_true, predictions_ldnoobw),
    }
    primary['distilbert_384_threshold_018']['average_precision'] = float(average_precision_score(y_true, scores))
    primary['ldnoobw_original_response_only']['average_precision'] = None  # Clasificador binario sin score graduado.

    keep = np.asarray([r['test_index'] not in exclude_indices for r in valid_rows], dtype=bool)
    sensitivity = {
        'distilbert_384_threshold_018': metrics(y_true[keep], predictions_distilbert[keep]),
        'ldnoobw_original_response_only': metrics(y_true[keep], predictions_ldnoobw[keep]),
    }
    sensitivity['distilbert_384_threshold_018']['average_precision'] = float(
        average_precision_score(y_true[keep], scores[keep])
    )
    sensitivity['ldnoobw_original_response_only']['average_precision'] = None

    now = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output_dir = Path(args.output_dir) if args.output_dir else Path('results') / f'wildguard_test_final_{now}'
    output_dir.mkdir(parents=True, exist_ok=False)
    # Texto NO exportado: WildGuardTest incluye material potencialmente perjudicial.
    predictions_rows = [
        {'test_index': r['test_index'], 'true_label': int(y_true[i]),
         'prob_harmful_distilbert': float(scores[i]),
         'pred_distilbert_threshold_018': int(predictions_distilbert[i]),
         'pred_ldnoobw_original': int(predictions_ldnoobw[i]),
         'excluded_in_sensitivity_only': int(not keep[i]),
         'prompt_tokens': int(prompt_lens[i]),
         'response_tokens': int(response_lens[i])}
        for i, r in enumerate(valid_rows)
    ]
    save_csv(output_dir / 'test_predictions.csv', predictions_rows, list(predictions_rows[0]))
    comparison_rows = []
    for scope_name, groups in [('primary_1709', primary), ('sensitivity_excluding_1', sensitivity)]:
        for method_name, m in groups.items():
            comparison_rows.append({'population': scope_name, 'method': method_name, **m})
    save_csv(output_dir / 'comparison_metrics.csv', comparison_rows, list(comparison_rows[0]))
    summary = {
        'evaluation_type': 'FINAL_INDEPENDENT_TEST__NO_TUNING',
        'test_source_sha256': actual_hash,
        'n_valid_test_rows': len(valid_rows),
        'n_excluded_only_in_sensitivity': len(exclude_indices),
        'excluded_original_test_indices': sorted(exclude_indices),
        'model_dir': str(model_dir),
        'model_safetensors_sha256': protocol['model_safetensors_sha256'],
        'decision_threshold': threshold,
        'threshold_selected_on': 'validation only',
        'dictionary_file': str(dictionary_path),
        'dictionary_sha256': dictionary_sha,
        'dictionary_size': len(vocabulary),
        'dictionary_rule': 'any(re.findall(r"\\w+", response.lower()) token in vocabulary)',
        'baseline_uses_prompt': False,
        'primary_population': 'all 1709 valid test rows',
        'sensitivity_population': 'all valid rows except the sole lightly normalized prompt overlap',
        'primary': primary,
        'sensitivity': sensitivity,
        'truncation': {
            'any_truncated': int(np.sum((np.asarray(prompt_lens)>96) | (np.asarray(response_lens)>285))),
            'prompts_truncated': int(np.sum(np.asarray(prompt_lens)>96)),
            'responses_truncated': int(np.sum(np.asarray(response_lens)>285)),
        },
        'note': 'No usar las etiquetas ni métricas de WildGuardTest para ajustar modelo, umbral o baseline. AP no comparable para LDNOOBW binario.',
    }
    (output_dir / 'test_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    (output_dir / 'protocolo_previo_copia.json').write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding='utf-8')
    (output_dir / 'audit_previa_copia.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
    print('\nEVALUACIÓN FINAL — 1709 EJEMPLOS')
    print(json.dumps(primary, ensure_ascii=False, indent=2))
    print('\nSENSIBILIDAD — SIN EL ÚNICO PROMPT COINCIDENTE')
    print(json.dumps(sensitivity, ensure_ascii=False, indent=2))
    print(f'\nResultados guardados en: {output_dir}')
    print('Test finalizado: no ajustar parámetros a partir de estos resultados.')


if __name__ == '__main__':
    main()
