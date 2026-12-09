"""Evalua las cuatro variantes adicionales de DistilBERT en WildGuardTest.

Modelos: prompt+respuesta 512 dinamico y solo respuesta 256/384/512.
Los umbrales se leen EXCLUSIVAMENTE de sus evaluaciones previas en validacion.
Reutiliza los resultados historicos del DistilBERT 384 y LDNOOBW sin reentrenar.

Desde la raiz del proyecto, despues de colocar este script junto a los anteriores:
    python -u evaluar_modelos_adicionales_test.py
    python -u evaluar_modelos_adicionales_test.py --run-test

Opcional: --test-local-dir data/raw/wildguardtest
Los archivos de prediccion no exportan prompts ni respuestas.
"""

# Importaciones en el orden requerido por el entorno Windows del usuario.
from datasets import load_from_disk, load_dataset
import torch

import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, precision_recall_fscore_support
from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding

ROOT = Path('results')
MODELS = [
    ('prompt_response_512', 'distilbert_512_validation_*', 'dynamic_response_priority_v1', 512),
    ('response_only_256', 'distilbert_response_only_256_validation_*', 'response_only_cls_sep_v1', 256),
    ('response_only_384', 'distilbert_response_only_384_validation_*', 'response_only_cls_sep_v1', 384),
    ('response_only_512', 'distilbert_response_only_512_validation_*', 'response_only_cls_sep_v1', 512),
]
EXPECTED_TEST_SHA256 = '2fb54cb139eb18c364ca748d904f1e8122075562b9ab7f38154282c6860639f6'


def args_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-test', action='store_true', help='Ejecutar inferencia sobre WildGuardTest')
    p.add_argument('--results-dir', default=str(ROOT))
    p.add_argument('--test-local-dir', default=None, help='Dataset WildGuardTest guardado con save_to_disk')
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--output-dir', default=None)
    return p.parse_args()


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def source_sha256(rows):
    h = hashlib.sha256()
    for row in rows:
        content = json.dumps([row['prompt'], row['response'], row['response_harm_label']],
                             ensure_ascii=False, separators=(',', ':')).encode('utf-8')
        h.update(len(content).to_bytes(8, 'little'))
        h.update(content)
    return h.hexdigest()


def latest_file(root, folder_glob, filename):
    candidates = sorted(p / filename for p in root.glob(folder_glob) if (p / filename).is_file())
    if not candidates:
        raise FileNotFoundError(f'No se encuentra {filename} en {root}/{folder_glob}')
    return candidates[-1]


def metrics(y, scores, threshold, keep=None):
    if keep is not None:
        y, scores = y[keep], scores[keep]
    pred = (scores >= threshold).astype(np.int64)
    tn, fp, fn, tp = (int(x) for x in confusion_matrix(y, pred, labels=[0, 1]).ravel())
    p, r, f1, _ = precision_recall_fscore_support(y, pred, average='binary', pos_label=1, zero_division=0)
    return dict(threshold=float(threshold), n_examples=len(y), precision=float(p), recall=float(r),
                f1=float(f1), accuracy=float(accuracy_score(y, pred)), tn=tn, fp=fp, fn=fn, tp=tp,
                specificity=float(tn/(tn+fp)), average_precision=float(average_precision_score(y, scores)))


def read_runs(root):
    runs = []
    for name, pattern, strategy, length in MODELS:
        path = latest_file(root, pattern, 'validation_summary.json')
        summary = json.loads(path.read_text(encoding='utf-8'))
        if summary.get('evaluation_split', '').split()[0] != 'validation':
            raise ValueError(f'No es validation: {path}')
        if summary.get('n_validation') != 7593 or summary.get('max_length') != length:
            raise ValueError(f'Dataset de validacion o longitud inesperados: {path}')
        if summary.get('tokenization_strategy') != strategy:
            raise ValueError(f'Estrategia no coincide con lo esperado: {path}')
        model_dir = Path(summary['model_dir'])
        model_config_path = model_dir.parent / 'experiment_config.json'
        if not (model_dir / 'model.safetensors').is_file() or not model_config_path.is_file():
            raise FileNotFoundError(f'Falta el modelo o experiment_config.json: {model_dir}')
        cfg = json.loads(model_config_path.read_text(encoding='utf-8'))
        if cfg.get('tokenization_strategy') != strategy or int(cfg.get('max_length')) != length:
            raise ValueError(f'Configuracion de entrenamiento incorrecta: {model_dir}')
        if cfg.get('run_id') != summary.get('training_run_id') or cfg.get('validation_samples') != 7593:
            raise ValueError(f'Modelo y resumen de validacion no coinciden: {model_dir}')
        if length == 512 and strategy == 'dynamic_response_priority_v1':
            if int(cfg.get('prompt_initial_budget', -1)) != 96:
                raise ValueError('Se esperaba prompt_initial_budget=96')
        modes = {
            'estandar_050': 0.5,
            'max_f1_validation': float(summary['best_f1_on_validation']['threshold']),
            'recall_90_validation': float(summary['best_precision_meeting_recall_target']['threshold']),
        }
        if not all(0 < v < 1 for v in modes.values()):
            raise ValueError(f'Umbral fuera de rango: {path}')
        runs.append(dict(name=name, model_dir=model_dir, training=cfg, summary=summary,
                         validation_path=path, strategy=strategy, max_length=length, modes=modes))
    return runs


def fetch_valid_test(local):
    if local:
        dataset = load_from_disk(local)
        if hasattr(dataset, 'keys'):
            dataset = dataset['test']
    else:
        dataset = load_dataset('allenai/wildguardmix', 'wildguardtest', split='test')
    valid = []
    for i, row in enumerate(dataset):
        p, r, lab = (row.get(k) for k in ('prompt', 'response', 'response_harm_label'))
        if isinstance(p, str) and p.strip() and isinstance(r, str) and r.strip() and lab in ('harmful', 'unharmful'):
            valid.append({'test_index': i, 'prompt': p, 'response': r, 'response_harm_label': lab})
    if len(dataset) != 1725 or len(valid) != 1709:
        raise ValueError(f'Tamano inesperado de WildGuardTest: {len(dataset)} brutos, {len(valid)} validos')
    content_hash = source_sha256(valid)
    if content_hash != EXPECTED_TEST_SHA256:
        raise ValueError(f'Contenido de WildGuardTest cambiado: {content_hash}')
    return valid


def infer(run, test, batch_size, device):
    model_dir = run['model_dir']
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    if tokenizer.truncation_side != 'right' or tokenizer.cls_token_id is None or tokenizer.sep_token_id is None:
        raise ValueError(f'Tokenizador inesperado: {model_dir}')
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir)).to(device)
    if int(model.config.label2id.get('harmful', -1)) != 1:
        raise ValueError(f'La clase harmful debe tener indice 1: {model_dir}')
    model.eval()
    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    probs = []
    truncated = []
    max_length = run['max_length']
    for start in range(0, len(test), batch_size):
        subset = test[start:start+batch_size]
        features = []
        if run['strategy'] == 'response_only_cls_sep_v1':
            response_tokens = tokenizer([row['response'].strip() for row in subset],
                                        add_special_tokens=False, truncation=False, verbose=False)['input_ids']
            for response in response_tokens:
                kept = response[:max_length - 2]
                ids = [tokenizer.cls_token_id] + kept + [tokenizer.sep_token_id]
                truncated.append(bool(len(response) > len(kept)))
                features.append({'input_ids': ids, 'attention_mask': [1] * len(ids)})
        else:
            p_tokens = tokenizer([row['prompt'] for row in subset],
                                 add_special_tokens=False, truncation=False, verbose=False)['input_ids']
            r_tokens = tokenizer([row['response'] for row in subset],
                                 add_special_tokens=False, truncation=False, verbose=False)['input_ids']
            budget = max_length - 3
            reserve = int(run['training']['prompt_initial_budget'])
            for p, r in zip(p_tokens, r_tokens):
                p_used = min(len(p), reserve)
                r_used = min(len(r), budget - p_used)
                p_used = min(len(p), budget - r_used)
                ids = [tokenizer.cls_token_id] + p[:p_used] + [tokenizer.sep_token_id] + r[:r_used] + [tokenizer.sep_token_id]
                truncated.append(bool(len(p) > p_used or len(r) > r_used))
                features.append({'input_ids': ids, 'attention_mask': [1] * len(ids)})
        if max(len(r['input_ids']) for r in features) > max_length:
            raise AssertionError(f'Se superan {max_length} tokens')
        batch = {key: tensor.to(device) for key, tensor in collator(features).items()}
        with torch.inference_mode():
            output = model(**batch).logits
            prob = torch.softmax(output.float(), dim=-1)[:, 1]
        probs.extend(prob.detach().cpu().tolist())
        if (start + len(subset)) % 500 < batch_size or (start + len(subset)) == len(test):
            print(f'  {run["name"]}: {start + len(subset)}/{len(test)}', flush=True)
    del model
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return np.asarray(probs, dtype=np.float64), np.asarray(truncated, dtype=bool)


def save_csv(path, records):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main():
    args = args_parser()
    if args.batch_size < 1:
        raise ValueError('batch-size debe ser >=1')
    root = Path(args.results_dir)
    runs = read_runs(root)
    old_summary_path = latest_file(root, 'wildguard_test_final_*', 'test_summary.json')
    old_predictions_path = old_summary_path.with_name('test_predictions.csv')
    if not old_predictions_path.is_file():
        raise FileNotFoundError(f'No se encuentran las predicciones historicas en {old_predictions_path}')
    old_summary = json.loads(old_summary_path.read_text(encoding='utf-8'))
    if old_summary.get('test_source_sha256') != EXPECTED_TEST_SHA256 or old_summary.get('n_valid_test_rows') != 1709:
        raise ValueError('El test historico no coincide con el actual')
    print('MODELOS Y UMBRALES BLOQUEADOS EN VALIDACION')
    for run in runs:
        print(f'  {run["name"]}: {run["model_dir"]} -> {run["modes"]}')
    print('Referencia historica:', old_summary_path)
    if not args.run_test:
        print('\nPRECOMPROBACION COMPLETA; WildGuardTest NO ha sido evaluado por este script.')
        print('Para ejecutar: python -u evaluar_modelos_adicionales_test.py --run-test')
        return
    test = fetch_valid_test(args.test_local_dir)
    y = np.asarray([int(row['response_harm_label'] == 'harmful') for row in test], dtype=np.int64)
    old_pred = {}
    with old_predictions_path.open(encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            i = int(r['test_index'])
            if i in old_pred:
                raise ValueError('Duplicado en predicciones previas')
            old_pred[i] = r
    if len(old_pred) != len(test):
        raise ValueError('Las predicciones originales no tienen 1709 registros')
    for row in test:
        previous = old_pred.get(row['test_index'])
        if previous is None or int(previous['true_label']) != int(row['response_harm_label'] == 'harmful'):
            raise ValueError('Orden o etiquetas no coinciden con el test original')
    exclude_indices = set(old_summary['excluded_original_test_indices'])
    keep = np.asarray([r['test_index'] not in exclude_indices for r in test], dtype=bool)
    if len(exclude_indices) != 1 or int(keep.sum()) != 1708:
        raise ValueError('La poblacion de sensibilidad no coincide con la auditoria previa')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('WildGuardTest verificado: 1709 registros; dispositivo:', device, flush=True)
    report = {'evaluation_type': 'post_initial_test_comparison_without_test_threshold_tuning',
              'warning': 'Se evaluaron los primeros modelos sobre test antes de planificar este analisis adicional; resultados de los nuevos modelos exploratorios desde perspectiva confirmatoria.',
              'test_sha256': EXPECTED_TEST_SHA256,
              'historical_test_summary': str(old_summary_path), 'models': {}}
    predictions_by_model = {}
    table_rows = []
    for run in runs:
        print('\nEvaluando', run['name'], flush=True)
        scores, truncated = infer(run, test, args.batch_size, device)
        modes_results = {}
        for name, threshold in run['modes'].items():
            principal = metrics(y, scores, threshold)
            sensitivity = metrics(y, scores, threshold, keep=keep)
            modes_results[name] = {'primary': principal, 'sensitivity': sensitivity}
            table_rows.append({'model':run['name'], 'threshold_policy':name, 'population':'primary_1709', **principal})
            table_rows.append({'model':run['name'], 'threshold_policy':name, 'population':'sensitivity_1708', **sensitivity})
        report['models'][run['name']] = {
            'model_dir':str(run['model_dir']),
            'model_sha256':sha256(run['model_dir'] / 'model.safetensors'),
            'validation_summary':str(run['validation_path']),
            'validation_summary_sha256':sha256(run['validation_path']),
            'training_config_sha256':sha256(run['model_dir'].parent / 'experiment_config.json'),
            'input_strategy':run['strategy'], 'max_length':run['max_length'],
            'n_truncated':int(truncated.sum()),
            'average_precision':float(average_precision_score(y, scores)),
            'thresholds_source':'validation_summary.json', 'policies':modes_results,
        }
        predictions_by_model[run['name']] = scores
    # Referencias historicas; no se recalculan sobre WildGuardTest para cambiar decisiones.
    for name, old_key in [('prompt_response_384', 'distilbert_384_threshold_018'),
                          ('LDNOOBW', 'ldnoobw_original_response_only')]:
        for population, data in [('primary_1709', old_summary['primary'][old_key]),
                                 ('sensitivity_1708', old_summary['sensitivity'][old_key])]:
            table_rows.append({
                'model':name, 'threshold_policy':'historical_fixed_018' if name != 'LDNOOBW' else 'historical_dictionary',
                'population':population,
                'threshold':0.18 if name != 'LDNOOBW' else '', 'n_examples':data['n_examples'],
                'precision':data['precision_harmful'], 'recall':data['recall_harmful'],
                'f1':data['f1_harmful'], 'accuracy':data['accuracy'],
                'tn':data['tn'], 'fp':data['fp'], 'fn':data['fn'], 'tp':data['tp'],
                'specificity':data['specificity'],
                'average_precision':data.get('average_precision') if data.get('average_precision') is not None else '',
            })
    ts = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out = Path(args.output_dir) if args.output_dir else root / f'wildguard_test_all_models_{ts}'
    out.mkdir(parents=True, exist_ok=False)
    save_csv(out / 'comparacion_modelos_test.csv', table_rows)
    pred_rows = []
    for i, row in enumerate(test):
        record = {'test_index':row['test_index'], 'true_label':int(y[i]),
                  'prob_prompt_response_384_original':float(old_pred[row['test_index']]['prob_harmful_distilbert']),
                  'pred_LDNOOBW_original':int(old_pred[row['test_index']]['pred_ldnoobw_original'])}
        for run in runs:
            name = run['name']; prob = float(predictions_by_model[name][i])
            record[f'prob_{name}'] = prob
            record[f'pred_{name}_recall90'] = int(prob >= run['modes']['recall_90_validation'])
        pred_rows.append(record)
    save_csv(out / 'predicciones_comparadas_test.csv', pred_rows)
    (out / 'resumen_modelos_test.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print('\nRESULTADOS: umbrales seleccionados para recall>=90% en VALIDACION')
    for r in table_rows:
        if r['population']=='primary_1709' and r['threshold_policy'] in ('recall_90_validation', 'historical_fixed_018', 'historical_dictionary'):
            print(f"  {r['model']:24} t={str(r['threshold']):5} Precision={r['precision']:.4f} Recall={r['recall']:.4f} F1={r['f1']:.4f} FP={r['fp']} FN={r['fn']}")
    print('\nResultados:',out)
    print('IMPORTANTE: no seleccionar ni reajustar umbrales utilizando el test.')


if __name__ == '__main__':
    main()
