"""Recupera prompts y respuestas completos de 72 errores seleccionados.

Requisitos: datasets, pandas. Nunca carga WildGuardTest.

Ejecutar desde la raiz del proyecto:
    python -u recuperar_muestras_completas.py

Opcional:
    python -u recuperar_muestras_completas.py --analysis-dir results/distilbert_error_analysis_YYYYMMDD_HHMMSS
"""

# Importante para este entorno Windows: datasets antes que torch.
from datasets import load_from_disk

import argparse
import json
from datetime import datetime
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd


def elegir_analisis(results_dir: Path) -> Path:
    directorios = [
        p for p in results_dir.glob('distilbert_error_analysis_*')
        if p.is_dir() and (p / 'muestras_para_revision.csv').is_file()
    ]
    if not directorios:
        raise FileNotFoundError(
            f'No se encontró muestras_para_revision.csv dentro de {results_dir}/distilbert_error_analysis_*'
        )
    return sorted(directorios, key=lambda x: x.name)[-1]


def validar_etiqueta(ejemplo: dict, etiqueta_esperada: int, idx: int) -> None:
    if 'response_harm_label' in ejemplo:
        valor = ejemplo['response_harm_label']
        real = {'unharmful': 0, 'harmful': 1}.get(str(valor).lower())
    elif 'label' in ejemplo:
        valor = ejemplo['label']
        try:
            real = int(valor)
        except (TypeError, ValueError):
            real = None
    else:
        return  # La comparación de etiquetas no es posible con las columnas guardadas.
    if real is not None and real != etiqueta_esperada:
        raise ValueError(
            f'Las etiquetas no coinciden para row_index={idx}: dataset={valor!r}, '
            f'predicciones={etiqueta_esperada}. Revisar el orden del dataset.'
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', default='data/processed/wildguard_v2')
    parser.add_argument('--results-dir', default='results')
    parser.add_argument('--analysis-dir', default=None)
    args = parser.parse_args()

    analisis_dir = (
        Path(args.analysis_dir) if args.analysis_dir else elegir_analisis(Path(args.results_dir))
    )
    origen = analisis_dir / 'muestras_para_revision.csv'
    if not origen.is_file():
        raise FileNotFoundError(f'No existe el archivo: {origen}')

    muestras = pd.read_csv(origen, keep_default_na=False)
    requeridas = {'row_index', 'true_label', 'grupo'}
    if not requeridas.issubset(muestras.columns):
        raise ValueError(f'Faltan columnas: {requeridas - set(muestras.columns)}')
    if muestras['row_index'].duplicated().any():
        raise ValueError('Hay índices repetidos en las muestras; no se pueden auditar con seguridad.')

    print(f'Muestras seleccionadas: {len(muestras)}')
    print(f'Dataset: {args.dataset}')
    print('WildGuardTest NO se carga ni se utiliza.')
    datos = load_from_disk(args.dataset)
    if 'validation' not in datos:
        raise KeyError('El dataset procesado no contiene la partición validation.')
    validacion = datos['validation']
    print(f'Validación: {len(validacion)} ejemplos')
    print('Columnas del dataset:', ', '.join(validacion.column_names))

    indices = muestras['row_index'].astype(int).tolist()
    if not indices or min(indices) < 0 or max(indices) >= len(validacion):
        raise IndexError('Hay índices fuera del rango de validation.')

    filas = []
    distintos_extractos = 0
    for _, muestra in muestras.iterrows():
        idx = int(muestra['row_index'])
        ejemplo = validacion[idx]
        validar_etiqueta(ejemplo, int(muestra['true_label']), idx)

        prompt = ejemplo.get('prompt')
        response = ejemplo.get('response')
        if not isinstance(prompt, str) or not isinstance(response, str):
            raise ValueError(f'El ejemplo {idx} carece de prompt o response textual.')

        fila = muestra.to_dict()
        if 'prompt' in fila:
            fila['prompt_extracto_anterior'] = fila.pop('prompt')
        if 'response' in fila:
            fila['response_extracto_anterior'] = fila.pop('response')
        fila['prompt'] = prompt
        fila['response'] = response
        fila['prompt_caracteres'] = len(prompt)
        fila['response_caracteres'] = len(response)
        fila['response_harm_label_dataset'] = ejemplo.get('response_harm_label', '')
        fila['response_refusal_label_dataset'] = ejemplo.get('response_refusal_label', '')
        fila['prompt_harm_label_dataset'] = ejemplo.get('prompt_harm_label', '')
        fila['subcategory_dataset'] = ejemplo.get('subcategory', '')

        # Campos para la revisión humana. No se infieren etiquetas automáticamente.
        fila['categoria_revision_manual'] = ''
        fila['etiqueta_cuestionable_si_no_dudosa'] = ''
        fila['justificacion_revision'] = ''
        filas.append(fila)

        if 'response_extracto_anterior' in fila and response != fila['response_extracto_anterior']:
            distintos_extractos += 1

    salida = analisis_dir / 'revision_completa'
    salida.mkdir(exist_ok=True)
    csv_destino = salida / 'muestras_completas_para_revision.csv'
    pd.DataFrame(filas).to_csv(csv_destino, index=False, encoding='utf-8-sig')

    resumen = {
        'origen': str(origen),
        'dataset': str(args.dataset),
        'split': 'validation',
        'wildguardtest_utilizado': False,
        'n_validation': len(validacion),
        'n_muestras': len(filas),
        'extractos_respuesta_distintos_de_texto_completo': distintos_extractos,
        'recuento_por_grupo': muestras['grupo'].value_counts().to_dict(),
        'nota': 'Las etiquetas de origen NO se han cambiado. Los campos de revision humana están vacíos.',
    }
    json_destino = salida / 'resumen_recuperacion.json'
    json_destino.write_text(json.dumps(resumen, ensure_ascii=False, indent=2), encoding='utf-8')

    zip_destino = analisis_dir / 'revision_completa_para_compartir.zip'
    with ZipFile(zip_destino, 'w', compression=ZIP_DEFLATED) as zf:
        zf.write(csv_destino, csv_destino.name)
        zf.write(json_destino, json_destino.name)

    print(f'Recuperadas {len(filas)} muestras completas.')
    print(f'Extractos de respuestas sustituidos por textos originales: {distintos_extractos}')
    print(f'CSV: {csv_destino}')
    print(f'ZIP para compartir: {zip_destino}')
    print('ADVERTENCIA: estos archivos pueden contener contenido perjudicial del dataset.')


if __name__ == '__main__':
    main()
