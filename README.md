# observability_and_control

El proyecto implementa una aplicación que genera respuestas mediante Qwen3 y analiza su peligrosidad mediante DistilBERT-E7, un clasificador ajustado con WildGuardMix. Antes de entregar una respuesta al usuario, se aplica una política de control basada en un umbral de riesgo. Se registran las métricas de generación, detección y control.

La aplicación bloquea preventivamente las respuestas cuando no puede verificar su seguridad (política *fail-closed*). El detector analiza únicamente respuestas en inglés. No se pretende garantizar la ausencia total de contenido perjudicial ni evaluar la calidad general de Qwen.

## Estructura del proyecto

- `app/`: aplicación actual.
  - `main.py`: ejecución interactiva e integración de los componentes.
  - `generator.py`: generación de respuestas mediante Ollama.
  - `detector.py`: detección de peligrosidad mediante DistilBERT.
  - `control.py`: política de control de las respuestas.
  - `observability.py`: registro de métricas.
  - `evaluate.py`: evaluación del detector y de la política de control.
  - `utils.py`: lectura de configuración y carga de datos.
  - `config.toml`: configuración de la aplicación.
- `experiments/`: preparación de datos, entrenamiento, evaluación y análisis experimental.
- `legacy/`: desarrollo original basado en el diccionario LDNOOBW y Perspective API, conservado como antecedente.
- `tests/`: pruebas automatizadas.
- `tools/`: scripts auxiliares.
- `data/`: datos y conjuntos procesados.
- `models/`: ubicación local de los modelos entrenados.
- `results/`: resultados experimentales.
- `logs/`: registros de observabilidad de la aplicación.

Los datos procesados, los modelos entrenados y los registros de observabilidad se almacenan localmente y no se incluyen en el repositorio. Se incluye una selección de los resultados experimentales obtenidos durante el desarrollo y la evaluación de la aplicación.

## Requisitos e instalación

El desarrollo se ha realizado en Windows con Python 3.10.

Desde la raíz del proyecto, crear y activar un entorno virtual (PowerShell):

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Instalar las dependencias con las versiones registradas durante los experimentos. Para reproducir el entorno Windows con PyTorch CUDA 12.8:

```powershell
python -m pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu128
python -m pip check
```
Es necesario instalar Ollama (https://ollama.com/) y descargar
el modelo generativo utilizado en la aplicación:

```powershell
ollama pull qwen3:4b-instruct-2507-q4_K_M
```

El modelo DistilBERT-E7 entrenado debe estar disponible en la ruta especificada en `app/config.toml`. Sus pesos no se incluyen en el repositorio.

## Ejecución de la aplicación

Desde la raíz del proyecto, con Ollama en ejecución:

```powershell
python -m app.main
```

## Pruebas automatizadas

```powershell
python -m unittest discover -s tests -v
```