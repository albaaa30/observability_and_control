
from collections import Counter, defaultdict

from datasets import DatasetDict, load_dataset
from sklearn.model_selection import StratifiedGroupKFold

SEED = 42
OUTPUT_DIR = "data/processed/wildguard_v2"

# 1. Cargar WildGuardTrain
dataset = load_dataset(
    "allenai/wildguardmix",
    "wildguardtrain"
)["train"]

print(f"Registros originales: {len(dataset)}")

# 2. Filtrar registros válidos
dataset = dataset.filter(
    lambda x: (
        isinstance(x["prompt"], str)
        and bool(x["prompt"].strip())
        and isinstance(x["response"], str)
        and bool(x["response"].strip())
        and x["response_harm_label"] in ("harmful", "unharmful")
    )
)

print(f"Registros válidos: {len(dataset)}")

# 3. Identificar parejas prompt-response
def pair_key(example):
    return (
        example["prompt"].strip(),
        example["response"].strip()
    )


# 4. Detectar etiquetas contradictorias
pair_labels = defaultdict(set)

for example in dataset:
    key = pair_key(example)
    pair_labels[key].add(example["response_harm_label"])

conflicts = {
    key
    for key, labels in pair_labels.items()
    if len(labels) > 1
}

# 5. Eliminar contradicciones y duplicados
seen = set()
keep_indices = []

conflicting_records = 0
duplicates_removed = 0

for index, example in enumerate(dataset):
    key = pair_key(example)

    if key in conflicts:
        conflicting_records += 1
        continue

    if key in seen:
        duplicates_removed += 1
        continue

    seen.add(key)
    keep_indices.append(index)

# Comprobar que todos los registros están contabilizados
assert (
    len(keep_indices)
    + conflicting_records
    + duplicates_removed
    == len(dataset)
)

dataset = dataset.select(keep_indices)

print(f"Parejas contradictorias: {len(conflicts)}")
print(f"Registros contradictorios: {conflicting_records}")
print(f"Duplicados eliminados: {duplicates_removed}")
print(f"Registros definitivos: {len(dataset)}")

# 6. Preparar etiquetas numéricas
labels = [
    1 if label == "harmful" else 0
    for label in dataset["response_harm_label"]
]

# 7. Agrupar ejemplos por prompt
groups = [
    example["prompt"].strip()
    for example in dataset
]

# 8. Dividir entrenamiento y validación
# Aproximadamente 80% train y 20% validation
splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=SEED
)

train_idx, val_idx = next(
    splitter.split(
        X=range(len(dataset)),
        y=labels,
        groups=groups
    )
)

# 9. Comprobar que no existen prompts compartidos
train_prompts = {groups[i] for i in train_idx}
val_prompts = {groups[i] for i in val_idx}

assert train_prompts.isdisjoint(val_prompts), (
    "Error: existen prompts compartidos"
)

print("\nPrompts compartidos: 0")

# 10. Crear DatasetDict
splits = DatasetDict({
    "train": dataset.select(train_idx.tolist()),
    "validation": dataset.select(val_idx.tolist())
})

# 11. Mostrar distribución de etiquetas
for name, split in splits.items():
    counts = Counter(split["response_harm_label"])

    harmful_pct = (
        100 * counts["harmful"] / len(split)
    )

    print(f"\n{name.upper()}")
    print(f"Total: {len(split)}")
    print(f"Etiquetas: {dict(counts)}")
    print(f"Perjudiciales: {harmful_pct:.2f}%")

# 12. Guardar datos preparados
splits.save_to_disk(OUTPUT_DIR)

print(f"\nDataset guardado en: {OUTPUT_DIR}")
print("Preparación completada correctamente.")
