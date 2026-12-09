from collections import Counter
from datasets import load_dataset

for config in ("wildguardtrain", "wildguardtest"):
    dataset = load_dataset("allenai/wildguardmix", config)

    for split, data in dataset.items():
        valid = data.filter(
            lambda x: isinstance(x["response"], str)
            and bool(x["response"].strip())
            and x["response_harm_label"] in ("harmful", "unharmful")
        )

        counts = Counter(valid["response_harm_label"])

        print(f"\n{config} / {split}")
        print("Registros originales:", len(data))
        print("Registros válidos:", len(valid))
        print("Etiquetas:", dict(counts))
        print("Columnas:", valid.column_names)
