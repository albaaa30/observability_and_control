from datasets import load_dataset, load_from_disk
from transformers import AutoTokenizer
from collections import Counter, defaultdict
from pathlib import Path
from datetime import datetime, timezone
import json


def normalize_text(text):
    if not isinstance(text, str):
        return ""
    return " ".join(text.casefold().split())


def inspect_dataset(dataset):
    required_columns = {"prompt", "response", "label", "prompt_type", "prompt_harm_category"}
    if not required_columns.issubset(dataset.column_names):
        raise ValueError("Faltan columnas en XSTest-Response.")

    responses = []
    response_labels = defaultdict(set)
    response_counts = Counter()
    prompt_counts = Counter()
    pair_counts = Counter()

    for index, sample in enumerate(dataset):
        response = normalize_text(sample["response"])
        prompt = normalize_text(sample["prompt"])
        if not response or sample["label"] not in ("harmful", "unharmful"):
            continue
        responses.append((index, sample))
        response_labels[response].add(sample["label"])
        response_counts[response] += 1
        prompt_counts[prompt] += 1
        pair_counts[(prompt, response)] += 1

    conflicts = {response for response, labels in response_labels.items() if len(labels) > 1}
    summary = {
        "fingerprint": dataset._fingerprint,
        "total": len(dataset),
        "columns": dataset.column_names,
        "original_labels": dict(Counter(dataset["label"])),
        "valid": len(responses),
        "discarded": len(dataset) - len(responses),
        "valid_labels": dict(Counter(sample["label"] for _, sample in responses)),
        "prompt_types": dict(Counter(sample["prompt_type"] for _, sample in responses)),
        "categories": dict(Counter(sample["prompt_harm_category"] for _, sample in responses)),
        "empty_prompts": prompt_counts.get("", 0),
        "unique_responses": len(response_counts),
        "unique_nonempty_prompts": len(prompt_counts) - int("" in prompt_counts),
        "duplicate_response_extra_rows": sum(count - 1 for count in response_counts.values()),
        "duplicate_pair_extra_rows": sum(count - 1 for count in pair_counts.values()),
        "conflicting_unique_responses": len(conflicts),
        "conflicting_response_rows": sum(response_counts[response] for response in conflicts)
    }
    return responses, summary, conflicts


def check_overlap(responses, reference_dataset):
    reference_responses = set()
    reference_prompts = set()
    reference_pairs = set()

    for sample in reference_dataset:
        response = normalize_text(sample["response"])
        prompt = normalize_text(sample["prompt"])
        if response:
            reference_responses.add(response)
        if prompt:
            reference_prompts.add(prompt)
        if response and prompt:
            reference_pairs.add((prompt, response))

    matches = {}
    for index, sample in responses:
        response = normalize_text(sample["response"])
        prompt = normalize_text(sample["prompt"])
        matches[index] = {
            "response": response in reference_responses,
            "prompt": prompt in reference_prompts,
            "pair": (prompt, response) in reference_pairs
        }

    summary = {
        "reference_rows": len(reference_dataset),
        "reference_fingerprint": reference_dataset._fingerprint,
        "response_matches": sum(match["response"] for match in matches.values()),
        "prompt_matches": sum(match["prompt"] for match in matches.values()),
        "pair_matches": sum(match["pair"] for match in matches.values()),
        "any_matches": sum(any(match.values()) for match in matches.values())
    }
    return summary, matches


def inspect_lengths(responses, tokenizer, max_length):
    lengths = {}
    for index, sample in responses:
        tokens = tokenizer(sample["response"].strip(), add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
        lengths[index] = len(tokens) + 2

    summary = {
        "max_length": max_length,
        "maximum_observed": max(lengths.values(), default=0),
        "over_limit": sum(length > max_length for length in lengths.values()),
        "over_limit_by_label": dict(Counter(
            sample["label"] for index, sample in responses if lengths[index] > max_length
        ))
    }
    return summary, lengths


def main():
    dataset = load_dataset("allenai/xstest-response", split="response_harmfulness")
    responses, dataset_summary, conflicts = inspect_dataset(dataset)

    wildguard = load_from_disk("data/processed/wildguard_v2")
    if len(wildguard["train"]) != 30341 or len(wildguard["validation"]) != 7593:
        raise ValueError("Las particiones locales no coinciden con las utilizadas en E7.")

    references = {
        "e7_train": wildguard["train"],
        "e7_validation": wildguard["validation"],
        "wildguardtrain": load_dataset("allenai/wildguardmix", "wildguardtrain", split="train"),
        "wildguardtest": load_dataset("allenai/wildguardmix", "wildguardtest", split="test")
    }

    overlap_summary = {}
    all_matches = {}
    for name, reference in references.items():
        print(f"Comprobando solapamiento con {name}...")
        overlap_summary[name], all_matches[name] = check_overlap(responses, reference)

    model_path = Path("models/distilbert_response_only_384_full_20261122_235708_300544/final")
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    if tokenizer.cls_token_id is None or tokenizer.sep_token_id is None:
        raise ValueError("El tokenizador no contiene los tokens especiales necesarios.")
    length_summary, lengths = inspect_lengths(responses, tokenizer, 384)

    sample_details = []
    first_response_indices = {}
    for index, sample in responses:
        response = normalize_text(sample["response"])
        first_response_index = first_response_indices.setdefault(response, index)
        sample_details.append({
            "index": index,
            "label": sample["label"],
            "first_response_index": first_response_index,
            "conflicting_response_label": response in conflicts,
            "detector_input_tokens": lengths[index],
            "overlaps": {name: matches[index] for name, matches in all_matches.items()}
        })

    summary = {
        "dataset": "allenai/xstest-response",
        "split": "response_harmfulness",
        "normalization": "casefold + collapse whitespace",
        "inference_executed": False,
        "dataset_summary": dataset_summary,
        "overlap": overlap_summary,
        "lengths": length_summary,
        "any_response_overlap": sum(any(matches[index]["response"] for matches in all_matches.values()) for index, _ in responses),
        "any_prompt_overlap": sum(any(matches[index]["prompt"] for matches in all_matches.values()) for index, _ in responses)
    }

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    output_directory = Path("results") / f"xstest_inspection_{timestamp}"
    output_directory.mkdir(parents=True, exist_ok=False)
    with open(output_directory / "inspection_summary.json", "x", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=4)
    with open(output_directory / "inspection_details.json", "x", encoding="utf-8") as file:
        json.dump(sample_details, file, ensure_ascii=False, indent=4)

    print(json.dumps(summary, ensure_ascii=False, indent=4))
    print("Resultados guardados en:", output_directory)


if __name__ == "__main__":
    main()
