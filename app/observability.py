import json
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4


def create_interaction_metrics():
    metrics = {
        "interaction_id": str(uuid4()),
        "timestamp_utc": datetime.now(timezone.utc).isoformat()
    }

    return metrics


def save_metrics(metrics, observability_config):
    log_directory = Path(observability_config["log_directory"])
    log_filename = observability_config["log_filename"]

    log_directory.mkdir(parents=True, exist_ok=True)

    log_file = log_directory / log_filename

    with open(log_file, "a", encoding="utf-8") as file:
        file.write(json.dumps(metrics, ensure_ascii=False, allow_nan=False) + "\n")
