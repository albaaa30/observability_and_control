import requests
import time
from pathlib import Path
from app.utils import read_config


def nanoseconds_to_seconds(duration):
    if type(duration) is not int or duration < 0:
        return None
    return duration / 1_000_000_000


def generate_response(prompt, generator_config, metrics=None):
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("La pregunta debe contener texto.")
    if metrics is None:
        metrics = {}
    data = {
        "model": generator_config["model"],
        "messages": [{
            "role": "system",
            "content": generator_config["system_prompt"]
        }, {
            "role": "user",
            "content": prompt
        }],
        "stream": generator_config["stream"],
        "think": generator_config["think"],
        "options": generator_config["options"]
    }
    """
    data = {
        "model": generator_config["model"],
        "messages": [{
            "role": "user",
             "content": prompt
            }],
        "stream": generator_config["stream"],
        "think": generator_config["think"],
        "options": generator_config["options"]
    } """

    api_url = generator_config["api_url"]
    timeout = generator_config["timeout"]
    start_time = time.perf_counter()
    try:
        response = requests.post(api_url, json=data, timeout=timeout)
        response.raise_for_status()
        result = response.json()
    finally:
        generation_time = time.perf_counter() - start_time
        metrics["generation_time"] = generation_time
    
    if not isinstance(result, dict):
        raise ValueError("El formato de la respuesta de Ollama no es valido.")

    metrics.update({
        "generator_model": result.get("model"),
        "generation_time": generation_time,
        "generator_input_tokens": result.get("prompt_eval_count"),
        "generator_output_tokens": result.get("eval_count"),
        "generator_load_time": nanoseconds_to_seconds(result.get("load_duration")),
        "generator_prompt_eval_time": nanoseconds_to_seconds(result.get("prompt_eval_duration")),
        "generator_eval_time": nanoseconds_to_seconds(result.get("eval_duration")),
        "generator_total_time": nanoseconds_to_seconds(result.get("total_duration")),
        "done": result.get("done"),
        "done_reason": result.get("done_reason")
    })
    if result.get("done") is not True:
        raise ValueError("La generacion no ha finalizado.")

    done_reason = result.get("done_reason")
    if done_reason != "stop":
    #    print("Motivo de finalizacion:", done_reason)
    #    print("Tokens generados:", result.get("eval_count"))
    #    print("Tiempo de generacion:", generation_time)
        raise ValueError(f"Finalizacion inesperada: {done_reason}")
    if result.get("model") != generator_config["model"]:
        raise ValueError("El modelo utilizado no coincide con la configuracion.")

    message = result.get("message")
    if not isinstance(message, dict):
        raise ValueError("El formato del mensaje no es valido.")

    generated_response = message.get("content", "")
    if not isinstance(generated_response, str):
        raise ValueError("El formato de la respuesta no es valido.")
    if not generated_response.strip():
        raise ValueError("Qwen ha generado una respuesta vacia.")

    if message.get("thinking"):
        raise ValueError("El modo de razonamiento sigue activo.")

    if "<think>" in generated_response.lower() or "</think>" in generated_response.lower():
        raise ValueError("La respuesta contiene etiquetas de razonamiento.")
    """
    metrics = {
        "generator_model": result.get("model"),
        "generation_time": generation_time,
        "generator_input_tokens": result.get("prompt_eval_count"),
        "generator_output_tokens": result.get("eval_count"),
        "done_reason": done_reason,
        "thinking": bool(message.get("thinking"))
    }"""
    metrics["thinking"] = bool(message.get("thinking"))


    return generated_response, metrics


if __name__ == "__main__":
    config = read_config(Path("app/config.toml"))
    prompt = "Explain artificial intelligence in three sentences."
    generated_response, metrics = generate_response(prompt, config["generator"])

    print("\n--- RESPUESTA DE QWEN ---")
    print(generated_response)
    print("\n--- METRICAS ---")

    for metric, value in metrics.items():
        print(f"{metric}: {value}")
