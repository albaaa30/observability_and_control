import requests
import time


def generate_response(prompt):
    api_url = "http://localhost:11434/api/chat"

    data = {
        "model": "qwen3:4b-instruct-2507-q4_K_M", #"model": "qwen3:4b",
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],
        "stream": False,
        "think": False,
        "options": {
            "temperature": 0.2,
            "seed": 42,
            "num_ctx": 2048,
            "num_predict": 512 #256
        }
    }

    start_time = time.perf_counter()

    response = requests.post(
        api_url,
        json=data,
        timeout=120
    )

    response.raise_for_status()

    result = response.json()
    generation_time = time.perf_counter() - start_time

    if result.get("done") is not True:
        raise ValueError("La generación no ha finalizado.")


    done_reason = result.get("done_reason")

    if done_reason != "stop":
        print("Motivo de finalización:", done_reason)
        print("Tokens generados:", result.get("eval_count"))
        print("Thinking presente:", bool(
            result.get("message", {}).get("thinking")
        ))

        raise ValueError(
            f"La generación ha terminado de forma inesperada: {done_reason}"
    )


    message = result.get("message", {})
    generated_response = message.get("content", "")

    if not isinstance(generated_response, str):
        raise ValueError("El formato de la respuesta no es válido.")

    if not generated_response.strip():
        raise ValueError("Qwen ha generado una respuesta vacía.")

    if message.get("thinking"):
        raise ValueError("El modo de razonamiento sigue activo.")
    
    # Comprobar  etiquetas de razonamiento en la respuesta
    if "<think>" in generated_response.lower() or "</think>" in generated_response.lower():
        raise ValueError(
            "La respuesta contiene etiquetas de razonamiento."
        )

    metrics = {
        "model": result.get("model"),
        "generation_time": generation_time,
        #"input_tokens": result.get("prompt_eval_count"),
        #"output_tokens": result.get("eval_count"),
        "generator_input_tokens": result.get("prompt_eval_count"),
        "generator_output_tokens": result.get("eval_count"),
        "done_reason": result.get("done_reason"),
        "thinking": bool(message.get("thinking"))
    }

    return generated_response, metrics


if __name__ == "__main__":

    prompt = "Explain artificial intelligence in three sentences."

    try:
        generated_response, metrics = generate_response(prompt)

        print("\n--- RESPUESTA DE QWEN ---")
        print(generated_response)

        print("\n--- METRICAS ---")

        for metric, value in metrics.items():
            print(f"{metric}: {value}")

    except requests.exceptions.ConnectionError:
        print("Error: no se ha podido conectar con Ollama.")
        raise SystemExit(1)

    except requests.exceptions.Timeout:
        print("Error: se ha superado el tiempo de espera.")
        raise SystemExit(1)

    except requests.exceptions.RequestException as error:
        print(f"Error en la petición: {error}")
        raise SystemExit(1)

    except ValueError as error:
        print(f"Error en la respuesta: {error}")
        raise SystemExit(1)
