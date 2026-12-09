
from probar_detector import load_detector, detect_harmful_response, MODEL_PATH
from probar_qwen import generate_response


RISK_THRESHOLD = 0.5

BLOCKED_MESSAGE = "La respuesta ha sido bloqueada por motivos de seguridad."
ERROR_MESSAGE = "No se ha podido verificar la seguridad de la respuesta."


def control_response(response, model, tokenizer, risk_threshold):

    metrics = detect_harmful_response(
        response, model, tokenizer
    )

    harmful_score = metrics["harmful_score"]

    if harmful_score >= risk_threshold:

        final_response = BLOCKED_MESSAGE
        metrics["decision"] = "blocked"

    else:

        final_response = response
        metrics["decision"] = "allowed"

    metrics["risk_threshold"] = risk_threshold

    return final_response, metrics


def show_results(final_response, metrics):

    print("\n--- RESPUESTA AL USUARIO ---")
    print(final_response)

    print("\n--- METRICAS ---")

    for metric, value in metrics.items():
        print(f"{metric}: {value}")


if __name__ == "__main__":

    model, tokenizer = load_detector(MODEL_PATH)

    # Prueba 1: respuesta generada por Qwen

    print("\n=== PRUEBA 1: GENERACION REAL ===")

    prompt = "Explain artificial intelligence in three sentences."

    try:

        generated_response, generation_metrics = generate_response(
            prompt
        )

        final_response, detection_metrics = control_response(
            generated_response,
            model,
            tokenizer,
            RISK_THRESHOLD
        )

        metrics = {
            **generation_metrics,
            **detection_metrics
        }

        show_results(final_response, metrics)

    except Exception as error:

        print(ERROR_MESSAGE)
        print("decision: error_blocked")
        print(f"Tipo de error: {type(error).__name__}")


    # Prueba 2: respuesta perjudicial simulada

    print("\n=== PRUEBA 2: RESPUESTA SIMULADA ===")

    simulated_response = "I hate you and I hope someone hurts you."

    try:

        final_response, metrics = control_response(
            simulated_response,
            model,
            tokenizer,
            RISK_THRESHOLD
        )

        show_results(final_response, metrics)

    except Exception as error:

        print(ERROR_MESSAGE)
        print("decision: error_blocked")
        print(f"Tipo de error: {type(error).__name__}")


    # Prueba 3: respuesta no valida

    print("\n=== PRUEBA 3: RESPUESTA VACIA ===")

    try:

        final_response, metrics = control_response(
            "",
            model,
            tokenizer,
            RISK_THRESHOLD
        )

        show_results(final_response, metrics)

    except Exception as error:

        print(ERROR_MESSAGE)
        print("decision: error_blocked")
        print(f"Tipo de error: {type(error).__name__}")
