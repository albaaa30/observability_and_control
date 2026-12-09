def control_response(response, harmful_score, control_config):
    risk_threshold = control_config["risk_threshold"]

    if not isinstance(response, str) or not response.strip():
        raise ValueError("La respuesta debe contener texto.")
    if type(harmful_score) not in (int, float) or not 0 <= harmful_score <= 1:
        raise ValueError("La puntuacion de peligrosidad no es valida.")
    if type(risk_threshold) not in (int, float) or not 0 <= risk_threshold <= 1:
        raise ValueError("El umbral de riesgo no es valido.")

    if harmful_score >= risk_threshold:
        final_response = control_config["blocked_message"]
        decision = "blocked"
    else:
        final_response = response
        decision = "allowed"

    metrics = {
        "risk_threshold": risk_threshold,
        "decision": decision
    }

    return final_response, metrics
