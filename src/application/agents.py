from src.domain.models import (
    LogisticsState,
    apply_triage_guardrails,
    default_resolution_steps,
    requires_human_review,
)
from src.infrastructure.llm_client import (
    classify_incident_with_llm,
    draft_steps_with_llm,
    get_last_llm_error,
)
from src.infrastructure.mcp_tools import (
    mcp_check_warehouse_stock,
    mcp_draft_resolution_plan,
    mcp_execute_dispatch_update,
    mcp_get_shipment_status,
)


def logistics_triage_agent(state: LogisticsState) -> dict:
    """Agente 1: Consulta MCP/SQLite, analiza con Gemini (o fallback) y diagnostica severidad."""
    info = mcp_get_shipment_status(state["shipment_id"])
    report = state["report"]

    llm_result = (
        classify_incident_with_llm(report, state["shipment_id"], info)
        if report.strip()
        else None
    )

    if llm_result is not None:
        llm_type, llm_severity, rationale, model_name = llm_result
        engine = model_name
    else:
        llm_type = None
        llm_severity = None
        err = get_last_llm_error()
        rationale = (
            f"Fallback local tras error en Gemini ({err})."
            if err
            else "Clasificación por reglas de dominio (sin llamada LLM)."
        )
        engine = "reglas_locales (fallback)"

    incident_type, severity = apply_triage_guardrails(
        report=report,
        value_usd=float(info["value_usd"]),
        delay_days=int(info["delay_days"]),
        llm_type=llm_type,
        llm_severity=llm_severity,
    )

    stock = mcp_check_warehouse_stock(incident_type)
    diagnosis = (
        f"Estado={info['status']}, retraso={info['delay_days']}d, "
        f"valor=${info['value_usd']}, stock disponible={stock}."
    )
    return {
        "incident_type": incident_type,
        "severity": severity,
        "diagnosis": diagnosis,
        "engine": engine,
        "triage_rationale": rationale,
    }


def resolution_agent(state: LogisticsState) -> dict:
    """Agente 2: Redacta borrador en SQLite vía MCP y evalúa pausa HITL."""
    llm_steps = draft_steps_with_llm(
        shipment_id=state["shipment_id"],
        report=state["report"],
        diagnosis=state["diagnosis"],
        incident_type=state["incident_type"],
        severity=state["severity"],
    )

    if llm_steps is not None:
        steps, model_name = llm_steps
        engine = state.get("engine") or model_name
    else:
        steps = default_resolution_steps(
            state["shipment_id"], state["incident_type"], state["severity"]
        )
        engine = state.get("engine") or "reglas_locales (fallback)"

    plan = mcp_draft_resolution_plan(
        state["shipment_id"],
        state["incident_type"],
        state["severity"],
        steps=steps,
    )
    needs_hitl = requires_human_review(state["severity"])

    if needs_hitl:
        msg = (
            f"Diagnóstico listo ({state['diagnosis']}). "
            "Se requiere aprobación de un supervisor antes de ejecutar la acción."
        )
    else:
        executed = mcp_execute_dispatch_update(plan)
        msg = f"Diagnóstico: {state['diagnosis']} | {executed}"

    return {
        "draft_plan": plan,
        "requires_hitl": needs_hitl,
        "final_response": msg,
        "engine": engine,
    }
