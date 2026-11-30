from typing import Literal, TypedDict
from typing_extensions import NotRequired

IncidentType = Literal["reemplazo", "reprogramacion", "consulta_estado"]
Severity = Literal["baja", "media", "alta"]

HIGH_VALUE_THRESHOLD_USD = 200

DAMAGE_KEYWORDS = ("roto", "dañado", "abierto", "mal estado")
DELAY_KEYWORDS = ("retraso", "tarde", "demora", "no llega")


class LogisticsState(TypedDict):
    shipment_id: str
    report: str
    incident_type: IncidentType
    severity: Severity
    diagnosis: str
    draft_plan: str
    requires_hitl: bool
    hitl_decision: str | None
    final_response: str
    engine: NotRequired[str]
    triage_rationale: NotRequired[str]


def requires_human_review(severity: Severity) -> bool:
    """Regla de dominio pura para determinar si un incidente requiere revisión humana."""
    return severity == "alta"


def apply_triage_guardrails(
    report: str,
    value_usd: float,
    delay_days: int,
    llm_type: IncidentType | None = None,
    llm_severity: Severity | None = None,
) -> tuple[IncidentType, Severity]:
    """Aplica reglas de negocio invariantes sobre la clasificación del reporte."""
    text = report.lower().strip()

    if any(k in text for k in DAMAGE_KEYWORDS) or value_usd >= HIGH_VALUE_THRESHOLD_USD:
        return "reemplazo", "alta"

    if not text:
        return "consulta_estado", "baja"

    if any(k in text for k in DELAY_KEYWORDS):
        return "reprogramacion", "media" if delay_days >= 2 else "baja"

    if llm_type is not None and llm_severity is not None:
        return llm_type, llm_severity

    return "consulta_estado", "baja"


def default_resolution_steps(
    shipment_id: str, incident_type: IncidentType, severity: Severity
) -> str:
    """Pasos operativos por defecto cuando no hay respuesta del LLM."""
    if incident_type == "reemplazo":
        return (
            f"1. Reservar 1 unidad en almacén para {shipment_id}; "
            "2. Emitir orden de reemplazo por daño/alto valor; "
            "3. Coordinar recolección del paquete afectado y notificar al cliente."
        )
    if incident_type == "reprogramacion":
        return (
            f"1. Priorizar ruta del envío {shipment_id} (severidad {severity}); "
            "2. Asignar nueva ventana de entrega con el operador logístico; "
            "3. Enviar confirmación de nueva fecha al cliente."
        )
    return (
        f"1. Verificar última ubicación de {shipment_id}; "
        "2. Confirmar estado operativo vigente; "
        "3. Responder al cliente con el seguimiento actualizado."
    )
