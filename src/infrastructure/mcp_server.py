"""Servidor MCP oficial (Model Context Protocol) respaldado por SQLite.

Puede ejecutarse de forma independiente por stdio:
    python -m src.infrastructure.mcp_server
"""

from mcp.server.mcpserver import MCPServer

from src.infrastructure.database import (
    db_create_draft_order,
    db_execute_order,
    db_get_shipment,
    db_get_stock,
    db_reject_order,
    init_db,
)

mcp = MCPServer(
    name="logistics-mcp",
    instructions="Herramientas MCP de logística conectadas a la base SQLite de envíos, almacén y despacho.",
)


@mcp.tool()
def get_shipment_status(shipment_id: str) -> dict:
    """Consulta en SQLite el estado actual del envío, días de retraso y valor en USD."""
    return db_get_shipment(shipment_id)


@mcp.tool()
def check_warehouse_stock(incident_type: str) -> int:
    """Consulta en SQLite el stock físico disponible en almacén según tipo de incidencia."""
    return db_get_stock(incident_type)


@mcp.tool()
def draft_resolution_plan(
    shipment_id: str, incident_type: str, severity: str, steps: str = ""
) -> str:
    """Registra en SQLite una orden en estado BORRADOR antes de ejecutar cambios."""
    return db_create_draft_order(shipment_id, incident_type, severity, steps)


@mcp.tool()
def execute_dispatch_update(plan: str) -> str:
    """Marca la orden como EJECUTADA en SQLite y actualiza stock/estado del envío."""
    return db_execute_order(plan)


@mcp.tool()
def reject_resolution_plan(plan: str) -> str:
    """Marca una orden en estado BORRADOR como RECHAZADO tras revisión HITL."""
    return db_reject_order(plan)


if __name__ == "__main__":
    init_db()
    mcp.run(transport="stdio")
