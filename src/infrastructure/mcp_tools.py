"""Adaptador cliente MCP que invoca las herramientas del servidor MCP real."""

import asyncio
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from mcp import Client, StdioServerParameters

from src.domain.models import IncidentType, Severity, default_resolution_steps
from src.infrastructure.mcp_server import mcp as inprocess_mcp_server


def _run_coro(coro: Any) -> Any:
    """Ejecuta una corrutina de forma segura desde contextos síncronos o asíncronos."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _extract_tool_result(result: Any) -> Any:
    text_parts = [getattr(block, "text", "") for block in (result.content or [])]
    text = "\n".join(part for part in text_parts if part).strip()
    if getattr(result, "is_error", False):
        raise RuntimeError(text or "Error en llamada MCP")
    structured = getattr(result, "structured_content", None)
    if isinstance(structured, dict) and "result" in structured:
        return structured["result"]
    if structured is not None:
        return structured
    if text:
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return text
    return None


async def _call_mcp_async(tool_name: str, arguments: dict[str, Any]) -> Any:
    transport = os.getenv("MCP_TRANSPORT", "memory").strip().lower()
    target: Any
    if transport == "stdio":
        target = StdioServerParameters(
            command=sys.executable,
            args=["-m", "src.infrastructure.mcp_server"],
        )
    else:
        target = inprocess_mcp_server

    async with Client(target) as client:
        res = await client.call_tool(tool_name, arguments)
    return _extract_tool_result(res)


def _call_mcp(tool_name: str, arguments: dict[str, Any]) -> Any:
    return _run_coro(_call_mcp_async(tool_name, arguments))


def mcp_get_shipment_status(shipment_id: str) -> dict:
    """Tool MCP real: consulta estado del envío en SQLite vía protocolo MCP."""
    return _call_mcp("get_shipment_status", {"shipment_id": shipment_id})


def mcp_check_warehouse_stock(incident_type: IncidentType) -> int:
    """Tool MCP real: consulta stock disponible en SQLite vía protocolo MCP."""
    return int(_call_mcp("check_warehouse_stock", {"incident_type": incident_type}))


def mcp_draft_resolution_plan(
    shipment_id: str,
    incident_type: IncidentType,
    severity: Severity,
    steps: str = "",
) -> str:
    """Tool MCP real: crea borrador de orden en SQLite vía protocolo MCP."""
    resolved_steps = steps.strip() or default_resolution_steps(
        shipment_id, incident_type, severity
    )
    return str(
        _call_mcp(
            "draft_resolution_plan",
            {
                "shipment_id": shipment_id,
                "incident_type": incident_type,
                "severity": severity,
                "steps": resolved_steps,
            },
        )
    )


def mcp_execute_dispatch_update(plan: str) -> str:
    """Tool MCP real: ejecuta la orden aprobada en SQLite vía protocolo MCP."""
    return str(_call_mcp("execute_dispatch_update", {"plan": plan}))


def mcp_reject_resolution_plan(plan: str) -> str:
    """Tool MCP real: marca la orden como rechazada en SQLite vía protocolo MCP."""
    return str(_call_mcp("reject_resolution_plan", {"plan": plan}))
