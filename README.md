# Tarea 6 — Sistema Agéntico Multiagente para Logística

Sistema multiagente en **LangGraph** para atención de incidencias de envío, con servidor **MCP real** (`MCPServer` del SDK oficial + **SQLite**), integración con **Google Gemini** (`gemini-2.5-flash` con fallback determinístico), memoria por hilo (`InMemorySaver` + `thread_id`) y aprobación humana (**HITL** con `interrupt()` + `Command(resume=...)`).

## Arquitectura Multiagente

```mermaid
flowchart TD
    C["Cliente / Operador"] -->|"Reporte de envío o incidencia"| G["Grafo / Orquestador (LangGraph)"]

    subgraph MEM["Memoria del Sistema"]
        M1[("Corto Plazo: InMemorySaver por thread_id")]
        M2[("Persistencia Operativa: SQLite (envíos, stock, órdenes)")]
    end

    G <--> M1

    G --> A1["Agente 1: logistics_triage_agent (Gemini + Guardrails)"]

    subgraph MCP1["Servidor MCP Oficial (src/infrastructure/mcp_server.py)"]
        T1["Tool MCP: get_shipment_status"]
        T2["Tool MCP: check_warehouse_stock"]
        T3["Tool MCP: draft_resolution_plan"]
        T4["Tool MCP: execute_dispatch_update"]
    end

    A1 <--> T1
    A1 <--> T2
    T1 <--> M2
    T2 <--> M2

    A1 -->|"Diagnóstico + Severidad + Stock"| A2["Agente 2: resolution_agent (Gemini + Política)"]
    A2 <--> T3
    T3 <--> M2

    A2 -->|"¿Severidad alta o valor >= $200?"| HITL{"Punto HITL: Supervisor de Operaciones"}
    HITL -->|"Aprobar (Command resume)"| T4
    HITL -->|"Rechazar"| R["Derivado a revisión manual"]
    T4 <--> M2
    T4 --> R2["Actualización y respuesta al cliente/operador"]
```

## Nivel de Autonomía Justificado

**Autonomía Supervisada (Nivel 3):**
- **Lectura, diagnóstico y borrador (Alta autonomía):** los agentes consultan SQLite vía MCP, clasifican la incidencia con Gemini y redactan un borrador operativo en estado `BORRADOR`.
- **Ejecución en despacho e inventario (Autonomía limitada):** consultas y retrasos leves/medios se ejecutan automáticamente; daños físicos o envíos de alto valor ($\ge \$200$) congelan el grafo mediante `interrupt()` hasta que un supervisor humano aprueba o rechaza.

## Estructura (Clean Architecture)

```text
src/
├── domain/models.py             # Estado, umbral ($200) y reglas invariantes (guardrails)
├── infrastructure/
│   ├── database.py              # Base SQLite (envíos, stock, órdenes de despacho)
│   ├── mcp_server.py            # Servidor MCP oficial (MCPServer)
│   ├── mcp_tools.py             # Cliente MCP (Client en memoria o stdio)
│   └── llm_client.py            # Cliente Gemini (langchain-google-genai) con fallback
├── application/agents.py        # Agente 1 (triage) y Agente 2 (resolución)
├── graph/workflow.py            # StateGraph, memoria InMemorySaver y nodo HITL
├── presentation/web_app.py      # API FastAPI + interfaz web con pestaña de BD MCP
└── main.py                      # Demo ejecutable por consola
tests/
├── conftest.py                  # Aislamiento SQLite por prueba
└── test_pyramid.py              # Pirámide de 10 pruebas: 5 típicas, 3 borde, 2 confrontación
```

## Instalación y configuración

```powershell
python -m venv .venv
python -m pip --python .venv\Scripts\python.exe install -r requirements.txt
copy .env.example .env
```

Edita `.env` y pega tu clave gratuita de Google AI Studio:

```env
GEMINI_API_KEY=tu_api_key_aqui
GEMINI_MODEL=gemini-2.5-flash
```

*(Si no se define `GEMINI_API_KEY`, el sistema funciona con el motor determinístico de fallback manteniendo activas las tools MCP + SQLite).*

## Ejecución

```powershell
python -m src.main                                          # Demo CLI con pausa HITL
python -m pytest -v                                         # Pirámide de 10 pruebas
uvicorn src.presentation.web_app:app --reload --port 8000   # Web UI local
python -m src.infrastructure.mcp_server                     # Servidor MCP standalone (stdio)
```

### Despliegue en Render
- **Build Command:** `pip install -r requirements.txt`
- **Start Command:** `uvicorn src.presentation.web_app:app --host 0.0.0.0 --port $PORT`
- **Environment Variables:** `GEMINI_API_KEY` (y opcionalmente `GEMINI_MODEL=gemini-2.5-flash`).
- **Health Check Path:** `/health`
