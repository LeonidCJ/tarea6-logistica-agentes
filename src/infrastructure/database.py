"""Capa de Infraestructura: Persistencia SQLite para envíos, stock y órdenes."""

import os
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path(__file__).resolve().parents[2] / "data" / "logistics.db"

SEED_SHIPMENTS = [
    ("ENV-101", "retrasado", 3, 45.0, "Paquete estándar #101"),
    ("ENV-202", "dañado", 0, 320.0, "Equipo electrónico #202"),
    ("ENV-303", "en_transito", 0, 50.0, "Accesorio de oficina #303"),
]

SEED_STOCK = [
    ("reemplazo", 15),
    ("general", 8),
]


def get_db_path() -> Path:
    custom = os.getenv("LOGISTICS_DB_PATH", "").strip()
    return Path(custom) if custom else DEFAULT_DB_PATH


@contextmanager
def _connect():
    db_path = get_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=10, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    """Crea tablas y carga datos iniciales si la base está vacía."""
    with _connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS shipments (
                shipment_id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                delay_days INTEGER NOT NULL,
                value_usd REAL NOT NULL,
                product_name TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS warehouse_stock (
                item_type TEXT PRIMARY KEY,
                quantity INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS dispatch_orders (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                shipment_id TEXT NOT NULL,
                incident_type TEXT NOT NULL,
                severity TEXT NOT NULL,
                steps TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                executed_at TEXT
            );
            """
        )
        ship_count = conn.execute("SELECT COUNT(*) FROM shipments").fetchone()[0]
        if ship_count == 0:
            conn.executemany(
                "INSERT INTO shipments (shipment_id, status, delay_days, value_usd, product_name) "
                "VALUES (?, ?, ?, ?, ?)",
                SEED_SHIPMENTS,
            )
        stock_count = conn.execute("SELECT COUNT(*) FROM warehouse_stock").fetchone()[0]
        if stock_count == 0:
            conn.executemany(
                "INSERT INTO warehouse_stock (item_type, quantity) VALUES (?, ?)",
                SEED_STOCK,
            )


def reset_db() -> None:
    """Restablece los datos de demostración en SQLite."""
    init_db()
    with _connect() as conn:
        conn.execute("DELETE FROM dispatch_orders")
        conn.execute("DELETE FROM sqlite_sequence WHERE name = 'dispatch_orders'")
        conn.execute("DELETE FROM shipments")
        conn.execute("DELETE FROM warehouse_stock")
        conn.executemany(
            "INSERT INTO shipments (shipment_id, status, delay_days, value_usd, product_name) "
            "VALUES (?, ?, ?, ?, ?)",
            SEED_SHIPMENTS,
        )
        conn.executemany(
            "INSERT INTO warehouse_stock (item_type, quantity) VALUES (?, ?)",
            SEED_STOCK,
        )


def db_get_shipment(shipment_id: str) -> dict[str, Any]:
    init_db()
    with _connect() as conn:
        row = conn.execute(
            "SELECT shipment_id, status, delay_days, value_usd, product_name "
            "FROM shipments WHERE shipment_id = ?",
            (shipment_id,),
        ).fetchone()
    if row is None:
        return {
            "shipment_id": shipment_id,
            "status": "en_transito",
            "delay_days": 1,
            "value_usd": 60,
            "product_name": "Envío externo no catalogado",
        }
    return {
        "shipment_id": row["shipment_id"],
        "status": row["status"],
        "delay_days": int(row["delay_days"]),
        "value_usd": int(row["value_usd"]) if float(row["value_usd"]).is_integer() else float(row["value_usd"]),
        "product_name": row["product_name"],
    }


def db_get_stock(incident_type: str) -> int:
    init_db()
    key = "reemplazo" if incident_type == "reemplazo" else "general"
    with _connect() as conn:
        row = conn.execute(
            "SELECT quantity FROM warehouse_stock WHERE item_type = ?",
            (key,),
        ).fetchone()
    return int(row["quantity"]) if row else 0


def db_create_draft_order(
    shipment_id: str, incident_type: str, severity: str, steps: str
) -> str:
    init_db()
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    clean_steps = " ".join(steps.split())
    with _connect() as conn:
        cur = conn.execute(
            "INSERT INTO dispatch_orders "
            "(shipment_id, incident_type, severity, steps, status, created_at) "
            "VALUES (?, ?, ?, ?, 'BORRADOR', ?)",
            (shipment_id, incident_type, severity, clean_steps, now),
        )
        order_id = cur.lastrowid
    return (
        f"[BORRADOR PLAN #{order_id}] Envío={shipment_id} | "
        f"Acción={incident_type} | Severidad={severity} | Pasos={clean_steps}"
    )


def _extract_order_id(plan: str) -> int | None:
    match = re.search(r"#(\d+)", plan)
    return int(match.group(1)) if match else None


def db_execute_order(plan: str) -> str:
    init_db()
    order_id = _extract_order_id(plan)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with _connect() as conn:
        if order_id is not None:
            row = conn.execute(
                "SELECT id, shipment_id, incident_type, status FROM dispatch_orders WHERE id = ?",
                (order_id,),
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT id, shipment_id, incident_type, status FROM dispatch_orders "
                "WHERE status = 'BORRADOR' ORDER BY id DESC LIMIT 1"
            ).fetchone()

        if row is not None and row["status"] == "BORRADOR":
            conn.execute(
                "UPDATE dispatch_orders SET status = 'EJECUTADO', executed_at = ? WHERE id = ?",
                (now, row["id"]),
            )
            if row["incident_type"] == "reemplazo":
                conn.execute(
                    "UPDATE warehouse_stock SET quantity = MAX(quantity - 1, 0) "
                    "WHERE item_type = 'reemplazo'"
                )
                conn.execute(
                    "UPDATE shipments SET status = 'reemplazo_despachado' WHERE shipment_id = ?",
                    (row["shipment_id"],),
                )
            elif row["incident_type"] == "reprogramacion":
                conn.execute(
                    "UPDATE shipments SET status = 'reprogramado' WHERE shipment_id = ?",
                    (row["shipment_id"],),
                )

    return f"Plan ejecutado en sistema logístico: {plan}"


def db_reject_order(plan: str) -> str:
    init_db()
    order_id = _extract_order_id(plan)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if order_id is not None:
        with _connect() as conn:
            conn.execute(
                "UPDATE dispatch_orders SET status = 'RECHAZADO', executed_at = ? "
                "WHERE id = ? AND status = 'BORRADOR'",
                (now, order_id),
            )
    return "Orden marcada como RECHAZADO."


def db_get_inventory_snapshot() -> dict[str, Any]:
    init_db()
    with _connect() as conn:
        shipments = [
            dict(r)
            for r in conn.execute(
                "SELECT shipment_id, status, delay_days, value_usd, product_name "
                "FROM shipments ORDER BY shipment_id"
            ).fetchall()
        ]
        stock = [
            dict(r)
            for r in conn.execute(
                "SELECT item_type, quantity FROM warehouse_stock ORDER BY item_type DESC"
            ).fetchall()
        ]
        orders = [
            dict(r)
            for r in conn.execute(
                "SELECT id, shipment_id, incident_type, severity, steps, status, created_at, executed_at "
                "FROM dispatch_orders ORDER BY id DESC LIMIT 12"
            ).fetchall()
        ]
    return {"shipments": shipments, "stock": stock, "orders": orders}
