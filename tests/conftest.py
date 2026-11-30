import pytest

from src.infrastructure.database import init_db


@pytest.fixture(autouse=True)
def isolated_sqlite_db(tmp_path, monkeypatch):
    """Aísla cada prueba en su propia base SQLite temporal."""
    monkeypatch.setenv("LOGISTICS_DB_PATH", str(tmp_path / "test_logistics.db"))
    init_db()
