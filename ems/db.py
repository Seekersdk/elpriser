from contextlib import contextmanager
from datetime import date, datetime
import hashlib
import json

from sqlalchemy import create_engine, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from .schema import state
from .timebase import utc


def jsonable(value):
    if isinstance(value, datetime):
        return utc(value, assume_utc=True).isoformat().replace("+00:00", "Z")
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, dict):
        return {key: jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def digest(value):
    return hashlib.sha256(
        json.dumps(jsonable(value), sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def engine_for(config):
    return create_engine(config.db_url, pool_pre_ping=True)


def dialect_insert(conn, table):
    return (pg_insert if conn.dialect.name == "postgresql" else sqlite_insert)(table)


def insert_once(conn, table, rows):
    for offset in range(0, len(rows), 500):
        conn.execute(
            dialect_insert(conn, table).values(rows[offset:offset + 500]).on_conflict_do_nothing()
        )


def set_state(conn, key, value):
    stmt = dialect_insert(conn, state).values(key=key, value=jsonable(value))
    conn.execute(stmt.on_conflict_do_update(index_elements=[state.c.key], set_={"value": stmt.excluded.value}))


@contextmanager
def lock(engine, name, *, wait=False):
    if engine.dialect.name != "postgresql":
        yield True
        return
    lock_id = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "big", signed=True)
    with engine.connect() as conn:
        fn = "pg_advisory_lock" if wait else "pg_try_advisory_lock"
        acquired = conn.scalar(text(f"SELECT {fn}(:key)"), {"key": lock_id})
        conn.commit()
        try:
            yield wait or bool(acquired)
        finally:
            if wait or acquired:
                conn.execute(text("SELECT pg_advisory_unlock(:key)"), {"key": lock_id})
                conn.commit()
