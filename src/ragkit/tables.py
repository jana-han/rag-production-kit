"""Table storage (Parquet) and a locked-down SQL path.

Safety model: each query gets a fresh in-memory DuckDB holding only the tables the
caller may see, with external access disabled. SQL is also parsed and must be a
single SELECT over those tables.
"""

import json
import re
import threading
from pathlib import Path

import duckdb
import sqlglot
from sqlglot import exp

from .errors import RagError

MAX_ROWS = 200
TIMEOUT_SECONDS = 5


class UnsafeSQL(RagError, ValueError):
    pass


def _identifier(name: str, seen: set[str]) -> str:
    base = re.sub(r"\W+", "_", name.strip().lower()).strip("_") or "col"
    if base[0].isdigit():
        base = f"c_{base}"
    out, n = base, 2
    while out in seen:
        out, n = f"{base}_{n}", n + 1
    seen.add(out)
    return out


def _column_type(values: list) -> str:
    present = [v for v in values if v not in (None, "")]
    if present and all(not isinstance(v, bool) and _is_number(v) for v in present):
        return "DOUBLE"
    return "VARCHAR"


def _is_number(value) -> bool:
    if isinstance(value, (int, float)):
        return True
    # Leading zeros mean an identifier (postcode, account code), not a quantity.
    text = str(value).strip()
    return bool(re.fullmatch(r"-?(0|[1-9]\d*)(\.\d+)?", text))


class TableCatalog:
    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.index = root / "catalog.json"
        self.entries: dict[str, dict] = (
            json.loads(self.index.read_text()) if self.index.exists() else {}
        )

    def add(self, table, table_id: str, doc_id: str, tenant: str, groups: list[str]) -> None:
        seen: set[str] = set()
        columns = [_identifier(h, seen) for h in table.header]
        width = len(columns)
        rows = [(list(r) + [None] * width)[:width] for r in table.rows]
        types = [_column_type([r[i] for r in rows]) for i in range(width)]
        converted = [
            [
                None if v in (None, "") else float(v) if types[i] == "DOUBLE" else str(v)
                for i, v in enumerate(row)
            ]
            for row in rows
        ]
        path = self.root / f"{table_id}.parquet"
        con = duckdb.connect()
        spec = ", ".join(f'"{c}" {t}' for c, t in zip(columns, types))
        con.execute(f"CREATE TABLE t ({spec})")
        if converted:
            con.executemany(f"INSERT INTO t VALUES ({', '.join('?' * width)})", converted)
        con.execute(f"COPY t TO '{str(path).replace(chr(39), chr(39) * 2)}' (FORMAT parquet)")
        con.close()
        self.entries[table_id] = {
            "doc_id": doc_id,
            "tenant": tenant,
            "groups": groups,
            "title": table.title,
            "columns": dict(zip(columns, types)),
            "location": table.source_range,
        }
        self._save()

    def delete(self, doc_id: str, tenant: str) -> None:
        for table_id, entry in list(self.entries.items()):
            if entry["doc_id"] == doc_id and entry["tenant"] == tenant:
                (self.root / f"{table_id}.parquet").unlink(missing_ok=True)
                del self.entries[table_id]
        self._save()

    def allowed(self, table_ids: list[str], who) -> list[str]:
        return [
            t
            for t in table_ids
            if t in self.entries
            and self.entries[t]["tenant"] == who.tenant
            and who.groups & set(self.entries[t]["groups"])
        ]

    def schema(self, table_ids: list[str]) -> str:
        lines = []
        for t in table_ids:
            entry = self.entries[t]
            columns = ", ".join(f"{c} {k}" for c, k in entry["columns"].items())
            lines.append(f"{t}({columns}) -- {entry['title']}")
        return "\n".join(lines)

    def run(self, sql: str, table_ids: list[str], who) -> tuple[list[str], list[tuple]]:
        ids = self.allowed(table_ids, who)
        validate_sql(sql, set(ids))
        con = duckdb.connect(config={"memory_limit": "256MB", "threads": 1})
        try:
            for t in ids:
                path = str(self.root / f"{t}.parquet").replace("'", "''")
                con.execute(f"CREATE TABLE \"{t}\" AS SELECT * FROM read_parquet('{path}')")
            con.execute("SET enable_external_access = false")
            con.execute("SET lock_configuration = true")
            timer = threading.Timer(TIMEOUT_SECONDS, con.interrupt)
            timer.start()
            try:
                cursor = con.execute(sql)
                columns = [d[0] for d in cursor.description]
                return columns, cursor.fetchmany(MAX_ROWS)
            finally:
                timer.cancel()
        finally:
            con.close()

    def _save(self) -> None:
        tmp = self.index.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.entries, indent=2))
        tmp.replace(self.index)


def validate_sql(sql: str, tables: set[str]) -> None:
    try:
        statements = sqlglot.parse(sql, read="duckdb")
    except sqlglot.errors.SqlglotError as error:
        raise UnsafeSQL(f"cannot parse SQL: {error}") from error
    if len(statements) != 1 or not isinstance(statements[0], (exp.Select, exp.SetOperation)):
        raise UnsafeSQL("only a single SELECT is allowed")
    tree = statements[0]
    ctes = {c.alias for c in tree.find_all(exp.CTE)}
    for table in tree.find_all(exp.Table):
        if not isinstance(table.this, exp.Identifier) or table.db or table.catalog:
            raise UnsafeSQL("table functions and qualified names are not allowed")
        if table.name not in tables | ctes:
            raise UnsafeSQL(f"table not allowed: {table.name}")
