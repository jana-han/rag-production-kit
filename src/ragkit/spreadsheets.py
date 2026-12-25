"""Turn real-world sheets into clean tables.

Handles several tables on one sheet (separated by blank rows or columns), title rows,
merged cells and two-row headers. Works for .xlsx and legacy .xls.
"""

from pathlib import Path

from .errors import UnsupportedDocument
from .models import Table

Merge = tuple[int, int, int, int]  # first row, last row, first column, last column (0-based)


def _empty(value) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _column_letter(index: int) -> str:
    out, n = "", index + 1
    while n:
        n, rest = divmod(n - 1, 26)
        out = chr(65 + rest) + out
    return out


def _runs(indexes: list[int]) -> list[list[int]]:
    runs: list[list[int]] = []
    for i in indexes:
        if runs and runs[-1][-1] == i - 1:
            runs[-1].append(i)
        else:
            runs.append([i])
    return runs


def _regions(grid, rows: list[int], cols: list[int]):
    """Split recursively on blank rows and blank columns."""
    used_rows = [r for r in rows if any(not _empty(grid[r][c]) for c in cols)]
    used_cols = [c for c in cols if any(not _empty(grid[r][c]) for r in used_rows)]
    row_runs, col_runs = _runs(used_rows), _runs(used_cols)
    if len(row_runs) == 1 and len(col_runs) == 1:
        yield row_runs[0], col_runs[0]
        return
    for r in row_runs:
        for c in col_runs:
            yield from _regions(grid, r, c)


def tables_from_grid(grid: list[list], merges: list[Merge], name: str, sheet: str) -> list[Table]:
    if not grid:
        return []
    width = max(len(row) for row in grid)
    grid = [list(row) + [None] * (width - len(row)) for row in grid]
    grouped_header_rows = set()
    for top, bottom, left, right in merges:
        for r in range(top, bottom + 1):
            for c in range(left, right + 1):
                grid[r][c] = grid[top][left]
        if right > left:
            grouped_header_rows.add((top, left))

    tables, title = [], ""
    for rows, cols in _regions(grid, list(range(len(grid))), list(range(width))):
        cells = [[grid[r][c] for c in cols] for r in rows]
        first = rows[0]
        # A row holding one distinct value across a wider region is a title.
        while len(cells) > 1 and len(cols) > 1 and len({v for v in cells[0] if not _empty(v)}) == 1:
            title = str(next(v for v in cells.pop(0) if not _empty(v)))
            first += 1
        if len(cells) == 1 and len({v for v in cells[0] if not _empty(v)}) == 1:
            title = str(next(v for v in cells[0] if not _empty(v)))
            continue
        header = ["" if _empty(v) else str(v) for v in cells.pop(0)]
        two_rows = len(cells) > 1 and any((first, c) in grouped_header_rows for c in cols)
        if two_rows:
            second = ["" if _empty(v) else str(v) for v in cells.pop(0)]
            header = [a if a == b else f"{a} {b}".strip() for a, b in zip(header, second)]
        rng = (
            f"{sheet}!{_column_letter(cols[0])}{rows[0] + 1}:"
            f"{_column_letter(cols[-1])}{rows[-1] + 1}"
        )
        tables.append(Table(f"{name} {title or sheet}".strip(), header, cells, rng))
        title = ""
    return tables


def read_xlsx(path: Path) -> tuple[list[Table], list[str]]:
    from openpyxl import load_workbook

    values = load_workbook(path, data_only=True)
    formulas = load_workbook(path, data_only=False)
    tables, warnings = [], []
    for ws in values.worksheets:
        grid = [list(row) for row in ws.iter_rows(min_row=1, min_col=1, values_only=True)]
        merges = [
            (m.min_row - 1, m.max_row - 1, m.min_col - 1, m.max_col - 1)
            for m in ws.merged_cells.ranges
        ]
        for row in formulas[ws.title].iter_rows():
            for cell in row:
                value = getattr(cell, "value", None)
                if (
                    isinstance(value, str)
                    and value.startswith("=")
                    and ws[cell.coordinate].value is None
                ):
                    warnings.append(f"{ws.title}!{cell.coordinate}: formula has no value")
        tables += tables_from_grid(grid, merges, path.stem, ws.title)
    return tables, warnings


def read_xls(path: Path) -> list[Table]:
    try:
        import xlrd
    except ImportError as error:
        raise UnsupportedDocument(".xls needs the optional extra: pip install '.[xls]'") from error

    book = xlrd.open_workbook(path, formatting_info=True)
    tables = []
    for sheet in book.sheets():
        grid = []
        for r in range(sheet.nrows):
            row = []
            for cell in sheet.row(r):
                if cell.ctype == xlrd.XL_CELL_DATE:
                    row.append(xlrd.xldate_as_datetime(cell.value, book.datemode))
                elif cell.ctype == xlrd.XL_CELL_NUMBER and float(cell.value).is_integer():
                    row.append(int(cell.value))
                else:
                    row.append(cell.value)
            grid.append(row)
        merges = [(a, b - 1, c, d - 1) for a, b, c, d in sheet.merged_cells]
        tables += tables_from_grid(grid, merges, path.stem, sheet.name)
    return tables
