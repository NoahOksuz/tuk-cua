"""Parameterised tabular datasets shared by spreadsheet / multi-app families."""
from __future__ import annotations

from typing import Any, Dict, List

from .vocab import PRODUCTS

EXP_CATS = ["Travel", "Meals", "Software", "Hardware", "Training", "Office", "Shipping", "Events"]
EXP_STATUS = ["Approved", "Pending", "Rejected"]
PROJ_STATUS = ["Active", "On Hold", "Completed", "Cancelled"]
CLASSES = ["7A", "7B", "8A", "8B", "9A", "9C"]


class Table:
    def __init__(self, kind: str, sheet: str, headers: List[str], kinds: List[str], rows: List[List[Any]]):
        self.kind, self.sheet, self.headers, self.kinds, self.rows = kind, sheet, headers, kinds, rows

    def col(self, name: str) -> int:
        return self.headers.index(name)

    def numeric(self) -> List[str]:
        return [h for h, k in zip(self.headers, self.kinds) if k in ("int", "money")]

    def cats(self) -> List[str]:
        return [h for h, k in zip(self.headers, self.kinds) if k == "cat"]

    def texts(self) -> List[str]:
        return [h for h, k in zip(self.headers, self.kinds) if k in ("text", "id")]

    def values(self, name: str) -> List[Any]:
        i = self.col(name)
        return [r[i] for r in self.rows]

    def grid(self) -> List[List[Any]]:
        return [list(self.headers)] + [list(r) for r in self.rows]


def _money(rng, lo, hi):
    return round(rng.uniform(lo, hi), 2)


def make_table(b, kind: str | None = None, n: int | None = None, unique_cols=()) -> Table:
    rng, v = b.rng, b.v
    kind = kind or rng.choice(["sales", "staff", "inventory", "grades", "expenses", "projects"])
    n = n or rng.randint(8, 22)
    rows: List[List[Any]] = []
    if kind == "sales":
        headers = ["Order ID", "Region", "Rep", "Product", "Units", "Unit Price"]
        kinds = ["id", "cat", "text", "text", "int", "money"]
        regions = v.some("region", rng.randint(3, 5))
        reps = v.people(rng.randint(3, 6))
        prods = v.products(min(8, n))
        base = rng.randint(1000, 8000)
        ids = sorted(rng.sample(range(base, base + 5 * n), n))
        for i in range(n):
            rows.append([f"SO-{ids[i]}", rng.choice(regions), rng.choice(reps), rng.choice(prods),
                         rng.randint(1, 60), _money(rng, 3, 400)])
        sheet = rng.choice(["Orders", "Sales", "Sheet1"])
    elif kind == "staff":
        headers = ["Employee", "Department", "City", "Salary", "Years"]
        kinds = ["text", "cat", "cat", "int", "int"]
        depts = v.some("dept", rng.randint(3, 5))
        cities = v.some("city", rng.randint(2, 4))
        names = v.people(n)
        for i in range(n):
            rows.append([names[i], rng.choice(depts), rng.choice(cities), rng.randrange(38000, 125000, 500),
                         rng.randint(0, 25)])
        sheet = rng.choice(["Staff", "Employees", "Sheet1"])
    elif kind == "inventory":
        headers = ["SKU", "Item", "Category", "Stock", "Reorder Level", "Unit Cost"]
        kinds = ["id", "text", "cat", "int", "int", "money"]
        items = v.products(min(n, 20))
        while len(items) < n:
            items.append(rng.choice(items))
        base = rng.randint(1000, 9000)
        skus = rng.sample(range(base, base + 10 * n), n)
        for i in range(n):
            rows.append([f"SKU-{skus[i]}", items[i], PRODUCTS[items[i]], rng.randint(0, 500), rng.randint(10, 100),
                         _money(rng, 1, 250)])
        sheet = rng.choice(["Inventory", "Stock", "Sheet1"])
    elif kind == "grades":
        headers = ["Student", "Class", "Math", "Science", "English"]
        kinds = ["text", "cat", "int", "int", "int"]
        names = v.people(n)
        cls = rng.sample(CLASSES, rng.randint(2, 4))
        for i in range(n):
            rows.append([names[i], rng.choice(cls), rng.randint(40, 100), rng.randint(40, 100), rng.randint(40, 100)])
        sheet = rng.choice(["Grades", "Scores", "Sheet1"])
    elif kind == "expenses":
        headers = ["Ref", "Employee", "Category", "Amount", "Status"]
        kinds = ["id", "text", "cat", "money", "cat"]
        people = v.people(rng.randint(3, 6))
        cats = rng.sample(EXP_CATS, rng.randint(3, 6))
        base = rng.randint(100, 900)
        for i in range(n):
            rows.append([f"EX-{base + i}", rng.choice(people), rng.choice(cats), _money(rng, 5, 900),
                         rng.choice(EXP_STATUS)])
        sheet = rng.choice(["Expenses", "Claims", "Sheet1"])
    elif kind == "projects":
        headers = ["Project", "Owner", "Department", "Budget", "Spent", "Status"]
        kinds = ["text", "text", "cat", "int", "int", "cat"]
        projs = v.some("project", min(n, 20))
        while len(projs) < n:
            projs.append(projs[len(projs) % 7] + " " + rng.choice(["II", "III", "Lite", "Plus"]))
        depts = v.some("dept", rng.randint(3, 5))
        for i in range(n):
            budget = rng.randrange(5000, 250000, 1000)
            rows.append([projs[i], v.person(), rng.choice(depts), budget, int(budget * rng.uniform(0.2, 1.3)),
                         rng.choice(PROJ_STATUS)])
        sheet = rng.choice(["Projects", "Portfolio", "Sheet1"])
    else:
        raise ValueError(kind)
    t = Table(kind, sheet, headers, kinds, rows)
    for uc in unique_cols:  # make a column unique (for sort tasks) by nudging duplicates
        i = t.col(uc)
        seen = set()
        for r in t.rows:
            while r[i] in seen:
                if isinstance(r[i], (int, float)):
                    r[i] = round(r[i] + (1 if isinstance(r[i], int) else 0.01), 2)
                else:
                    r[i] = r[i] + " " + rng.choice("ABCDEFGHJK")
            seen.add(r[i])
    # make sure every categorical column has at least 2 distinct values
    for ci, k in enumerate(kinds):
        if k == "cat" and len({r[ci] for r in rows}) < 2 and len(rows) > 1:
            pool = sorted({r[ci] for r in rows}) + ["Other"]
            rows[-1][ci] = pool[-1]
    return t
