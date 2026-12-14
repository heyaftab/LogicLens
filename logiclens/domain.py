"""Numeric domains and disjoint, label-free experimental splits."""
import keyword
import math
import numpy as np
import sympy as sp


def schema(names, types, domains):
    if not names or len(names) != len(set(names)) or set(names) != set(domains) or set(types) != set(names):
        raise ValueError("Provide unique names and matching domain/type maps")
    result = {}
    for name in names:
        if not name.isidentifier() or keyword.iskeyword(name) or not isinstance(sp.sympify(name), sp.Symbol):
            raise ValueError(f"Use a non-reserved symbolic variable name for {name}")
        lo, hi = map(float, domains[name])
        kind = types[name]
        if not np.isfinite([lo, hi]).all() or lo >= hi or kind not in {"continuous", "integer", "categorical"}:
            raise ValueError(f"Invalid domain for {name}")
        if kind != "continuous" and not (lo.is_integer() and hi.is_integer()):
            raise ValueError("Discrete features require integral bounds")
        result[name] = [lo, hi, kind]
    return result


def split(schema, counts, seed):
    rng = np.random.default_rng(seed)
    total = sum(counts)
    if all(k != "continuous" for _, _, k in schema.values()):
        size = math.prod(int(b-a+1) for a, b, _ in schema.values())
        if size < total:
            raise ValueError("Domain too small for disjoint candidate, validation and test sets")
    rows = {}
    for _ in range(100):
        n = total - len(rows)
        if n == 0:
            break
        columns = [rng.uniform(a, b, n) if k == "continuous" else
                   rng.integers(int(a), int(b)+1, n) for a, b, k in schema.values()]
        rows.update(dict.fromkeys(map(tuple, np.column_stack(columns))))
    if len(rows) != total:
        raise ValueError("Could not generate enough unique inputs")
    return np.split(np.array(list(rows), dtype=float), np.cumsum(counts)[:-1])


class Observations:
    """Budgeted oracle with optional deterministic batch replay after interruption."""
    def __init__(self, oracle, limit, journal, save):
        self.oracle, self.limit, self.journal, self.save = oracle, limit, journal, save
        self.count = self.position = 0

    def __call__(self, X):
        if self.count + len(X) > self.limit:
            raise ValueError("Query budget exceeded")
        if self.position < len(self.journal):
            batch = self.journal[self.position]
            if batch["X"] != X.tolist():
                raise ValueError("Checkpoint diverged from requested inputs")
            y = np.array(batch["y"], dtype=float)
        else:
            y = np.asarray(self.oracle(X.copy()), dtype=float).reshape(-1)
            if len(y) != len(X) or not np.isfinite(y).all():
                raise ValueError("Oracle must return one finite scalar per input")
            self.journal.append({"X": X.tolist(), "y": y.tolist()})
            self.save()
        self.position += 1
        self.count += len(X)
        return y
