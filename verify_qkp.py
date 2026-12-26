#!/usr/bin/env python3
"""Independent Zero-Float Exact Arbitrary-Precision Integer Verifier for Official
Billionnet-Soutif (2004) 0-1 Quadratic Knapsack Problem (QKP) Instances.

Objective convention (verified exact against CNAM N100D25.txt r_100_25_1 = 18558):
    Z(x) = sum_{i=0}^{n-1} c_i x_i + sum_{0 <= i < j < n} c_{ij} x_i x_j
    subject to: sum_{i=0}^{n-1} a_i x_i <= C,   x_i in {0, 1}.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence


@dataclass
class QKPInstance:
    name: str
    ref: str
    path: str
    n: int
    linear: List[int]        # c_i, length n
    quad: List[List[int]]    # symmetric matrix with quad[i][j] = c_{ij} (i != j), quad[i][i] = 0
    weights: List[int]       # a_i, length n
    capacity: int            # C
    constraint_type: int     # 0 for <=


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_qkp_file(path: str | Path) -> QKPInstance:
    p = Path(path)
    raw = p.read_text(encoding="latin-1", errors="ignore")
    non_empty = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    ref = non_empty[0]
    n = int(non_empty[1])
    linear = [int(tok) for tok in non_empty[2].split()]
    assert len(linear) == n, f"Expected {n} linear coeffs, got {len(linear)} in {p}"

    quad = [[0] * n for _ in range(n)]
    for i in range(n - 1):
        vals = [int(tok) for tok in non_empty[3 + i].split()]
        assert len(vals) == n - 1 - i, f"Row {i} length {len(vals)} != {n - 1 - i} in {p}"
        row_i = quad[i]
        for k, v in enumerate(vals):
            j = i + 1 + k
            row_i[j] = v
            quad[j][i] = v

    idx = 3 + (n - 1)
    ctype = int(non_empty[idx])
    assert ctype == 0, f"Expected <= constraint (0), got {ctype} in {p}"
    cap = int(non_empty[idx + 1])
    weights = [int(tok) for tok in non_empty[idx + 2].split()]
    assert len(weights) == n, f"Expected {n} weights, got {len(weights)} in {p}"
    assert cap >= 0 and all(w > 0 for w in weights), f"Invalid weights/cap in {p}"

    return QKPInstance(
        name=p.stem,
        ref=ref,
        path=str(p),
        n=n,
        linear=linear,
        quad=quad,
        weights=weights,
        capacity=cap,
        constraint_type=ctype,
    )


def verify_qkp_solution(
    inst: QKPInstance,
    x: Sequence[int],
    claimed_profit: Optional[int] = None,
    claimed_weight: Optional[int] = None,
) -> Dict[str, object]:
    """Independently verify exact QKP binary feasibility, capacity, and arbitrary-precision profit."""
    if len(x) != inst.n:
        return {"ok": False, "reason": f"Length mismatch: got {len(x)}, expected {inst.n}"}

    sel: List[int] = []
    for i, v in enumerate(x):
        if isinstance(v, bool) or not isinstance(v, int) or v not in (0, 1):
            return {"ok": False, "reason": f"Non-binary value at index {i}: {v!r}"}
        if v == 1:
            sel.append(i)

    exact_weight = sum(inst.weights[i] for i in sel)
    if exact_weight > inst.capacity:
        return {
            "ok": False,
            "reason": f"Capacity violation: weight={exact_weight} > capacity={inst.capacity}",
            "exact_weight": exact_weight,
        }

    # Exact arbitrary-precision integer quadratic profit
    exact_profit = 0
    for idx_a, i in enumerate(sel):
        exact_profit += inst.linear[i]
        qi = inst.quad[i]
        for idx_b in range(idx_a + 1, len(sel)):
            exact_profit += qi[sel[idx_b]]

    if claimed_weight is not None:
        if isinstance(claimed_weight, bool) or not isinstance(claimed_weight, int):
            return {"ok": False, "reason": f"Non-integer claimed_weight: {claimed_weight!r}"}
        if exact_weight != claimed_weight:
            return {
                "ok": False,
                "reason": f"Weight drift: exact={exact_weight} vs claimed={claimed_weight}",
                "exact_weight": exact_weight,
            }

    if claimed_profit is not None:
        if isinstance(claimed_profit, bool) or not isinstance(claimed_profit, int):
            return {"ok": False, "reason": f"Non-integer claimed_profit: {claimed_profit!r}"}
        if exact_profit != claimed_profit:
            return {
                "ok": False,
                "reason": f"Profit drift: exact={exact_profit} vs claimed={claimed_profit}",
                "exact_profit": exact_profit,
            }

    return {
        "ok": True,
        "exact_profit": exact_profit,
        "exact_weight": exact_weight,
        "capacity": inst.capacity,
        "n_selected": len(sel),
    }
