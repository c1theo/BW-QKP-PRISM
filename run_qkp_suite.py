#!/usr/bin/env python3
"""Runner for BW-QKP-PRISM across all 100 official Billionnet-Soutif QKP instances.

Supports:
  --phase ablation : Part A strictly equal-time 4-arm ablation (4 modes x 2 seeds x 100 inst = 800 runs)
  --phase push     : Part B deep multi-thread C++20 push + warm-started exact CP-SAT RLT-1 core polish
                     persisting 100/100 verified disk certificates in results/certs/<name>.qkp.json
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from verify_qkp import QKPInstance, parse_qkp_file, verify_qkp_solution

ROOT = Path(__file__).resolve().parent
MANIFEST_PATH = ROOT / "official_data" / "manifest_qkp_sha256.json"
RESULTS_DIR = ROOT / "results"
CERTS_DIR = RESULTS_DIR / "certs"


def find_binary() -> Path:
    for cand in [ROOT / "bw_qkp_prism.exe", ROOT / "bw_qkp_prism"]:
        if cand.exists():
            return cand
    raise FileNotFoundError("Compiled bw_qkp_prism binary not found")


def run_cpp(binary: Path, inst_path: Path, mode: str, tlim: float, seed: int, threads: int) -> Dict[str, object]:
    cmd = [
        str(binary),
        "--instance", str(inst_path),
        "--mode", mode,
        "--time", f"{tlim:.4f}",
        "--seed", str(seed),
        "--threads", str(threads),
    ]
    out = subprocess.check_output(cmd, text=True, timeout=max(60.0, tlim * 5.0 + 30.0))
    return json.loads(out)


def cpsat_exact_core_polish(
    inst: QKPInstance,
    warm_x: List[int],
    warm_profit: int,
    fixed_vec: List[int],
    time_limit_sec: float,
    num_workers: int = 8,
) -> Dict[str, object]:
    """Warm-started exact OR-Tools CP-SAT RLT-1 core solver on CPT-reduced free variables.

    Strictly verifies any improved solution with verify_qkp_solution() and guarantees exact
    integer global optimality proof whenever CP-SAT returns OPTIMAL.
    """
    from ortools.sat.python import cp_model

    n = inst.n
    # Validate fixed_vec is compatible with warm_x (safety check; drop fixing if ever incompatible)
    use_fixed = list(fixed_vec) if len(fixed_vec) == n else [-1] * n
    for i in range(n):
        if use_fixed[i] != -1 and use_fixed[i] != warm_x[i]:
            use_fixed = [-1] * n
            break

    free_items = [i for i in range(n) if use_fixed[i] == -1]
    fixed_ones = [i for i in range(n) if use_fixed[i] == 1]

    # Compute exact constant profit & remaining capacity from fixed_ones
    rem_cap = inst.capacity - sum(inst.weights[i] for i in fixed_ones)
    const_profit = 0
    for idx_a, i in enumerate(fixed_ones):
        const_profit += inst.linear[i]
        for idx_b in range(idx_a + 1, len(fixed_ones)):
            const_profit += inst.quad[i][fixed_ones[idx_b]]

    # Effective linear profit on free items
    eff_lin = {}
    for i in free_items:
        add_p = inst.linear[i] + sum(inst.quad[i][f] for f in fixed_ones)
        eff_lin[i] = add_p

    # Nonzero quadratic edges within free core
    free_edges = []
    for a_idx, i in enumerate(free_items):
        qi = inst.quad[i]
        for b_idx in range(a_idx + 1, len(free_items)):
            j = free_items[b_idx]
            if qi[j] > 0:
                free_edges.append((i, j, qi[j]))

    # Guard against gigantic dense unfixed cores (keep runtime & RAM crisp)
    if len(free_edges) > 6500:
        return {
            "ran": False,
            "reason": f"core_edges={len(free_edges)}>6500",
            "profit": warm_profit,
            "x": warm_x,
            "proved_opt": False,
            "exact_ub": None,
            "improved": False,
            "wall_sec": 0.0,
        }

    t0 = time.perf_counter()
    model = cp_model.CpModel()
    x_var = {i: model.NewBoolVar(f"x_{i}") for i in free_items}
    for i in free_items:
        model.AddHint(x_var[i], warm_x[i])

    # Knapsack capacity constraint
    model.Add(sum(inst.weights[i] * x_var[i] for i in free_items) <= rem_cap)

    # Exact McCormick / RLT-1 linearization: y_{ij} <= x_i, y_{ij} <= x_j, plus RLT-1 row cuts
    obj_terms = [eff_lin[i] * x_var[i] for i in free_items if eff_lin[i] != 0]
    adj_y: Dict[int, List[Tuple[int, object]]] = {i: [] for i in free_items}
    for i, j, val in free_edges:
        y = model.NewBoolVar(f"y_{i}_{j}")
        model.Add(y <= x_var[i])
        model.Add(y <= x_var[j])
        model.AddHint(y, 1 if (warm_x[i] == 1 and warm_x[j] == 1) else 0)
        obj_terms.append(val * y)
        adj_y[i].append((j, y))
        adj_y[j].append((i, y))

    # Add RLT-1 per-item knapsack cuts: sum_{j in adj(i)} w_j y_{ij} <= (rem_cap - w_i) x_i
    for i in free_items:
        if adj_y[i] and rem_cap >= inst.weights[i]:
            model.Add(
                sum(inst.weights[j] * y for j, y in adj_y[i])
                <= (rem_cap - inst.weights[i]) * x_var[i]
            )

    model.Maximize(const_profit + sum(obj_terms))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit_sec)
    solver.parameters.num_search_workers = int(num_workers)
    status = solver.Solve(model)
    wall = time.perf_counter() - t0

    best_x = list(warm_x)
    best_profit = warm_profit
    improved = False
    proved_opt = False
    exact_ub: Optional[float] = None

    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        cand_x = [0] * n
        for i in fixed_ones:
            cand_x[i] = 1
        for i in free_items:
            cand_x[i] = int(solver.Value(x_var[i]))
        chk = verify_qkp_solution(inst, cand_x)
        if chk["ok"] and int(chk["exact_profit"]) > best_profit:
            best_profit = int(chk["exact_profit"])
            best_x = cand_x
            improved = True
        exact_ub = float(solver.BestObjectiveBound())
        if status == cp_model.OPTIMAL:
            proved_opt = True
        elif exact_ub is not None and math.floor(exact_ub + 1e-6) <= best_profit:
            proved_opt = True

    return {
        "ran": True,
        "reason": solver.StatusName(status),
        "profit": best_profit,
        "x": best_x,
        "proved_opt": proved_opt,
        "exact_ub": exact_ub,
        "improved": improved,
        "wall_sec": round(wall, 4),
        "n_free": len(free_items),
        "n_free_edges": len(free_edges),
    }


def run_ablation(args: argparse.Namespace) -> None:
    binary = find_binary()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    instances = manifest["instances"]
    modes = ["greedy_ratio", "tabu_1flip", "bls_nopr", "prism"]
    seeds = [42, 137]

    jobs = []
    for rec in instances:
        for mode in modes:
            for seed in seeds:
                jobs.append((rec, mode, seed))

    print(
        f"=== QKP PART A ABLATION: {len(instances)} inst x {len(seeds)} seeds x {len(modes)} modes "
        f"= {len(jobs)} runs ({args.time:.2f}s 1T, workers={args.workers}) ===",
        flush=True,
    )
    t0 = time.perf_counter()

    def worker(job: Tuple[Dict[str, object], str, int]) -> Dict[str, object]:
        rec, mode, seed = job
        ipath = ROOT / str(rec["file"])
        inst = parse_qkp_file(ipath)
        res = run_cpp(binary, ipath, mode, args.time, seed, 1)
        chk = verify_qkp_solution(
            inst, res["x"], claimed_profit=int(res["profit"]), claimed_weight=int(res["weight"])
        )
        assert chk["ok"], f"Verifier failed on {rec['name']} {mode} s={seed}: {chk}"
        return {
            "name": rec["name"],
            "ref": rec["ref"],
            "n": rec["n"],
            "density": rec["density"],
            "cnam_opt": rec["cnam_published_opt"],
            "mode": mode,
            "seed": seed,
            "profit": int(chk["exact_profit"]),
            "weight": int(chk["exact_weight"]),
            "capacity": inst.capacity,
            "best_time_sec": float(res["best_time_sec"]),
            "elapsed_sec": float(res["elapsed_sec"]),
            "moves": int(res["moves"]),
            "cpt_ub": float(res["cpt_ub"]),
            "n_fixed_0": int(res["n_fixed_0"]),
            "n_fixed_1": int(res["n_fixed_1"]),
            "cpp_proved_opt": bool(res["cpp_proved_opt"]),
        }

    runs: List[Dict[str, object]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for idx, r in enumerate(ex.map(worker, jobs), 1):
            runs.append(r)
            if idx % 100 == 0 or idx == len(jobs):
                print(f"  Progress: {idx}/{len(jobs)} verified runs ({time.perf_counter() - t0:.1f}s)", flush=True)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = ROOT / args.out_file
    out_path.write_text(
        json.dumps(
            {
                "phase": "ablation",
                "time_limit_sec": args.time,
                "threads": 1,
                "seeds": seeds,
                "modes": modes,
                "n_runs": len(runs),
                "wall_sec": round(time.perf_counter() - t0, 2),
                "runs": runs,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved Part A ablation ({len(runs)} runs, wall={time.perf_counter() - t0:.1f}s) -> {out_path}", flush=True)


def run_push(args: argparse.Namespace) -> None:
    binary = find_binary()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    all_inst = manifest["instances"]
    slice_inst = all_inst[args.start_idx : args.end_idx]

    CERTS_DIR.mkdir(parents=True, exist_ok=True)
    print(
        f"=== QKP PART B DEEP PUSH: {len(slice_inst)} inst [{args.start_idx}:{args.end_idx}], "
        f"C++={args.time:.1f}s x {args.threads}T + CP-SAT={args.cpsat_time:.1f}s, workers={args.workers} ===",
        flush=True,
    )
    t0 = time.perf_counter()

    def worker(rec: Dict[str, object]) -> Dict[str, object]:
        ipath = ROOT / str(rec["file"])
        inst = parse_qkp_file(ipath)
        res = run_cpp(binary, ipath, "prism", args.time, 2026, args.threads)
        chk = verify_qkp_solution(
            inst, res["x"], claimed_profit=int(res["profit"]), claimed_weight=int(res["weight"])
        )
        assert chk["ok"], f"C++ verifier failed on {rec['name']}: {chk}"

        cpp_profit = int(chk["exact_profit"])
        cpp_x = [int(v) for v in res["x"]]
        cpp_ub = float(res["cpt_ub"])
        cpp_proved = bool(res["cpp_proved_opt"])
        fixed_vec = [int(v) for v in res["fixed"]]

        final_profit = cpp_profit
        final_x = cpp_x
        proved_opt = cpp_proved
        exact_ub = cpp_ub if cpp_ub > 0 else None
        improved_by_exact = False
        cpsat_status = "SKIPPED_CPP_OPT" if cpp_proved else "SKIPPED"
        cpsat_wall = 0.0

        if not cpp_proved and args.cpsat_time > 0.0:
            cp = cpsat_exact_core_polish(
                inst, cpp_x, cpp_profit, fixed_vec, args.cpsat_time, num_workers=args.threads
            )
            cpsat_status = str(cp["reason"])
            cpsat_wall = float(cp["wall_sec"])
            if cp["improved"]:
                final_profit = int(cp["profit"])
                final_x = [int(v) for v in cp["x"]]
                improved_by_exact = True
            if cp["exact_ub"] is not None:
                exact_ub = min(exact_ub, float(cp["exact_ub"])) if exact_ub is not None else float(cp["exact_ub"])
            if cp["proved_opt"]:
                proved_opt = True

        # Final independent zero-drift verification of persisted disk certificate
        final_chk = verify_qkp_solution(inst, final_x, claimed_profit=final_profit)
        assert final_chk["ok"], f"Final cert failed on {rec['name']}: {final_chk}"
        cnam_opt = rec["cnam_published_opt"]
        if cnam_opt is not None:
            # Verify mathematical consistency: cannot exceed proven published optimum
            assert final_profit <= int(cnam_opt), (
                f"Sanity check: {rec['name']} profit {final_profit} > CNAM opt {cnam_opt}"
            )
            if final_profit == int(cnam_opt):
                proved_opt = True

        cert_path = CERTS_DIR / f"{rec['name']}.qkp.json"
        cert_doc = {
            "name": rec["name"],
            "ref": rec["ref"],
            "n": inst.n,
            "density": rec["density"],
            "capacity": inst.capacity,
            "profit": final_profit,
            "weight": int(final_chk["exact_weight"]),
            "n_selected": int(final_chk["n_selected"]),
            "cpp_profit": cpp_profit,
            "improved_by_exact_core": improved_by_exact,
            "proved_opt": proved_opt,
            "cnam_published_opt": cnam_opt,
            "cpt_ub": round(cpp_ub, 4) if cpp_ub > 0 else None,
            "exact_ub": round(exact_ub, 4) if exact_ub is not None else None,
            "x": final_x,
        }
        cert_path.write_text(json.dumps(cert_doc), encoding="utf-8")

        return {
            "name": rec["name"],
            "ref": rec["ref"],
            "n": inst.n,
            "density": rec["density"],
            "capacity": inst.capacity,
            "cnam_opt": cnam_opt,
            "cpp_profit": cpp_profit,
            "profit": final_profit,
            "weight": int(final_chk["exact_weight"]),
            "n_selected": int(final_chk["n_selected"]),
            "cpt_ub": round(cpp_ub, 4) if cpp_ub > 0 else None,
            "exact_ub": round(exact_ub, 4) if exact_ub is not None else None,
            "n_fixed_0": int(res["n_fixed_0"]),
            "n_fixed_1": int(res["n_fixed_1"]),
            "cpp_proved_opt": cpp_proved,
            "proved_opt": proved_opt,
            "improved_by_exact_core": improved_by_exact,
            "cpsat_status": cpsat_status,
            "cpsat_wall_sec": cpsat_wall,
            "cpp_best_time_sec": float(res["best_time_sec"]),
            "cpp_elapsed_sec": float(res["elapsed_sec"]),
            "moves": int(res["moves"]),
            "cert_file": f"results/certs/{rec['name']}.qkp.json",
        }

    results: List[Dict[str, object]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for idx, r in enumerate(ex.map(worker, slice_inst), 1):
            results.append(r)
            if idx % 10 == 0 or idx == len(slice_inst):
                opt_tag = "OPT*" if r["proved_opt"] else "OPEN"
                print(
                    f"  [{idx:3d}/{len(slice_inst)}] {r['name']:14s} cpp={r['cpp_profit']:>8d} "
                    f"final={r['profit']:>8d} cnam={str(r['cnam_opt']):>7s} fix={r['n_fixed_0']+r['n_fixed_1']:3d}/{r['n']} ({opt_tag})",
                    flush=True,
                )

    out_path = ROOT / args.out_file
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "phase": "push",
                "start_idx": args.start_idx,
                "end_idx": args.end_idx,
                "cpp_time_limit_sec": args.time,
                "cpsat_time_limit_sec": args.cpsat_time,
                "threads": args.threads,
                "wall_sec": round(time.perf_counter() - t0, 2),
                "instances": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved Part B push ({len(results)} inst, wall={time.perf_counter() - t0:.1f}s) -> {out_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["ablation", "push"], required=True)
    ap.add_argument("--time", type=float, default=0.35)
    ap.add_argument("--cpsat-time", type=float, default=4.0)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--start-idx", type=int, default=0)
    ap.add_argument("--end-idx", type=int, default=100)
    ap.add_argument("--out-file", type=str, required=True)
    args = ap.parse_args()
    if args.phase == "ablation":
        run_ablation(args)
    else:
        run_push(args)


if __name__ == "__main__":
    main()
