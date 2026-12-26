#!/usr/bin/env python3
"""Hostile OP-16 Zero-Trust Verification Suite for BW-QKP-PRISM on Official Billionnet-Soutif QKP."""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from verify_qkp import QKPInstance, parse_qkp_file, sha256_file, verify_qkp_solution


def test_01_official_manifest_100_qkp_sha256() -> None:
    mpath = ROOT / "official_data" / "manifest_qkp_sha256.json"
    assert mpath.exists(), "Missing manifest_qkp_sha256.json"
    m = json.loads(mpath.read_text(encoding="utf-8"))
    insts = m["instances"]
    assert len(insts) == 100
    assert m["groups"] == {"n100": 40, "n200": 40, "n300": 20}
    assert m["n_cnam_published_opt"] == 40
    for rec in insts:
        p = ROOT / rec["file"]
        assert p.exists(), f"Missing {p}"
        assert sha256_file(p) == rec["sha256"], f"SHA-256 mismatch on {p}"
        inst = parse_qkp_file(p)
        assert inst.n == rec["n"] and inst.capacity == rec["capacity"]


def test_02_ten_hostile_negative_controls_on_qkp_verifier() -> None:
    inst = QKPInstance(
        name="SYNTH4",
        ref="r_synth4",
        path="<mem>",
        n=4,
        linear=[10, 20, 15, 30],
        quad=[
            [0, 5, 7, 11],
            [5, 0, 13, 17],
            [7, 13, 0, 19],
            [11, 17, 19, 0],
        ],
        weights=[4, 5, 6, 7],
        capacity=12,
        constraint_type=0,
    )
    # Valid: x = [1, 0, 0, 1] -> W = 4 + 7 = 11 <= 12, Z = 10 + 30 + 11 = 51
    ok = verify_qkp_solution(inst, [1, 0, 0, 1], claimed_profit=51, claimed_weight=11)
    assert ok["ok"] and ok["exact_profit"] == 51 and ok["exact_weight"] == 11

    # Control 1: Capacity overflow (W = 6 + 7 = 13 > 12)
    assert not verify_qkp_solution(inst, [0, 0, 1, 1])["ok"]
    # Control 2: Profit drift (+1)
    assert not verify_qkp_solution(inst, [1, 0, 0, 1], claimed_profit=52)["ok"]
    # Control 3: Weight drift (-1)
    assert not verify_qkp_solution(inst, [1, 0, 0, 1], claimed_weight=10)["ok"]
    # Control 4: Non-binary integer (2)
    assert not verify_qkp_solution(inst, [2, 0, 0, 0])["ok"]
    # Control 5: Negative entry (-1)
    assert not verify_qkp_solution(inst, [-1, 0, 0, 1])["ok"]
    # Control 6: Float injection (1.0)
    assert not verify_qkp_solution(inst, [1.0, 0, 0, 1])["ok"]
    # Control 7: Boolean injection (True)
    assert not verify_qkp_solution(inst, [True, 0, 0, 1])["ok"]
    # Control 8: Length mismatch (too short)
    assert not verify_qkp_solution(inst, [1, 0, 1])["ok"]
    # Control 9: Length mismatch (too long)
    assert not verify_qkp_solution(inst, [1, 0, 0, 1, 0])["ok"]
    # Control 10: Non-integer claimed_profit (float)
    assert not verify_qkp_solution(inst, [1, 0, 0, 1], claimed_profit=51.0)["ok"]  # type: ignore[arg-type]


def test_03_live_cpp20_werror_compile_selftest_and_4mode_smoke() -> None:
    cpp = ROOT / "bw_qkp_prism.cpp"
    # Syntax-only strict -Wall -Wextra -Werror check
    subprocess.check_call([
        "g++", "-O3", "-fopenmp", "-std=c++20", "-Wall", "-Wextra", "-Werror",
        "-fsyntax-only", str(cpp),
    ])
    exe = ROOT / ("bw_qkp_prism.exe" if sys.platform.startswith("win") else "bw_qkp_prism")
    assert exe.exists()
    st_out = subprocess.check_output([str(exe), "--self-test"], text=True)
    assert "SELF-TEST PASS" in st_out

    sample_path = ROOT / "official_data" / "instances" / "jeu_100_25_1.txt"
    inst = parse_qkp_file(sample_path)
    for mode in ["greedy_ratio", "tabu_1flip", "bls_nopr", "prism"]:
        out = subprocess.check_output(
            [str(exe), "--instance", str(sample_path), "--mode", mode, "--time", "0.20", "--seed", "42", "--threads", "1"],
            text=True,
        )
        d = json.loads(out)
        chk = verify_qkp_solution(inst, d["x"], claimed_profit=int(d["profit"]), claimed_weight=int(d["weight"]))
        assert chk["ok"], f"{mode} smoke failed: {chk}"
        assert int(chk["exact_profit"]) <= 18558


def test_04_independent_replay_all_100_disk_qkp_certificates() -> None:
    m = json.loads((ROOT / "official_data" / "manifest_qkp_sha256.json").read_text(encoding="utf-8"))
    summary = json.loads((ROOT / "results" / "qkp_prism_summary.json").read_text(encoding="utf-8"))
    by_name = {r["name"]: r for r in summary["instances"]}
    assert len(by_name) == 100

    cnam_matches = 0
    for rec in m["instances"]:
        nm = rec["name"]
        inst = parse_qkp_file(ROOT / rec["file"])
        cpath = ROOT / "results" / "certs" / f"{nm}.qkp.json"
        assert cpath.exists(), f"Missing cert {cpath}"
        cert = json.loads(cpath.read_text(encoding="utf-8"))
        chk = verify_qkp_solution(
            inst,
            cert["x"],
            claimed_profit=int(cert["profit"]),
            claimed_weight=int(cert["weight"]),
        )
        assert chk["ok"], f"Cert replay failed on {nm}: {chk}"
        assert int(chk["exact_profit"]) == int(by_name[nm]["profit"])
        if rec["cnam_published_opt"] is not None:
            assert int(chk["exact_profit"]) <= int(rec["cnam_published_opt"])
            if int(chk["exact_profit"]) == int(rec["cnam_published_opt"]):
                cnam_matches += 1
        # Verify CPT UB validity if present
        if cert.get("cpt_ub") is not None:
            assert float(cert["cpt_ub"]) + 1e-4 >= float(chk["exact_profit"]), (
                f"Invalid CPT UB on {nm}: {cert['cpt_ub']} < {chk['exact_profit']}"
            )
    assert cnam_matches == summary["part_b"]["all100"]["cnam_hybrid_exact_matches"]


def test_05_ablation_wilcoxon_parity_and_report_hygiene() -> None:
    abl = json.loads((ROOT / "results" / "qkp_ablation_100.json").read_text(encoding="utf-8"))
    summary = json.loads((ROOT / "results" / "qkp_prism_summary.json").read_text(encoding="utf-8"))
    assert len(abl["runs"]) == 800

    by_inst: dict = {}
    for r in abl["runs"]:
        by_inst.setdefault(r["name"], {}).setdefault(r["mode"], []).append(r)

    names = sorted(by_inst.keys())
    assert len(names) == 100
    prism_m = [float(np.mean([x["profit"] for x in by_inst[nm]["prism"]])) for nm in names]
    for bm in ["bls_nopr", "tabu_1flip", "greedy_ratio"]:
        base_m = [float(np.mean([x["profit"] for x in by_inst[nm][bm]])) for nm in names]
        diffs = [a - b for a, b in zip(prism_m, base_m)]
        nz = [d for d in diffs if d != 0]
        p = float(stats.wilcoxon(nz, alternative="two-sided").pvalue) if nz else 1.0
        rec = summary["part_a"]["wilcoxon_100_means"][bm]
        assert rec["wins"] == sum(1 for d in diffs if d > 0)
        assert rec["losses"] == sum(1 for d in diffs if d < 0)
        assert abs(rec["p_value"] - p) < 1e-12

    # Hygiene: 0 em dashes, 0 forbidden tokens in report & summary & source
    bad_re = re.compile(
        r"(API_KEY|sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{16,}|persa-colab|gpu-a100-hm|/tmp/swarm-)",
        re.IGNORECASE,
    )
    for rel in [
        "QKP_PRISM_REPORT.md",
        "results/qkp_prism_summary.json",
        "bw_qkp_prism.cpp",
        "verify_qkp.py",
        "fetch_qkp.py",
        "run_qkp_suite.py",
        "generate_qkp_report_and_plots.py",
    ]:
        txt = (ROOT / rel).read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"Em dash found in {rel}"
        assert not bad_re.search(txt), f"Forbidden token found in {rel}"
    assert (ROOT / "results" / "qkp_prism_dashboard.png").stat().st_size > 40_000
