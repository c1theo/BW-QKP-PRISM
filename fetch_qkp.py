#!/usr/bin/env python3
"""Fetch all 100 official Billionnet-Soutif QKP benchmark instances from CEDRIC/CNAM
and pin every instance with its exact SHA-256 digest and CNAM published reference values.

Official source: https://cedric.cnam.fr/~soutif/QKP/QKP.html
  - n = 100, density in {25, 50, 75, 100}, index 1..10 (40 instances)
  - n = 200, density in {25, 50, 75, 100}, index 1..10 (40 instances)
  - n = 300, density in {25, 50}, index 1..10 (20 instances)
  Total = 100 official Billionnet-Soutif (2004) QKP benchmark instances.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import re
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

BASE_URL = "https://cedric.cnam.fr/~soutif/QKP/"
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "official_data"
INST_DIR = DATA_DIR / "instances"
TABLES_DIR = DATA_DIR / "cnam_tables"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def fetch_url(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (BW-QKP-PRISM)"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read()


def parse_qkp_header(raw_text: str) -> Tuple[str, int, int, int]:
    """Quick structural sanity check on CNAM QKP format."""
    lines = [ln.strip() for ln in raw_text.splitlines()]
    non_empty = [ln for ln in lines if ln]
    ref = non_empty[0]
    n = int(non_empty[1])
    # Linear coeffs: line index 2 -> n ints
    lin = [int(x) for x in non_empty[2].split()]
    assert len(lin) == n, f"Linear len {len(lin)} != {n} in {ref}"
    # Quadratic upper triangle: n-1 lines
    idx = 3 + (n - 1)
    ctype = int(non_empty[idx])
    assert ctype in (0, 1), f"Unexpected ctype {ctype} in {ref}"
    cap = int(non_empty[idx + 1])
    weights = [int(x) for x in non_empty[idx + 2].split()]
    assert len(weights) == n, f"Weights len {len(weights)} != {n} in {ref}"
    return ref, n, cap, sum(weights)


def parse_cnam_tables() -> Dict[str, Dict[str, Optional[int]]]:
    """Parse official CNAM result tables N100D25.txt, N200D100.txt, N300D25.txt, N300D50.txt."""
    known: Dict[str, Dict[str, Optional[int]]] = {}

    # N100D25.txt and N200D100.txt list their 10 instances in exact order 1..10
    for tf, n_exp, d_exp in [("N100D25.txt", 100, 25), ("N200D100.txt", 200, 100)]:
        p = TABLES_DIR / tf
        if not p.exists():
            continue
        txt = p.read_text(encoding="latin-1", errors="ignore")
        row_idx = 0
        for ln in txt.splitlines():
            parts = [c.strip() for c in ln.split("|")]
            if len(parts) >= 9 and parts[1].isdigit():
                n = int(parts[1])
                d = int(round(float(parts[2].replace("%", "").strip())))
                if n == n_exp and d == d_exp:
                    row_idx += 1
                    opt_str = parts[7].strip()
                    opt_val = int(opt_str) if opt_str.isdigit() else None
                    known[f"r_{n}_{d}_{row_idx}"] = {"cnam_opt": opt_val, "source": tf}

    # N300D25.txt and N300D50.txt list r_300_25_1 .. r_300_25_20 directly
    for tf in ["N300D25.txt", "N300D50.txt"]:
        p = TABLES_DIR / tf
        if not p.exists():
            continue
        txt = p.read_text(encoding="latin-1", errors="ignore")
        for ln in txt.splitlines():
            parts = [c.strip() for c in ln.split("|")]
            if len(parts) >= 6 and parts[1].startswith("r_"):
                ref = parts[1].strip()
                opt_str = parts[5].strip()
                opt_val = int(opt_str) if opt_str.isdigit() else None
                known[ref] = {"cnam_opt": opt_val, "source": tf}

    return known


def main() -> None:
    INST_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Download CNAM result tables
    for tf in ["N100D25.txt", "N200D100.txt", "N300D25.txt", "N300D50.txt"]:
        dst = TABLES_DIR / tf
        if not dst.exists():
            dst.write_bytes(fetch_url(BASE_URL + tf))
    cnam_known = parse_cnam_tables()

    # 2. Build exact canonical list of 100 Billionnet-Soutif instances
    specs: List[Tuple[int, int, int, str]] = []
    for n in [100, 200]:
        for d in [25, 50, 75, 100]:
            for i in range(1, 11):
                specs.append((n, d, i, f"jeu_{n}_{d}_{i}.txt"))
    for d in [25, 50]:
        for i in range(1, 11):
            specs.append((300, d, i, f"jeu_300_{d}_{i}.txt"))
    assert len(specs) == 100

    def download_one(spec: Tuple[int, int, int, str]) -> Dict[str, object]:
        n, d, idx, fname = spec
        dst = INST_DIR / fname
        if not dst.exists():
            raw = fetch_url(BASE_URL + fname)
            dst.write_bytes(raw)
        else:
            raw = dst.read_bytes()
        text = raw.decode("latin-1", errors="ignore")
        ref, parsed_n, cap, sum_w = parse_qkp_header(text)
        assert parsed_n == n, f"Expected n={n}, got {parsed_n} in {fname}"
        m_seed = re.search(r"Seed\s*:\s*(\d+)", text, re.I)
        seed_val = int(m_seed.group(1)) if m_seed else None

        cnam_opt = None
        cnam_src = None
        if ref in cnam_known:
            cnam_opt = cnam_known[ref]["cnam_opt"]
            cnam_src = cnam_known[ref]["source"]
        elif seed_val is not None and f"seed_{n}_{d}_{seed_val}" in cnam_known:
            cnam_opt = cnam_known[f"seed_{n}_{d}_{seed_val}"]["cnam_opt"]
            cnam_src = cnam_known[f"seed_{n}_{d}_{seed_val}"]["source"]

        return {
            "name": fname[:-4],
            "file": f"official_data/instances/{fname}",
            "ref": ref,
            "n": n,
            "density": d,
            "index": idx,
            "seed": seed_val,
            "capacity": cap,
            "sum_weights": sum_w,
            "cap_ratio": round(cap / sum_w, 4),
            "bytes": len(raw),
            "sha256": sha256_bytes(raw),
            "cnam_published_opt": cnam_opt,
            "cnam_table_source": cnam_src,
            "url": BASE_URL + fname,
        }

    records: List[Dict[str, object]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        records = list(ex.map(download_one, specs))

    n_cnam_opt = sum(1 for r in records if r["cnam_published_opt"] is not None)
    manifest = {
        "benchmark": "Official Billionnet-Soutif (2004) 0-1 Quadratic Knapsack Problem (QKP) Library",
        "source_url": BASE_URL + "QKP.html",
        "n_instances": len(records),
        "n_cnam_published_opt": n_cnam_opt,
        "groups": {
            "n100": sum(1 for r in records if r["n"] == 100),
            "n200": sum(1 for r in records if r["n"] == 200),
            "n300": sum(1 for r in records if r["n"] == 300),
        },
        "instances": records,
    }
    out_path = DATA_DIR / "manifest_qkp_sha256.json"
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Downloaded & SHA-256 pinned {len(records)} official CNAM QKP instances -> {out_path} ({out_path.stat().st_size:,d} B)")
    print(f"CNAM table published optima matched: {n_cnam_opt}/{len(records)}")


if __name__ == "__main__":
    main()
