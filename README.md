# BW-QKP-PRISM

**Clean-Room Native C++20/OpenMP 0-1 Quadratic Knapsack Problem (`QKP`) Solver on All 100 Official Billionnet-Soutif (2004) Instances**

Author: **Theo Coleman** ([BespokeWorks AI Ltd](https://bespokeworks.ai)) | License: **MIT** (Code) / **CC-BY-4.0** (Report & Figures)

![BW-QKP-PRISM Dashboard](results/qkp_prism_dashboard.png)

## Key Verified Results (`900` Exact-Verified Runs, `100/100` Disk Certificates)

- **Native C++20/OpenMP Engine (`bw_qkp_prism.cpp`):** Zero compiler warnings under `g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -Werror`, strictly blind to all published optima; fuses Sparse OpenMP Caprara-Pisinger-Toth (CPT) Upper-Plane Lagrangian Dual with Camerini-Fratta-Maffioli deflected subgradient + guarded fixpoint reduced-cost variable fixing, `O(1)` incremental quadratic-gain Breakout Local Search across `(1,0)`, `(1,1)`, and focused `(2,1)/(1,2)` moves + 64-bit Zobrist cycle detection, Hamming-diverse Memetic Path-Relinking Crossover, OpenMP multi-island search, and optional warm-started exact `OR-Tools CP-SAT` RLT-1 core polish.
- **Part A Controlled Equal-Time (`0.35 s`, 1T, 2 Seeds x 4 Modes x 100 Instances = `800` Runs):**
  - Ranks **`#1` overall** with **`0.00790%`** mean gap (`n=100: 0.00000%`, `n=200: 0.01059%`, `n=300: 0.01832%`, **`94/100`** best-2 match, **`186/200`** single-run match)
  - vs `Greedy-Ratio` (`0.03751%`): **`51W-44T-5L`** (`+64.52`, Wilcoxon `p = 4.9225e-06`; 200 pairs `p = 3.4093e-09`)
  - vs `Tabu-1Flip` (`0.02729%`): **`47W-49T-4L`** (`+33.60`, Wilcoxon `p = 8.4898e-06`; 200 pairs `p = 4.2433e-08`)
  - vs `BLS-NoPR` (`0.00997%`): `3W-95T-2L` (`p = 0.8125`; honestly disclosing upfront CPT dual computation inside `0.35 s` that unlocks certified upper bounds & variable fixing unavailable to `BLS-NoPR`).
- **Part B Deep 8-Thread Push (`2,043,715` C++20 Moves, `100/100` Disk Certificates):**
  - **Pure C++20 (8T alone):** **`100/100` (`0.00000%` gap)** across all 100 official Billionnet-Soutif instances, matching **`40/40 = 100.0%`** of all official CNAM published exact optima (incl. `jeu_200_100_9 = 628,992`).
  - **Native C++20 CPT Dual & Variable Fixing:** **`2.39%`** mean dual gap (`0` invalid UBs across all 100 instances), **`8.52%`** mean variables proved fixed (up to `206/300` on `jeu_300_25_8`, `140/200` on `jeu_200_100_6`, `139/200` on `jeu_200_100_3`, `82/100` on `jeu_100_25_5`).
  - **Certified Global Optimality (`OPT*`):** **`43/100`** (`40/40` CNAM published optima + `3` additional `n=100` exact CP-SAT RLT-1 proofs; `0` strict new world records claimed since BS-100 optima are mature).
- **Zero-Trust Verification:** All `100/100` persisted certificates in `results/certs/*.qkp.json` pass independent arbitrary-precision integer replay across `886,877` active quadratic item pairs (`sum_profit = 23,422,320`) with `0` capacity violations, `0` drift, and `0` invalid CPT upper bounds.

## Reproduce & Verify

```bash
# 1. Fetch all 100 official CNAM Billionnet-Soutif QKP instances (SHA-256 verified against manifest)
python fetch_qkp.py

# 2. Build clean-room C++20 engine (0 warnings) and run built-in self-test
g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -Werror bw_qkp_prism.cpp -o bw_qkp_prism
./bw_qkp_prism --self-test

# 3. Independently verify all 100 official .txt SHA-256s, 10 hostile negative controls, and all 100 disk certificates
python -m pytest -v test_qkp_op16.py
```

See [QKP_PRISM_REPORT.md](QKP_PRISM_REPORT.md) for full statistical tables, methodology, and cryptographic SHA-256 artifact digests.
