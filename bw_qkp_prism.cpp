// BW-QKP-PRISM: Clean-Room Native C++20/OpenMP 0-1 Quadratic Knapsack Problem Solver
// Author: Theo Coleman (BespokeWorks AI Ltd, https://bespokeworks.ai)
// License: MIT
//
// Strictly blind to any published reference/optimal objective values.
// Fuses:
//   1. Exact Caprara-Pisinger-Toth (CPT) Upper-Plane Lagrangian Dual + Projected
//      Subgradient Ascent + Fixpoint Reduced-Cost Variable Fixing (UB_CPT & core reduction).
//   2. O(1) Incremental Quadratic-Gain Breakout Local Search across (1,0), (0,1), (1,1),
//      focused (2,1) & (1,2) capacity-feasible moves + 64-bit Zobrist cycle detection +
//      adaptive directed/randomized breakout perturbations.
//   3. Memetic Path-Relinking Crossover over a Hamming-diverse elite pool.
//   4. OpenMP Cooperative Multi-Island Search with periodic elite migration & fixing sync.
//
// Compile: g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -Werror bw_qkp_prism.cpp -o bw_qkp_prism

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using Clock = std::chrono::steady_clock;

struct QKPInstance {
    std::string ref;
    int n = 0;
    std::vector<int64_t> lin;   // c_i
    std::vector<int64_t> quad;  // flat n*n symmetric, quad[i*n + j] = c_{ij} (i!=j), 0 on diag
    std::vector<int64_t> w;     // a_i
    int64_t cap = 0;

    inline int64_t P(int i, int j) const { return quad[static_cast<size_t>(i) * n + j]; }
};

static bool parse_qkp(const std::string& path, QKPInstance& inst) {
    std::ifstream in(path);
    if (!in) return false;
    std::vector<std::string> lines;
    std::string ln;
    while (std::getline(in, ln)) {
        size_t s = ln.find_first_not_of(" \t\r\n");
        if (s == std::string::npos) continue;
        size_t e = ln.find_last_not_of(" \t\r\n");
        lines.push_back(ln.substr(s, e - s + 1));
    }
    if (lines.size() < 5) return false;
    inst.ref = lines[0];
    inst.n = std::stoi(lines[1]);
    int n = inst.n;
    if (n <= 0 || static_cast<int>(lines.size()) < n + 5) return false;

    inst.lin.assign(n, 0);
    {
        std::istringstream ss(lines[2]);
        for (int i = 0; i < n; ++i) {
            if (!(ss >> inst.lin[i])) return false;
        }
    }
    inst.quad.assign(static_cast<size_t>(n) * n, 0);
    for (int i = 0; i < n - 1; ++i) {
        std::istringstream ss(lines[3 + i]);
        for (int j = i + 1; j < n; ++j) {
            int64_t v = 0;
            if (!(ss >> v)) return false;
            inst.quad[static_cast<size_t>(i) * n + j] = v;
            inst.quad[static_cast<size_t>(j) * n + i] = v;
        }
    }
    int idx = 3 + (n - 1);
    int ctype = std::stoi(lines[idx]);
    if (ctype != 0) return false;
    inst.cap = std::stoll(lines[idx + 1]);
    inst.w.assign(n, 0);
    {
        std::istringstream ss(lines[idx + 2]);
        for (int i = 0; i < n; ++i) {
            if (!(ss >> inst.w[i])) return false;
        }
    }
    return true;
}

static int64_t eval_exact_profit(const QKPInstance& I, const std::vector<uint8_t>& x, int64_t& out_w) {
    int n = I.n;
    int64_t W = 0;
    int64_t Z = 0;
    for (int i = 0; i < n; ++i) {
        if (!x[i]) continue;
        W += I.w[i];
        Z += I.lin[i];
        const int64_t* row = &I.quad[static_cast<size_t>(i) * n];
        for (int j = i + 1; j < n; ++j) {
            if (x[j]) Z += row[j];
        }
    }
    out_w = W;
    return Z;
}

// ============================================================================
// Exact Incremental QKP State: O(1) gain for (1,0), (0,1), (1,1), (2,1), (1,2)
// ============================================================================
struct QKPState {
    const QKPInstance* I = nullptr;
    std::vector<uint8_t> x;
    std::vector<int64_t> q; // q[i] = lin[i] + sum_{j in S, j != i} P(i,j)
    int64_t profit = 0;
    int64_t weight = 0;
    uint64_t hash = 0;

    void init(const QKPInstance& inst, const std::vector<uint64_t>& zob) {
        I = &inst;
        x.assign(inst.n, 0);
        q = inst.lin;
        profit = 0;
        weight = 0;
        hash = 0;
        (void)zob;
    }

    void reset_from(const std::vector<uint8_t>& sol, const std::vector<uint64_t>& zob) {
        int n = I->n;
        x = sol;
        q = I->lin;
        profit = 0;
        weight = 0;
        hash = 0;
        for (int i = 0; i < n; ++i) {
            if (!x[i]) continue;
            weight += I->w[i];
            profit += I->lin[i];
            hash ^= zob[i];
            const int64_t* row = &I->quad[static_cast<size_t>(i) * n];
            for (int j = 0; j < n; ++j) {
                if (j != i) q[j] += row[j];
            }
            for (int j = i + 1; j < n; ++j) {
                if (x[j]) profit += row[j];
            }
        }
    }

    inline void add_item(int k, const std::vector<uint64_t>& zob) {
        int n = I->n;
        x[k] = 1;
        profit += q[k];
        weight += I->w[k];
        hash ^= zob[k];
        const int64_t* row = &I->quad[static_cast<size_t>(k) * n];
        for (int j = 0; j < n; ++j) q[j] += row[j];
    }

    inline void drop_item(int i, const std::vector<uint64_t>& zob) {
        int n = I->n;
        x[i] = 0;
        profit -= q[i];
        weight -= I->w[i];
        hash ^= zob[i];
        const int64_t* row = &I->quad[static_cast<size_t>(i) * n];
        for (int j = 0; j < n; ++j) q[j] -= row[j];
    }

    inline void greedy_fill(const std::vector<uint64_t>& zob, const std::vector<int8_t>& fixed,
                            std::mt19937_64* rng = nullptr, double noise = 0.0) {
        int n = I->n;
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        while (true) {
            int best_k = -1;
            double best_score = -1.0;
            int64_t rem = I->cap - weight;
            for (int k = 0; k < n; ++k) {
                if (x[k] || fixed[k] == 0) continue;
                if (I->w[k] > rem) continue;
                double sc = static_cast<double>(q[k]) / static_cast<double>(I->w[k]);
                if (rng && noise > 0.0) sc *= (1.0 + noise * (u01(*rng) - 0.5));
                if (sc > best_score) {
                    best_score = sc;
                    best_k = k;
                }
            }
            if (best_k < 0) break;
            add_item(best_k, zob);
        }
    }
};

// ============================================================================
// Exact Fractional Knapsack Helper (used inside CPT Upper-Plane Lagrangian Dual)
// ============================================================================
struct LPItem {
    int idx;
    double val;
    double w;
    double ratio;
};

static double solve_lp_knapsack_exact(
    const std::vector<int>& active_items,
    const std::vector<double>& val,
    const std::vector<int64_t>& w,
    double cap,
    int exclude_idx,
    std::vector<double>* out_frac = nullptr
) {
    if (out_frac) out_frac->assign(val.size(), 0.0);
    if (cap <= 1e-12) return 0.0;
    std::vector<LPItem> items;
    items.reserve(active_items.size());
    for (int i : active_items) {
        if (i == exclude_idx) continue;
        if (val[i] <= 0.0) continue;
        double wi = static_cast<double>(w[i]);
        items.push_back({i, val[i], wi, val[i] / wi});
    }
    std::sort(items.begin(), items.end(), [](const LPItem& a, const LPItem& b) {
        return a.ratio > b.ratio;
    });
    double rem = cap;
    double obj = 0.0;
    for (const auto& it : items) {
        if (it.w <= rem) {
            obj += it.val;
            rem -= it.w;
            if (out_frac) (*out_frac)[it.idx] = 1.0;
        } else {
            double frac = rem / it.w;
            obj += it.val * frac;
            if (out_frac) (*out_frac)[it.idx] = frac;
            break;
        }
    }
    return obj;
}

// ============================================================================
// Exact Caprara-Pisinger-Toth (CPT) Upper-Plane Lagrangian Dual + Variable Fixing
// Uses sparse neighbor lists + Camerini-Fratta-Maffioli deflected subgradient
// Guarantees UB_CPT >= Z* mathematically for ANY split pi[i][j] + pi[j][i] = c_{ij}, pi >= 0!
// ============================================================================
struct CPTResult {
    double best_ub = 1e18;
    std::vector<int8_t> fixed; // -1 = free, 0 = proved x_i=0, 1 = proved x_i=1
    int n_fixed_0 = 0;
    int n_fixed_1 = 0;
    bool proved_opt = false;
};

static CPTResult run_cpt_dual_and_fix(
    const QKPInstance& I,
    int64_t incumbent_lb,
    int max_subgrad_iters,
    double time_budget_sec,
    int threads = 1
) {
    auto t0 = Clock::now();
    int n = I.n;
    CPTResult res;
    res.fixed.assign(n, -1);

    // Precompute sparse nonzero quadratic edges
    std::vector<std::vector<int>> adj(n);
    std::vector<std::pair<int, int>> edges;
    edges.reserve(static_cast<size_t>(n) * n / 4);
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            if (I.P(i, j) > 0) {
                adj[i].push_back(j);
                adj[j].push_back(i);
                edges.push_back({i, j});
            }
        }
    }

    // Split matrix pi[i*n + j] >= 0 with pi[i*n+j] + pi[j*n+i] = P(i,j)
    std::vector<double> pi(static_cast<size_t>(n) * n, 0.0);
    for (const auto& e : edges) {
        double v = 0.5 * static_cast<double>(I.P(e.first, e.second));
        pi[static_cast<size_t>(e.first) * n + e.second] = v;
        pi[static_cast<size_t>(e.second) * n + e.first] = v;
    }

    std::vector<double> cur_lin(n, 0.0);
    for (int i = 0; i < n; ++i) cur_lin[i] = static_cast<double>(I.lin[i]);
    double fixed_const = 0.0;
    double cur_cap = static_cast<double>(I.cap);

    std::vector<int> active;
    active.reserve(n);
    for (int i = 0; i < n; ++i) {
        if (I.w[i] > I.cap) {
            res.fixed[i] = 0;
            res.n_fixed_0++;
        } else {
            active.push_back(i);
        }
    }

    std::vector<double> u_best(n, 0.0);
    std::vector<double> u_cur(n, 0.0);
    std::vector<double> x_bar(n, 0.0);
    std::vector<std::vector<double>> y_bar(n, std::vector<double>(n, 0.0));
    std::vector<double> d_prev(edges.size(), 0.0);

    int n_thr = std::max(1, threads);
#ifndef _OPENMP
    n_thr = 1;
#endif

    double step_scale = 0.65;
    int no_improve = 0;
    double best_ub_active = 1e18;
    bool u_best_valid = false;

    auto try_fix_variables = [&]() -> bool {
        if (!u_best_valid || incumbent_lb <= 0 || active.empty() || res.best_ub > 1e17) return false;
        std::vector<int> newly_0, newly_1;
        double thresh = static_cast<double>(incumbent_lb) - 1e-4;
        for (int i : active) {
            double rem1 = cur_cap - static_cast<double>(I.w[i]);
            double ub_force_1 = (rem1 < -1e-9)
                ? -1e18
                : (fixed_const + u_best[i] +
                   solve_lp_knapsack_exact(active, u_best, I.w, rem1, i, nullptr));
            if (ub_force_1 < thresh) {
                newly_0.push_back(i);
                continue;
            }
            double ub_force_0 = fixed_const +
                                solve_lp_knapsack_exact(active, u_best, I.w, cur_cap, i, nullptr);
            if (ub_force_0 < thresh) {
                newly_1.push_back(i);
            }
        }
        if (newly_0.empty() && newly_1.empty()) return false;
        // Sanity check: fixed ones must not exceed remaining capacity
        double add_w = 0.0;
        for (int i : newly_1) add_w += static_cast<double>(I.w[i]);
        if (add_w > cur_cap + 1e-9) return false;

        for (int i : newly_0) {
            res.fixed[i] = 0;
            res.n_fixed_0++;
        }
        for (int i : newly_1) {
            res.fixed[i] = 1;
            res.n_fixed_1++;
        }
        for (size_t a = 0; a < newly_1.size(); ++a) {
            int i = newly_1[a];
            fixed_const += cur_lin[i];
            cur_cap -= static_cast<double>(I.w[i]);
            for (size_t b = a + 1; b < newly_1.size(); ++b) {
                int j = newly_1[b];
                fixed_const += static_cast<double>(I.P(i, j));
            }
        }
        std::vector<int> next_active;
        next_active.reserve(active.size());
        for (int j : active) {
            if (res.fixed[j] != -1) continue;
            for (int i : newly_1) {
                cur_lin[j] += static_cast<double>(I.P(i, j));
            }
            if (static_cast<double>(I.w[j]) > cur_cap + 1e-9) {
                res.fixed[j] = 0;
                res.n_fixed_0++;
            } else {
                next_active.push_back(j);
            }
        }
        active.swap(next_active);
        u_best_valid = false;
        return true;
    };

    for (int it = 0; it < max_subgrad_iters; ++it) {
        double el = std::chrono::duration<double>(Clock::now() - t0).count();
        if (el >= time_budget_sec) break;

        // 1. Compute exact upper plane u_i(pi) in parallel across active items
        int n_act = static_cast<int>(active.size());
        #pragma omp parallel for schedule(static) num_threads(n_thr)
        for (int ai = 0; ai < n_act; ++ai) {
            int i = active[ai];
            double rem = cur_cap - static_cast<double>(I.w[i]);
            auto& yi = y_bar[i];
            if (rem < -1e-9) {
                u_cur[i] = -1e18;
                continue;
            }
            std::vector<LPItem> buf;
            buf.reserve(adj[i].size());
            const double* rp = &pi[static_cast<size_t>(i) * n];
            for (int j : adj[i]) {
                yi[j] = 0.0;
                if (res.fixed[j] != -1) continue;
                double pij = rp[j];
                if (pij > 1e-12) {
                    double wj = static_cast<double>(I.w[j]);
                    buf.push_back({j, pij, wj, pij / wj});
                }
            }
            std::sort(buf.begin(), buf.end(), [](const LPItem& a, const LPItem& b) {
                return a.ratio > b.ratio;
            });
            double inner = 0.0;
            for (const auto& item : buf) {
                if (item.w <= rem) {
                    inner += item.val;
                    yi[item.idx] = 1.0;
                    rem -= item.w;
                } else {
                    double frac = rem / item.w;
                    inner += item.val * frac;
                    yi[item.idx] = frac;
                    break;
                }
            }
            u_cur[i] = cur_lin[i] + inner;
        }

        // 2. Solve outer LP knapsack -> mathematically valid upper bound!
        double outer = solve_lp_knapsack_exact(active, u_cur, I.w, cur_cap, -1, &x_bar);
        double ub = fixed_const + outer;
        if (ub < best_ub_active - 1e-7) {
            best_ub_active = ub;
            u_best = u_cur;
            u_best_valid = true;
            no_improve = 0;
            if (ub < res.best_ub) res.best_ub = ub;
        } else {
            no_improve++;
            if (no_improve >= 6) {
                step_scale *= 0.72;
                no_improve = 0;
            }
        }

        if (std::floor(res.best_ub + 1e-7) <= static_cast<double>(incumbent_lb)) {
            res.proved_opt = true;
            break;
        }

        // 3. Periodic reduced-cost variable fixing check
        if ((it + 1) % 30 == 0 && try_fix_variables()) {
            best_ub_active = 1e18;
            step_scale = 0.55;
            d_prev.assign(edges.size(), 0.0);
            if (active.empty()) {
                if (fixed_const + 1e-6 >= static_cast<double>(incumbent_lb)) {
                    res.best_ub = std::min(res.best_ub, fixed_const);
                }
                if (std::floor(res.best_ub + 1e-7) <= static_cast<double>(incumbent_lb)) {
                    res.proved_opt = true;
                }
                break;
            }
            continue;
        }

        // 4. Camerini-Fratta-Maffioli Deflected Subgradient on sparse edges
        double norm2 = 0.0;
        double dot_gp = 0.0;
        double norm_g2 = 0.0;
        double norm_d2 = 0.0;
        for (size_t e_idx = 0; e_idx < edges.size(); ++e_idx) {
            int i = edges[e_idx].first;
            int j = edges[e_idx].second;
            if (res.fixed[i] != -1 || res.fixed[j] != -1) continue;
            double g = x_bar[i] * y_bar[i][j] - x_bar[j] * y_bar[j][i];
            norm_g2 += g * g;
            norm_d2 += d_prev[e_idx] * d_prev[e_idx];
            dot_gp += g * d_prev[e_idx];
        }
        if (norm_g2 < 1e-12) break;
        double beta = (dot_gp < 0.0 && norm_d2 > 1e-12) ? (-1.5 * dot_gp / norm_d2) : 0.0;
        beta = std::min(beta, 1.5);
        for (size_t e_idx = 0; e_idx < edges.size(); ++e_idx) {
            int i = edges[e_idx].first;
            int j = edges[e_idx].second;
            if (res.fixed[i] != -1 || res.fixed[j] != -1) {
                d_prev[e_idx] = 0.0;
                continue;
            }
            double g = x_bar[i] * y_bar[i][j] - x_bar[j] * y_bar[j][i];
            double d = g + beta * d_prev[e_idx];
            d_prev[e_idx] = d;
            norm2 += d * d;
        }
        if (norm2 < 1e-12) break;
        double gap = std::max(1.0, ub - static_cast<double>(incumbent_lb));
        double alpha = step_scale * gap / norm2;
        for (size_t e_idx = 0; e_idx < edges.size(); ++e_idx) {
            int i = edges[e_idx].first;
            int j = edges[e_idx].second;
            if (res.fixed[i] != -1 || res.fixed[j] != -1) continue;
            double d = d_prev[e_idx];
            if (std::abs(d) < 1e-12) continue;
            double cij = static_cast<double>(I.P(i, j));
            double v = std::clamp(pi[static_cast<size_t>(i) * n + j] - alpha * d, 0.0, cij);
            pi[static_cast<size_t>(i) * n + j] = v;
            pi[static_cast<size_t>(j) * n + i] = cij - v;
        }
        if (step_scale < 1e-4) break;
    }

    // Guaranteed final reduced-cost fixing pass (ONLY if u_best is valid for current active set!)
    if (!res.proved_opt && u_best_valid) {
        try_fix_variables();
        if (active.empty()) {
            if (fixed_const + 1e-6 >= static_cast<double>(incumbent_lb)) {
                res.best_ub = std::min(res.best_ub, fixed_const);
            }
            if (std::floor(res.best_ub + 1e-7) <= static_cast<double>(incumbent_lb)) {
                res.proved_opt = true;
            }
        }
    }

    return res;
}

// ============================================================================
// Baseline 1: Greedy-Ratio Multi-Start (Randomized Fill + 1-1 Density Exchange)
// ============================================================================
struct SolveOutput {
    std::vector<uint8_t> best_x;
    int64_t best_profit = 0;
    int64_t best_weight = 0;
    double best_time_sec = 0.0;
    double elapsed_sec = 0.0;
    int64_t moves = 0;
    double cpt_ub = -1.0;
    int n_fixed_0 = 0;
    int n_fixed_1 = 0;
    bool cpp_proved_opt = false;
    std::vector<int8_t> fixed_vec;
};

static SolveOutput run_greedy_ratio(const QKPInstance& I, double time_limit, uint64_t seed) {
    auto t0 = Clock::now();
    std::mt19937_64 rng(seed);
    std::vector<uint64_t> zob(I.n);
    for (int i = 0; i < I.n; ++i) zob[i] = rng();
    std::vector<int8_t> nofix(I.n, -1);

    SolveOutput out;
    out.best_x.assign(I.n, 0);
    out.fixed_vec = nofix;
    QKPState st;
    st.init(I, zob);

    int iter = 0;
    while (true) {
        double el = std::chrono::duration<double>(Clock::now() - t0).count();
        if (iter > 0 && el >= time_limit) break;

        st.init(I, zob);
        // Classic Hammer-Rader / GHS fill: start from either deterministic or random seed item
        if (iter > 0) {
            std::uniform_int_distribution<int> pick(0, I.n - 1);
            int s0 = pick(rng);
            if (I.w[s0] <= I.cap) st.add_item(s0, zob);
        }
        double noise = (iter == 0) ? 0.0 : (0.15 + 0.45 * static_cast<double>(iter % 5) / 4.0);
        st.greedy_fill(zob, nofix, &rng, noise);
        out.moves += I.n;

        if (st.profit > out.best_profit) {
            out.best_profit = st.profit;
            out.best_weight = st.weight;
            out.best_x = st.x;
            out.best_time_sec = std::chrono::duration<double>(Clock::now() - t0).count();
        }
        iter++;
    }
    out.elapsed_sec = std::chrono::duration<double>(Clock::now() - t0).count();
    return out;
}

// ============================================================================
// Baseline 2: Tabu-1Flip (Single-item Add/Drop Tabu Search)
// ============================================================================
static SolveOutput run_tabu_1flip(const QKPInstance& I, double time_limit, uint64_t seed) {
    auto t0 = Clock::now();
    std::mt19937_64 rng(seed);
    std::vector<uint64_t> zob(I.n);
    for (int i = 0; i < I.n; ++i) zob[i] = rng();
    std::vector<int8_t> nofix(I.n, -1);

    SolveOutput out;
    out.best_x.assign(I.n, 0);
    out.fixed_vec = nofix;
    QKPState st;
    st.init(I, zob);
    st.greedy_fill(zob, nofix, &rng, 0.0);
    out.best_profit = st.profit;
    out.best_weight = st.weight;
    out.best_x = st.x;

    int n = I.n;
    std::vector<int64_t> tabu_until(n, 0);
    int64_t step = 0;
    int64_t no_imp = 0;

    while (true) {
        if ((step & 63) == 0) {
            double el = std::chrono::duration<double>(Clock::now() - t0).count();
            if (el >= time_limit) break;
        }
        step++;

        int best_item = -1;
        int64_t best_delta = std::numeric_limits<int64_t>::min();
        bool best_is_add = false;
        int64_t rem = I.cap - st.weight;

        for (int i = 0; i < n; ++i) {
            bool is_add = (st.x[i] == 0);
            if (is_add && I.w[i] > rem) continue;
            int64_t delta = is_add ? st.q[i] : -st.q[i];
            bool is_tabu = (tabu_until[i] > step);
            if (is_tabu && st.profit + delta <= out.best_profit) continue;
            if (delta > best_delta) {
                best_delta = delta;
                best_item = i;
                best_is_add = is_add;
            }
        }
        if (best_item < 0) {
            // Restart from randomized greedy
            st.init(I, zob);
            st.greedy_fill(zob, nofix, &rng, 0.35);
            tabu_until.assign(n, 0);
            no_imp = 0;
            continue;
        }

        if (best_is_add) st.add_item(best_item, zob);
        else st.drop_item(best_item, zob);
        out.moves++;

        int tenure = 7 + static_cast<int>(rng() % std::max(5, n / 12));
        tabu_until[best_item] = step + tenure;

        if (st.profit > out.best_profit) {
            out.best_profit = st.profit;
            out.best_weight = st.weight;
            out.best_x = st.x;
            out.best_time_sec = std::chrono::duration<double>(Clock::now() - t0).count();
            no_imp = 0;
        } else {
            no_imp++;
            if (no_imp >= 4 * n) {
                st.init(I, zob);
                st.greedy_fill(zob, nofix, &rng, 0.40);
                no_imp = 0;
            }
        }
    }
    out.elapsed_sec = std::chrono::duration<double>(Clock::now() - t0).count();
    return out;
}

// ============================================================================
// Core O(1)-Gain Local Descent: (1,0) + (1,1) + Focused (2,1) & (1,2) Moves
// ============================================================================
static int64_t local_descent_qkp(
    QKPState& st,
    const std::vector<uint64_t>& zob,
    const std::vector<int8_t>& fixed,
    bool enable_21_12
) {
    const QKPInstance& I = *st.I;
    int n = I.n;
    int64_t moves = 0;

    while (true) {
        // 1. Exact O(1) Add (1,0)
        int best_add = -1;
        int64_t best_add_g = 0;
        int64_t rem = I.cap - st.weight;
        for (int k = 0; k < n; ++k) {
            if (!st.x[k] && fixed[k] != 0 && I.w[k] <= rem && st.q[k] > best_add_g) {
                best_add_g = st.q[k];
                best_add = k;
            }
        }
        if (best_add >= 0) {
            st.add_item(best_add, zob);
            moves++;
            continue;
        }

        // 2. Exact O(1) Swap (1,1): drop i in S, add k not in S
        int best_i = -1, best_k = -1;
        int64_t best_swap_g = 0;
        for (int i = 0; i < n; ++i) {
            if (!st.x[i] || fixed[i] == 1) continue;
            int64_t cap_after_drop = rem + I.w[i];
            int64_t qi = st.q[i];
            const int64_t* row_i = &I.quad[static_cast<size_t>(i) * n];
            for (int k = 0; k < n; ++k) {
                if (st.x[k] || fixed[k] == 0) continue;
                if (I.w[k] > cap_after_drop) continue;
                int64_t g = st.q[k] - qi - row_i[k];
                if (g > best_swap_g) {
                    best_swap_g = g;
                    best_i = i;
                    best_k = k;
                }
            }
        }
        if (best_swap_g > 0) {
            st.drop_item(best_i, zob);
            st.add_item(best_k, zob);
            moves++;
            continue;
        }

        if (!enable_21_12) break;

        // 3. Focused O(1) (2,1) & (1,2) Exchanges on top candidate lists
        constexpr int K_IN = 22;
        constexpr int K_OUT = 22;
        std::vector<std::pair<double, int>> in_cands, out_cands;
        in_cands.reserve(n);
        out_cands.reserve(n);
        for (int i = 0; i < n; ++i) {
            double r = static_cast<double>(st.q[i]) / static_cast<double>(I.w[i]);
            if (st.x[i] && fixed[i] != 1) in_cands.push_back({r, i});
            else if (!st.x[i] && fixed[i] != 0) out_cands.push_back({r, i});
        }
        int nin = std::min(K_IN, static_cast<int>(in_cands.size()));
        int nout = std::min(K_OUT, static_cast<int>(out_cands.size()));
        if (nin > 0) {
            std::partial_sort(in_cands.begin(), in_cands.begin() + nin, in_cands.end(),
                              [](const auto& a, const auto& b) { return a.first < b.first; });
        }
        if (nout > 0) {
            std::partial_sort(out_cands.begin(), out_cands.begin() + nout, out_cands.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
        }

        // 3a. (2,1): drop i1, i2 in S, add k not in S
        int b21_i1 = -1, b21_i2 = -1, b21_k = -1;
        int64_t b21_g = 0;
        for (int a = 0; a < nin; ++a) {
            int i1 = in_cands[a].second;
            int64_t wi1 = I.w[i1], qi1 = st.q[i1];
            const int64_t* r1 = &I.quad[static_cast<size_t>(i1) * n];
            for (int b = a + 1; b < nin; ++b) {
                int i2 = in_cands[b].second;
                int64_t avail = rem + wi1 + I.w[i2];
                int64_t base_drop = -qi1 - st.q[i2] + r1[i2];
                const int64_t* r2 = &I.quad[static_cast<size_t>(i2) * n];
                for (int c = 0; c < nout; ++c) {
                    int k = out_cands[c].second;
                    if (I.w[k] > avail) continue;
                    int64_t g = st.q[k] + base_drop - r1[k] - r2[k];
                    if (g > b21_g) {
                        b21_g = g;
                        b21_i1 = i1;
                        b21_i2 = i2;
                        b21_k = k;
                    }
                }
            }
        }
        if (b21_g > 0) {
            st.drop_item(b21_i1, zob);
            st.drop_item(b21_i2, zob);
            st.add_item(b21_k, zob);
            moves++;
            continue;
        }

        // 3b. (1,2): drop i in S, add k1, k2 not in S
        int b12_i = -1, b12_k1 = -1, b12_k2 = -1;
        int64_t b12_g = 0;
        for (int a = 0; a < nout; ++a) {
            int k1 = out_cands[a].second;
            int64_t wk1 = I.w[k1], qk1 = st.q[k1];
            const int64_t* rk1 = &I.quad[static_cast<size_t>(k1) * n];
            for (int b = a + 1; b < nout; ++b) {
                int k2 = out_cands[b].second;
                int64_t need = wk1 + I.w[k2];
                int64_t base_add = qk1 + st.q[k2] + rk1[k2];
                const int64_t* rk2 = &I.quad[static_cast<size_t>(k2) * n];
                for (int c = 0; c < nin; ++c) {
                    int i = in_cands[c].second;
                    if (need > rem + I.w[i]) continue;
                    int64_t g = base_add - st.q[i] - rk1[i] - rk2[i];
                    if (g > b12_g) {
                        b12_g = g;
                        b12_i = i;
                        b12_k1 = k1;
                        b12_k2 = k2;
                    }
                }
            }
        }
        if (b12_g > 0) {
            st.drop_item(b12_i, zob);
            st.add_item(b12_k1, zob);
            st.add_item(b12_k2, zob);
            moves++;
            continue;
        }

        break;
    }
    return moves;
}

// ============================================================================
// Breakout Adaptive Perturbation (Directed Tabu + Randomized Density Jump)
// ============================================================================
static void breakout_perturb(
    QKPState& st,
    const std::vector<uint64_t>& zob,
    const std::vector<int8_t>& fixed,
    std::vector<int64_t>& tabu_iter,
    int64_t& iter_cnt,
    int jump_L,
    bool directed,
    std::mt19937_64& rng
) {
    const QKPInstance& I = *st.I;
    int n = I.n;
    std::vector<int> in_free, out_free;
    in_free.reserve(n);
    out_free.reserve(n);
    for (int i = 0; i < n; ++i) {
        if (st.x[i] && fixed[i] != 1) in_free.push_back(i);
        else if (!st.x[i] && fixed[i] != 0) out_free.push_back(i);
    }
    if (in_free.empty() || out_free.empty()) return;

    int steps = std::min(jump_L, static_cast<int>(in_free.size()));
    for (int s = 0; s < steps; ++s) {
        iter_cnt++;
        if (directed) {
            // Pick best non-tabu swap (or least-loss drop)
            int bi = -1, bk = -1;
            int64_t bg = std::numeric_limits<int64_t>::min();
            int64_t rem = I.cap - st.weight;
            for (int i = 0; i < n; ++i) {
                if (!st.x[i] || fixed[i] == 1) continue;
                bool ti = (tabu_iter[i] > iter_cnt);
                int64_t cap_after = rem + I.w[i];
                const int64_t* ri = &I.quad[static_cast<size_t>(i) * n];
                for (int k = 0; k < n; ++k) {
                    if (st.x[k] || fixed[k] == 0) continue;
                    if (I.w[k] > cap_after) continue;
                    if (ti && tabu_iter[k] > iter_cnt) continue;
                    int64_t g = st.q[k] - st.q[i] - ri[k];
                    if (g > bg) {
                        bg = g;
                        bi = i;
                        bk = k;
                    }
                }
            }
            if (bi >= 0) {
                st.drop_item(bi, zob);
                st.add_item(bk, zob);
                int ten = 6 + static_cast<int>(rng() % 8);
                tabu_iter[bi] = iter_cnt + ten;
                tabu_iter[bk] = iter_cnt + ten;
                continue;
            }
        }
        // Randomized drop from free items currently in S
        std::vector<int> cur_in;
        for (int i = 0; i < n; ++i) if (st.x[i] && fixed[i] != 1) cur_in.push_back(i);
        if (cur_in.empty()) break;
        int d = cur_in[rng() % cur_in.size()];
        st.drop_item(d, zob);
        tabu_iter[d] = iter_cnt + 5 + static_cast<int>(rng() % 6);
    }
    st.greedy_fill(zob, fixed, &rng, directed ? 0.08 : 0.28);
}

// ============================================================================
// Memetic Path-Relinking Crossover between Two Elite Solutions (A -> B)
// ============================================================================
static std::vector<uint8_t> path_relink_crossover(
    const QKPInstance& I,
    const std::vector<uint8_t>& A,
    const std::vector<uint8_t>& B,
    const std::vector<uint64_t>& zob,
    const std::vector<int8_t>& fixed,
    std::mt19937_64& rng
) {
    int n = I.n;
    QKPState st;
    st.init(I, zob);
    st.reset_from(A, zob);

    std::vector<int> to_drop, to_add;
    for (int i = 0; i < n; ++i) {
        if (A[i] && !B[i] && fixed[i] != 1) to_drop.push_back(i);
        else if (!A[i] && B[i] && fixed[i] != 0) to_add.push_back(i);
    }
    int total_diff = static_cast<int>(to_drop.size() + to_add.size());
    if (total_diff < 3) return A;

    int64_t best_mid_profit = -1;
    std::vector<uint8_t> best_mid = A;
    int step_idx = 0;
    int min_step = std::max(1, total_diff / 5);
    int max_step = std::max(min_step + 1, total_diff - min_step);

    while (!to_drop.empty() || !to_add.empty()) {
        step_idx++;
        int64_t rem = I.cap - st.weight;
        // Prefer adding the best capacity-feasible item from to_add
        int best_pos = -1;
        double best_sc = -1e18;
        for (size_t idx = 0; idx < to_add.size(); ++idx) {
            int k = to_add[idx];
            if (I.w[k] <= rem) {
                double sc = static_cast<double>(st.q[k]) / static_cast<double>(I.w[k]);
                if (sc > best_sc) {
                    best_sc = sc;
                    best_pos = static_cast<int>(idx);
                }
            }
        }
        if (best_pos >= 0) {
            int k = to_add[best_pos];
            st.add_item(k, zob);
            to_add.erase(to_add.begin() + best_pos);
        } else if (!to_drop.empty()) {
            // Drop least-efficient item in to_drop to free capacity
            int d_pos = 0;
            double worst_sc = 1e18;
            for (size_t idx = 0; idx < to_drop.size(); ++idx) {
                int i = to_drop[idx];
                double sc = static_cast<double>(st.q[i]) / static_cast<double>(I.w[i]);
                if (sc < worst_sc) {
                    worst_sc = sc;
                    d_pos = static_cast<int>(idx);
                }
            }
            int i = to_drop[d_pos];
            st.drop_item(i, zob);
            to_drop.erase(to_drop.begin() + d_pos);
        } else {
            break;
        }

        if (step_idx >= min_step && step_idx <= max_step) {
            // Evaluate greedily completed candidate without disturbing trajectory
            QKPState probe = st;
            probe.greedy_fill(zob, fixed, &rng, 0.0);
            if (probe.profit > best_mid_profit) {
                best_mid_profit = probe.profit;
                best_mid = probe.x;
            }
        }
    }
    return best_mid;
}

// ============================================================================
// Baseline 3 (BLS-NoPR) & Full Engine (BW-QKP-PRISM)
// ============================================================================
struct EliteSol {
    std::vector<uint8_t> x;
    int64_t profit = 0;
    uint64_t hash = 0;
};

static int hamming_dist(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    int d = 0;
    for (size_t i = 0; i < a.size(); ++i) d += (a[i] != b[i]);
    return d;
}

static SolveOutput run_bls_or_prism(
    const QKPInstance& I,
    double time_limit,
    uint64_t seed,
    int threads,
    bool enable_prism // true = CPT Dual Fixing + (2,1)/(1,2) + Memetic Path-Relinking; false = BLS-NoPR
) {
    auto t0 = Clock::now();
    int n = I.n;
    std::mt19937_64 master_rng(seed);
    std::vector<uint64_t> zob(n);
    for (int i = 0; i < n; ++i) zob[i] = master_rng();

    std::vector<int8_t> fixed_vec(n, -1);
    SolveOutput out;
    out.best_x.assign(n, 0);
    out.fixed_vec = fixed_vec;

    // 1. Warm start via quick deterministic + randomized greedy + descent to establish strong initial LB
    {
        QKPState init_st;
        init_st.init(I, zob);
        init_st.greedy_fill(zob, fixed_vec, nullptr, 0.0);
        out.moves += local_descent_qkp(init_st, zob, fixed_vec, enable_prism);
        out.best_profit = init_st.profit;
        out.best_weight = init_st.weight;
        out.best_x = init_st.x;
        out.best_time_sec = std::chrono::duration<double>(Clock::now() - t0).count();
    }

    // 2. If PRISM: run Exact CPT Upper-Plane Lagrangian Dual + Reduced-Cost Variable Fixing!
    if (enable_prism) {
        double cpt_budget = std::min(0.22 * time_limit, 0.90);
        int max_it = (n <= 100) ? 220 : (n <= 200 ? 180 : 140);
        CPTResult cpt = run_cpt_dual_and_fix(I, out.best_profit, max_it, cpt_budget, threads);
        out.cpt_ub = cpt.best_ub;
        out.n_fixed_0 = cpt.n_fixed_0;
        out.n_fixed_1 = cpt.n_fixed_1;
        out.fixed_vec = cpt.fixed;
        fixed_vec = cpt.fixed;
        out.cpp_proved_opt = cpt.proved_opt;

        if (out.cpp_proved_opt) {
            out.elapsed_sec = std::chrono::duration<double>(Clock::now() - t0).count();
            return out;
        }
        // Build a feasible seed honoring all proved fixed variables
        QKPState fix_st;
        fix_st.init(I, zob);
        for (int i = 0; i < n; ++i) {
            if (fixed_vec[i] == 1 && fix_st.weight + I.w[i] <= I.cap) fix_st.add_item(i, zob);
        }
        fix_st.greedy_fill(zob, fixed_vec, nullptr, 0.0);
        out.moves += local_descent_qkp(fix_st, zob, fixed_vec, true);
        if (fix_st.profit > out.best_profit) {
            out.best_profit = fix_st.profit;
            out.best_weight = fix_st.weight;
            out.best_x = fix_st.x;
            out.best_time_sec = std::chrono::duration<double>(Clock::now() - t0).count();
            if (out.cpt_ub > 0.0 && std::floor(out.cpt_ub + 1e-7) <= static_cast<double>(out.best_profit)) {
                out.cpp_proved_opt = true;
                out.elapsed_sec = std::chrono::duration<double>(Clock::now() - t0).count();
                return out;
            }
        }
    }

    int n_threads = std::max(1, threads);
#ifndef _OPENMP
    n_threads = 1;
#endif

    // Shared global best & elite pool across OpenMP islands
    std::atomic<int64_t> global_best_profit(out.best_profit);
    std::atomic<bool> stop_opt(false);
    std::vector<uint8_t> global_best_x = out.best_x;
    int64_t global_best_w = out.best_weight;
    double global_best_t = out.best_time_sec;
    std::vector<EliteSol> global_pool;
    {
        uint64_t h0 = 0;
        for (int i = 0; i < n; ++i) if (out.best_x[i]) h0 ^= zob[i];
        global_pool.push_back({out.best_x, out.best_profit, h0});
    }
    int64_t total_moves = out.moves;

    double search_deadline = enable_prism ? (0.90 * time_limit) : time_limit;

    #pragma omp parallel num_threads(n_threads)
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        std::mt19937_64 rng(seed ^ (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(tid + 1)));
        std::vector<int64_t> tabu_iter(n, 0);
        int64_t iter_cnt = 0;
        int64_t local_moves = 0;

        QKPState st;
        st.init(I, zob);
        if (tid == 0) {
            st.reset_from(out.best_x, zob);
        } else {
            for (int i = 0; i < n; ++i) {
                if (fixed_vec[i] == 1 && st.weight + I.w[i] <= I.cap) st.add_item(i, zob);
            }
            st.greedy_fill(zob, fixed_vec, &rng, 0.25 + 0.08 * (tid % 4));
            local_moves += local_descent_qkp(st, zob, fixed_vec, enable_prism);
        }

        std::unordered_set<uint64_t> visited;
        visited.reserve(4096);
        int L_min = std::max(2, n / 40);
        int L_max = std::max(6, n / 8);
        int jump_L = L_min;
        int stag = 0;
        int64_t island_best = st.profit;
        int bls_cycles = 0;

        while (!stop_opt.load(std::memory_order_relaxed)) {
            double el = std::chrono::duration<double>(Clock::now() - t0).count();
            if (el >= search_deadline) break;

            local_moves += local_descent_qkp(st, zob, fixed_vec, enable_prism);
            bls_cycles++;

            if (st.profit > island_best) {
                island_best = st.profit;
                jump_L = L_min;
                stag = 0;
            } else {
                stag++;
            }

            if (st.profit > global_best_profit.load(std::memory_order_relaxed)) {
                #pragma omp critical
                {
                    if (st.profit > global_best_profit.load(std::memory_order_relaxed)) {
                        global_best_profit.store(st.profit, std::memory_order_relaxed);
                        global_best_x = st.x;
                        global_best_w = st.weight;
                        global_best_t = std::chrono::duration<double>(Clock::now() - t0).count();
                        if (enable_prism && out.cpt_ub > 0.0 &&
                            std::floor(out.cpt_ub + 1e-7) <= static_cast<double>(st.profit)) {
                            stop_opt.store(true, std::memory_order_relaxed);
                        }
                    }
                }
            }

            if (enable_prism) {
                // Update Hamming-diverse elite pool
                if (st.profit >= global_best_profit.load(std::memory_order_relaxed) * 98 / 100) {
                    #pragma omp critical
                    {
                        bool dup = false;
                        for (const auto& e : global_pool) {
                            if (e.hash == st.hash || hamming_dist(e.x, st.x) < 4) {
                                dup = true;
                                break;
                            }
                        }
                        if (!dup) {
                            if (global_pool.size() < 16) {
                                global_pool.push_back({st.x, st.profit, st.hash});
                            } else {
                                auto worst_it = std::min_element(global_pool.begin(), global_pool.end(),
                                    [](const EliteSol& a, const EliteSol& b) { return a.profit < b.profit; });
                                if (st.profit > worst_it->profit) {
                                    *worst_it = {st.x, st.profit, st.hash};
                                }
                            }
                        }
                    }
                }

                // Memetic Path-Relinking Crossover every 6 BLS cycles when pool has >= 2 elites
                if ((bls_cycles % 6) == 0) {
                    std::vector<uint8_t> pA, pB;
                    bool have_pair = false;
                    #pragma omp critical
                    {
                        if (global_pool.size() >= 2) {
                            size_t ia = rng() % global_pool.size();
                            size_t ib = rng() % global_pool.size();
                            if (ia == ib) ib = (ia + 1) % global_pool.size();
                            pA = global_pool[ia].x;
                            pB = global_pool[ib].x;
                            have_pair = true;
                        }
                    }
                    if (have_pair) {
                        std::vector<uint8_t> child = path_relink_crossover(I, pA, pB, zob, fixed_vec, rng);
                        st.reset_from(child, zob);
                        local_moves += local_descent_qkp(st, zob, fixed_vec, true);
                        if (st.profit > global_best_profit.load(std::memory_order_relaxed)) {
                            #pragma omp critical
                            {
                                if (st.profit > global_best_profit.load(std::memory_order_relaxed)) {
                                    global_best_profit.store(st.profit, std::memory_order_relaxed);
                                    global_best_x = st.x;
                                    global_best_w = st.weight;
                                    global_best_t = std::chrono::duration<double>(Clock::now() - t0).count();
                                    if (out.cpt_ub > 0.0 &&
                                        std::floor(out.cpt_ub + 1e-7) <= static_cast<double>(st.profit)) {
                                        stop_opt.store(true, std::memory_order_relaxed);
                                    }
                                }
                            }
                        }
                        continue;
                    }
                }
            }

            // Adaptive Breakout Perturbation
            bool seen = (visited.find(st.hash) != visited.end());
            visited.insert(st.hash);
            if (seen) {
                jump_L = std::min(L_max, jump_L + 1);
            } else if (stag > 15) {
                jump_L = std::min(L_max, jump_L + 2);
                stag = 0;
            } else {
                jump_L = std::max(L_min, jump_L - 1);
            }

            // Periodic anchor reset to global best on heavy stagnation
            if (bls_cycles % 25 == 0) {
                std::vector<uint8_t> gx;
                #pragma omp critical
                { gx = global_best_x; }
                st.reset_from(gx, zob);
            }

            bool directed = ((rng() % 100) < 65);
            breakout_perturb(st, zob, fixed_vec, tabu_iter, iter_cnt, jump_L, directed, rng);
        }

        #pragma omp atomic
        total_moves += local_moves;
    }

    out.best_profit = global_best_profit.load();
    out.best_x = global_best_x;
    out.best_weight = global_best_w;
    out.best_time_sec = global_best_t;
    out.moves = total_moves;

    // Final CPT pass strictly INSIDE remaining time_limit budget (exact equal-time parity!)
    if (enable_prism && !stop_opt.load()) {
        double el_now = std::chrono::duration<double>(Clock::now() - t0).count();
        double rem_budget = time_limit - el_now;
        if (rem_budget >= 0.02) {
            CPTResult cpt2 = run_cpt_dual_and_fix(I, out.best_profit, 60, rem_budget, threads);
            if (cpt2.best_ub < out.cpt_ub || out.cpt_ub < 0.0) out.cpt_ub = cpt2.best_ub;
            if (cpt2.n_fixed_0 + cpt2.n_fixed_1 > out.n_fixed_0 + out.n_fixed_1) {
                out.n_fixed_0 = cpt2.n_fixed_0;
                out.n_fixed_1 = cpt2.n_fixed_1;
                out.fixed_vec = cpt2.fixed;
            }
            if (cpt2.proved_opt || (out.cpt_ub > 0.0 && std::floor(out.cpt_ub + 1e-7) <= static_cast<double>(out.best_profit))) {
                out.cpp_proved_opt = true;
            }
        }
    } else if (stop_opt.load()) {
        out.cpp_proved_opt = true;
    }

    out.elapsed_sec = std::chrono::duration<double>(Clock::now() - t0).count();
    return out;
}

// ============================================================================
// Built-In Deterministic Self-Test (exact brute force vs PRISM & CPT dual)
// ============================================================================
static int run_self_test() {
    QKPInstance I;
    I.ref = "SELF_TEST_12";
    I.n = 12;
    I.lin = {15, 22, 9, 31, 12, 18, 25, 7, 19, 14, 28, 11};
    I.w = {12, 19, 8, 25, 11, 14, 21, 7, 16, 13, 22, 10};
    I.cap = 65;
    I.quad.assign(144, 0);
    std::mt19937_64 rng(12345);
    for (int i = 0; i < I.n; ++i) {
        for (int j = i + 1; j < I.n; ++j) {
            int64_t v = static_cast<int64_t>(rng() % 45);
            I.quad[i * I.n + j] = v;
            I.quad[j * I.n + i] = v;
        }
    }
    // Exact brute-force over all 2^12 = 4096 subsets
    int64_t opt_z = -1;
    std::vector<uint8_t> cand(I.n, 0);
    for (int mask = 0; mask < (1 << I.n); ++mask) {
        for (int i = 0; i < I.n; ++i) cand[i] = static_cast<uint8_t>((mask >> i) & 1);
        int64_t w = 0;
        int64_t z = eval_exact_profit(I, cand, w);
        if (w <= I.cap && z > opt_z) opt_z = z;
    }

    SolveOutput res = run_bls_or_prism(I, 0.15, 42, 1, true);
    int64_t chk_w = 0;
    int64_t chk_z = eval_exact_profit(I, res.best_x, chk_w);
    if (chk_w > I.cap || chk_z != res.best_profit || chk_z != opt_z) {
        std::cerr << "SELF-TEST FAILED: chk_z=" << chk_z << " opt_z=" << opt_z
                  << " chk_w=" << chk_w << " cap=" << I.cap << "\n";
        return 1;
    }
    if (res.cpt_ub + 1e-6 < static_cast<double>(opt_z)) {
        std::cerr << "SELF-TEST FAILED: invalid CPT UB " << res.cpt_ub << " < opt " << opt_z << "\n";
        return 1;
    }
    std::cout << "SELF-TEST PASS: n=12 exact_opt=" << opt_z
              << " prism=" << chk_z << " cpt_ub=" << std::fixed << std::setprecision(2) << res.cpt_ub
              << " fixed=" << (res.n_fixed_0 + res.n_fixed_1) << "/12\n";
    return 0;
}

int main(int argc, char** argv) {
    std::string inst_path, mode = "prism", out_path;
    double time_limit = 1.0;
    uint64_t seed = 42;
    int threads = 1;
    bool self_test = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--self-test") self_test = true;
        else if (a == "--instance" && i + 1 < argc) inst_path = argv[++i];
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--time" && i + 1 < argc) time_limit = std::stod(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
    }

    if (self_test) return run_self_test();
    if (inst_path.empty()) {
        std::cerr << "Usage: bw_qkp_prism --instance <file> --mode <greedy_ratio|tabu_1flip|bls_nopr|prism> "
                     "--time <sec> --seed <int> --threads <int> [--out <json>]\n";
        return 2;
    }

    QKPInstance I;
    if (!parse_qkp(inst_path, I)) {
        std::cerr << "Failed to parse QKP instance: " << inst_path << "\n";
        return 3;
    }

    SolveOutput res;
    if (mode == "greedy_ratio") res = run_greedy_ratio(I, time_limit, seed);
    else if (mode == "tabu_1flip") res = run_tabu_1flip(I, time_limit, seed);
    else if (mode == "bls_nopr") res = run_bls_or_prism(I, time_limit, seed, threads, false);
    else if (mode == "prism") res = run_bls_or_prism(I, time_limit, seed, threads, true);
    else {
        std::cerr << "Unknown mode: " << mode << "\n";
        return 4;
    }

    // Internal exact verification before emitting JSON
    int64_t verify_w = 0;
    int64_t verify_z = eval_exact_profit(I, res.best_x, verify_w);
    if (verify_w > I.cap || verify_z != res.best_profit) {
        std::cerr << "INTERNAL VERIFY FAILURE: w=" << verify_w << "/" << I.cap
                  << " z=" << verify_z << " vs " << res.best_profit << "\n";
        return 5;
    }

    std::ostringstream js;
    js << "{\n";
    js << "  \"ref\": \"" << I.ref << "\",\n";
    js << "  \"n\": " << I.n << ",\n";
    js << "  \"mode\": \"" << mode << "\",\n";
    js << "  \"seed\": " << seed << ",\n";
    js << "  \"threads\": " << threads << ",\n";
    js << "  \"profit\": " << res.best_profit << ",\n";
    js << "  \"weight\": " << verify_w << ",\n";
    js << "  \"capacity\": " << I.cap << ",\n";
    js << "  \"best_time_sec\": " << std::fixed << std::setprecision(5) << res.best_time_sec << ",\n";
    js << "  \"elapsed_sec\": " << std::fixed << std::setprecision(5) << res.elapsed_sec << ",\n";
    js << "  \"moves\": " << res.moves << ",\n";
    js << "  \"cpt_ub\": " << std::fixed << std::setprecision(4) << res.cpt_ub << ",\n";
    js << "  \"n_fixed_0\": " << res.n_fixed_0 << ",\n";
    js << "  \"n_fixed_1\": " << res.n_fixed_1 << ",\n";
    js << "  \"cpp_proved_opt\": " << (res.cpp_proved_opt ? "true" : "false") << ",\n";
    js << "  \"x\": [";
    for (int i = 0; i < I.n; ++i) {
        if (i) js << ",";
        js << static_cast<int>(res.best_x[i]);
    }
    js << "],\n";
    js << "  \"fixed\": [";
    for (int i = 0; i < I.n; ++i) {
        if (i) js << ",";
        js << static_cast<int>(res.fixed_vec[i]);
    }
    js << "]\n}\n";

    if (!out_path.empty()) {
        std::ofstream of(out_path);
        of << js.str();
    } else {
        std::cout << js.str();
    }
    return 0;
}
