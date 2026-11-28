#include "floorplan.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <omp.h>
#include <string>
#include <vector>

namespace chiplet {

struct SolveStats {
    std::string method;
    int iters = 0;
    int outer_iters = 1;
    double elapsed_ms = 0.0;
    double spmv_gbs = 0.0;
    PhysicsAudit audit;
    bool converged = false;
};

static inline double dot_omp(int n, const double* a, const double* b) {
    double s = 0.0;
#pragma omp parallel for reduction(+ : s) schedule(static)
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

static inline void spmv_omp(const CsrSystem& sys, const double* x, double* y) {
    const int n = sys.n;
    const int* rp = sys.row_ptr.data();
    const int* ci = sys.col_ind.data();
    const double* val = sys.values.data();
#pragma omp parallel for schedule(static)
    for (int r = 0; r < n; ++r) {
        double sum = 0.0;
        const int p0 = rp[r], p1 = rp[r + 1];
        for (int p = p0; p < p1; ++p) sum += val[p] * x[ci[p]];
        y[r] = sum;
    }
}

// Symmetric Red-Black Gauss-Seidel preconditioner: Red(init=0) -> Black -> Red
// Equivalent to symmetric M_RB * D^-1 * M_BR, strictly SPD for 5-point mesh CSR.
static inline void rbgs_sym_precond_omp(
    const CsrSystem& sys, const double* inv_diag, const double* r, double* z)
{
    const int nx = sys.nx;
    const int ny = sys.ny;
    const int* rp = sys.row_ptr.data();
    const int* ci = sys.col_ind.data();
    const double* val = sys.values.data();

    // Sweep 1 (Red from z=0 -> neighbors are 0, so z_R = inv_diag * r)
#pragma omp parallel for schedule(static)
    for (int j = 0; j < ny; ++j) {
        for (int i = (j & 1); i < nx; i += 2) {
            const int idx = j * nx + i;
            z[idx] = inv_diag[idx] * r[idx];
        }
    }

    // Sweep 2 (Black reads updated Red neighbors)
#pragma omp parallel for schedule(static)
    for (int j = 0; j < ny; ++j) {
        for (int i = 1 - (j & 1); i < nx; i += 2) {
            const int idx = j * nx + i;
            double off = 0.0;
            for (int p = rp[idx]; p < rp[idx + 1]; ++p) {
                int c = ci[p];
                if (c != idx) off += val[p] * z[c];
            }
            z[idx] = inv_diag[idx] * (r[idx] - off);
        }
    }

    // Sweep 3 (Red backward symmetric pass reads updated Black neighbors)
#pragma omp parallel for schedule(static)
    for (int j = 0; j < ny; ++j) {
        for (int i = (j & 1); i < nx; i += 2) {
            const int idx = j * nx + i;
            double off = 0.0;
            for (int p = rp[idx]; p < rp[idx + 1]; ++p) {
                int c = ci[p];
                if (c != idx) off += val[p] * z[c];
            }
            z[idx] = inv_diag[idx] * (r[idx] - off);
        }
    }
}

SolveStats solve_cpu_pcg(
    const CsrSystem& sys, std::vector<double>& x,
    bool use_rbgs, double tol = 1e-10, int max_iters = 5000)
{
    const int n = sys.n;
    x.assign(n, sys.ambient_ref);
    std::vector<double> inv_diag(n, 1.0);
    for (int r = 0; r < n; ++r) {
        for (int p = sys.row_ptr[r]; p < sys.row_ptr[r + 1]; ++p) {
            if (sys.col_ind[p] == r) {
                inv_diag[r] = 1.0 / sys.values[p];
                break;
            }
        }
    }

    std::vector<double> r(n), z(n), p(n), ap(n);
    auto t0 = std::chrono::steady_clock::now();

    spmv_omp(sys, x.data(), ap.data());
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) r[i] = sys.rhs[i] - ap[i];

    const double bb = dot_omp(n, sys.rhs.data(), sys.rhs.data());
    const double target_r2 = (bb > 0.0 ? bb : 1.0) * tol * tol;

    if (use_rbgs && sys.is_grid) {
        rbgs_sym_precond_omp(sys, inv_diag.data(), r.data(), z.data());
    } else {
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) z[i] = inv_diag[i] * r[i];
    }
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) p[i] = z[i];

    double rz = dot_omp(n, r.data(), z.data());
    int it = 0;
    bool conv = false;
    for (; it < max_iters; ++it) {
        double rr = dot_omp(n, r.data(), r.data());
        if (rr <= target_r2) {
            conv = true;
            break;
        }
        spmv_omp(sys, p.data(), ap.data());
        double pap = dot_omp(n, p.data(), ap.data());
        if (pap <= 0.0) break;
        double alpha = rz / pap;

#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        if (use_rbgs && sys.is_grid) {
            rbgs_sym_precond_omp(sys, inv_diag.data(), r.data(), z.data());
        } else {
#pragma omp parallel for schedule(static)
            for (int i = 0; i < n; ++i) z[i] = inv_diag[i] * r[i];
        }
        double rz_next = dot_omp(n, r.data(), z.data());
        double beta = rz_next / rz;
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) p[i] = z[i] + beta * p[i];
        rz = rz_next;
    }

    auto t1 = std::chrono::steady_clock::now();
    SolveStats st;
    st.method = (use_rbgs && sys.is_grid) ? "cpu_omp_rbgs_pcg" : "cpu_omp_jacobi_pcg";
    st.iters = it;
    st.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    st.converged = conv;
    st.audit = audit_solution(sys, x);
    // Rough CSR SpMV DRAM volume per iter: nnz*(8B val + 4B col) + n*(4B row + 2*8B vec)
    const double bytes_per_iter = static_cast<double>(sys.nnz) * 12.0 + static_cast<double>(sys.n) * 20.0;
    if (st.elapsed_ms > 0.0) {
        st.spmv_gbs = (bytes_per_iter * std::max(1, it)) / (st.elapsed_ms * 1e6);
    }
    return st;
}

static void write_field_csv(const CsrSystem& sys, const std::vector<double>& x, const std::string& path) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("cannot write field csv: " + path);
    out << "i,j,x_mm,y_mm,val\n";
    // Downsample to at most 128x128 for compact repo artifact rendering
    const int step = std::max(1, sys.nx / 128);
    for (int j = 0; j < sys.ny; j += step) {
        for (int i = 0; i < sys.nx; i += step) {
            const int idx = j * sys.nx + i;
            out << i << "," << j << "," << ((i + 0.5) * 12.0 / sys.nx) << ","
                << ((j + 0.5) * 12.0 / sys.ny) << "," << x[idx] << "\n";
        }
    }
}

static int run_tests() {
    std::printf("=== Running chiplet-signoff-cuda CPU & physics tests ===\n");
    for (Mode m : {Mode::Thermal, Mode::IrDrop}) {
        FloorplanConfig cfg{m, 64, 64, 87.0};
        CsrSystem sys = build_chiplet_system(cfg);
        std::vector<double> x_jac, x_rbgs;
        SolveStats sj = solve_cpu_pcg(sys, x_jac, false, 1e-11, 5000);
        SolveStats sr = solve_cpu_pcg(sys, x_rbgs, true, 1e-11, 5000);
        double max_diff = 0.0;
        for (int i = 0; i < sys.n; ++i) {
            max_diff = std::max(max_diff, std::abs(x_jac[i] - x_rbgs[i]));
        }
        std::printf("[%s 64x64] jacobi iters=%d rel=%.2e bal=%.2e | rbgs iters=%d rel=%.2e bal=%.2e | max_diff=%.2e\n",
                    m == Mode::Thermal ? "thermal" : "ir_drop",
                    sj.iters, sj.audit.rel_residual, sj.audit.balance_rel_err,
                    sr.iters, sr.audit.rel_residual, sr.audit.balance_rel_err, max_diff);
        if (!sj.converged || !sr.converged || sj.audit.balance_rel_err > 1e-9 ||
            sr.audit.balance_rel_err > 1e-9 || max_diff > 1e-8) {
            std::fprintf(stderr, "FAILED physics or convergence invariant\n");
            return 1;
        }
    }
    // Matrix Market round-trip test
    {
        FloorplanConfig cfg{Mode::Thermal, 32, 32, 87.0};
        CsrSystem sys = build_chiplet_system(cfg);
        const std::string tmp = "_test_chiplet.mtx";
        export_mtx(sys, tmp);
        CsrSystem loaded = load_mtx(tmp);
        std::remove(tmp.c_str());
        std::vector<double> x_mtx;
        SolveStats sm = solve_cpu_pcg(loaded, x_mtx, false, 1e-11, 5000);
        double max_err_ones = 0.0;
        for (double v : x_mtx) max_err_ones = std::max(max_err_ones, std::abs(v - 1.0));
        std::printf("[mtx round-trip 32x32] n=%d nnz=%d iters=%d max_err_vs_ones=%.2e\n",
                    loaded.n, loaded.nnz, sm.iters, max_err_ones);
        if (loaded.n != sys.n || loaded.nnz != sys.nnz || max_err_ones > 1e-8) {
            std::fprintf(stderr, "FAILED Matrix Market round-trip test\n");
            return 1;
        }
    }
    std::printf("ALL CPU & PHYSICS TESTS PASSED\n");
    return 0;
}

}  // namespace chiplet

int main(int argc, char** argv) {
    using namespace chiplet;
    FloorplanConfig cfg;
    int threads = omp_get_max_threads();
    bool do_test = false;
    std::string export_field_path;
    std::string export_mtx_path;
    std::string load_mtx_path;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--test") do_test = true;
        else if (arg == "--mode" && i + 1 < argc) {
            std::string v = argv[++i];
            cfg.mode = (v == "ir_drop" || v == "irdrop") ? Mode::IrDrop : Mode::Thermal;
        } else if (arg == "--grid" && i + 1 < argc) {
            cfg.nx = cfg.ny = std::atoi(argv[++i]);
        } else if (arg == "--contrast" && i + 1 < argc) {
            cfg.contrast = std::atof(argv[++i]);
        } else if (arg == "--threads" && i + 1 < argc) {
            threads = std::atoi(argv[++i]);
        } else if (arg == "--export-field" && i + 1 < argc) {
            export_field_path = argv[++i];
        } else if (arg == "--export-mtx" && i + 1 < argc) {
            export_mtx_path = argv[++i];
        } else if (arg == "--mtx" && i + 1 < argc) {
            load_mtx_path = argv[++i];
        }
    }

    omp_set_num_threads(threads);
    if (do_test) return run_tests();

    CsrSystem sys = load_mtx_path.empty() ? build_chiplet_system(cfg) : load_mtx(load_mtx_path);
    if (!export_mtx_path.empty()) {
        export_mtx(sys, export_mtx_path);
        std::printf("exported mtx: %s (n=%d, nnz=%d)\n", export_mtx_path.c_str(), sys.n, sys.nnz);
    }

    std::vector<double> x_jac, x_rbgs;
    SolveStats sj = solve_cpu_pcg(sys, x_jac, false, 1e-10, 8000);
    std::printf("%-18s | n=%d nnz=%d threads=%d | iters=%4d | %8.2f ms | rel=%.2e | bal=%.2e | min=%.4f max=%.4f\n",
                sj.method.c_str(), sys.n, sys.nnz, threads, sj.iters, sj.elapsed_ms,
                sj.audit.rel_residual, sj.audit.balance_rel_err, sj.audit.min_val, sj.audit.max_val);

    if (sys.is_grid) {
        SolveStats sr = solve_cpu_pcg(sys, x_rbgs, true, 1e-10, 8000);
        double max_diff = 0.0;
        for (int i = 0; i < sys.n; ++i) max_diff = std::max(max_diff, std::abs(x_jac[i] - x_rbgs[i]));
        std::printf("%-18s | n=%d nnz=%d threads=%d | iters=%4d | %8.2f ms | rel=%.2e | bal=%.2e | max_diff=%.2e\n",
                    sr.method.c_str(), sys.n, sys.nnz, threads, sr.iters, sr.elapsed_ms,
                    sr.audit.rel_residual, sr.audit.balance_rel_err, max_diff);
        if (!export_field_path.empty()) write_field_csv(sys, x_rbgs, export_field_path);
    } else if (!export_field_path.empty()) {
        std::fprintf(stderr, "note: --export-field ignored for external .mtx\n");
    }
    return 0;
}
