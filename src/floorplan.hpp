#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace chiplet {

enum class Mode { Thermal, IrDrop };

struct FloorplanConfig {
    Mode mode = Mode::Thermal;
    int nx = 512;
    int ny = 512;
    double contrast = 87.0;  // k_Si / k_TIM conductivity contrast (~130 / 1.5)
};

struct CsrSystem {
    int n = 0;
    int nnz = 0;
    int nx = 0;
    int ny = 0;
    bool is_grid = false;
    Mode mode = Mode::Thermal;

    std::vector<int> row_ptr;
    std::vector<int> col_ind;
    std::vector<double> values;
    std::vector<double> rhs;

    // Physics audit metadata for Kirchhoff / thermal energy conservation checks
    std::vector<double> diag_sink;   // g_robin or g_bump conductance to ambient / VDD
    std::vector<double> src_power;   // injected power [W] or load current [A] per cell
    double ambient_ref = 45.0;       // T_amb [C] for thermal, 0.0 for voltage droop [V]
    double total_source = 0.0;       // total W or total A
    double vdd = 0.85;               // nominal VDD [V] for IR-drop reporting
};

struct DieBlock {
    const char* name;
    double x0_mm, y0_mm, x1_mm, y1_mm;
    double power_w_mm2;
    double k_wm_k;
    double h_tsv_w_m2k;
};

// Realistic 12mm x 12mm 2.5D Chiplet Package (2 Compute Dies + 2 HBM3 Stacks + Hotspot Macros)
inline void eval_cell_physics(
    double x_mm, double y_mm, const FloorplanConfig& cfg,
    double& k_out, double& q_flux_w_m2, double& h_eff_w_m2k,
    double& r_sheet_ohm, double& j_load_a_m2, bool& has_bump_zone)
{
    const double k_si = 130.0;
    const double k_tim = k_si / std::max(1.0, cfg.contrast);

    // Default interposer / underfill trench
    k_out = k_tim;
    q_flux_w_m2 = 0.02e6;  // 0.02 W/mm^2 passive background
    h_eff_w_m2k = 3500.0;
    r_sheet_ohm = 0.45;
    j_load_a_m2 = 0.01e6;
    has_bump_zone = false;

    auto inside = [&](double x0, double y0, double x1, double y1) {
        return x_mm >= x0 && x_mm <= x1 && y_mm >= y0 && y_mm <= y1;
    };

    // Compute Die 0 (left) and Compute Die 1 (right) separated by a 1.6mm TIM trench
    if (inside(1.0, 2.2, 5.2, 9.8)) {
        k_out = k_si;
        q_flux_w_m2 = 0.65e6;  // 0.65 W/mm^2 logic base
        h_eff_w_m2k = 18000.0;
        r_sheet_ohm = 0.08;
        j_load_a_m2 = 0.75e6;
        has_bump_zone = true;
        // High-utilization tensor/ALU hotspots
        if (inside(1.6, 5.8, 3.2, 7.6)) {
            q_flux_w_m2 = 2.80e6;
            j_load_a_m2 = 3.20e6;
        } else if (inside(3.6, 3.0, 4.9, 4.6)) {
            q_flux_w_m2 = 2.15e6;
            j_load_a_m2 = 2.40e6;
        }
    } else if (inside(6.8, 2.2, 11.0, 9.8)) {
        k_out = k_si;
        q_flux_w_m2 = 0.68e6;
        h_eff_w_m2k = 18000.0;
        r_sheet_ohm = 0.08;
        j_load_a_m2 = 0.78e6;
        has_bump_zone = true;
        // Concentrated vector/cache hotspot near inter-die bridge
        if (inside(7.1, 4.4, 8.7, 6.6)) {
            q_flux_w_m2 = 3.20e6;
            j_load_a_m2 = 3.70e6;
        } else if (inside(9.1, 7.2, 10.6, 9.1)) {
            q_flux_w_m2 = 1.95e6;
            j_load_a_m2 = 2.20e6;
        }
    } else if (inside(1.4, 0.5, 10.6, 1.7) || inside(1.4, 10.3, 10.6, 11.5)) {
        // HBM3 memory stacks at top and bottom of interposer
        k_out = 48.0;
        q_flux_w_m2 = 0.22e6;
        h_eff_w_m2k = 11000.0;
        r_sheet_ohm = 0.14;
        j_load_a_m2 = 0.28e6;
        has_bump_zone = true;
    }
}

// Assemble a guaranteed-SPD 5-point FVM CSR matrix (row indices sorted ascending).
inline CsrSystem build_chiplet_system(const FloorplanConfig& cfg) {
    CsrSystem sys;
    const int nx = cfg.nx;
    const int ny = cfg.ny;
    const int n = nx * ny;
    sys.n = n;
    sys.nx = nx;
    sys.ny = ny;
    sys.is_grid = true;
    sys.mode = cfg.mode;
    sys.ambient_ref = (cfg.mode == Mode::Thermal) ? 45.0 : 0.0;
    sys.vdd = 0.85;

    const double domain_m = 12.0e-3;  // 12 mm
    const double dx = domain_m / nx;
    const double dy = domain_m / ny;
    const double area = dx * dy;
    const double die_thick_m = 0.35e-3;  // 350 um silicon/interposer effective thickness

    std::vector<double> cell_g_lat(n, 0.0);
    sys.diag_sink.assign(n, 0.0);
    sys.src_power.assign(n, 0.0);
    sys.rhs.assign(n, 0.0);

    // Bump grid pitch in IR-drop mode (~every 16 cells at 512 -> scales cleanly with nx)
    const int bump_pitch = std::max(8, nx / 32);
    const double r_bump_ohm = 0.12;  // single C4 bump + TSV via resistance

    for (int j = 0; j < ny; ++j) {
        const double y_mm = (j + 0.5) * (12.0 / ny);
        for (int i = 0; i < nx; ++i) {
            const double x_mm = (i + 0.5) * (12.0 / nx);
            const int idx = j * nx + i;
            double k = 0.0, q_flux = 0.0, h_eff = 0.0, r_sq = 0.0, j_load = 0.0;
            bool bump_zone = false;
            eval_cell_physics(x_mm, y_mm, cfg, k, q_flux, h_eff, r_sq, j_load, bump_zone);

            if (cfg.mode == Mode::Thermal) {
                cell_g_lat[idx] = k * die_thick_m;  // lateral thermal conductance factor [W/K]
                const double g_vert = h_eff * area; // Robin heat transfer to cold plate [W/K]
                const double power_w = q_flux * area;
                sys.diag_sink[idx] = g_vert;
                sys.src_power[idx] = power_w;
                sys.rhs[idx] = power_w + g_vert * sys.ambient_ref;
                sys.total_source += power_w;
            } else {
                cell_g_lat[idx] = 1.0 / r_sq;  // sheet conductance [S]
                const bool is_bump = (bump_zone && (i % bump_pitch == bump_pitch / 2) &&
                                      (j % bump_pitch == bump_pitch / 2)) ||
                                     (i == 0 && j == 0);
                // Mild substrate leakage conductance keeps system nonsingular even away from bumps
                const double g_bump = is_bump ? (1.0 / r_bump_ohm) : 1e-6;
                const double current_a = j_load * area;
                sys.diag_sink[idx] = g_bump;
                sys.src_power[idx] = current_a;
                sys.rhs[idx] = current_a;
                sys.total_source += current_a;
            }
        }
    }

    // Build CSR with strictly ascending column order per row: (south, west, diag, east, north)
    sys.row_ptr.resize(n + 1, 0);
    std::vector<int> row_nnz(n, 0);
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            int cnt = 1;
            if (j > 0) ++cnt;
            if (i > 0) ++cnt;
            if (i + 1 < nx) ++cnt;
            if (j + 1 < ny) ++cnt;
            row_nnz[j * nx + i] = cnt;
        }
    }
    for (int idx = 0; idx < n; ++idx) {
        sys.row_ptr[idx + 1] = sys.row_ptr[idx] + row_nnz[idx];
    }
    sys.nnz = sys.row_ptr[n];
    sys.col_ind.resize(sys.nnz);
    sys.values.resize(sys.nnz);

    auto harmonic = [](double a, double b) -> double {
        return (a + b > 0.0) ? (2.0 * a * b) / (a + b) : 0.0;
    };

    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const int idx = j * nx + i;
            int p = sys.row_ptr[idx];
            double diag = sys.diag_sink[idx];

            double gs = 0.0, gw = 0.0, ge = 0.0, gn = 0.0;
            if (j > 0) gs = harmonic(cell_g_lat[idx], cell_g_lat[idx - nx]);
            if (i > 0) gw = harmonic(cell_g_lat[idx], cell_g_lat[idx - 1]);
            if (i + 1 < nx) ge = harmonic(cell_g_lat[idx], cell_g_lat[idx + 1]);
            if (j + 1 < ny) gn = harmonic(cell_g_lat[idx], cell_g_lat[idx + nx]);

            diag += gs + gw + ge + gn;

            if (j > 0) {
                sys.col_ind[p] = idx - nx;
                sys.values[p++] = -gs;
            }
            if (i > 0) {
                sys.col_ind[p] = idx - 1;
                sys.values[p++] = -gw;
            }
            sys.col_ind[p] = idx;
            sys.values[p++] = diag;
            if (i + 1 < nx) {
                sys.col_ind[p] = idx + 1;
                sys.values[p++] = -ge;
            }
            if (j + 1 < ny) {
                sys.col_ind[p] = idx + nx;
                sys.values[p++] = -gn;
            }
        }
    }
    return sys;
}

// Export sparse matrix A in standard Matrix Market (.mtx) coordinate format
inline void export_mtx(const CsrSystem& sys, const std::string& path) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("cannot open mtx for write: " + path);
    out << "%%MatrixMarket matrix coordinate real symmetric\n";
    out << "% chiplet-signoff-cuda grid=" << sys.nx << "x" << sys.ny << "\n";
    long long sym_nnz = 0;
    for (int r = 0; r < sys.n; ++r) {
        for (int p = sys.row_ptr[r]; p < sys.row_ptr[r + 1]; ++p) {
            if (sys.col_ind[p] <= r) ++sym_nnz;
        }
    }
    out << sys.n << " " << sys.n << " " << sym_nnz << "\n";
    out << std::setprecision(16);
    for (int r = 0; r < sys.n; ++r) {
        for (int p = sys.row_ptr[r]; p < sys.row_ptr[r + 1]; ++p) {
            int c = sys.col_ind[p];
            if (c <= r) out << (r + 1) << " " << (c + 1) << " " << sys.values[p] << "\n";
        }
    }
}

// Load arbitrary general or symmetric Matrix Market (.mtx) matrix into sorted CSR
inline CsrSystem load_mtx(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open mtx: " + path);
    std::string header;
    if (!std::getline(in, header)) throw std::runtime_error("empty mtx file");
    const bool is_sym = (header.find("symmetric") != std::string::npos);

    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line[0] != '%') break;
    }
    int rows = 0, cols = 0;
    long long entries = 0;
    {
        std::istringstream iss(line);
        if (!(iss >> rows >> cols >> entries) || rows != cols || rows <= 0) {
            throw std::runtime_error("invalid mtx header dimensions");
        }
    }

    struct Triplet { int r, c; double v; };
    std::vector<Triplet> tris;
    tris.reserve(static_cast<size_t>(entries) * (is_sym ? 2 : 1));
    int r = 0, c = 0;
    double v = 0.0;
    while (in >> r >> c >> v) {
        --r; --c;
        if (r < 0 || r >= rows || c < 0 || c >= cols) continue;
        tris.push_back({r, c, v});
        if (is_sym && r != c) tris.push_back({c, r, v});
    }
    std::sort(tris.begin(), tris.end(), [](const Triplet& a, const Triplet& b) {
        return (a.r != b.r) ? (a.r < b.r) : (a.c < b.c);
    });

    CsrSystem sys;
    sys.n = rows;
    sys.is_grid = false;
    sys.row_ptr.assign(rows + 1, 0);
    for (const auto& t : tris) sys.row_ptr[t.r + 1]++;
    for (int i = 0; i < rows; ++i) sys.row_ptr[i + 1] += sys.row_ptr[i];
    sys.nnz = sys.row_ptr[rows];
    sys.col_ind.resize(sys.nnz);
    sys.values.resize(sys.nnz);
    for (int i = 0; i < sys.nnz; ++i) {
        sys.col_ind[i] = tris[i].c;
        sys.values[i] = tris[i].v;
    }
    // Synthetic deterministic RHS b = A * ones for arbitrary external .mtx checks
    sys.rhs.assign(rows, 0.0);
    for (int row = 0; row < rows; ++row) {
        double s = 0.0;
        for (int p = sys.row_ptr[row]; p < sys.row_ptr[row + 1]; ++p) s += sys.values[p];
        sys.rhs[row] = s;
    }
    return sys;
}

struct PhysicsAudit {
    double rel_residual = 0.0;
    double balance_rel_err = 0.0;
    double min_val = 0.0;
    double max_val = 0.0;
    double sum_x = 0.0;
};

inline PhysicsAudit audit_solution(const CsrSystem& sys, const std::vector<double>& x) {
    PhysicsAudit a;
    double rr2 = 0.0, bb2 = 0.0, extracted = 0.0;
    a.min_val = x.empty() ? 0.0 : x[0];
    a.max_val = a.min_val;
    for (int r = 0; r < sys.n; ++r) {
        double ax = 0.0;
        for (int p = sys.row_ptr[r]; p < sys.row_ptr[r + 1]; ++p) {
            ax += sys.values[p] * x[sys.col_ind[p]];
        }
        double d = sys.rhs[r] - ax;
        rr2 += d * d;
        bb2 += sys.rhs[r] * sys.rhs[r];
        a.sum_x += x[r];
        a.min_val = std::min(a.min_val, x[r]);
        a.max_val = std::max(a.max_val, x[r]);
        if (!sys.diag_sink.empty()) {
            extracted += sys.diag_sink[r] * (x[r] - sys.ambient_ref);
        }
    }
    a.rel_residual = (bb2 > 0.0) ? std::sqrt(rr2 / bb2) : std::sqrt(rr2);
    if (sys.total_source > 0.0) {
        a.balance_rel_err = std::abs(extracted - sys.total_source) / sys.total_source;
    }
    return a;
}

}  // namespace chiplet
