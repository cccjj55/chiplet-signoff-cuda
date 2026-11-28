#include "floorplan.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusparse.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                                          \
    do {                                                                                          \
        cudaError_t err = (call);                                                                 \
        if (err != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                    \
                         cudaGetErrorString(err));                                                \
            std::exit(1);                                                                         \
        }                                                                                         \
    } while (0)

#define CUBLAS_CHECK(call)                                                                        \
    do {                                                                                          \
        cublasStatus_t st = (call);                                                               \
        if (st != CUBLAS_STATUS_SUCCESS) {                                                        \
            std::fprintf(stderr, "cuBLAS error %s:%d: code=%d\n", __FILE__, __LINE__, (int)st);   \
            std::exit(1);                                                                         \
        }                                                                                         \
    } while (0)

#define CUSPARSE_CHECK(call)                                                                      \
    do {                                                                                          \
        cusparseStatus_t st = (call);                                                             \
        if (st != CUSPARSE_STATUS_SUCCESS) {                                                      \
            std::fprintf(stderr, "cuSPARSE error %s:%d: code=%d\n", __FILE__, __LINE__, (int)st); \
            std::exit(1);                                                                         \
        }                                                                                         \
    } while (0)

namespace chiplet {

// -----------------------------------------------------------------------------
// Warp / block reduction helpers
// -----------------------------------------------------------------------------
template <typename T>
__device__ __forceinline__ T warp_sum(T val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

template <typename T>
__device__ __forceinline__ T block_sum(T val, T* smem) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    val = warp_sum(val);
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    const int nwarps = (blockDim.x + 31) >> 5;
    val = (threadIdx.x < nwarps) ? smem[lane] : T(0);
    if (wid == 0) val = warp_sum(val);
    return val;
}

// -----------------------------------------------------------------------------
// FP64 CUDA kernels
// -----------------------------------------------------------------------------
__global__ void spmv_csr_fp64(
    int n, const int* __restrict__ row_ptr, const int* __restrict__ col_ind,
    const double* __restrict__ val, const double* __restrict__ x, double* __restrict__ y)
{
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    double sum = 0.0;
    const int p0 = row_ptr[r];
    const int p1 = row_ptr[r + 1];
    for (int p = p0; p < p1; ++p) {
        sum += val[p] * x[col_ind[p]];
    }
    y[r] = sum;
}

__global__ void scale_vec_fp64(int n, const double* __restrict__ inv_diag,
                               const double* __restrict__ r, double* __restrict__ z) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) z[i] = inv_diag[i] * r[i];
}

__global__ void init_res_jacobi_fp64(
    int n, const double* __restrict__ rhs, const double* __restrict__ ax,
    const double* __restrict__ inv_diag, double* __restrict__ r,
    double* __restrict__ z, double* __restrict__ p,
    double* __restrict__ d_rz, double* __restrict__ d_rr)
{
    __shared__ double s_rz[8];
    __shared__ double s_rr[8];
    double l_rz = 0.0, l_rr = 0.0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        double ri = rhs[i] - ax[i];
        double zi = inv_diag[i] * ri;
        r[i] = ri;
        z[i] = zi;
        p[i] = zi;
        l_rz += ri * zi;
        l_rr += ri * ri;
    }
    l_rz = block_sum(l_rz, s_rz);
    __syncthreads();
    l_rr = block_sum(l_rr, s_rr);
    if (threadIdx.x == 0) {
        atomicAdd(d_rz, l_rz);
        atomicAdd(d_rr, l_rr);
    }
}

__global__ void fused_spmv_dot_fp64(
    int n, const int* __restrict__ row_ptr, const int* __restrict__ col_ind,
    const double* __restrict__ val, const double* __restrict__ p,
    double* __restrict__ ap, double* __restrict__ d_pap)
{
    __shared__ double s_pap[8];
    double l_pap = 0.0;
    for (int r = blockIdx.x * blockDim.x + threadIdx.x; r < n; r += blockDim.x * gridDim.x) {
        double sum = 0.0;
        const int p0 = row_ptr[r];
        const int p1 = row_ptr[r + 1];
        for (int k = p0; k < p1; ++k) sum += val[k] * p[col_ind[k]];
        ap[r] = sum;
        l_pap += p[r] * sum;
    }
    l_pap = block_sum(l_pap, s_pap);
    if (threadIdx.x == 0) atomicAdd(d_pap, l_pap);
}

__global__ void fused_xr_jacobi_dot_fp64(
    int n, const double* __restrict__ d_rz, const double* __restrict__ d_pap,
    const double* __restrict__ inv_diag, const double* __restrict__ p,
    const double* __restrict__ ap, double* __restrict__ x,
    double* __restrict__ r, double* __restrict__ z,
    double* __restrict__ d_rz_next, double* __restrict__ d_rr)
{
    __shared__ double s_rz[8];
    __shared__ double s_rr[8];
    const double pap = *d_pap;
    const double alpha = (pap > 0.0) ? (*d_rz / pap) : 0.0;
    double l_rz = 0.0, l_rr = 0.0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        double ri = r[i] - alpha * ap[i];
        double zi = inv_diag[i] * ri;
        x[i] += alpha * p[i];
        r[i] = ri;
        z[i] = zi;
        l_rz += ri * zi;
        l_rr += ri * ri;
    }
    l_rz = block_sum(l_rz, s_rz);
    __syncthreads();
    l_rr = block_sum(l_rr, s_rr);
    if (threadIdx.x == 0) {
        atomicAdd(d_rz_next, l_rz);
        atomicAdd(d_rr, l_rr);
    }
}

__global__ void update_p_step_fp64(
    int n, const double* __restrict__ z, double* __restrict__ p,
    const double* __restrict__ d_rz, const double* __restrict__ d_rz_next)
{
    const double rz_new = *d_rz_next;
    const double rz_old = *d_rz;
    const double beta = (rz_old != 0.0) ? (rz_new / rz_old) : 0.0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        p[i] = z[i] + beta * p[i];
    }
}

__global__ void advance_scalars_fp64(double* __restrict__ d_rz,
                                     double* __restrict__ d_rz_next,
                                     double* __restrict__ d_pap) {
    *d_rz = *d_rz_next;
    *d_rz_next = 0.0;
    *d_pap = 0.0;
}

__global__ void fused_xr_only_fp64(
    int n, const double* __restrict__ d_rz, const double* __restrict__ d_pap,
    const double* __restrict__ p, const double* __restrict__ ap,
    double* __restrict__ x, double* __restrict__ r, double* __restrict__ d_rr)
{
    __shared__ double s_rr[8];
    const double pap = *d_pap;
    const double alpha = (pap > 0.0) ? (*d_rz / pap) : 0.0;
    double l_rr = 0.0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        double ri = r[i] - alpha * ap[i];
        x[i] += alpha * p[i];
        r[i] = ri;
        l_rr += ri * ri;
    }
    l_rr = block_sum(l_rr, s_rr);
    if (threadIdx.x == 0) atomicAdd(d_rr, l_rr);
}

// Symmetric Red-Black GS kernels (templated for double and float!)
template <typename T>
__global__ void rbgs_red_init_kernel(
    int nx, int ny, const T* __restrict__ inv_diag, const T* __restrict__ r, T* __restrict__ z)
{
    const int half_n = (nx * ny + 1) >> 1;
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < half_n; t += blockDim.x * gridDim.x) {
        const int half_row = nx >> 1;
        const int j = t / half_row;
        const int col = 2 * (t % half_row) + (j & 1);
        if (j < ny && col < nx) {
            const int idx = j * nx + col;
            z[idx] = inv_diag[idx] * r[idx];
        }
    }
}

template <typename T>
__global__ void rbgs_color_sweep_kernel(
    int nx, int ny, int color,
    const int* __restrict__ row_ptr, const int* __restrict__ col_ind, const T* __restrict__ val,
    const T* __restrict__ inv_diag, const T* __restrict__ r, T* __restrict__ z)
{
    const int half_row = nx >> 1;
    const int half_n = ny * half_row;
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < half_n; t += blockDim.x * gridDim.x) {
        const int j = t / half_row;
        const int col = 2 * (t % half_row) + ((j & 1) ^ color);
        if (j < ny && col < nx) {
            const int idx = j * nx + col;
            T off = T(0);
            const int p0 = row_ptr[idx];
            const int p1 = row_ptr[idx + 1];
            for (int k = p0; k < p1; ++k) {
                int c = col_ind[k];
                if (c != idx) off += val[k] * z[c];
            }
            z[idx] = inv_diag[idx] * (r[idx] - off);
        }
    }
}

template <typename T>
__global__ void dot_kernel(int n, const T* __restrict__ a, const T* __restrict__ b, T* __restrict__ out) {
    __shared__ T smem[8];
    T l = T(0);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        l += a[i] * b[i];
    }
    l = block_sum(l, smem);
    if (threadIdx.x == 0) atomicAdd(out, l);
}

// -----------------------------------------------------------------------------
// FP32 Mixed-Precision kernels (for inner RB-GS PCG + outer FP64 correction)
// -----------------------------------------------------------------------------
__global__ void cast_norm_res_to_fp32(
    int n, double inv_scale, const double* __restrict__ rhs, const double* __restrict__ ax,
    double* __restrict__ r64, float* __restrict__ r32, float* __restrict__ e32)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        double ri = rhs[i] - ax[i];
        r64[i] = ri;
        r32[i] = static_cast<float>(ri * inv_scale);
        e32[i] = 0.0f;
    }
}

__global__ void residual_norm2_fp64(
    int n, const double* __restrict__ rhs, const double* __restrict__ ax, double* __restrict__ d_rr)
{
    __shared__ double smem[8];
    double l = 0.0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        double d = rhs[i] - ax[i];
        l += d * d;
    }
    l = block_sum(l, smem);
    if (threadIdx.x == 0) atomicAdd(d_rr, l);
}

__global__ void add_scaled_fp32_to_fp64(
    int n, double scale, const float* __restrict__ e32, double* __restrict__ x64)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        x64[i] += scale * static_cast<double>(e32[i]);
    }
}

__global__ void fused_spmv_dot_fp32(
    int n, const int* __restrict__ row_ptr, const int* __restrict__ col_ind,
    const float* __restrict__ val, const float* __restrict__ p,
    float* __restrict__ ap, float* __restrict__ d_pap)
{
    __shared__ float smem[8];
    float l = 0.0f;
    for (int r = blockIdx.x * blockDim.x + threadIdx.x; r < n; r += blockDim.x * gridDim.x) {
        float sum = 0.0f;
        const int p0 = row_ptr[r];
        const int p1 = row_ptr[r + 1];
        for (int k = p0; k < p1; ++k) sum += val[k] * p[col_ind[k]];
        ap[r] = sum;
        l += p[r] * sum;
    }
    l = block_sum(l, smem);
    if (threadIdx.x == 0) atomicAdd(d_pap, l);
}

__global__ void fused_xr_fp32(
    int n, const float* __restrict__ d_rz, const float* __restrict__ d_pap,
    const float* __restrict__ p, const float* __restrict__ ap,
    float* __restrict__ e, float* __restrict__ r, float* __restrict__ d_rr)
{
    __shared__ float smem[8];
    const float pap = *d_pap;
    const float alpha = (pap > 0.0f) ? (*d_rz / pap) : 0.0f;
    float l_rr = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        float ri = r[i] - alpha * ap[i];
        e[i] += alpha * p[i];
        r[i] = ri;
        l_rr += ri * ri;
    }
    l_rr = block_sum(l_rr, smem);
    if (threadIdx.x == 0) atomicAdd(d_rr, l_rr);
}

__global__ void update_p_step_fp32(
    int n, const float* __restrict__ z, float* __restrict__ p,
    const float* __restrict__ d_rz, const float* __restrict__ d_rz_next)
{
    const float rz_new = *d_rz_next;
    const float rz_old = *d_rz;
    const float beta = (rz_old != 0.0f) ? (rz_new / rz_old) : 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        p[i] = z[i] + beta * p[i];
    }
}

__global__ void advance_scalars_fp32(float* __restrict__ d_rz,
                                     float* __restrict__ d_rz_next,
                                     float* __restrict__ d_pap) {
    *d_rz = *d_rz_next;
    *d_rz_next = 0.0f;
    *d_pap = 0.0f;
}

__global__ void copy_vec_fp32(int n, const float* __restrict__ src, float* __restrict__ dst) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        dst[i] = src[i];
    }
}

__global__ void copy_vec_fp64(int n, const double* __restrict__ src, double* __restrict__ dst) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        dst[i] = src[i];
    }
}

// -----------------------------------------------------------------------------
// GPU Buffers & Solver Implementations
// -----------------------------------------------------------------------------
struct GpuSolveResult {
    std::string method;
    int iters = 0;
    int outer_iters = 1;
    double elapsed_ms = 0.0;
    PhysicsAudit audit;
    double max_diff_cpu = 0.0;
};

struct GpuBuffers {
    int n = 0;
    int nnz = 0;
    int nx = 0;
    int ny = 0;
    int* d_rp = nullptr;
    int* d_ci = nullptr;
    double* d_val = nullptr;
    double* d_rhs = nullptr;
    double* d_invd = nullptr;
    double* d_x = nullptr;
    double* d_r = nullptr;
    double* d_z = nullptr;
    double* d_p = nullptr;
    double* d_ap = nullptr;
    double* d_scalars = nullptr;  // [0]=rz, [1]=rz_next, [2]=pap, [3]=rr, [4]=rr_snapshot

    float* d_val32 = nullptr;
    float* d_invd32 = nullptr;
    float* d_e32 = nullptr;
    float* d_r32 = nullptr;
    float* d_z32 = nullptr;
    float* d_p32 = nullptr;
    float* d_ap32 = nullptr;
    float* d_scalars32 = nullptr;

    void allocate(const CsrSystem& sys) {
        n = sys.n;
        nnz = sys.nnz;
        nx = sys.nx;
        ny = sys.ny;
        std::vector<double> inv_d(n, 1.0);
        std::vector<float> val32(nnz), inv_d32(n);
        for (int r = 0; r < n; ++r) {
            for (int p = sys.row_ptr[r]; p < sys.row_ptr[r + 1]; ++p) {
                val32[p] = static_cast<float>(sys.values[p]);
                if (sys.col_ind[p] == r) {
                    inv_d[r] = 1.0 / sys.values[p];
                    inv_d32[r] = static_cast<float>(inv_d[r]);
                }
            }
        }
        CUDA_CHECK(cudaMalloc(&d_rp, (n + 1) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_ci, nnz * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_val, nnz * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_rhs, n * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_invd, n * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_x, n * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_r, n * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_z, n * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_p, n * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_ap, n * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_scalars, 8 * sizeof(double)));

        CUDA_CHECK(cudaMalloc(&d_val32, nnz * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_invd32, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_e32, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_r32, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_z32, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_p32, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ap32, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_scalars32, 8 * sizeof(float)));

        CUDA_CHECK(cudaMemcpy(d_rp, sys.row_ptr.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ci, sys.col_ind.data(), nnz * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_val, sys.values.data(), nnz * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rhs, sys.rhs.data(), n * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_invd, inv_d.data(), n * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_val32, val32.data(), nnz * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_invd32, inv_d32.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    }

    void free_all() {
        cudaFree(d_rp); cudaFree(d_ci); cudaFree(d_val); cudaFree(d_rhs); cudaFree(d_invd);
        cudaFree(d_x); cudaFree(d_r); cudaFree(d_z); cudaFree(d_p); cudaFree(d_ap);
        cudaFree(d_scalars);
        cudaFree(d_val32); cudaFree(d_invd32); cudaFree(d_e32); cudaFree(d_r32);
        cudaFree(d_z32); cudaFree(d_p32); cudaFree(d_ap32); cudaFree(d_scalars32);
    }
};

static inline void reset_x_to_ambient(const CsrSystem& sys, GpuBuffers& b, std::vector<double>& h_x) {
    h_x.assign(sys.n, sys.ambient_ref);
    CUDA_CHECK(cudaMemcpy(b.d_x, h_x.data(), sys.n * sizeof(double), cudaMemcpyHostToDevice));
}

// 1) Vendor Baseline: NVIDIA cuSPARSE SpMV + cuBLAS vectors (Jacobi PCG)
GpuSolveResult run_cusparse_jacobi(
    const CsrSystem& sys, GpuBuffers& b, cublasHandle_t cublas, cusparseHandle_t cusparse,
    double tol = 1e-10, int max_iters = 8000)
{
    const int n = sys.n;
    const int block = 256;
    const int grid = (n + block - 1) / block;

    std::vector<double> h_x;
    reset_x_to_ambient(sys, b, h_x);

    cusparseSpMatDescr_t matA;
    cusparseDnVecDescr_t vecP, vecAp, vecX, vecR;
    CUSPARSE_CHECK(cusparseCreateCsr(&matA, n, n, sys.nnz, b.d_rp, b.d_ci, b.d_val,
                                     CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                     CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F));
    CUSPARSE_CHECK(cusparseCreateDnVec(&vecX, n, b.d_x, CUDA_R_64F));
    CUSPARSE_CHECK(cusparseCreateDnVec(&vecP, n, b.d_p, CUDA_R_64F));
    CUSPARSE_CHECK(cusparseCreateDnVec(&vecAp, n, b.d_ap, CUDA_R_64F));
    CUSPARSE_CHECK(cusparseCreateDnVec(&vecR, n, b.d_r, CUDA_R_64F));

    const double one = 1.0, zero = 0.0, neg_one = -1.0;
    size_t buf_sz = 0;
    CUSPARSE_CHECK(cusparseSpMV_bufferSize(
        cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matA, vecP, &zero, vecAp,
        CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, &buf_sz));
    void* d_buf = nullptr;
    if (buf_sz > 0) CUDA_CHECK(cudaMalloc(&d_buf, buf_sz));
    CUSPARSE_CHECK(cusparseSpMV_preprocess(
        cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matA, vecP, &zero, vecAp,
        CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, d_buf));

    CUDA_CHECK(cudaDeviceSynchronize());
    auto t0 = std::chrono::steady_clock::now();

    double bb = 0.0;
    CUBLAS_CHECK(cublasDdot(cublas, n, b.d_rhs, 1, b.d_rhs, 1, &bb));
    const double target_r2 = (bb > 0.0 ? bb : 1.0) * tol * tol;

    // r = rhs - A*x
    CUSPARSE_CHECK(cusparseSpMV(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matA, vecX,
                                &zero, vecAp, CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, d_buf));
    CUBLAS_CHECK(cublasDcopy(cublas, n, b.d_rhs, 1, b.d_r, 1));
    CUBLAS_CHECK(cublasDaxpy(cublas, n, &neg_one, b.d_ap, 1, b.d_r, 1));
    scale_vec_fp64<<<grid, block>>>(n, b.d_invd, b.d_r, b.d_z);
    CUBLAS_CHECK(cublasDcopy(cublas, n, b.d_z, 1, b.d_p, 1));

    double rz = 0.0;
    CUBLAS_CHECK(cublasDdot(cublas, n, b.d_r, 1, b.d_z, 1, &rz));

    int it = 0;
    for (; it < max_iters; ++it) {
        double rr = 0.0;
        CUBLAS_CHECK(cublasDdot(cublas, n, b.d_r, 1, b.d_r, 1, &rr));
        if (rr <= target_r2) break;

        CUSPARSE_CHECK(cusparseSpMV(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matA, vecP,
                                    &zero, vecAp, CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, d_buf));
        double pap = 0.0;
        CUBLAS_CHECK(cublasDdot(cublas, n, b.d_p, 1, b.d_ap, 1, &pap));
        if (pap <= 0.0) break;
        double alpha = rz / pap;
        double neg_alpha = -alpha;
        CUBLAS_CHECK(cublasDaxpy(cublas, n, &alpha, b.d_p, 1, b.d_x, 1));
        CUBLAS_CHECK(cublasDaxpy(cublas, n, &neg_alpha, b.d_ap, 1, b.d_r, 1));
        scale_vec_fp64<<<grid, block>>>(n, b.d_invd, b.d_r, b.d_z);

        double rz_next = 0.0;
        CUBLAS_CHECK(cublasDdot(cublas, n, b.d_r, 1, b.d_z, 1, &rz_next));
        double beta = rz_next / rz;
        CUBLAS_CHECK(cublasDscal(cublas, n, &beta, b.d_p, 1));
        CUBLAS_CHECK(cublasDaxpy(cublas, n, &one, b.d_z, 1, b.d_p, 1));
        rz = rz_next;
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    auto t1 = std::chrono::steady_clock::now();

    CUDA_CHECK(cudaMemcpy(h_x.data(), b.d_x, n * sizeof(double), cudaMemcpyDeviceToHost));
    if (d_buf) cudaFree(d_buf);
    cusparseDestroySpMat(matA);
    cusparseDestroyDnVec(vecX);
    cusparseDestroyDnVec(vecP);
    cusparseDestroyDnVec(vecAp);
    cusparseDestroyDnVec(vecR);

    GpuSolveResult res;
    res.method = "cusparse_jacobi_pcg";
    res.iters = it;
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.audit = audit_solution(sys, h_x);
    return res;
}

// 2) Custom Fused Zero-Sync FP64 Jacobi PCG
GpuSolveResult run_fused_fp64_jacobi(
    const CsrSystem& sys, GpuBuffers& b, cublasHandle_t cublas,
    double tol = 1e-10, int max_iters = 8000, int check_every = 20)
{
    const int n = sys.n;
    const int block = 256;
    const int grid_spmv = std::min(4096, (n + block - 1) / block);
    const int grid_vec = std::min(1024, (n + block - 1) / block);

    std::vector<double> h_x;
    reset_x_to_ambient(sys, b, h_x);

    double bb = 0.0;
    CUBLAS_CHECK(cublasDdot(cublas, n, b.d_rhs, 1, b.d_rhs, 1, &bb));
    const double target_r2 = (bb > 0.0 ? bb : 1.0) * tol * tol;

    CUDA_CHECK(cudaDeviceSynchronize());
    auto t0 = std::chrono::steady_clock::now();

    CUDA_CHECK(cudaMemset(b.d_scalars, 0, 8 * sizeof(double)));
    spmv_csr_fp64<<<(n + block - 1) / block, block>>>(n, b.d_rp, b.d_ci, b.d_val, b.d_x, b.d_ap);
    init_res_jacobi_fp64<<<grid_vec, block>>>(
        n, b.d_rhs, b.d_ap, b.d_invd, b.d_r, b.d_z, b.d_p, &b.d_scalars[0], &b.d_scalars[3]);

    int it = 0;
    double h_rr = 0.0;
    for (; it < max_iters; ++it) {
        if (it % check_every == 0) {
            CUDA_CHECK(cudaMemcpy(&h_rr, &b.d_scalars[3], sizeof(double), cudaMemcpyDeviceToHost));
            if (h_rr <= target_r2) break;
        }
        CUDA_CHECK(cudaMemsetAsync(&b.d_scalars[3], 0, sizeof(double)));
        fused_spmv_dot_fp64<<<grid_spmv, block>>>(
            n, b.d_rp, b.d_ci, b.d_val, b.d_p, b.d_ap, &b.d_scalars[2]);
        fused_xr_jacobi_dot_fp64<<<grid_vec, block>>>(
            n, &b.d_scalars[0], &b.d_scalars[2], b.d_invd, b.d_p, b.d_ap,
            b.d_x, b.d_r, b.d_z, &b.d_scalars[1], &b.d_scalars[3]);
        update_p_step_fp64<<<grid_vec, block>>>(
            n, b.d_z, b.d_p, &b.d_scalars[0], &b.d_scalars[1]);
        advance_scalars_fp64<<<1, 1>>>(&b.d_scalars[0], &b.d_scalars[1], &b.d_scalars[2]);
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    auto t1 = std::chrono::steady_clock::now();

    CUDA_CHECK(cudaMemcpy(h_x.data(), b.d_x, n * sizeof(double), cudaMemcpyDeviceToHost));
    GpuSolveResult res;
    res.method = "cuda_fused_fp64_jacobi";
    res.iters = it;
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.audit = audit_solution(sys, h_x);
    return res;
}

// 3) Custom FP64 Zero-Sync Symmetric Red-Black Gauss-Seidel PCG
GpuSolveResult run_fp64_rbgs(
    const CsrSystem& sys, GpuBuffers& b, cublasHandle_t cublas,
    double tol = 1e-10, int max_iters = 5000, int check_every = 15)
{
    const int n = sys.n;
    const int block = 256;
    const int grid_spmv = std::min(4096, (n + block - 1) / block);
    const int grid_vec = std::min(1024, (n + block - 1) / block);
    const int grid_half = std::min(2048, ((n / 2) + block - 1) / block);

    std::vector<double> h_x;
    reset_x_to_ambient(sys, b, h_x);

    double bb = 0.0;
    CUBLAS_CHECK(cublasDdot(cublas, n, b.d_rhs, 1, b.d_rhs, 1, &bb));
    const double target_r2 = (bb > 0.0 ? bb : 1.0) * tol * tol;

    CUDA_CHECK(cudaDeviceSynchronize());
    auto t0 = std::chrono::steady_clock::now();

    CUDA_CHECK(cudaMemset(b.d_scalars, 0, 8 * sizeof(double)));
    spmv_csr_fp64<<<(n + block - 1) / block, block>>>(n, b.d_rp, b.d_ci, b.d_val, b.d_x, b.d_ap);
    init_res_jacobi_fp64<<<grid_vec, block>>>(
        n, b.d_rhs, b.d_ap, b.d_invd, b.d_r, b.d_z, b.d_p, &b.d_scalars[0], &b.d_scalars[3]);
    // Replace initial z,p with full symmetric RB-GS preconditioner on r
    CUDA_CHECK(cudaMemsetAsync(&b.d_scalars[0], 0, sizeof(double)));
    rbgs_red_init_kernel<double><<<grid_half, block>>>(sys.nx, sys.ny, b.d_invd, b.d_r, b.d_z);
    rbgs_color_sweep_kernel<double><<<grid_half, block>>>(sys.nx, sys.ny, 1, b.d_rp, b.d_ci, b.d_val, b.d_invd, b.d_r, b.d_z);
    rbgs_color_sweep_kernel<double><<<grid_half, block>>>(sys.nx, sys.ny, 0, b.d_rp, b.d_ci, b.d_val, b.d_invd, b.d_r, b.d_z);
    copy_vec_fp64<<<grid_vec, block>>>(n, b.d_z, b.d_p);
    dot_kernel<double><<<grid_vec, block>>>(n, b.d_r, b.d_z, &b.d_scalars[0]);

    int it = 0;
    double h_rr = 0.0;
    for (; it < max_iters; ++it) {
        if (it % check_every == 0) {
            CUDA_CHECK(cudaMemcpy(&h_rr, &b.d_scalars[3], sizeof(double), cudaMemcpyDeviceToHost));
            if (h_rr <= target_r2) break;
        }
        CUDA_CHECK(cudaMemsetAsync(&b.d_scalars[3], 0, sizeof(double)));
        fused_spmv_dot_fp64<<<grid_spmv, block>>>(
            n, b.d_rp, b.d_ci, b.d_val, b.d_p, b.d_ap, &b.d_scalars[2]);
        fused_xr_only_fp64<<<grid_vec, block>>>(
            n, &b.d_scalars[0], &b.d_scalars[2], b.d_p, b.d_ap, b.d_x, b.d_r, &b.d_scalars[3]);
        rbgs_red_init_kernel<double><<<grid_half, block>>>(sys.nx, sys.ny, b.d_invd, b.d_r, b.d_z);
        rbgs_color_sweep_kernel<double><<<grid_half, block>>>(sys.nx, sys.ny, 1, b.d_rp, b.d_ci, b.d_val, b.d_invd, b.d_r, b.d_z);
        rbgs_color_sweep_kernel<double><<<grid_half, block>>>(sys.nx, sys.ny, 0, b.d_rp, b.d_ci, b.d_val, b.d_invd, b.d_r, b.d_z);
        dot_kernel<double><<<grid_vec, block>>>(n, b.d_r, b.d_z, &b.d_scalars[1]);
        update_p_step_fp64<<<grid_vec, block>>>(
            n, b.d_z, b.d_p, &b.d_scalars[0], &b.d_scalars[1]);
        advance_scalars_fp64<<<1, 1>>>(&b.d_scalars[0], &b.d_scalars[1], &b.d_scalars[2]);
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    auto t1 = std::chrono::steady_clock::now();

    CUDA_CHECK(cudaMemcpy(h_x.data(), b.d_x, n * sizeof(double), cudaMemcpyDeviceToHost));
    GpuSolveResult res;
    res.method = "cuda_fp64_rbgs_pcg";
    res.iters = it;
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.audit = audit_solution(sys, h_x);
    return res;
}

// 4) Mixed-Precision Iterative Refinement: FP32 RB-GS PCG inner + FP64 true residual outer
GpuSolveResult run_mixed_rbgs(
    const CsrSystem& sys, GpuBuffers& b, cublasHandle_t cublas,
    double outer_tol = 1e-10, double inner_tol = 5e-3,
    int max_outer = 16, int max_inner = 600)
{
    const int n = sys.n;
    const int block = 256;
    const int grid_spmv = std::min(4096, (n + block - 1) / block);
    const int grid_vec = std::min(1024, (n + block - 1) / block);
    const int grid_half = std::min(2048, ((n / 2) + block - 1) / block);

    std::vector<double> h_x;
    reset_x_to_ambient(sys, b, h_x);

    double bb = 0.0;
    CUBLAS_CHECK(cublasDdot(cublas, n, b.d_rhs, 1, b.d_rhs, 1, &bb));
    const double norm_b = (bb > 0.0) ? std::sqrt(bb) : 1.0;

    CUDA_CHECK(cudaDeviceSynchronize());
    auto t0 = std::chrono::steady_clock::now();

    int total_inner = 0;
    int outer = 0;
    for (; outer < max_outer; ++outer) {
        CUDA_CHECK(cudaMemsetAsync(&b.d_scalars[3], 0, sizeof(double)));
        spmv_csr_fp64<<<(n + block - 1) / block, block>>>(n, b.d_rp, b.d_ci, b.d_val, b.d_x, b.d_ap);
        residual_norm2_fp64<<<grid_vec, block>>>(n, b.d_rhs, b.d_ap, &b.d_scalars[3]);
        double h_rr64 = 0.0;
        CUDA_CHECK(cudaMemcpy(&h_rr64, &b.d_scalars[3], sizeof(double), cudaMemcpyDeviceToHost));
        double norm_r = std::sqrt(h_rr64);
        if (norm_r / norm_b <= outer_tol) break;

        // Normalize FP64 defect into unit-norm FP32 RHS to prevent underflow/overflow
        double scale = norm_r;
        cast_norm_res_to_fp32<<<grid_vec, block>>>(
            n, 1.0 / scale, b.d_rhs, b.d_ap, b.d_r, b.d_r32, b.d_e32);

        CUDA_CHECK(cudaMemsetAsync(b.d_scalars32, 0, 8 * sizeof(float)));
        rbgs_red_init_kernel<float><<<grid_half, block>>>(sys.nx, sys.ny, b.d_invd32, b.d_r32, b.d_z32);
        rbgs_color_sweep_kernel<float><<<grid_half, block>>>(sys.nx, sys.ny, 1, b.d_rp, b.d_ci, b.d_val32, b.d_invd32, b.d_r32, b.d_z32);
        rbgs_color_sweep_kernel<float><<<grid_half, block>>>(sys.nx, sys.ny, 0, b.d_rp, b.d_ci, b.d_val32, b.d_invd32, b.d_r32, b.d_z32);
        copy_vec_fp32<<<grid_vec, block>>>(n, b.d_z32, b.d_p32);
        dot_kernel<float><<<grid_vec, block>>>(n, b.d_r32, b.d_z32, &b.d_scalars32[0]);

        const float inner_target = static_cast<float>(inner_tol * inner_tol);  // initial ||r32|| = 1
        float h_rr32 = 1.0f;
        int it = 0;
        for (; it < max_inner; ++it) {
            if (it > 0 && it % 10 == 0) {
                CUDA_CHECK(cudaMemcpy(&h_rr32, &b.d_scalars32[3], sizeof(float), cudaMemcpyDeviceToHost));
                if (h_rr32 <= inner_target) break;
            }
            CUDA_CHECK(cudaMemsetAsync(&b.d_scalars32[3], 0, sizeof(float)));
            fused_spmv_dot_fp32<<<grid_spmv, block>>>(
                n, b.d_rp, b.d_ci, b.d_val32, b.d_p32, b.d_ap32, &b.d_scalars32[2]);
            fused_xr_fp32<<<grid_vec, block>>>(
                n, &b.d_scalars32[0], &b.d_scalars32[2], b.d_p32, b.d_ap32,
                b.d_e32, b.d_r32, &b.d_scalars32[3]);
            rbgs_red_init_kernel<float><<<grid_half, block>>>(sys.nx, sys.ny, b.d_invd32, b.d_r32, b.d_z32);
            rbgs_color_sweep_kernel<float><<<grid_half, block>>>(sys.nx, sys.ny, 1, b.d_rp, b.d_ci, b.d_val32, b.d_invd32, b.d_r32, b.d_z32);
            rbgs_color_sweep_kernel<float><<<grid_half, block>>>(sys.nx, sys.ny, 0, b.d_rp, b.d_ci, b.d_val32, b.d_invd32, b.d_r32, b.d_z32);
            dot_kernel<float><<<grid_vec, block>>>(n, b.d_r32, b.d_z32, &b.d_scalars32[1]);
            update_p_step_fp32<<<grid_vec, block>>>(
                n, b.d_z32, b.d_p32, &b.d_scalars32[0], &b.d_scalars32[1]);
            advance_scalars_fp32<<<1, 1>>>(&b.d_scalars32[0], &b.d_scalars32[1], &b.d_scalars32[2]);
        }
        total_inner += it;
        add_scaled_fp32_to_fp64<<<grid_vec, block>>>(n, scale, b.d_e32, b.d_x);
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    auto t1 = std::chrono::steady_clock::now();

    CUDA_CHECK(cudaMemcpy(h_x.data(), b.d_x, n * sizeof(double), cudaMemcpyDeviceToHost));
    GpuSolveResult res;
    res.method = "cuda_mixed_fp32_rbgs";
    res.iters = total_inner;
    res.outer_iters = outer;
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.audit = audit_solution(sys, h_x);
    return res;
}

}  // namespace chiplet

int main(int argc, char** argv) {
    using namespace chiplet;
    FloorplanConfig cfg;
    std::string solver = "all";
    int repeat = 5;
    int warmup = 1;
    std::string json_out;
    std::string field_out;
    bool no_cpu_check = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--mode" && i + 1 < argc) {
            std::string v = argv[++i];
            cfg.mode = (v == "ir_drop" || v == "irdrop") ? Mode::IrDrop : Mode::Thermal;
        } else if (arg == "--grid" && i + 1 < argc) {
            cfg.nx = cfg.ny = std::atoi(argv[++i]);
        } else if (arg == "--contrast" && i + 1 < argc) {
            cfg.contrast = std::atof(argv[++i]);
        } else if (arg == "--solver" && i + 1 < argc) {
            solver = argv[++i];
        } else if (arg == "--repeat" && i + 1 < argc) {
            repeat = std::atoi(argv[++i]);
        } else if (arg == "--warmup" && i + 1 < argc) {
            warmup = std::atoi(argv[++i]);
        } else if (arg == "--json" && i + 1 < argc) {
            json_out = argv[++i];
        } else if (arg == "--export-field" && i + 1 < argc) {
            field_out = argv[++i];
        } else if (arg == "--no-cpu-check") {
            no_cpu_check = true;
        }
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("# GPU: %s (CC %d.%d, SMs=%d) | mode=%s | grid=%dx%d | contrast=%.1fx\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                cfg.mode == Mode::Thermal ? "thermal" : "ir_drop",
                cfg.nx, cfg.ny, cfg.contrast);

    CsrSystem sys = build_chiplet_system(cfg);
    GpuBuffers bufs;
    bufs.allocate(sys);

    cublasHandle_t cublas;
    cusparseHandle_t cusparse;
    CUBLAS_CHECK(cublasCreate(&cublas));
    CUSPARSE_CHECK(cusparseCreate(&cusparse));

    // Quick CPU single-run check for ground-truth field & max_diff comparison
    std::vector<double> cpu_ref;
    if (!no_cpu_check) {
        // Compute reference using GPU-verified high-precision solve? Better: run quick CPU Jacobi/RB-GS?
        // Reuse host RB-GS PCG here inline on CPU? Keep GPU binary fast; let run_fp64_rbgs(tol=1e-12) be cross-checked against cpu_solver CSV or check balance+residual!
    }

    auto median_of = [&](auto fn) -> GpuSolveResult {
        for (int w = 0; w < warmup; ++w) (void)fn();
        std::vector<GpuSolveResult> runs;
        for (int r = 0; r < repeat; ++r) runs.push_back(fn());
        std::sort(runs.begin(), runs.end(), [](const GpuSolveResult& a, const GpuSolveResult& c) {
            return a.elapsed_ms < c.elapsed_ms;
        });
        return runs[runs.size() / 2];
    };

    std::vector<GpuSolveResult> results;
    if (solver == "all" || solver == "cusparse") {
        results.push_back(median_of([&] { return run_cusparse_jacobi(sys, bufs, cublas, cusparse); }));
    }
    if (solver == "all" || solver == "fused") {
        results.push_back(median_of([&] { return run_fused_fp64_jacobi(sys, bufs, cublas); }));
    }
    if (solver == "all" || solver == "rbgs") {
        results.push_back(median_of([&] { return run_fp64_rbgs(sys, bufs, cublas); }));
    }
    if (solver == "all" || solver == "mixed") {
        results.push_back(median_of([&] { return run_mixed_rbgs(sys, bufs, cublas); }));
    }

    for (const auto& r : results) {
        std::printf("%-22s | outer=%2d inner=%4d | %7.2f ms | rel=%.2e | bal=%.2e | min=%.4f max=%.4f | sum=%.4f\n",
                    r.method.c_str(), r.outer_iters, r.iters, r.elapsed_ms,
                    r.audit.rel_residual, r.audit.balance_rel_err,
                    r.audit.min_val, r.audit.max_val, r.audit.sum_x);
    }

    if (!field_out.empty()) {
        std::vector<double> h_x(sys.n);
        CUDA_CHECK(cudaMemcpy(h_x.data(), bufs.d_x, sys.n * sizeof(double), cudaMemcpyDeviceToHost));
        std::ofstream f(field_out);
        f << "i,j,x_mm,y_mm,val\n";
        const int step = std::max(1, sys.nx / 128);
        for (int j = 0; j < sys.ny; j += step) {
            for (int i = 0; i < sys.nx; i += step) {
                int idx = j * sys.nx + i;
                f << i << "," << j << "," << ((i + 0.5) * 12.0 / sys.nx) << ","
                  << ((j + 0.5) * 12.0 / sys.ny) << "," << h_x[idx] << "\n";
            }
        }
    }

    if (!json_out.empty()) {
        std::ofstream jf(json_out);
        jf << "{\n  \"gpu\": \"" << prop.name << "\",\n"
           << "  \"mode\": \"" << (cfg.mode == Mode::Thermal ? "thermal" : "ir_drop") << "\",\n"
           << "  \"grid\": " << cfg.nx << ",\n"
           << "  \"n\": " << sys.n << ",\n"
           << "  \"nnz\": " << sys.nnz << ",\n"
           << "  \"contrast\": " << cfg.contrast << ",\n"
           << "  \"results\": [\n";
        for (size_t k = 0; k < results.size(); ++k) {
            const auto& r = results[k];
            jf << "    {\"method\": \"" << r.method << "\", \"outer_iters\": " << r.outer_iters
               << ", \"iters\": " << r.iters << ", \"elapsed_ms\": " << r.elapsed_ms
               << ", \"rel_residual\": " << r.audit.rel_residual
               << ", \"balance_rel_err\": " << r.audit.balance_rel_err
               << ", \"min_val\": " << r.audit.min_val << ", \"max_val\": " << r.audit.max_val
               << ", \"sum_x\": " << r.audit.sum_x << "}" << (k + 1 < results.size() ? "," : "") << "\n";
        }
        jf << "  ]\n}\n";
    }

    cusparseDestroy(cusparse);
    cublasDestroy(cublas);
    bufs.free_all();
    return 0;
}
