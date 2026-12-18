/*
 * cuda_kernels.cu -- CUDA-ядра двойной точности для решателя MPI+CUDA (Этап 4).
 *
 * Строгое соответствие методическим указаниям Task_GPU_2026.docx:
 *   1. Без cuBLAS / cuSPARSE (п. 1).
 *   2. Без возможностей CUDA > cc 3.5: собирается и работает как с ARCH=sm_35,
 *      так и с ARCH=sm_60 (п. 2).
 *   3. Разделяемая память (__shared__) НЕ используется вообще (п. 9):
 *      редукция реализована исключительно через регистровые варп-обмены
 *      __shfl_down_sync (доступны с cc 3.0) и 2-проходную сборку частичных
 *      сумм варпов в глобальной памяти; нет atomicAdd(double*), нет __syncthreads().
 *   4. Grid-stride 2D-циклы с ограниченной сеткой блоков (<= 64x64 блоков =
 *      <= 32768 варпов) ограничивают буфер редукции величиной < 0.8 МБ даже на
 *      сетке 12000x18000 (~13.8 ГБ, ~87% памяти Tesla P100 16 ГБ) (п. 10).
 *   5. Раздельный учёт времени каждого вычислительного ядра и всех копирований
 *      D2H/H2D через аппаратные события CUDA Event без дополнительных барьеров (п. 8).
 */
#include "cuda_kernels.h"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define BX 32
#define BY 8
#define MAX_GX 64
#define MAX_GY 64
#define REDUCE_MID 32

static void cuda_die(cudaError_t err, const char *expr, const char *file, int line, int rank)
{
    std::fprintf(stderr, "[rank %d] CUDA error %d (%s) at %s:%d in %s\n",
                 rank, (int)err, cudaGetErrorString(err), file, line, expr);
    std::fflush(stderr);
    std::exit(2);
}

#define CUDA_CHECK(call, rank) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) cuda_die(_e, #call, __FILE__, __LINE__, (rank)); \
} while (0)

#define CUDA_CHECK_LAST(rank) do { \
    cudaError_t _e = cudaGetLastError(); \
    if (_e != cudaSuccess) cuda_die(_e, "kernel launch", __FILE__, __LINE__, (rank)); \
} while (0)

/* ---------------- варп-редукция FP64 без __shared__ (совместима с cc 3.5 и cc 6.0) ---------------- */
__device__ static inline double warp_reduce_sum(double val)
{
    const unsigned int mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        int lo = __double2loint(val);
        int hi = __double2hiint(val);
        lo = __shfl_down_sync(mask, lo, offset);
        hi = __shfl_down_sync(mask, hi, offset);
        val += __hiloint2double(hi, lo);
    }
    return val;
}

__device__ static inline double warp_reduce_max(double val)
{
    const unsigned int mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        int lo = __double2loint(val);
        int hi = __double2hiint(val);
        lo = __shfl_down_sync(mask, lo, offset);
        hi = __shfl_down_sync(mask, hi, offset);
        double other = __hiloint2double(hi, lo);
        if (other > val) val = other;
    }
    return val;
}

/* ---------------- геометрия задачи на устройстве (аналог problem.h) ---------------- */
__device__ static inline double dev_overlap(double a, double b, double c, double d)
{
    double lo = a > c ? a : c;
    double hi = b < d ? b : d;
    return hi > lo ? hi - lo : 0.0;
}

__device__ static inline double dev_cell_area_in_D(double x, double y, double h1, double h2)
{
    double xl = x - 0.5 * h1, xr = x + 0.5 * h1;
    double yl = y - 0.5 * h2, yr = y + 0.5 * h2;
    double big   = dev_overlap(xl, xr, -1.0, 1.0) * dev_overlap(yl, yr, -1.0, 1.0);
    double small = dev_overlap(xl, xr,  0.0, 1.0) * dev_overlap(yl, yr,  0.0, 1.0);
    return big - small;
}

__device__ static inline double dev_v0_ext(double x, double y)
{
    return sin(x + y);
}

/* ---------------- сборка коэффициентов Q, Dg, B на GPU ---------------- */
__global__ static void k_setup_coeffs(
    double *Q, double *Dg, double *B,
    int nx, int ny, int stride,
    int i0, int j0, int M, int N,
    double A1, double B1, double A2, double B2,
    double h1, double h2, double eps, int fvar)
{
    const double hh  = h1 * h2;
    const double ih1 = 1.0 / (h1 * h1);
    const double ih2 = 1.0 / (h2 * h2);
    const int step_i = gridDim.y * blockDim.y;
    const int step_j = gridDim.x * blockDim.x;

    for (int li = 1 + blockIdx.y * blockDim.y + threadIdx.y; li <= nx; li += step_i) {
        int i = i0 + li - 1;
        double x = A1 + i * h1;
        size_t row = (size_t)li * (size_t)stride;
        for (int lj = 1 + blockIdx.x * blockDim.x + threadIdx.x; lj <= ny; lj += step_j) {
            int j = j0 + lj - 1;
            double y = A2 + j * h2;

            double S = dev_cell_area_in_D(x, y, h1, h2);
            if (S < 0.0) S = 0.0;
            if (S > hh)  S = hh;

            double q = (hh - S) / hh / (eps * eps);
            double F;
            if (fvar == 1 || S >= hh * (1.0 - 1e-12)) F = 1.0;
            else F = S / hh;

            double b = F + q * dev_v0_ext(x, y);
            if (i == 1)     b += ih1 * dev_v0_ext(A1, y);
            if (i == M - 1) b += ih1 * dev_v0_ext(B1, y);
            if (j == 1)     b += ih2 * dev_v0_ext(x, A2);
            if (j == N - 1) b += ih2 * dev_v0_ext(x, B2);

            size_t k = row + (size_t)lj;
            Q[k]  = q;
            Dg[k] = 2.0 * ih1 + 2.0 * ih2 + q;
            B[k]  = b;
        }
    }
}

/* ---------------- инициализация PCG: r=B, z=r/Dg, p=z, варп-редукция (z, r) ---------------- */
__global__ static void k_init_cg(
    const double *B, const double *Dg,
    double *r, double *z, double *p,
    double *part0,
    int nx, int ny, int stride)
{
    const int step_i = gridDim.y * blockDim.y;
    const int step_j = gridDim.x * blockDim.x;
    double v0 = 0.0;

    for (int li = 1 + blockIdx.y * blockDim.y + threadIdx.y; li <= nx; li += step_i) {
        size_t row = (size_t)li * (size_t)stride;
        for (int lj = 1 + blockIdx.x * blockDim.x + threadIdx.x; lj <= ny; lj += step_j) {
            size_t k = row + (size_t)lj;
            double rk = B[k];
            double zk = rk / Dg[k];
            r[k] = rk;
            z[k] = zk;
            p[k] = zk;
            v0 += zk * rk;
        }
    }

    v0 = warp_reduce_sum(v0);
    if (threadIdx.x == 0) {
        int gw = (blockIdx.y * gridDim.x + blockIdx.x) * BY + threadIdx.y;
        part0[gw] = v0;
    }
}

/* ---------------- ядро 1: Ap = A*p и варп-редукция (Ap, p) ---------------- */
__global__ static void k_apply_A_dot(
    const double *p, const double *Q,
    double *Ap, double *part0,
    int nx, int ny, int stride,
    double ih1, double ih2)
{
    const int step_i = gridDim.y * blockDim.y;
    const int step_j = gridDim.x * blockDim.x;
    double v0 = 0.0;

    for (int li = 1 + blockIdx.y * blockDim.y + threadIdx.y; li <= nx; li += step_i) {
        size_t row = (size_t)li * (size_t)stride;
        for (int lj = 1 + blockIdx.x * blockDim.x + threadIdx.x; lj <= ny; lj += step_j) {
            size_t k = row + (size_t)lj;
            double pk = __ldg(&p[k]);
            double a = -(__ldg(&p[k + stride]) - 2.0 * pk + __ldg(&p[k - stride])) * ih1
                       -(__ldg(&p[k + 1])      - 2.0 * pk + __ldg(&p[k - 1]))      * ih2
                       + __ldg(&Q[k]) * pk;
            Ap[k] = a;
            v0 += a * pk;
        }
    }

    v0 = warp_reduce_sum(v0);
    if (threadIdx.x == 0) {
        int gw = (blockIdx.y * gridDim.x + blockIdx.x) * BY + threadIdx.y;
        part0[gw] = v0;
    }
}

/* ---------------- ядро 2: w, r, z = r/Dg и тройная варп-редукция ---------------- */
__global__ static void k_update_wr_norms(
    double *w, double *r, double *z,
    const double *p, const double *Ap, const double *B, const double *Dg,
    double *part0, double *part1, double *part2,
    int nx, int ny, int stride, double alpha)
{
    const int step_i = gridDim.y * blockDim.y;
    const int step_j = gridDim.x * blockDim.x;
    double v0 = 0.0, v1 = 0.0, v2 = 0.0;

    for (int li = 1 + blockIdx.y * blockDim.y + threadIdx.y; li <= nx; li += step_i) {
        size_t row = (size_t)li * (size_t)stride;
        for (int lj = 1 + blockIdx.x * blockDim.x + threadIdx.x; lj <= ny; lj += step_j) {
            size_t k = row + (size_t)lj;
            double pk = __ldg(&p[k]);
            double wk = w[k] + alpha * pk;
            double rk = r[k] - alpha * __ldg(&Ap[k]);
            double zk = rk / __ldg(&Dg[k]);
            w[k] = wk;
            r[k] = rk;
            z[k] = zk;
            v0 += pk * pk;
            v1 += (__ldg(&B[k]) + rk) * wk;
            v2 += zk * rk;
        }
    }

    v0 = warp_reduce_sum(v0);
    v1 = warp_reduce_sum(v1);
    v2 = warp_reduce_sum(v2);
    if (threadIdx.x == 0) {
        int gw = (blockIdx.y * gridDim.x + blockIdx.x) * BY + threadIdx.y;
        part0[gw] = v0;
        part1[gw] = v1;
        part2[gw] = v2;
    }
}

/* ---------------- ядро 3: p = z + beta * p ---------------- */
__global__ static void k_update_p(
    double *p, const double *z,
    int nx, int ny, int stride, double beta)
{
    const int step_i = gridDim.y * blockDim.y;
    const int step_j = gridDim.x * blockDim.x;

    for (int li = 1 + blockIdx.y * blockDim.y + threadIdx.y; li <= nx; li += step_i) {
        size_t row = (size_t)li * (size_t)stride;
        for (int lj = 1 + blockIdx.x * blockDim.x + threadIdx.x; lj <= ny; lj += step_j) {
            size_t k = row + (size_t)lj;
            p[k] = z[k] + beta * p[k];
        }
    }
}

/* ---------------- ветка рестарта при нарушении монотонности J ---------------- */
__global__ static void k_rollback_w(
    double *w, const double *p,
    int nx, int ny, int stride, double alpha)
{
    const int step_i = gridDim.y * blockDim.y;
    const int step_j = gridDim.x * blockDim.x;

    for (int li = 1 + blockIdx.y * blockDim.y + threadIdx.y; li <= nx; li += step_i) {
        size_t row = (size_t)li * (size_t)stride;
        for (int lj = 1 + blockIdx.x * blockDim.x + threadIdx.x; lj <= ny; lj += step_j) {
            size_t k = row + (size_t)lj;
            w[k] -= alpha * p[k];
        }
    }
}

__global__ static void k_restart_residual(
    const double *w, const double *B, const double *Q, const double *Dg,
    double *r, double *z, double *p,
    double *part0,
    int nx, int ny, int stride,
    double ih1, double ih2)
{
    const int step_i = gridDim.y * blockDim.y;
    const int step_j = gridDim.x * blockDim.x;
    double v0 = 0.0;

    for (int li = 1 + blockIdx.y * blockDim.y + threadIdx.y; li <= nx; li += step_i) {
        size_t row = (size_t)li * (size_t)stride;
        for (int lj = 1 + blockIdx.x * blockDim.x + threadIdx.x; lj <= ny; lj += step_j) {
            size_t k = row + (size_t)lj;
            double wk = w[k];
            double aw = -(w[k + stride] - 2.0 * wk + w[k - stride]) * ih1
                        -(w[k + 1]      - 2.0 * wk + w[k - 1])      * ih2
                        + Q[k] * wk;
            double rk = B[k] - aw;
            double zk = rk / Dg[k];
            r[k] = rk;
            z[k] = zk;
            p[k] = zk;
            v0 += zk * rk;
        }
    }

    v0 = warp_reduce_sum(v0);
    if (threadIdx.x == 0) {
        int gw = (blockIdx.y * gridDim.x + blockIdx.x) * BY + threadIdx.y;
        part0[gw] = v0;
    }
}

/* ---------------- 2-проходная варп-редукция частичных сумм БЕЗ __shared__ ---------------- */
/* Проход 1: REDUCE_MID (=32) блоков по 32 нити (1 варп на блок) -> 32 суммы в mid[0..31] */
__global__ static void k_reduce_pass1_1(const double *in0, int n, double *mid0)
{
    int gid = blockIdx.x * 32 + threadIdx.x;
    int step = gridDim.x * 32;
    double a0 = 0.0;
    for (int i = gid; i < n; i += step) a0 += in0[i];
    a0 = warp_reduce_sum(a0);
    if (threadIdx.x == 0) mid0[blockIdx.x] = a0;
}

__global__ static void k_reduce_pass1_3(
    const double *in0, const double *in1, const double *in2,
    int n, double *mid0, double *mid1, double *mid2)
{
    int gid = blockIdx.x * 32 + threadIdx.x;
    int step = gridDim.x * 32;
    double a0 = 0.0, a1 = 0.0, a2 = 0.0;
    for (int i = gid; i < n; i += step) {
        a0 += in0[i];
        a1 += in1[i];
        a2 += in2[i];
    }
    a0 = warp_reduce_sum(a0);
    a1 = warp_reduce_sum(a1);
    a2 = warp_reduce_sum(a2);
    if (threadIdx.x == 0) {
        mid0[blockIdx.x] = a0;
        mid1[blockIdx.x] = a1;
        mid2[blockIdx.x] = a2;
    }
}

/* Проход 2: 1 блок из 32 нитей (1 варп) суммирует <= 32 элементов -> out */
__global__ static void k_reduce_pass2_1(const double *mid0, int n, double *out)
{
    int lane = threadIdx.x;
    double a0 = (lane < n) ? mid0[lane] : 0.0;
    a0 = warp_reduce_sum(a0);
    if (lane == 0) out[0] = a0;
}

__global__ static void k_reduce_pass2_3(
    const double *mid0, const double *mid1, const double *mid2,
    int n, double *out)
{
    int lane = threadIdx.x;
    double a0 = (lane < n) ? mid0[lane] : 0.0;
    double a1 = (lane < n) ? mid1[lane] : 0.0;
    double a2 = (lane < n) ? mid2[lane] : 0.0;
    a0 = warp_reduce_sum(a0);
    a1 = warp_reduce_sum(a1);
    a2 = warp_reduce_sum(a2);
    if (lane == 0) {
        out[0] = a0;
        out[1] = a1;
        out[2] = a2;
    }
}

/* ---------------- диагностика norm_C(w) и max|w-v0|_fict на GPU без __shared__ ---------------- */
__global__ static void k_diagnostics(
    const double *w, int nx, int ny, int stride,
    int i0, int j0, double A1, double A2, double h1, double h2,
    double *part0, double *part1)
{
    const int step_i = gridDim.y * blockDim.y;
    const int step_j = gridDim.x * blockDim.x;
    double mC = 0.0, mF = 0.0;

    for (int li = 1 + blockIdx.y * blockDim.y + threadIdx.y; li <= nx; li += step_i) {
        int i = i0 + li - 1;
        double x = A1 + i * h1;
        size_t row = (size_t)li * (size_t)stride;
        for (int lj = 1 + blockIdx.x * blockDim.x + threadIdx.x; lj <= ny; lj += step_j) {
            int j = j0 + lj - 1;
            double y = A2 + j * h2;
            double v = __ldg(&w[row + (size_t)lj]);
            double av = fabs(v);
            if (av > mC) mC = av;
            if (dev_cell_area_in_D(x, y, h1, h2) <= 0.0) {
                double d = fabs(v - dev_v0_ext(x, y));
                if (d > mF) mF = d;
            }
        }
    }
    mC = warp_reduce_max(mC);
    mF = warp_reduce_max(mF);
    if (threadIdx.x == 0) {
        int gw = (blockIdx.y * gridDim.x + blockIdx.x) * BY + threadIdx.y;
        part0[gw] = mC;
        part1[gw] = mF;
    }
}

__global__ static void k_reduce_max_pass1_2(
    const double *in0, const double *in1, int n,
    double *mid0, double *mid1)
{
    int gid = blockIdx.x * 32 + threadIdx.x;
    int step = gridDim.x * 32;
    double a0 = 0.0, a1 = 0.0;
    for (int i = gid; i < n; i += step) {
        double x0 = in0[i], x1 = in1[i];
        if (x0 > a0) a0 = x0;
        if (x1 > a1) a1 = x1;
    }
    a0 = warp_reduce_max(a0);
    a1 = warp_reduce_max(a1);
    if (threadIdx.x == 0) { mid0[blockIdx.x] = a0; mid1[blockIdx.x] = a1; }
}

__global__ static void k_reduce_max_pass2_2(
    const double *mid0, const double *mid1, int n, double *out)
{
    int lane = threadIdx.x;
    double a0 = (lane < n) ? mid0[lane] : 0.0;
    double a1 = (lane < n) ? mid1[lane] : 0.0;
    a0 = warp_reduce_max(a0);
    a1 = warp_reduce_max(a1);
    if (lane == 0) { out[0] = a0; out[1] = a1; }
}

/* ---------------- упаковка / распаковка столбцов (граней по y) ---------------- */
__global__ static void k_pack_y(
    const double *u, int nx, int ny, int stride,
    double *sdown, double *sup)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx) return;
    size_t row = (size_t)(idx + 1) * (size_t)stride;
    if (sdown) sdown[idx] = u[row + 1];
    if (sup)   sup[idx]   = u[row + ny];
}

__global__ static void k_unpack_y(
    double *u, int nx, int ny, int stride,
    const double *rdown, const double *rup)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx) return;
    size_t row = (size_t)(idx + 1) * (size_t)stride;
    if (rdown) u[row + 0]      = rdown[idx];
    if (rup)   u[row + ny + 1] = rup[idx];
}

/* ---------------- вспомогательные функции для событий и редукции ---------------- */
static inline float event_ms(void *e0, void *e1, int rank)
{
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, (cudaEvent_t)e0, (cudaEvent_t)e1), rank);
    return ms;
}

static inline void launch_reduce1(struct GpuState *g)
{
    if (g->num_warps <= 32) {
        k_reduce_pass2_1<<<1, 32>>>(g->d_part0, g->num_warps, g->d_scal);
    } else {
        k_reduce_pass1_1<<<REDUCE_MID, 32>>>(g->d_part0, g->num_warps, g->d_mid0);
        k_reduce_pass2_1<<<1, 32>>>(g->d_mid0, REDUCE_MID, g->d_scal);
    }
}

static inline void launch_reduce3(struct GpuState *g)
{
    if (g->num_warps <= 32) {
        k_reduce_pass2_3<<<1, 32>>>(g->d_part0, g->d_part1, g->d_part2, g->num_warps, g->d_scal);
    } else {
        k_reduce_pass1_3<<<REDUCE_MID, 32>>>(g->d_part0, g->d_part1, g->d_part2,
                                             g->num_warps, g->d_mid0, g->d_mid1, g->d_mid2);
        k_reduce_pass2_3<<<1, 32>>>(g->d_mid0, g->d_mid1, g->d_mid2, REDUCE_MID, g->d_scal);
    }
}

extern "C" {

int gpu_init_device(int local_rank, int rank, int *dev_count,
                    char *dev_name, int name_len, int *pci_domain_id, int *pci_bus_id,
                    size_t *total_mem_bytes)
{
    int n = 0;
    CUDA_CHECK(cudaGetDeviceCount(&n), rank);
    if (n <= 0) {
        std::fprintf(stderr, "[rank %d] error: no CUDA devices found\n", rank);
        std::exit(2);
    }
    int dev = local_rank % n;
    CUDA_CHECK(cudaSetDevice(dev), rank);
    CUDA_CHECK(cudaFree(0), rank);

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev), rank);
    if (dev_count) *dev_count = n;
    if (pci_domain_id) *pci_domain_id = prop.pciDomainID;
    if (pci_bus_id) *pci_bus_id = prop.pciBusID;
    if (total_mem_bytes) *total_mem_bytes = prop.totalGlobalMem;
    if (dev_name && name_len > 0) {
        std::strncpy(dev_name, prop.name, (size_t)(name_len - 1));
        dev_name[name_len - 1] = '\0';
    }
    return dev;
}

void gpu_alloc(struct GpuState *g, int nx, int ny, int rank)
{
    std::memset(g, 0, sizeof(*g));
    g->nx = nx;
    g->ny = ny;
    g->stride = ((ny + 2 + 15) / 16) * 16;
    g->sz = (size_t)(nx + 2) * (size_t)g->stride;

    int gx = (ny + BX - 1) / BX;
    int gy = (nx + BY - 1) / BY;
    if (gx < 1) gx = 1;
    if (gy < 1) gy = 1;
    if (gx > MAX_GX) gx = MAX_GX;
    if (gy > MAX_GY) gy = MAX_GY;
    g->gx = gx;
    g->gy = gy;
    g->num_warps = gx * gy * BY;

    size_t bytes = g->sz * sizeof(double);
    double **arrs[8] = {
        &g->d_w, &g->d_r, &g->d_z, &g->d_p,
        &g->d_Ap, &g->d_B, &g->d_Q, &g->d_Dg
    };
    size_t tot = 0;
    for (int i = 0; i < 8; ++i) {
        CUDA_CHECK(cudaMalloc((void **)arrs[i], bytes), rank);
        CUDA_CHECK(cudaMemset(*arrs[i], 0, bytes), rank);
        tot += bytes;
    }

    size_t pbytes = (size_t)g->num_warps * sizeof(double);
    size_t mbytes = (size_t)REDUCE_MID * sizeof(double);
    CUDA_CHECK(cudaMalloc((void **)&g->d_part0, pbytes), rank);
    CUDA_CHECK(cudaMalloc((void **)&g->d_part1, pbytes), rank);
    CUDA_CHECK(cudaMalloc((void **)&g->d_part2, pbytes), rank);
    CUDA_CHECK(cudaMalloc((void **)&g->d_mid0,  mbytes), rank);
    CUDA_CHECK(cudaMalloc((void **)&g->d_mid1,  mbytes), rank);
    CUDA_CHECK(cudaMalloc((void **)&g->d_mid2,  mbytes), rank);
    CUDA_CHECK(cudaMalloc((void **)&g->d_scal,  3 * sizeof(double)), rank);
    CUDA_CHECK(cudaMallocHost((void **)&g->h_scal, 3 * sizeof(double)), rank);
    tot += 3 * pbytes + 3 * mbytes + 3 * sizeof(double);

    size_t xbytes = (size_t)(nx > 0 ? nx : 1) * sizeof(double);
    size_t ybytes = (size_t)(ny > 0 ? ny : 1) * sizeof(double);
    CUDA_CHECK(cudaMalloc((void **)&g->d_sdown, xbytes), rank);
    CUDA_CHECK(cudaMalloc((void **)&g->d_sup,   xbytes), rank);
    CUDA_CHECK(cudaMalloc((void **)&g->d_rdown, xbytes), rank);
    CUDA_CHECK(cudaMalloc((void **)&g->d_rup,   xbytes), rank);
    tot += 4 * xbytes;

    CUDA_CHECK(cudaMallocHost((void **)&g->h_sleft,  ybytes), rank);
    CUDA_CHECK(cudaMallocHost((void **)&g->h_sright, ybytes), rank);
    CUDA_CHECK(cudaMallocHost((void **)&g->h_rleft,  ybytes), rank);
    CUDA_CHECK(cudaMallocHost((void **)&g->h_rright, ybytes), rank);
    CUDA_CHECK(cudaMallocHost((void **)&g->h_sdown,  xbytes), rank);
    CUDA_CHECK(cudaMallocHost((void **)&g->h_sup,    xbytes), rank);
    CUDA_CHECK(cudaMallocHost((void **)&g->h_rdown,  xbytes), rank);
    CUDA_CHECK(cudaMallocHost((void **)&g->h_rup,    xbytes), rank);

    g->gpu_bytes = tot;

    cudaEvent_t e;
    CUDA_CHECK(cudaEventCreate(&e), rank); g->ev_a0  = e;
    CUDA_CHECK(cudaEventCreate(&e), rank); g->ev_a1  = e;
    CUDA_CHECK(cudaEventCreate(&e), rank); g->ev_wr0 = e;
    CUDA_CHECK(cudaEventCreate(&e), rank); g->ev_wr1 = e;
    CUDA_CHECK(cudaEventCreate(&e), rank); g->ev_p0  = e;
    CUDA_CHECK(cudaEventCreate(&e), rank); g->ev_p1  = e;
    CUDA_CHECK(cudaEventCreate(&e), rank); g->ev_h0  = e;
    CUDA_CHECK(cudaEventCreate(&e), rank); g->ev_h1  = e;
}

void gpu_free(struct GpuState *g)
{
    if (!g) return;
    if (g->ev_a0)  cudaEventDestroy((cudaEvent_t)g->ev_a0);
    if (g->ev_a1)  cudaEventDestroy((cudaEvent_t)g->ev_a1);
    if (g->ev_wr0) cudaEventDestroy((cudaEvent_t)g->ev_wr0);
    if (g->ev_wr1) cudaEventDestroy((cudaEvent_t)g->ev_wr1);
    if (g->ev_p0)  cudaEventDestroy((cudaEvent_t)g->ev_p0);
    if (g->ev_p1)  cudaEventDestroy((cudaEvent_t)g->ev_p1);
    if (g->ev_h0)  cudaEventDestroy((cudaEvent_t)g->ev_h0);
    if (g->ev_h1)  cudaEventDestroy((cudaEvent_t)g->ev_h1);

    cudaFree(g->d_w);     cudaFree(g->d_r);
    cudaFree(g->d_z);     cudaFree(g->d_p);
    cudaFree(g->d_Ap);    cudaFree(g->d_B);
    cudaFree(g->d_Q);     cudaFree(g->d_Dg);
    cudaFree(g->d_part0); cudaFree(g->d_part1); cudaFree(g->d_part2);
    cudaFree(g->d_mid0);  cudaFree(g->d_mid1);  cudaFree(g->d_mid2);
    cudaFree(g->d_scal);
    cudaFree(g->d_sdown); cudaFree(g->d_sup);
    cudaFree(g->d_rdown); cudaFree(g->d_rup);

    if (g->h_scal)   cudaFreeHost(g->h_scal);
    if (g->h_sleft)  cudaFreeHost(g->h_sleft);
    if (g->h_sright) cudaFreeHost(g->h_sright);
    if (g->h_rleft)  cudaFreeHost(g->h_rleft);
    if (g->h_rright) cudaFreeHost(g->h_rright);
    if (g->h_sdown)  cudaFreeHost(g->h_sdown);
    if (g->h_sup)    cudaFreeHost(g->h_sup);
    if (g->h_rdown)  cudaFreeHost(g->h_rdown);
    if (g->h_rup)    cudaFreeHost(g->h_rup);
    std::memset(g, 0, sizeof(*g));
}

void gpu_sync(int rank)
{
    CUDA_CHECK(cudaDeviceSynchronize(), rank);
}

void gpu_flush_p_timer(struct GpuState *g, int rank)
{
    if (g->pending_p_event) {
        CUDA_CHECK(cudaEventSynchronize((cudaEvent_t)g->ev_p1), rank);
        g->tm.t_loop_p += 1e-3 * (double)event_ms(g->ev_p0, g->ev_p1, rank);
        g->pending_p_event = 0;
    }
}

void gpu_setup_coeffs(struct GpuState *g,
                      int i0, int j0, int M, int N,
                      double A1, double B1, double A2, double B2,
                      double h1, double h2, double eps, int fvar,
                      int rank)
{
    dim3 block(BX, BY);
    dim3 grid((unsigned int)g->gx, (unsigned int)g->gy);
    k_setup_coeffs<<<grid, block>>>(
        g->d_Q, g->d_Dg, g->d_B,
        g->nx, g->ny, g->stride,
        i0, j0, M, N,
        A1, B1, A2, B2, h1, h2, eps, fvar);
    CUDA_CHECK_LAST(rank);
}

double gpu_init_cg(struct GpuState *g, int rank)
{
    dim3 block(BX, BY);
    dim3 grid((unsigned int)g->gx, (unsigned int)g->gy);
    k_init_cg<<<grid, block>>>(
        g->d_B, g->d_Dg, g->d_r, g->d_z, g->d_p,
        g->d_part0, g->nx, g->ny, g->stride);
    CUDA_CHECK_LAST(rank);
    launch_reduce1(g);
    CUDA_CHECK_LAST(rank);
    CUDA_CHECK(cudaMemcpy(g->h_scal, g->d_scal, sizeof(double), cudaMemcpyDeviceToHost), rank);
    return g->h_scal[0];
}

double gpu_apply_A_dot(struct GpuState *g, double ih1, double ih2, int rank)
{
    dim3 block(BX, BY);
    dim3 grid((unsigned int)g->gx, (unsigned int)g->gy);

    CUDA_CHECK(cudaEventRecord((cudaEvent_t)g->ev_a0, 0), rank);
    k_apply_A_dot<<<grid, block>>>(
        g->d_p, g->d_Q, g->d_Ap, g->d_part0,
        g->nx, g->ny, g->stride, ih1, ih2);
    launch_reduce1(g);
    CUDA_CHECK(cudaEventRecord((cudaEvent_t)g->ev_a1, 0), rank);

    CUDA_CHECK(cudaEventRecord((cudaEvent_t)g->ev_h0, 0), rank);
    CUDA_CHECK(cudaMemcpy(g->h_scal, g->d_scal, sizeof(double), cudaMemcpyDeviceToHost), rank);
    CUDA_CHECK(cudaEventRecord((cudaEvent_t)g->ev_h1, 0), rank);
    CUDA_CHECK(cudaEventSynchronize((cudaEvent_t)g->ev_h1), rank);

    /* к этому моменту k_update_p предыдущей итерации гарантированно завершено */
    if (g->pending_p_event) {
        g->tm.t_loop_p += 1e-3 * (double)event_ms(g->ev_p0, g->ev_p1, rank);
        g->pending_p_event = 0;
    }
    g->tm.t_loop_A   += 1e-3 * (double)event_ms(g->ev_a0, g->ev_a1, rank);
    g->tm.t_d2h_iter += 1e-3 * (double)event_ms(g->ev_h0, g->ev_h1, rank);
    return g->h_scal[0];
}

void gpu_update_wr_norms(struct GpuState *g, double alpha, double out3[3], int rank)
{
    dim3 block(BX, BY);
    dim3 grid((unsigned int)g->gx, (unsigned int)g->gy);

    CUDA_CHECK(cudaEventRecord((cudaEvent_t)g->ev_wr0, 0), rank);
    k_update_wr_norms<<<grid, block>>>(
        g->d_w, g->d_r, g->d_z,
        g->d_p, g->d_Ap, g->d_B, g->d_Dg,
        g->d_part0, g->d_part1, g->d_part2,
        g->nx, g->ny, g->stride, alpha);
    launch_reduce3(g);
    CUDA_CHECK(cudaEventRecord((cudaEvent_t)g->ev_wr1, 0), rank);

    CUDA_CHECK(cudaEventRecord((cudaEvent_t)g->ev_h0, 0), rank);
    CUDA_CHECK(cudaMemcpy(g->h_scal, g->d_scal, 3 * sizeof(double), cudaMemcpyDeviceToHost), rank);
    CUDA_CHECK(cudaEventRecord((cudaEvent_t)g->ev_h1, 0), rank);
    CUDA_CHECK(cudaEventSynchronize((cudaEvent_t)g->ev_h1), rank);

    g->tm.t_loop_wr  += 1e-3 * (double)event_ms(g->ev_wr0, g->ev_wr1, rank);
    g->tm.t_d2h_iter += 1e-3 * (double)event_ms(g->ev_h0,  g->ev_h1,  rank);

    out3[0] = g->h_scal[0];
    out3[1] = g->h_scal[1];
    out3[2] = g->h_scal[2];
}

void gpu_update_p(struct GpuState *g, double beta, int rank)
{
    dim3 block(BX, BY);
    dim3 grid((unsigned int)g->gx, (unsigned int)g->gy);
    CUDA_CHECK(cudaEventRecord((cudaEvent_t)g->ev_p0, 0), rank);
    k_update_p<<<grid, block>>>(g->d_p, g->d_z, g->nx, g->ny, g->stride, beta);
    CUDA_CHECK(cudaEventRecord((cudaEvent_t)g->ev_p1, 0), rank);
    g->pending_p_event = 1;
}

void gpu_rollback_w(struct GpuState *g, double alpha, int rank)
{
    dim3 block(BX, BY);
    dim3 grid((unsigned int)g->gx, (unsigned int)g->gy);
    k_rollback_w<<<grid, block>>>(g->d_w, g->d_p, g->nx, g->ny, g->stride, alpha);
    CUDA_CHECK_LAST(rank);
}

double gpu_restart_residual(struct GpuState *g, double ih1, double ih2, int rank)
{
    dim3 block(BX, BY);
    dim3 grid((unsigned int)g->gx, (unsigned int)g->gy);
    k_restart_residual<<<grid, block>>>(
        g->d_w, g->d_B, g->d_Q, g->d_Dg,
        g->d_r, g->d_z, g->d_p,
        g->d_part0, g->nx, g->ny, g->stride, ih1, ih2);
    CUDA_CHECK_LAST(rank);
    launch_reduce1(g);
    CUDA_CHECK_LAST(rank);
    CUDA_CHECK(cudaMemcpy(g->h_scal, g->d_scal, sizeof(double), cudaMemcpyDeviceToHost), rank);
    return g->h_scal[0];
}

void gpu_halo_pack_d2h(struct GpuState *g, int which_field,
                       int has_left, int has_right, int has_down, int has_up,
                       int rank)
{
    const double *d_u = (which_field == 0) ? g->d_p : g->d_w;
    size_t xbytes = (size_t)g->nx * sizeof(double);
    size_t ybytes = (size_t)g->ny * sizeof(double);

    CUDA_CHECK(cudaEventRecord((cudaEvent_t)g->ev_h0, 0), rank);
    if (has_down || has_up) {
        int nb = (g->nx + 255) / 256;
        if (nb < 1) nb = 1;
        k_pack_y<<<nb, 256>>>(d_u, g->nx, g->ny, g->stride,
                              has_down ? g->d_sdown : 0,
                              has_up   ? g->d_sup   : 0);
    }
    if (has_left)
        CUDA_CHECK(cudaMemcpyAsync(g->h_sleft,  d_u + (size_t)1 * g->stride + 1,
                                   ybytes, cudaMemcpyDeviceToHost, 0), rank);
    if (has_right)
        CUDA_CHECK(cudaMemcpyAsync(g->h_sright, d_u + (size_t)g->nx * g->stride + 1,
                                   ybytes, cudaMemcpyDeviceToHost, 0), rank);
    if (has_down)
        CUDA_CHECK(cudaMemcpyAsync(g->h_sdown,  g->d_sdown,
                                   xbytes, cudaMemcpyDeviceToHost, 0), rank);
    if (has_up)
        CUDA_CHECK(cudaMemcpyAsync(g->h_sup,    g->d_sup,
                                   xbytes, cudaMemcpyDeviceToHost, 0), rank);
    CUDA_CHECK(cudaEventRecord((cudaEvent_t)g->ev_h1, 0), rank);
    CUDA_CHECK(cudaStreamSynchronize(0), rank);

    if (g->pending_p_event) {
        g->tm.t_loop_p += 1e-3 * (double)event_ms(g->ev_p0, g->ev_p1, rank);
        g->pending_p_event = 0;
    }
    g->tm.t_d2h_iter += 1e-3 * (double)event_ms(g->ev_h0, g->ev_h1, rank);
}

void gpu_halo_h2d_unpack(struct GpuState *g, int which_field,
                         int has_left, int has_right, int has_down, int has_up,
                         int rank)
{
    double *d_u = (which_field == 0) ? g->d_p : g->d_w;
    size_t xbytes = (size_t)g->nx * sizeof(double);
    size_t ybytes = (size_t)g->ny * sizeof(double);

    CUDA_CHECK(cudaEventRecord((cudaEvent_t)g->ev_h0, 0), rank);
    if (has_left)
        CUDA_CHECK(cudaMemcpyAsync(d_u + 1, g->h_rleft,
                                   ybytes, cudaMemcpyHostToDevice, 0), rank);
    if (has_right)
        CUDA_CHECK(cudaMemcpyAsync(d_u + (size_t)(g->nx + 1) * g->stride + 1, g->h_rright,
                                   ybytes, cudaMemcpyHostToDevice, 0), rank);
    if (has_down)
        CUDA_CHECK(cudaMemcpyAsync(g->d_rdown, g->h_rdown,
                                   xbytes, cudaMemcpyHostToDevice, 0), rank);
    if (has_up)
        CUDA_CHECK(cudaMemcpyAsync(g->d_rup,   g->h_rup,
                                   xbytes, cudaMemcpyHostToDevice, 0), rank);
    if (has_down || has_up) {
        int nb = (g->nx + 255) / 256;
        if (nb < 1) nb = 1;
        k_unpack_y<<<nb, 256>>>(d_u, g->nx, g->ny, g->stride,
                                has_down ? g->d_rdown : 0,
                                has_up   ? g->d_rup   : 0);
    }
    CUDA_CHECK(cudaEventRecord((cudaEvent_t)g->ev_h1, 0), rank);
    CUDA_CHECK(cudaStreamSynchronize(0), rank);
    g->tm.t_h2d_iter += 1e-3 * (double)event_ms(g->ev_h0, g->ev_h1, rank);
}

void gpu_download_w(struct GpuState *g, double *h_w_interior, int rank)
{
    CUDA_CHECK(cudaEventRecord((cudaEvent_t)g->ev_h0, 0), rank);
    CUDA_CHECK(cudaMemcpy2D(
        h_w_interior, (size_t)g->ny * sizeof(double),
        g->d_w + (size_t)g->stride + 1, (size_t)g->stride * sizeof(double),
        (size_t)g->ny * sizeof(double), (size_t)g->nx,
        cudaMemcpyDeviceToHost), rank);
    CUDA_CHECK(cudaEventRecord((cudaEvent_t)g->ev_h1, 0), rank);
    CUDA_CHECK(cudaEventSynchronize((cudaEvent_t)g->ev_h1), rank);
    g->tm.t_d2h_final += 1e-3 * (double)event_ms(g->ev_h0, g->ev_h1, rank);
}

void gpu_diagnostics(struct GpuState *g, int i0, int j0,
                     double A1, double A2, double h1, double h2,
                     double out2[2], int rank)
{
    dim3 block(BX, BY);
    dim3 grid((unsigned int)g->gx, (unsigned int)g->gy);
    k_diagnostics<<<grid, block>>>(
        g->d_w, g->nx, g->ny, g->stride,
        i0, j0, A1, A2, h1, h2,
        g->d_part0, g->d_part1);
    CUDA_CHECK_LAST(rank);
    if (g->num_warps <= 32) {
        k_reduce_max_pass2_2<<<1, 32>>>(g->d_part0, g->d_part1, g->num_warps, g->d_scal);
    } else {
        k_reduce_max_pass1_2<<<REDUCE_MID, 32>>>(g->d_part0, g->d_part1, g->num_warps, g->d_mid0, g->d_mid1);
        k_reduce_max_pass2_2<<<1, 32>>>(g->d_mid0, g->d_mid1, REDUCE_MID, g->d_scal);
    }
    CUDA_CHECK_LAST(rank);
    CUDA_CHECK(cudaMemcpy(g->h_scal, g->d_scal, 2 * sizeof(double), cudaMemcpyDeviceToHost), rank);
    out2[0] = g->h_scal[0];
    out2[1] = g->h_scal[1];
}

} /* extern "C" */
