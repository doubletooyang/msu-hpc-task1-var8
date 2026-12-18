/*
 * cuda_kernels.h -- C-интерфейс к CUDA-ядрам для решателя MPI+CUDA (Этап 4).
 *
 * Соответствие Task_GPU_2026.docx:
 *   - п. 1: без cuBLAS / cuSPARSE;
 *   - п. 2: совместимость с ARCH=sm_35 и ARCH=sm_60 (без возможностей > cc 3.5);
 *   - п. 8: аппаратные замеры всех ядер, копирований D2H/H2D, инициализации и завершения;
 *   - п. 9: редукция БЕЗ разделяемой памяти (__shared__ не используется вообще).
 */
#ifndef CUDA_KERNELS_H
#define CUDA_KERNELS_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

struct GpuTiming {
    double t_loop_A;     /* суммарное время ядра Ap = A*p и редукции (Ap, p) [сек] */
    double t_loop_wr;    /* суммарное время объединённого ядра w, r, z и 3 редукций [сек] */
    double t_loop_p;     /* суммарное время ядра p = z + beta*p [сек] */
    double t_d2h_iter;   /* D2H на итерациях (скаляры + упаковка/копирование теневых граней) [сек] */
    double t_h2d_iter;   /* H2D на итерациях (копирование/распаковка теневых граней) [сек] */
    double t_d2h_final;  /* финальная выгрузка решения w с GPU на хост [сек] */
};

struct GpuState {
    int nx, ny;
    int stride;          /* выровненный шаг по строке >= ny + 2 (кратно 16 double = 128 Б) */
    size_t sz;           /* (nx + 2) * stride */
    size_t gpu_bytes;    /* суммарный объём выделенной видеопамяти на устройстве [байт] */
    int gx, gy;          /* размеры 2D-сетки блоков (ограничены <= 64x64) */
    int num_warps;       /* число варпов в сетке редукции (<= 32768) */

    /* 8 сеточных массивов на GPU */
    double *d_w;
    double *d_r;
    double *d_z;
    double *d_p;
    double *d_Ap;
    double *d_B;
    double *d_Q;
    double *d_Dg;

    /* буферы многопроходной варп-редукции в глобальной памяти (БЕЗ __shared__) */
    double *d_part0, *d_part1, *d_part2;
    double *d_mid0,  *d_mid1,  *d_mid2;
    double *d_scal;
    double *h_scal;      /* 3 double в pinned host memory */

    /* буферы теневых граней (y-границы на GPU + 4 грани в pinned host memory) */
    double *d_sdown, *d_sup, *d_rdown, *d_rup;
    double *h_sleft, *h_sright, *h_rleft, *h_rright;
    double *h_sdown, *h_sup,    *h_rdown, *h_rup;

    /* CUDA events для точного профилирования ядер без лишних синхронизаций */
    void *ev_a0,  *ev_a1;
    void *ev_wr0, *ev_wr1;
    void *ev_p0,  *ev_p1;
    void *ev_h0,  *ev_h1;
    int   pending_p_event;

    struct GpuTiming tm;
};

int gpu_init_device(int local_rank, int rank, int *dev_count,
                    char *dev_name, int name_len, int *pci_domain_id, int *pci_bus_id,
                    size_t *total_mem_bytes);

void gpu_alloc(struct GpuState *g, int nx, int ny, int rank);
void gpu_free(struct GpuState *g);
void gpu_sync(int rank);
void gpu_flush_p_timer(struct GpuState *g, int rank);

void gpu_setup_coeffs(struct GpuState *g,
                      int i0, int j0, int M, int N,
                      double A1, double B1, double A2, double B2,
                      double h1, double h2, double eps, int fvar,
                      int rank);

double gpu_init_cg(struct GpuState *g, int rank);
double gpu_apply_A_dot(struct GpuState *g, double ih1, double ih2, int rank);
void   gpu_update_wr_norms(struct GpuState *g, double alpha, double out3[3], int rank);
void   gpu_update_p(struct GpuState *g, double beta, int rank);
void   gpu_rollback_w(struct GpuState *g, double alpha, int rank);
double gpu_restart_residual(struct GpuState *g, double ih1, double ih2, int rank);

void gpu_halo_pack_d2h(struct GpuState *g, int which_field,
                       int has_left, int has_right, int has_down, int has_up,
                       int rank);
void gpu_halo_h2d_unpack(struct GpuState *g, int which_field,
                         int has_left, int has_right, int has_down, int has_up,
                         int rank);

void gpu_download_w(struct GpuState *g, double *h_w_interior, int rank);

/* Вычисление norm_C(w) и max|w-v0|_fictitious на GPU (без __shared__, через warp-max) */
void gpu_diagnostics(struct GpuState *g, int i0, int j0,
                     double A1, double A2, double h1, double h2,
                     double out2[2], int rank);

#ifdef __cplusplus
}
#endif

#endif /* CUDA_KERNELS_H */
