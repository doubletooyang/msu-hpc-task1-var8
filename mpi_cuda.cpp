/*
 * mpi_cuda.cpp -- гибридная MPI+CUDA версия решателя (Этап 4, IBM Polus).
 * Полное соответствие методическим указаниям Task_GPU_2026.docx (п. 1-10):
 *   - без cuBLAS/cuSPARSE; редукция без __shared__ (warp-shuffle, совместима с cc 3.5/6.0);
 *   - поддержка -maxit K для замеров на крупных сетках (~13.8 ГБ на 1 GPU);
 *   - полный раздельный учёт времени (init, loop_A, loop_wr, loop_p, d2h, h2d,
 *     mpi_halo, mpi_allreduce, finalize, wall_total).
 */
#include "problem.h"
#include "decomp.h"
#include "cuda_kernels.h"

#include <mpi.h>
#include <unistd.h>
#include <vector>

struct Local {
    int nx, ny, i0, j0;
    int left, right, down, up;
    MPI_Comm comm;
};

static double g_tcomm_all = 0.0;
static double g_tmpi_halo = 0.0;
static double g_tmpi_ar   = 0.0;

static inline void allreduce_sum(Local &L, const double *sbuf, double *rbuf, int n)
{
    double t = MPI_Wtime();
    MPI_Allreduce(sbuf, rbuf, n, MPI_DOUBLE, MPI_SUM, L.comm);
    double dt = MPI_Wtime() - t;
    g_tmpi_ar   += dt;
    g_tcomm_all += dt;
}

static void exchange_gpu(Local &L, GpuState &G, int which_field, int rank)
{
    int hl = (L.left  != MPI_PROC_NULL);
    int hr = (L.right != MPI_PROC_NULL);
    int hd = (L.down  != MPI_PROC_NULL);
    int hu = (L.up    != MPI_PROC_NULL);
    if (!hl && !hr && !hd && !hu) return;

    double t_start = MPI_Wtime();
    gpu_halo_pack_d2h(&G, which_field, hl, hr, hd, hu, rank);

    double t_m0 = MPI_Wtime();
    MPI_Request reqs[8];
    int nreq = 0;

    if (hr) MPI_Irecv(G.h_rright, L.ny, MPI_DOUBLE, L.right, 0, L.comm, &reqs[nreq++]);
    if (hl) MPI_Irecv(G.h_rleft,  L.ny, MPI_DOUBLE, L.left,  1, L.comm, &reqs[nreq++]);
    if (hu) MPI_Irecv(G.h_rup,    L.nx, MPI_DOUBLE, L.up,    2, L.comm, &reqs[nreq++]);
    if (hd) MPI_Irecv(G.h_rdown,  L.nx, MPI_DOUBLE, L.down,  3, L.comm, &reqs[nreq++]);

    if (hl) MPI_Isend(G.h_sleft,  L.ny, MPI_DOUBLE, L.left,  0, L.comm, &reqs[nreq++]);
    if (hr) MPI_Isend(G.h_sright, L.ny, MPI_DOUBLE, L.right, 1, L.comm, &reqs[nreq++]);
    if (hd) MPI_Isend(G.h_sdown,  L.nx, MPI_DOUBLE, L.down,  2, L.comm, &reqs[nreq++]);
    if (hu) MPI_Isend(G.h_sup,    L.nx, MPI_DOUBLE, L.up,    3, L.comm, &reqs[nreq++]);

    if (nreq > 0) MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE);
    g_tmpi_halo += MPI_Wtime() - t_m0;

    gpu_halo_h2d_unpack(&G, which_field, hl, hr, hd, hu, rank);
    g_tcomm_all += MPI_Wtime() - t_start;
}

int main(int argc, char **argv)
{
    double t_prog0 = wtime();
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    Params P;
    if (parse_params(argc, argv, P)) {
        if (!rank) usage(argv[0]);
        MPI_Finalize();
        return 1;
    }

    const int M = P.M, N = P.N;
    const double h1 = (P.B1 - P.A1) / M, h2 = (P.B2 - P.A2) / N;
    const double h = h1 > h2 ? h1 : h2;
    const double eps = h * h;
    const double ih1 = 1.0 / (h1 * h1), ih2 = 1.0 / (h2 * h2), hh = h1 * h2;

    int Px = 0, Py = 0;
    if (choose_decomp(M, N, size, Px, Py)) {
        if (!rank) std::fprintf(stderr, "error: no admissible decomposition for P=%d\n", size);
        MPI_Finalize();
        return 1;
    }

    Local L;
    int dims[2] = {Px, Py}, periods[2] = {0, 0}, coords[2];
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &L.comm);
    MPI_Comm_rank(L.comm, &rank);
    MPI_Cart_coords(L.comm, rank, 2, coords);
    MPI_Cart_shift(L.comm, 0, 1, &L.left, &L.right);
    MPI_Cart_shift(L.comm, 1, 1, &L.down, &L.up);

    int sx, cx, sy, cy;
    chunk(M, Px, coords[0], sx, cx);
    chunk(N, Py, coords[1], sy, cy);
    int ex = sx + cx - 1, ey = sy + cy - 1;
    if (ex > M - 1) ex = M - 1;
    if (ey > N - 1) ey = N - 1;
    L.i0 = sx; L.j0 = sy;
    L.nx = ex - sx + 1; L.ny = ey - sy + 1;

    MPI_Comm shmcomm;
    MPI_Comm_split_type(L.comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &shmcomm);
    int local_rank = 0;
    MPI_Comm_rank(shmcomm, &local_rank);
    MPI_Comm_free(&shmcomm);

    int dev_count = 0, pci_dom = 0, pci_bus = -1;
    size_t dev_mem_total = 0;
    char gpu_name[128];
    std::memset(gpu_name, 0, sizeof(gpu_name));
    int gpu_id = gpu_init_device(local_rank, rank, &dev_count, gpu_name, sizeof(gpu_name),
                                 &pci_dom, &pci_bus, &dev_mem_total);

    /* ---------- выделение массивов и сборка коэффициентов (time_setup) ---------- */
    MPI_Barrier(L.comm);
    double t0 = MPI_Wtime();

    GpuState G;
    gpu_alloc(&G, L.nx, L.ny, rank);
    gpu_setup_coeffs(&G, L.i0, L.j0, M, N,
                     P.A1, P.B1, P.A2, P.B2,
                     h1, h2, eps, P.fvar, rank);
    gpu_sync(rank);

    MPI_Barrier(L.comm);
    double t1 = MPI_Wtime();
    double t_init_full = wtime() - t_prog0;

    /* ---------- итерационный процесс PCG на GPU (time_solve) ---------- */
    long maxit = (long)(M - 1) * (N - 1);
    if (P.maxit > 0 && P.maxit < maxit) maxit = P.maxit;
    long   it = 0, restarts = 0;
    double diff = 0.0, alpha = 0.0, zr = 0.0, Jprev = 0.0, J = 0.0;
    double loc = 0.0, glob = 0.0;
    double loc3[3], glob3[3];
    int    converged = 0, consecutive_restarts = 0;

    loc = gpu_init_cg(&G, rank);
    allreduce_sum(L, &loc, &glob, 1);
    zr = glob * hh;

    while (it < maxit) {
        ++it;
        exchange_gpu(L, G, 0, rank);

        loc = gpu_apply_A_dot(&G, ih1, ih2, rank);
        allreduce_sum(L, &loc, &glob, 1);
        alpha = zr / (glob * hh);

        gpu_update_wr_norms(&G, alpha, loc3, rank);
        allreduce_sum(L, loc3, glob3, 3);
        diff = std::fabs(alpha) * std::sqrt(glob3[0] * hh);
        J    = -0.5 * glob3[1] * hh;

        if (J > Jprev + P.jtol * std::fabs(Jprev)) {
            ++restarts; ++consecutive_restarts;
            gpu_rollback_w(&G, alpha, rank);
            exchange_gpu(L, G, 1, rank);
            loc = gpu_restart_residual(&G, ih1, ih2, rank);
            allreduce_sum(L, &loc, &glob, 1);
            zr = glob * hh;
            if (consecutive_restarts >= 3) break;
            continue;
        }
        consecutive_restarts = 0;
        Jprev = J;
        if (diff < P.delta) { converged = 1; break; }
        if (it >= maxit) break;

        double zr_new = glob3[2] * hh;
        double beta   = zr_new / zr;
        zr = zr_new;
        gpu_update_p(&G, beta, rank);
    }

    gpu_flush_p_timer(&G, rank);
    gpu_sync(rank);
    MPI_Barrier(L.comm);
    double t2 = MPI_Wtime();

    /* ---------- выгрузка решения, диагностика на GPU и освобождение (time_finalize) ---------- */
    double t_fin0 = wtime();
    const int nx = L.nx, ny = L.ny;
    double loc2[2] = {0.0, 0.0}, glob2[2] = {0.0, 0.0};
    gpu_diagnostics(&G, L.i0, L.j0, P.A1, P.A2, h1, h2, loc2, rank);
    MPI_Reduce(loc2, glob2, 2, MPI_DOUBLE, MPI_MAX, 0, L.comm);

    /* выгрузка вычисленного решения w с GPU на хост (учитывается в d2h_final и finalize) */
    std::vector<double> mine((size_t)nx * ny > 0 ? (size_t)nx * ny : 1, 0.0);
    gpu_download_w(&G, &mine[0], rank);

    /* сбор решения в файл (только при -o) */
    if (P.out) {
        int meta[4] = {L.i0, L.j0, nx, ny};
        std::vector<int> allmeta(rank ? 1 : 4 * size);
        MPI_Gather(meta, 4, MPI_INT, &allmeta[0], 4, MPI_INT, 0, L.comm);
        std::vector<int> counts(rank ? 1 : size), displs(rank ? 1 : size);
        std::vector<double> all;
        if (!rank) {
            int tot = 0;
            for (int q = 0; q < size; ++q) {
                counts[q] = allmeta[4 * q + 2] * allmeta[4 * q + 3];
                displs[q] = tot;
                tot += counts[q];
            }
            all.resize(tot > 0 ? tot : 1);
        }
        MPI_Gatherv(&mine[0], nx * ny, MPI_DOUBLE,
                    rank ? 0 : &all[0], &counts[0], &displs[0],
                    MPI_DOUBLE, 0, L.comm);
        if (!rank) {
            const int NY = N + 1;
            std::vector<double> Sol((size_t)(M + 1) * NY, 0.0);
            for (int q = 0; q < size; ++q) {
                int qi0 = allmeta[4 * q], qj0 = allmeta[4 * q + 1];
                int qnx = allmeta[4 * q + 2], qny = allmeta[4 * q + 3];
                for (int a = 0; a < qnx; ++a)
                    for (int b = 0; b < qny; ++b)
                        Sol[(size_t)(qi0 + a) * NY + (qj0 + b)] = all[displs[q] + (size_t)a * qny + b];
            }
            for (int i = 0; i <= M; ++i) {
                Sol[(size_t)i * NY]     = v0_ext(P.A1 + i * h1, P.A2);
                Sol[(size_t)i * NY + N] = v0_ext(P.A1 + i * h1, P.B2);
            }
            for (int j = 0; j <= N; ++j) {
                Sol[j]                  = v0_ext(P.A1, P.A2 + j * h2);
                Sol[(size_t)M * NY + j] = v0_ext(P.B1, P.A2 + j * h2);
            }
            FILE *fp = std::fopen(P.out, "w");
            if (fp) {
                std::fprintf(fp, "# M=%d N=%d fvar=%d box=%g %g %g %g ; columns: x y w inD\n",
                             M, N, P.fvar, P.A1, P.B1, P.A2, P.B2);
                for (int i = 0; i <= M; ++i)
                    for (int j = 0; j <= N; ++j) {
                        double x = P.A1 + i * h1, y = P.A2 + j * h2;
                        std::fprintf(fp, "%.10f %.10f %.15e %d\n", x, y, Sol[(size_t)i * NY + j], in_D(x, y));
                    }
                std::fclose(fp);
            } else {
                std::perror(P.out);
            }
        }
    }

    size_t my_gpu_bytes = G.gpu_bytes;
    int my_stride = G.stride, my_gx = G.gx, my_gy = G.gy;
    GpuTiming my_tm = G.tm;
    gpu_free(&G);

    /* сбор максимумов таймеров по всем процессам */
    double t_fin_loc = wtime() - t_fin0;
    double b_loc[10] = {
        t_init_full, my_tm.t_loop_A, my_tm.t_loop_wr, my_tm.t_loop_p,
        my_tm.t_d2h_iter, my_tm.t_d2h_final, my_tm.t_h2d_iter,
        g_tmpi_halo, g_tmpi_ar, t_fin_loc
    };
    double b_max[10];
    MPI_Reduce(b_loc, b_max, 10, MPI_DOUBLE, MPI_MAX, 0, L.comm);
    double tcomm_max = 0.0, tcomm_min = 0.0;
    MPI_Reduce(&g_tcomm_all, &tcomm_max, 1, MPI_DOUBLE, MPI_MAX, 0, L.comm);
    MPI_Reduce(&g_tcomm_all, &tcomm_min, 1, MPI_DOUBLE, MPI_MIN, 0, L.comm);

    if (std::getenv("DIAG")) {
        int info_i[4] = {local_rank, gpu_id, pci_dom, pci_bus};
        double info_d[2] = {(t2 - t1) - g_tcomm_all, g_tcomm_all};
        char hn[64];
        std::memset(hn, 0, sizeof(hn));
        gethostname(hn, sizeof(hn) - 1);
        std::vector<int>    all_i(rank ? 1 : 4 * size);
        std::vector<double> all_d(rank ? 1 : 2 * size);
        std::vector<char>   all_h(rank ? 1 : 64 * size);
        MPI_Gather(info_i, 4, MPI_INT,    &all_i[0], 4, MPI_INT,    0, L.comm);
        MPI_Gather(info_d, 2, MPI_DOUBLE, &all_d[0], 2, MPI_DOUBLE, 0, L.comm);
        MPI_Gather(hn,    64, MPI_CHAR,   &all_h[0], 64, MPI_CHAR,  0, L.comm);
        if (!rank) {
            for (int q = 0; q < size; ++q) {
                int qc[2];
                MPI_Cart_coords(L.comm, q, 2, qc);
                std::printf("diag rank=%d coords=(%d,%d) host=%.24s local_rank=%d gpu=%d pci=%04x:%02x compute=%.4f comm=%.4f\n",
                            q, qc[0], qc[1], &all_h[64 * q],
                            all_i[4 * q], all_i[4 * q + 1], all_i[4 * q + 2], all_i[4 * q + 3],
                            all_d[2 * q], all_d[2 * q + 1]);
            }
        }
    }

    MPI_Comm_free(&L.comm);
    MPI_Finalize();
    double t_wall_total = wtime() - t_prog0;

    if (!rank) {
        double gb_used  = (double)my_gpu_bytes / (1024.0 * 1024.0 * 1024.0);
        double gb_total = (double)dev_mem_total / (1024.0 * 1024.0 * 1024.0);
        std::printf("version=mpi_cuda procs=%d gpus=%d decomp=%dx%d M=%d N=%d fvar=%d maxit=%ld h1=%.6g h2=%.6g eps=%.6g delta=%.3g\n",
                    size, size, Px, Py, M, N, P.fvar, P.maxit, h1, h2, eps, P.delta);
        std::printf("gpu_device=%s dev_count_per_node=%d gpu_mem_gb=%.3f/%.2f grid=%dx%d block=32x8 stride=%d shared_mem=0\n",
                    gpu_name, dev_count, gb_used, gb_total, my_gx, my_gy, my_stride);
        std::printf("iterations=%ld restarts=%ld converged=%d last_diff=%.6e J=%.12e\n",
                    it, restarts, converged, diff, J);
        std::printf("norm_C(w)=%.10f max|w-v0|_fictitious=%.3e\n", glob2[0], glob2[1]);
        std::printf("time_setup=%.6f time_solve=%.6f time_total=%.6f\n", t1 - t0, t2 - t1, t2 - t0);
        std::printf("time_comm_max=%.6f time_comm_min=%.6f\n", tcomm_max, tcomm_min);
        std::printf("breakdown init=%.6f loop_A=%.6f loop_wr=%.6f loop_p=%.6f d2h_iter=%.6f d2h_final=%.6f h2d_iter=%.6f mpi_halo=%.6f mpi_allreduce=%.6f finalize=%.6f wall_total=%.6f\n",
                    b_max[0], b_max[1], b_max[2], b_max[3],
                    b_max[4], b_max[5], b_max[6],
                    b_max[7], b_max[8], b_max[9], t_wall_total);
    }
    return 0;
}
