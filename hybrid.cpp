/*
 * hybrid.cpp -- гибридная MPI+OpenMP версия с детальным профилированием (п. 8, 10 Task_GPU_2026).
 */
#include "problem.h"
#include "decomp.h"
#include <mpi.h>
#include <omp.h>
#include <sched.h>
#include <unistd.h>
#include <vector>

struct Local {
    int nx, ny, i0, j0;
    int NYL;
    int left, right, down, up;
    MPI_Comm comm;
    std::vector<double> sbuf, rbuf;
};
#define LID(li, lj) ((size_t)(li) * (size_t)L.NYL + (size_t)(lj))

static double g_tcomm = 0.0, g_thalo = 0.0, g_tar = 0.0;

static inline void ar_sum(Local &L, const double *sbuf, double *rbuf, int n)
{
    double t = MPI_Wtime();
    MPI_Allreduce(sbuf, rbuf, n, MPI_DOUBLE, MPI_SUM, L.comm);
    double dt = MPI_Wtime() - t;
    g_tar   += dt;
    g_tcomm += dt;
}

static void exchange(Local &L, double *u)
{
    double t_start = MPI_Wtime();
    const int nx = L.nx, ny = L.ny;
    MPI_Status st;
    MPI_Sendrecv(&u[LID(1, 1)],      ny, MPI_DOUBLE, L.left,  0,
                 &u[LID(nx + 1, 1)], ny, MPI_DOUBLE, L.right, 0, L.comm, &st);
    MPI_Sendrecv(&u[LID(nx, 1)],     ny, MPI_DOUBLE, L.right, 1,
                 &u[LID(0, 1)],      ny, MPI_DOUBLE, L.left,  1, L.comm, &st);
#pragma omp parallel for schedule(static)
    for (int li = 1; li <= nx; ++li) L.sbuf[li - 1] = u[LID(li, 1)];
    MPI_Sendrecv(&L.sbuf[0], nx, MPI_DOUBLE, L.down, 2,
                 &L.rbuf[0], nx, MPI_DOUBLE, L.up,   2, L.comm, &st);
    if (L.up != MPI_PROC_NULL)
        for (int li = 1; li <= nx; ++li) u[LID(li, ny + 1)] = L.rbuf[li - 1];
#pragma omp parallel for schedule(static)
    for (int li = 1; li <= nx; ++li) L.sbuf[li - 1] = u[LID(li, ny)];
    MPI_Sendrecv(&L.sbuf[0], nx, MPI_DOUBLE, L.up,   3,
                 &L.rbuf[0], nx, MPI_DOUBLE, L.down, 3, L.comm, &st);
    if (L.down != MPI_PROC_NULL)
        for (int li = 1; li <= nx; ++li) u[LID(li, 0)] = L.rbuf[li - 1];
    double dt = MPI_Wtime() - t_start;
    g_thalo += dt;
    g_tcomm += dt;
}

int main(int argc, char **argv)
{
    double t_prog0 = wtime();
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    Params P;
    if (parse_params(argc, argv, P)) {
        if (!rank) usage(argv[0]);
        MPI_Finalize(); return 1;
    }
    const int M = P.M, N = P.N;
    const double h1 = (P.B1 - P.A1) / M, h2 = (P.B2 - P.A2) / N;
    const double h = h1 > h2 ? h1 : h2;
    const double eps = h * h;
    const double ih1 = 1.0 / (h1 * h1), ih2 = 1.0 / (h2 * h2), hh = h1 * h2;

    int Px = 0, Py = 0;
    if (choose_decomp(M, N, size, Px, Py)) {
        if (!rank) std::fprintf(stderr, "error: no admissible decomposition for P=%d\n", size);
        MPI_Finalize(); return 1;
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
    L.NYL = L.ny + 2;
    const int nx = L.nx, ny = L.ny;
    const size_t SZ = (size_t)(nx + 2) * (size_t)(ny + 2);
    L.sbuf.assign(nx > 0 ? nx : 1, 0.0);
    L.rbuf.assign(nx > 0 ? nx : 1, 0.0);

    MPI_Barrier(L.comm);
    double t0 = MPI_Wtime();

    std::vector<double> arena;
    double *ga[8];
    carve_arrays(arena, SZ, 8, ga);
    double *w = ga[0], *r = ga[1], *z = ga[2], *p = ga[3], *Ap = ga[4];
    double *B = ga[5], *Q = ga[6], *Dg = ga[7];
    for (size_t k = 0; k < SZ; ++k) Dg[k] = 1.0;

#pragma omp parallel for schedule(static)
    for (int li = 1; li <= nx; ++li)
        for (int lj = 1; lj <= ny; ++lj) {
            int i = L.i0 + li - 1, j = L.j0 + lj - 1;
            double x = P.A1 + i * h1, y = P.A2 + j * h2, q, F;
            node_coeffs(x, y, h1, h2, eps, P.fvar, q, F);
            size_t k = LID(li, lj);
            Q[k] = q;
            Dg[k] = 2.0 * ih1 + 2.0 * ih2 + q;
            double b = F + q * v0_ext(x, y);
            if (i == 1)     b += ih1 * v0_ext(P.A1, y);
            if (i == M - 1) b += ih1 * v0_ext(P.B1, y);
            if (j == 1)     b += ih2 * v0_ext(x, P.A2);
            if (j == N - 1) b += ih2 * v0_ext(x, P.B2);
            B[k] = b;
        }

    MPI_Barrier(L.comm);
    double t1 = MPI_Wtime();
    double t_init_full = wtime() - t_prog0;

    long maxit = (long)(M - 1) * (N - 1);
    if (P.maxit > 0 && P.maxit < maxit) maxit = P.maxit;
    long   it = 0, restarts = 0;
    double diff = 0.0, alpha, zr, Jprev = 0.0, J = 0.0, loc, glob, s_loc;
    double loc3[3], glob3[3];
    int    converged = 0, consecutive_restarts = 0;
    double t_loop_A = 0.0, t_loop_wr = 0.0, t_loop_p = 0.0;

    s_loc = 0.0;
#pragma omp parallel for schedule(static) reduction(+:s_loc)
    for (int li = 1; li <= nx; ++li)
        for (int lj = 1; lj <= ny; ++lj) {
            size_t k = LID(li, lj);
            r[k] = B[k];
            z[k] = r[k] / Dg[k];
            p[k] = z[k];
            s_loc += z[k] * r[k];
        }
    loc = s_loc;
    ar_sum(L, &loc, &glob, 1);
    zr = glob * hh;

    while (it < maxit) {
        ++it;
        exchange(L, p);

        double ta = MPI_Wtime();
        s_loc = 0.0;
#pragma omp parallel for schedule(static) reduction(+:s_loc)
        for (int li = 1; li <= nx; ++li)
            for (int lj = 1; lj <= ny; ++lj) {
                size_t k = LID(li, lj);
                double pk = p[k];
                double a = -(p[k + L.NYL] - 2.0 * pk + p[k - L.NYL]) * ih1
                           -(p[k + 1]     - 2.0 * pk + p[k - 1])     * ih2
                           + Q[k] * pk;
                Ap[k] = a;
                s_loc += a * pk;
            }
        t_loop_A += MPI_Wtime() - ta;
        loc = s_loc;
        ar_sum(L, &loc, &glob, 1);
        alpha = zr / (glob * hh);

        double twr = MPI_Wtime();
        double spp = 0.0, sJ = 0.0, szr = 0.0;
#pragma omp parallel for schedule(static) reduction(+:spp,sJ,szr)
        for (int li = 1; li <= nx; ++li)
            for (int lj = 1; lj <= ny; ++lj) {
                size_t k = LID(li, lj);
                double pk = p[k];
                double wk = w[k] + alpha * pk;
                double rk = r[k] - alpha * Ap[k];
                double zk = rk / Dg[k];
                w[k] = wk; r[k] = rk; z[k] = zk;
                spp += pk * pk;
                sJ  += (B[k] + rk) * wk;
                szr += zk * rk;
            }
        t_loop_wr += MPI_Wtime() - twr;
        loc3[0] = spp; loc3[1] = sJ; loc3[2] = szr;
        ar_sum(L, loc3, glob3, 3);
        diff = std::fabs(alpha) * std::sqrt(glob3[0] * hh);
        J    = -0.5 * glob3[1] * hh;

        if (J > Jprev + P.jtol * std::fabs(Jprev)) {
            ++restarts; ++consecutive_restarts;
#pragma omp parallel for schedule(static)
            for (int li = 1; li <= nx; ++li)
                for (int lj = 1; lj <= ny; ++lj) w[LID(li, lj)] -= alpha * p[LID(li, lj)];
            exchange(L, w);
            s_loc = 0.0;
#pragma omp parallel for schedule(static) reduction(+:s_loc)
            for (int li = 1; li <= nx; ++li)
                for (int lj = 1; lj <= ny; ++lj) {
                    size_t k = LID(li, lj);
                    double aw = -(w[k + L.NYL] - 2.0 * w[k] + w[k - L.NYL]) * ih1
                                -(w[k + 1]     - 2.0 * w[k] + w[k - 1])     * ih2
                                + Q[k] * w[k];
                    r[k] = B[k] - aw;
                    z[k] = r[k] / Dg[k];
                    p[k] = z[k];
                    s_loc += z[k] * r[k];
                }
            loc = s_loc;
            ar_sum(L, &loc, &glob, 1);
            zr = glob * hh;
            if (consecutive_restarts >= 3) break;
            continue;
        }
        consecutive_restarts = 0;
        Jprev = J;
        if (diff < P.delta) { converged = 1; break; }
        if (it >= maxit) break;

        double zr_new = glob3[2] * hh;
        double beta = zr_new / zr;
        zr = zr_new;
        double tp = MPI_Wtime();
#pragma omp parallel for schedule(static)
        for (int li = 1; li <= nx; ++li)
            for (int lj = 1; lj <= ny; ++lj) {
                size_t k = LID(li, lj);
                p[k] = z[k] + beta * p[k];
            }
        t_loop_p += MPI_Wtime() - tp;
    }

    MPI_Barrier(L.comm);
    double t2 = MPI_Wtime();
    double t_fin0 = wtime();

    double wC = 0.0, devFict = 0.0;
#pragma omp parallel for schedule(static) reduction(max:wC,devFict)
    for (int li = 1; li <= nx; ++li)
        for (int lj = 1; lj <= ny; ++lj) {
            int i = L.i0 + li - 1, j = L.j0 + lj - 1;
            double x = P.A1 + i * h1, y = P.A2 + j * h2, v = w[LID(li, lj)];
            if (std::fabs(v) > wC) wC = std::fabs(v);
            if (cell_area_in_D(x, y, h1, h2) <= 0.0) {
                double d = std::fabs(v - v0_ext(x, y));
                if (d > devFict) devFict = d;
            }
        }
    double loc2[2] = {wC, devFict}, glob2[2] = {0.0, 0.0};
    MPI_Reduce(loc2, glob2, 2, MPI_DOUBLE, MPI_MAX, 0, L.comm);

    if (P.out) {
        int meta[4] = {L.i0, L.j0, nx, ny};
        std::vector<int> allmeta(rank ? 1 : 4 * size);
        MPI_Gather(meta, 4, MPI_INT, &allmeta[0], 4, MPI_INT, 0, L.comm);
        std::vector<double> mine((size_t)nx * ny > 0 ? (size_t)nx * ny : 1);
        for (int li = 1; li <= nx; ++li)
            for (int lj = 1; lj <= ny; ++lj) mine[(size_t)(li - 1) * ny + (lj - 1)] = w[LID(li, lj)];
        std::vector<int> counts(rank ? 1 : size), displs(rank ? 1 : size);
        std::vector<double> all;
        if (!rank) {
            int tot = 0;
            for (int q = 0; q < size; ++q) { counts[q] = allmeta[4*q+2] * allmeta[4*q+3]; displs[q] = tot; tot += counts[q]; }
            all.resize(tot > 0 ? tot : 1);
        }
        MPI_Gatherv(&mine[0], nx * ny, MPI_DOUBLE, rank ? 0 : &all[0], &counts[0], &displs[0],
                    MPI_DOUBLE, 0, L.comm);
        if (!rank) {
            const int NY = N + 1;
            std::vector<double> G((size_t)(M + 1) * NY, 0.0);
            for (int q = 0; q < size; ++q) {
                int qi0 = allmeta[4*q], qj0 = allmeta[4*q+1], qnx = allmeta[4*q+2], qny = allmeta[4*q+3];
                for (int a = 0; a < qnx; ++a)
                    for (int b = 0; b < qny; ++b)
                        G[(size_t)(qi0 + a) * NY + (qj0 + b)] = all[displs[q] + (size_t)a * qny + b];
            }
            for (int i = 0; i <= M; ++i) {
                G[(size_t)i * NY]     = v0_ext(P.A1 + i * h1, P.A2);
                G[(size_t)i * NY + N] = v0_ext(P.A1 + i * h1, P.B2);
            }
            for (int j = 0; j <= N; ++j) {
                G[j]                  = v0_ext(P.A1, P.A2 + j * h2);
                G[(size_t)M * NY + j] = v0_ext(P.B1, P.A2 + j * h2);
            }
            FILE *fp = std::fopen(P.out, "w");
            if (fp) {
                std::fprintf(fp, "# M=%d N=%d fvar=%d box=%g %g %g %g ; columns: x y w inD\n",
                             M, N, P.fvar, P.A1, P.B1, P.A2, P.B2);
                for (int i = 0; i <= M; ++i)
                    for (int j = 0; j <= N; ++j) {
                        double x = P.A1 + i * h1, y = P.A2 + j * h2;
                        std::fprintf(fp, "%.10f %.10f %.15e %d\n", x, y, G[(size_t)i * NY + j], in_D(x, y));
                    }
                std::fclose(fp);
            } else std::perror(P.out);
        }
    }

    double t_fin_loc = wtime() - t_fin0;
    double b_loc[7] = {t_init_full, t_loop_A, t_loop_wr, t_loop_p, g_thalo, g_tar, t_fin_loc};
    double b_max[7];
    MPI_Reduce(b_loc, b_max, 7, MPI_DOUBLE, MPI_MAX, 0, L.comm);
    double tcomm_max = 0.0, tcomm_min = 0.0;
    MPI_Reduce(&g_tcomm, &tcomm_max, 1, MPI_DOUBLE, MPI_MAX, 0, L.comm);
    MPI_Reduce(&g_tcomm, &tcomm_min, 1, MPI_DOUBLE, MPI_MIN, 0, L.comm);

    int nthreads = omp_get_max_threads();
    MPI_Comm_free(&L.comm);
    MPI_Finalize();
    double t_wall = wtime() - t_prog0;

    if (!rank) {
        std::printf("version=hybrid procs=%d threads=%d decomp=%dx%d M=%d N=%d fvar=%d maxit=%ld h1=%.6g h2=%.6g eps=%.6g delta=%.3g\n",
                    size, nthreads, Px, Py, M, N, P.fvar, P.maxit, h1, h2, eps, P.delta);
        std::printf("iterations=%ld restarts=%ld converged=%d last_diff=%.6e J=%.12e\n",
                    it, restarts, converged, diff, J);
        std::printf("norm_C(w)=%.10f max|w-v0|_fictitious=%.3e\n", glob2[0], glob2[1]);
        std::printf("time_setup=%.6f time_solve=%.6f time_total=%.6f\n", t1 - t0, t2 - t1, t2 - t0);
        std::printf("time_comm_max=%.6f time_comm_min=%.6f\n", tcomm_max, tcomm_min);
        std::printf("breakdown init=%.6f loop_A=%.6f loop_wr=%.6f loop_p=%.6f d2h_iter=0.000000 d2h_final=0.000000 h2d_iter=0.000000 mpi_halo=%.6f mpi_allreduce=%.6f finalize=%.6f wall_total=%.6f\n",
                    b_max[0], b_max[1], b_max[2], b_max[3], b_max[4], b_max[5], b_max[6], t_wall);
    }
    return 0;
}
