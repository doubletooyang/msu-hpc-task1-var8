/*
 * omp.cpp -- OpenMP-версия с детальным профилированием (п. 8, 10 Task_GPU_2026).
 */
#include "problem.h"
#include <vector>
#include <omp.h>

int main(int argc, char **argv)
{
    double t_prog0 = omp_get_wtime();
    Params P;
    if (parse_params(argc, argv, P)) { usage(argv[0]); return 1; }
    const int M = P.M, N = P.N;
    const double h1 = (P.B1 - P.A1) / M, h2 = (P.B2 - P.A2) / N;
    const double h = h1 > h2 ? h1 : h2;
    const double eps = h * h;
    const double ih1 = 1.0 / (h1 * h1), ih2 = 1.0 / (h2 * h2), hh = h1 * h2;
    const int NY = N + 1;
    const size_t SZ = (size_t)(M + 1) * (size_t)(N + 1);
#define ID(i, j) ((size_t)(i) * (size_t)NY + (size_t)(j))

    double t0 = omp_get_wtime();

    std::vector<double> arena;
    double *ga[8];
    carve_arrays(arena, SZ, 8, ga);
    double *w = ga[0], *r = ga[1], *z = ga[2], *p = ga[3], *Ap = ga[4];
    double *B = ga[5], *Q = ga[6], *Dg = ga[7];
    for (size_t k = 0; k < SZ; ++k) Dg[k] = 1.0;

#pragma omp parallel for schedule(static)
    for (int i = 1; i < M; ++i)
        for (int j = 1; j < N; ++j) {
            double x = P.A1 + i * h1, y = P.A2 + j * h2, q, F;
            node_coeffs(x, y, h1, h2, eps, P.fvar, q, F);
            size_t k = ID(i, j);
            Q[k]  = q;
            Dg[k] = 2.0 * ih1 + 2.0 * ih2 + q;
            double b = F + q * v0_ext(x, y);
            if (i == 1)     b += ih1 * v0_ext(P.A1, y);
            if (i == M - 1) b += ih1 * v0_ext(P.B1, y);
            if (j == 1)     b += ih2 * v0_ext(x, P.A2);
            if (j == N - 1) b += ih2 * v0_ext(x, P.B2);
            B[k] = b;
        }

    double t1 = omp_get_wtime();
    double t_init_full = t1 - t_prog0;

    long maxit = (long)(M - 1) * (N - 1);
    if (P.maxit > 0 && P.maxit < maxit) maxit = P.maxit;
    long   it = 0, restarts = 0;
    double diff = 0.0, alpha, zr, Jprev = 0.0, J = 0.0;
    int    converged = 0, consecutive_restarts = 0;
    double t_loop_A = 0.0, t_loop_wr = 0.0, t_loop_p = 0.0;

    zr = 0.0;
#pragma omp parallel for schedule(static) reduction(+:zr)
    for (int i = 1; i < M; ++i)
        for (int j = 1; j < N; ++j) {
            size_t k = ID(i, j);
            r[k] = B[k];
            z[k] = r[k] / Dg[k];
            p[k] = z[k];
            zr += z[k] * r[k];
        }
    zr *= hh;

    while (it < maxit) {
        ++it;
        double ta = omp_get_wtime();
        double App = 0.0;
#pragma omp parallel for schedule(static) reduction(+:App)
        for (int i = 1; i < M; ++i)
            for (int j = 1; j < N; ++j) {
                size_t k = ID(i, j);
                double pk = p[k];
                double a = -(p[k + NY] - 2.0 * pk + p[k - NY]) * ih1
                           -(p[k + 1]  - 2.0 * pk + p[k - 1])  * ih2
                           + Q[k] * pk;
                Ap[k] = a;
                App += a * pk;
            }
        t_loop_A += omp_get_wtime() - ta;
        alpha = zr / (App * hh);

        double twr = omp_get_wtime();
        double pp = 0.0, Jsum = 0.0, zr_loc = 0.0;
#pragma omp parallel for schedule(static) reduction(+:pp,Jsum,zr_loc)
        for (int i = 1; i < M; ++i)
            for (int j = 1; j < N; ++j) {
                size_t k = ID(i, j);
                double pk = p[k];
                double wk = w[k] + alpha * pk;
                double rk = r[k] - alpha * Ap[k];
                double zk = rk / Dg[k];
                w[k] = wk; r[k] = rk; z[k] = zk;
                pp     += pk * pk;
                Jsum   += (B[k] + rk) * wk;
                zr_loc += zk * rk;
            }
        t_loop_wr += omp_get_wtime() - twr;
        diff = std::fabs(alpha) * std::sqrt(pp * hh);
        J    = -0.5 * Jsum * hh;

        if (J > Jprev + P.jtol * std::fabs(Jprev)) {
            ++restarts; ++consecutive_restarts;
            zr = 0.0;
#pragma omp parallel for schedule(static)
            for (int i = 1; i < M; ++i)
                for (int j = 1; j < N; ++j) w[ID(i, j)] -= alpha * p[ID(i, j)];
#pragma omp parallel for schedule(static) reduction(+:zr)
            for (int i = 1; i < M; ++i)
                for (int j = 1; j < N; ++j) {
                    size_t k = ID(i, j);
                    double aw = -((i + 1 < M ? w[k + NY] : 0.0) - 2.0 * w[k] + (i - 1 > 0 ? w[k - NY] : 0.0)) * ih1
                                -((j + 1 < N ? w[k + 1]  : 0.0) - 2.0 * w[k] + (j - 1 > 0 ? w[k - 1]  : 0.0)) * ih2
                                + Q[k] * w[k];
                    r[k] = B[k] - aw;
                    z[k] = r[k] / Dg[k];
                    p[k] = z[k];
                    zr += z[k] * r[k];
                }
            zr *= hh;
            if (consecutive_restarts >= 3) break;
            continue;
        }
        consecutive_restarts = 0;
        Jprev = J;
        if (diff < P.delta) { converged = 1; break; }
        if (it >= maxit) break;

        double zr_new = zr_loc * hh;
        double beta = zr_new / zr;
        zr = zr_new;
        double tp = omp_get_wtime();
#pragma omp parallel for schedule(static)
        for (int i = 1; i < M; ++i)
            for (int j = 1; j < N; ++j) {
                size_t k = ID(i, j);
                p[k] = z[k] + beta * p[k];
            }
        t_loop_p += omp_get_wtime() - tp;
    }

    double t2 = omp_get_wtime();
    double t_fin0 = t2;

    for (int i = 0; i <= M; ++i) {
        w[ID(i, 0)] = v0_ext(P.A1 + i * h1, P.A2);
        w[ID(i, N)] = v0_ext(P.A1 + i * h1, P.B2);
    }
    for (int j = 0; j <= N; ++j) {
        w[ID(0, j)] = v0_ext(P.A1, P.A2 + j * h2);
        w[ID(M, j)] = v0_ext(P.B1, P.A2 + j * h2);
    }

    double wC = 0.0, devFict = 0.0;
#pragma omp parallel for schedule(static) reduction(max:wC,devFict)
    for (int i = 1; i < M; ++i)
        for (int j = 1; j < N; ++j) {
            double x = P.A1 + i * h1, y = P.A2 + j * h2, v = w[ID(i, j)];
            if (std::fabs(v) > wC) wC = std::fabs(v);
            if (cell_area_in_D(x, y, h1, h2) <= 0.0) {
                double d = std::fabs(v - v0_ext(x, y));
                if (d > devFict) devFict = d;
            }
        }

    if (P.out) {
        FILE *fp = std::fopen(P.out, "w");
        if (!fp) { std::perror(P.out); return 1; }
        std::fprintf(fp, "# M=%d N=%d fvar=%d box=%g %g %g %g ; columns: x y w inD\n",
                     M, N, P.fvar, P.A1, P.B1, P.A2, P.B2);
        for (int i = 0; i <= M; ++i)
            for (int j = 0; j <= N; ++j) {
                double x = P.A1 + i * h1, y = P.A2 + j * h2;
                std::fprintf(fp, "%.10f %.10f %.15e %d\n", x, y, w[ID(i, j)], in_D(x, y));
            }
        std::fclose(fp);
    }

    double t_fin = omp_get_wtime() - t_fin0;
    double t_wall = omp_get_wtime() - t_prog0;

    std::printf("version=omp threads=%d M=%d N=%d fvar=%d maxit=%ld h1=%.6g h2=%.6g eps=%.6g delta=%.3g\n",
                omp_get_max_threads(), M, N, P.fvar, P.maxit, h1, h2, eps, P.delta);
    std::printf("iterations=%ld restarts=%ld converged=%d last_diff=%.6e J=%.12e\n",
                it, restarts, converged, diff, J);
    std::printf("norm_C(w)=%.10f max|w-v0|_fictitious=%.3e\n", wC, devFict);
    std::printf("time_setup=%.6f time_solve=%.6f time_total=%.6f\n", t1 - t0, t2 - t1, t2 - t0);
    std::printf("breakdown init=%.6f loop_A=%.6f loop_wr=%.6f loop_p=%.6f d2h_iter=0.000000 d2h_final=0.000000 h2d_iter=0.000000 mpi_halo=0.000000 mpi_allreduce=0.000000 finalize=%.6f wall_total=%.6f\n",
                t_init_full, t_loop_A, t_loop_wr, t_loop_p, t_fin, t_wall);
    return 0;
}
