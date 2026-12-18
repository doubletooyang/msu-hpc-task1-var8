/*
 * problem.h -- общая часть для всех версий программы (seq / omp / mpi / hybrid / mpi_cuda).
 *
 * Задача 1 (Мокин А.Ю.), вариант 8: область-сапожок
 *     D = {(x,y): -1 < x,y < 1} \ {(x,y): 0 <= x,y <= 1},
 *     -Laplace(u) = f = 1 в D,   u = phi = sin(x+y) на границе gamma.
 *
 * Расширение для Этапа 4 (Task_GPU_2026.docx):
 *   - добавлен параметр -maxit K (0 = до сходимости delta=1e-6; K > 0 = фиксированное
 *     число итераций для замеров на крупных сетках, занимающих почти всю память GPU).
 */
#ifndef PROBLEM_H
#define PROBLEM_H

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/time.h>
#include <vector>

struct Params {
    int    M, N;        /* число отрезков сетки по x и y: x_i = A1 + i*h1, i = 0..M */
    double A1, B1, A2, B2;
    int    fvar;        /* 0 -- формула (5), 1 -- непрерывное продолжение f */
    double delta;       /* точность итераций, критерий (16): ||w^{k+1}-w^k||_E < delta */
    double jtol;        /* допуск при проверке монотонности J (относительный) */
    long   maxit;       /* 0 -- (M-1)*(N-1), >0 -- принудительный лимит итераций */
    const char *out;    /* файл для решения (NULL -- не писать) */
    int    quiet;
};

static void usage(const char *prog)
{
    std::fprintf(stderr,
        "usage: %s M N [-f 0|1] [-d delta] [-maxit K] [-box A1 B1 A2 B2] [-o file] [-jtol t] [-q]\n"
        "  M N      : number of grid intervals in x and y (grid (M+1)x(N+1))\n"
        "  -f 0|1   : 0 = F by formula (5) (default), 1 = continuous extension F=1\n"
        "  -d       : delta in stopping criterion (16), default 1e-6\n"
        "  -maxit K : cap iterations at K (0 = default (M-1)*(N-1))\n"
        "  -box     : rectangle Pi, default -1.25 1.25 -1.25 1.25\n"
        "  -o file  : write solution x y w inD to file\n", prog);
}

static int parse_params(int argc, char **argv, Params &p)
{
    p.M = p.N = 0;
    p.A1 = -1.25; p.B1 = 1.25; p.A2 = -1.25; p.B2 = 1.25;
    p.fvar = 0; p.delta = 1e-6; p.jtol = 1e-12; p.maxit = 0; p.out = 0; p.quiet = 0;
    if (argc < 3) return 1;
    p.M = std::atoi(argv[1]);
    p.N = std::atoi(argv[2]);
    for (int k = 3; k < argc; ++k) {
        if (!std::strcmp(argv[k], "-f") && k + 1 < argc)          p.fvar  = std::atoi(argv[++k]);
        else if (!std::strcmp(argv[k], "-d") && k + 1 < argc)     p.delta = std::atof(argv[++k]);
        else if (!std::strcmp(argv[k], "-jtol") && k + 1 < argc)  p.jtol  = std::atof(argv[++k]);
        else if (!std::strcmp(argv[k], "-maxit") && k + 1 < argc) p.maxit = std::atol(argv[++k]);
        else if (!std::strcmp(argv[k], "-o") && k + 1 < argc)     p.out   = argv[++k];
        else if (!std::strcmp(argv[k], "-q"))                     p.quiet = 1;
        else if (!std::strcmp(argv[k], "-box") && k + 4 < argc) {
            p.A1 = std::atof(argv[++k]); p.B1 = std::atof(argv[++k]);
            p.A2 = std::atof(argv[++k]); p.B2 = std::atof(argv[++k]);
        } else return 1;
    }
    if (p.M < 2 || p.N < 2 || (p.fvar != 0 && p.fvar != 1) || p.maxit < 0) return 1;
    if (!(p.A1 < -1.0 && p.B1 > 1.0 && p.A2 < -1.0 && p.B2 > 1.0)) {
        std::fprintf(stderr, "error: closure of D must lie strictly inside Pi\n");
        return 1;
    }
    return 0;
}

static inline double f_rhs(double, double) { return 1.0; }
static inline double phi_bc(double x, double y) { return std::sin(x + y); }
static inline double v0_ext(double x, double y) { return std::sin(x + y); }

static inline int in_D(double x, double y)
{
    if (!(x > -1.0 && x < 1.0 && y > -1.0 && y < 1.0)) return 0;
    if (x >= 0.0 && y >= 0.0) return 0;
    return 1;
}

static inline double overlap(double a, double b, double c, double d)
{
    double lo = a > c ? a : c, hi = b < d ? b : d;
    return hi > lo ? hi - lo : 0.0;
}

static inline double cell_area_in_D(double x, double y, double h1, double h2)
{
    double xl = x - 0.5 * h1, xr = x + 0.5 * h1;
    double yl = y - 0.5 * h2, yr = y + 0.5 * h2;
    double big   = overlap(xl, xr, -1.0, 1.0) * overlap(yl, yr, -1.0, 1.0);
    double small = overlap(xl, xr,  0.0, 1.0) * overlap(yl, yr,  0.0, 1.0);
    return big - small;
}

static inline void node_coeffs(double x, double y, double h1, double h2, double eps,
                               int fvar, double &Q, double &F)
{
    double hh = h1 * h2;
    double S  = cell_area_in_D(x, y, h1, h2);
    if (S < 0.0) S = 0.0;
    if (S > hh)  S = hh;
    Q = (hh - S) / hh / (eps * eps);
    if (fvar == 1) {
        F = f_rhs(x, y);
    } else if (S >= hh * (1.0 - 1e-12)) {
        F = f_rhs(x, y);
    } else {
        F = S / hh * f_rhs(x, y);
    }
}

static inline void carve_arrays(std::vector<double> &buf, size_t SZ, int n, double **ptrs)
{
    const size_t PAGE = 8192;                         /* 64 КБ в элементах double */
    size_t stride = ((SZ + PAGE - 1) / PAGE) * PAGE + 1040;
    if (std::getenv("NOPAD")) stride = ((SZ + PAGE - 1) / PAGE) * PAGE;
    buf.assign(stride * (size_t)n + 64, 0.0);
    for (int i = 0; i < n; ++i) ptrs[i] = &buf[0] + (size_t)i * stride;
}

static inline double wtime()
{
    struct timeval tv;
    gettimeofday(&tv, 0);
    return tv.tv_sec + 1e-6 * tv.tv_usec;
}

#endif
