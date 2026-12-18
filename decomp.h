/*
 * decomp.h -- двумерное разбиение прямоугольника Pi на домены (п. 4 задания).
 *
 * Сетка имеет M x N точек (как в таблицах: «Число точек сетки (M x N)»):
 * по x разбивается множество индексов i = 1..M, по y -- j = 1..N
 * (узлы i = M, j = N лежат на Gamma; они входят в последний домен,
 * но не являются неизвестными -- там действует условие (13)).
 *
 * Требования:
 *  (а) в каждом домене отношение числа узлов по x и по y лежит в [1/2, 2];
 *  (б) числа узлов по x (и по y) любых двух доменов отличаются не более чем на 1.
 * (б) обеспечивается равномерной раздачей остатка: размер = M/Px или M/Px + 1.
 * Из всех P = Px*Py, удовлетворяющих (а), выбирается разбиение с минимальной
 * суммарной длиной внутренних границ (Px-1)*N + (Py-1)*M -- т.е. с минимальным
 * объёмом обменов.
 */
#ifndef DECOMP_H
#define DECOMP_H

/* размер и начало куска c из n элементов, разбитых на parts частей (нумерация с 1) */
static inline void chunk(int n, int parts, int c, int &start, int &size)
{
    int base = n / parts, rem = n % parts;
    size  = base + (c < rem ? 1 : 0);
    start = 1 + c * base + (c < rem ? c : rem);
}

/* проверка условия (а) для всех доменов разбиения Px x Py */
static inline int decomp_ok(int M, int N, int Px, int Py)
{
    if (Px > M || Py > N) return 0;
    int nxmin = M / Px, nxmax = nxmin + (M % Px ? 1 : 0);
    int nymin = N / Py, nymax = nymin + (N % Py ? 1 : 0);
    if (nxmin < 1 || nymin < 1) return 0;
    /* худшие сочетания размеров: nx/ny <= 2 и nx/ny >= 1/2 */
    if (nxmax > 2 * nymin) return 0;
    if (nymax > 2 * nxmin) return 0;
    return 1;
}

/* выбирает Px, Py; возвращает 0 при успехе, 1 если допустимого разбиения нет */
static inline int choose_decomp(int M, int N, int P, int &Px, int &Py)
{
    long best = -1;
    for (int px = 1; px <= P; ++px) {
        if (P % px) continue;
        int py = P / px;
        if (!decomp_ok(M, N, px, py)) continue;
        long cost = (long)(px - 1) * N + (long)(py - 1) * M;
        if (best < 0 || cost < best) { best = cost; Px = px; Py = py; }
    }
    return best < 0;
}

#endif
