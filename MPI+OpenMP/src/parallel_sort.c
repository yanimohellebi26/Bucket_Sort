#include "parallel_sort.h"

#include <stdlib.h>

#ifdef _OPENMP
#include <omp.h>
#include <string.h>
#endif

int compare_int(const void *a, const void *b) {
    int x = *(const int *)a;
    int y = *(const int *)b;
    return (x > y) - (x < y);
}

#ifdef _OPENMP

static int min_int(int a, int b) { return a < b ? a : b; }
static int max_int(int a, int b) { return a > b ? a : b; }

// Début de la part i quand on coupe size éléments en parts presque égales
static int split(int size, int i, int parts) {
    return (int)((long long)size * i / parts);
}

/**
 * Nombre d'éléments de a parmi les k premiers de la fusion de a et b.
 * À valeur égale, a passe avant b.
 */
static int corank(int k, const int *a, int na, const int *b, int nb) {
    int low = max_int(0, k - nb);
    int high = min_int(k, na);

    while (low < high) {
        int i = low + (high - low) / 2;
        if (a[i] <= b[k - i - 1]) {
            low = i + 1;
        } else {
            high = i;
        }
    }
    return low;
}

/**
 * Écrit dans out les éléments de rang from à to (exclu) de la fusion de a et b.
 */
static void merge_range(const int *a, int na, const int *b, int nb,
                        int from, int to, int *out) {
    int i = corank(from, a, na, b, nb);
    int i_end = corank(to, a, na, b, nb);
    int j = from - i;
    int j_end = to - i_end;

    while (i < i_end && j < j_end) {
        *out++ = (a[i] <= b[j]) ? a[i++] : b[j++];
    }
    memcpy(out, a + i, (size_t)(i_end - i) * sizeof(int));
    out += i_end - i;
    memcpy(out, b + j, (size_t)(j_end - j) * sizeof(int));
}

/**
 * Fusionne deux à deux les sections triées de src vers dst.
 * bounds[s] est le début de la section s, bounds[sections] la taille totale.
 *
 * Le travail est partagé selon la sortie : chaque part écrit le même nombre
 * d'éléments, quelle que soit la paire dont ils viennent. Tous les threads
 * travaillent donc aussi au dernier tour, où il ne reste qu'une paire.
 */
static void merge_round(const int *src, int *dst, const int *bounds,
                        int sections, int parts) {
    int size = bounds[sections];

    #pragma omp parallel for schedule(static, 1)
    for (int p = 0; p < parts; p++) {
        int part_start = split(size, p, parts);
        int part_end = split(size, p + 1, parts);

        for (int s = 0; s < sections; s += 2) {
            int start = bounds[s];
            int middle = bounds[s + 1];
            // Section sans voisine : fusion avec une section vide, donc copie
            int end = bounds[min_int(s + 2, sections)];
            int from = max_int(part_start, start);
            int to = min_int(part_end, end);

            if (from < to) {
                merge_range(src + start, middle - start,
                            src + middle, end - middle,
                            from - start, to - start, dst + from);
            }
        }
    }
}

void parallel_sort(int *arr, int size) {
    int parts = omp_get_max_threads();
    int *buffer = NULL;
    int *bounds = NULL;

    if (size > PARALLEL_SORT_THRESHOLD && parts > 1) {
        buffer = malloc((size_t)size * sizeof(int));
        bounds = malloc((size_t)(parts + 1) * sizeof(int));
    }
    if (buffer == NULL || bounds == NULL) {
        free(buffer);
        free(bounds);
        qsort(arr, size, sizeof(int), compare_int);
        return;
    }

    for (int s = 0; s <= parts; s++) {
        bounds[s] = split(size, s, parts);
    }

    #pragma omp parallel for schedule(static, 1)
    for (int s = 0; s < parts; s++) {
        qsort(arr + bounds[s], bounds[s + 1] - bounds[s], sizeof(int), compare_int);
    }

    int *src = arr;
    int *dst = buffer;
    int sections = parts;

    while (sections > 1) {
        merge_round(src, dst, bounds, sections, parts);

        // Une section sur deux disparaît
        int merged = (sections + 1) / 2;
        for (int s = 0; s < merged; s++) {
            bounds[s] = bounds[2 * s];
        }
        bounds[merged] = size;
        sections = merged;

        int *previous = src;
        src = dst;
        dst = previous;
    }

    // Après un nombre impair de tours, le résultat est dans le tampon
    if (src != arr) {
        #pragma omp parallel for schedule(static, 1)
        for (int p = 0; p < parts; p++) {
            int from = split(size, p, parts);
            int to = split(size, p + 1, parts);
            memcpy(arr + from, src + from, (size_t)(to - from) * sizeof(int));
        }
    }

    free(buffer);
    free(bounds);
}

#else

void parallel_sort(int *arr, int size) {
    qsort(arr, size, sizeof(int), compare_int);
}

#endif
