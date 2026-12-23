/**
 * Compare parallel_sort à qsort, sans MPI : plusieurs nombres de threads,
 * tailles autour du seuil et non divisibles, données défavorables.
 */

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

#include "parallel_sort.h"

enum { RANDOM, SORTED, REVERSED, CONSTANT, FEW_VALUES, EXTREMES, NUM_PATTERNS };

static const char *const pattern_names[NUM_PATTERNS] = {
    "aléatoire", "trié", "inversé", "constant", "peu de valeurs", "extrêmes"
};

static int value_at(int pattern, int i, int size, unsigned int *seed) {
    switch (pattern) {
        case SORTED:     return i;
        case REVERSED:   return size - i;
        case CONSTANT:   return 7;
        case FEW_VALUES: return rand_r(seed) % 3;
        case EXTREMES:   return (rand_r(seed) % 2) ? INT_MAX : INT_MIN;
        default:         return rand_r(seed);
    }
}

int main(void) {
    const int threads[] = {1, 2, 3, 5, 8};
    const int sizes[] = {0, 1, PARALLEL_SORT_THRESHOLD, PARALLEL_SORT_THRESHOLD + 1, 100003};
    const int num_threads = sizeof(threads) / sizeof(threads[0]);
    const int num_sizes = sizeof(sizes) / sizeof(sizes[0]);
    int failures = 0;

    for (int t = 0; t < num_threads; t++) {
        omp_set_num_threads(threads[t]);
        for (int n = 0; n < num_sizes; n++) {
            int size = sizes[n];
            size_t bytes = (size_t)size * sizeof(int);
            for (int pattern = 0; pattern < NUM_PATTERNS; pattern++) {
                unsigned int seed = 42;
                int *actual = malloc(bytes + 1);
                int *expected = malloc(bytes + 1);
                if (actual == NULL || expected == NULL) {
                    fprintf(stderr, "Erreur d'allocation mémoire\n");
                    return 2;
                }
                for (int i = 0; i < size; i++) {
                    actual[i] = value_at(pattern, i, size, &seed);
                }
                memcpy(expected, actual, bytes);

                parallel_sort(actual, size);
                qsort(expected, size, sizeof(int), compare_int);

                if (memcmp(actual, expected, bytes) != 0) {
                    printf("Écart : T=%d N=%d, %s\n",
                           threads[t], size, pattern_names[pattern]);
                    failures++;
                }
                free(actual);
                free(expected);
            }
        }
    }

    printf("Valeurs correctes: %s\n", failures == 0 ? "OUI" : "NON");
    return failures == 0 ? 0 : 1;
}
