/**
 * Tri croissant d'un tableau d'entiers, réparti entre les threads OpenMP.
 */

#ifndef PARALLEL_SORT_H
#define PARALLEL_SORT_H

// En dessous de cette taille, un seul qsort suffit
#define PARALLEL_SORT_THRESHOLD 10000

int compare_int(const void *a, const void *b);

/**
 * Chaque thread trie une section avec qsort, puis les sections sont fusionnées
 * deux à deux jusqu'à n'en former qu'une. Demande un tampon de même taille que
 * le tableau ; s'il ne peut pas être alloué, le tri se fait avec un seul qsort.
 */
void parallel_sort(int *arr, int size);

#endif
