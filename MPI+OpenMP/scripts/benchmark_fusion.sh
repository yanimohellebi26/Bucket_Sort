#!/bin/bash
# Mesure le Bucket Sort hybride avant et après la fusion parallèle, sur la même
# machine et avec les mêmes options de compilation.
#
# « avant » est le code du commit 086fcbe, qui retriait tout le bucket avec
# qsort après le tri des sections. Il est extrait de l'historique git : il faut
# un clone complet.
#
# Réglages : SIZES, CONFIGS (« processus x threads ») et RUNS, par exemple
#   RUNS=2 SIZES="1000000" CONFIGS="1x4 2x2" scripts/benchmark_fusion.sh

set -euo pipefail
export LC_ALL=C

cd "$(dirname "${BASH_SOURCE[0]}")/.."

BEFORE_COMMIT=086fcbe
CFLAGS="${CFLAGS:--Wall -O3 -std=c99 -fopenmp}"
RESULTS_DIR="${RESULTS_DIR:-results}"
RUNS="${RUNS:-5}"
read -ra SIZES <<< "${SIZES:-1000000 10000000}"
read -ra CONFIGS <<< "${CONFIGS:-1x1 1x2 1x4 1x8 2x4 4x2}"

RAW="$RESULTS_DIR/fusion_mesures.csv"
SUMMARY="$RESULTS_DIR/fusion_resume.csv"
MACHINE="$RESULTS_DIR/fusion_machine.txt"

mkdir -p bin "$RESULTS_DIR"

if ! git show "$BEFORE_COMMIT:MPI+OpenMPI/src/bucket_sort_hybrid.c" > bin/avant.c; then
    echo "Commit $BEFORE_COMMIT introuvable : lancer « git fetch --unshallow »." >&2
    exit 1
fi
read -ra FLAGS <<< "$CFLAGS"
mpicc "${FLAGS[@]}" -o bin/bucket_sort_avant bin/avant.c
mpicc "${FLAGS[@]}" -o bin/bucket_sort_apres src/bucket_sort_hybrid.c src/parallel_sort.c

{
    echo "Date : $(date +%F)"
    echo "Cœurs utilisables : $(nproc)"
    lscpu | grep -E '^(Architecture|Model name|CPU\(s\)|Thread|Core|Socket|NUMA node\(s\)|L[23])'
    grep MemTotal /proc/meminfo
    uname -sr
    mpicc --version | sed -n 1p
    mpirun --version | sed -n 1p
    getconf GNU_LIBC_VERSION
    echo "CFLAGS : $CFLAGS"
    echo "Charge au départ : $(cut -d' ' -f1-3 /proc/loadavg)"
} > "$MACHINE"
cat "$MACHINE"
echo ""

echo "version,mpi_procs,omp_threads,size,run,time,comp_time,comm_time" > "$RAW"

for SIZE in "${SIZES[@]}"; do
    for CONFIG in "${CONFIGS[@]}"; do
        NP="${CONFIG%x*}"
        THREADS="${CONFIG#*x}"
        echo "N=$SIZE, $NP processus x $THREADS threads"
        # Versions alternées : une dérive de la machine touche les deux
        for ((RUN = 1; RUN <= RUNS; RUN++)); do
            for VERSION in avant apres; do
                # --bind-to none : sinon OpenMPI attache chaque processus à un
                # seul cœur (jusqu'à 2 processus) et ses threads se le partagent
                OUTPUT=$(mpirun --oversubscribe --bind-to none -np "$NP" \
                    "bin/bucket_sort_$VERSION" "$SIZE" "$THREADS")
                grep -q "Valeurs correctes: OUI" <<< "$OUTPUT"
                TIMES=$(sed -n 's/^CSV: //p' <<< "$OUTPUT" | cut -d, -f4-6)
                echo "$VERSION,$NP,$THREADS,$SIZE,$RUN,$TIMES" >> "$RAW"
            done
        done
    done
done

# Médiane du temps total et du temps de calcul, accélération = avant / après
awk -F, '
function median(list,    v, n, i, j, x) {
    n = split(list, v, " ")
    for (i = 2; i <= n; i++) {
        x = v[i] + 0
        for (j = i - 1; j > 0 && v[j] + 0 > x; j--) v[j + 1] = v[j]
        v[j + 1] = x
    }
    return n % 2 ? v[(n + 1) / 2] : (v[n / 2] + v[n / 2 + 1]) / 2
}
NR > 1 {
    key = $4 "," $2 "," $3
    if (!(key in seen)) { seen[key] = 1; order[++count] = key }
    total[$1, key] = total[$1, key] " " $6
    comp[$1, key] = comp[$1, key] " " $7
}
END {
    print "size,mpi_procs,omp_threads,time_avant,time_apres,speedup,comp_avant,comp_apres,comp_speedup"
    for (i = 1; i <= count; i++) {
        key = order[i]
        a = median(total["avant", key]); b = median(total["apres", key])
        c = median(comp["avant", key]); d = median(comp["apres", key])
        printf "%s,%.6f,%.6f,%.2f,%.6f,%.6f,%.2f\n", key, a, b, a / b, c, d, c / d
    }
}' "$RAW" > "$SUMMARY"

echo ""
cat "$SUMMARY"
