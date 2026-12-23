#!/bin/bash
# Tests de non-régression : chaque programme compare son résultat au tri
# séquentiel des mêmes données et sort avec un code non nul en cas d'écart.
# Prérequis : programmes compilés (lancer « make test » à la racine).
#
# Usage : run_tests.sh [mpi|hybrid-sort|hybrid-topk]
# Sans argument, les trois groupes se suivent. Ils sont indépendants et peuvent
# tourner en même temps.

GROUP="${1:-all}"
case "$GROUP" in
    all|mpi|hybrid-sort|hybrid-topk) ;;
    *) echo "Groupe inconnu : $GROUP (attendu : mpi, hybrid-sort ou hybrid-topk)" >&2; exit 2 ;;
esac

selected() {  # selected <groupe>
    [ "$GROUP" = "all" ] || [ "$GROUP" = "$1" ]
}

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MPI="$ROOT/MPI"
HYBRID="$ROOT/MPI+OpenMP/bin"
RUN=(timeout 60 mpirun --oversubscribe --bind-to none -np)
PASS=0
FAIL=0

report() {  # report <0|1> <nom> <sortie>
    if [ "$1" -eq 0 ]; then
        PASS=$((PASS + 1))
        echo "ok   - $2"
    else
        FAIL=$((FAIL + 1))
        echo "FAIL - $2"
        echo "$3"
    fi
}

# Le programme doit réussir et annoncer des valeurs correctes
expect_ok() {
    local name="$1" out
    shift
    if out=$("$@" 2>&1) && grep -q "Valeurs correctes: OUI" <<< "$out"; then
        report 0 "$name" ""
    else
        report 1 "$name" "$out"
    fi
}

# Le programme doit refuser l'entrée avec le message attendu
expect_error() {
    local name="$1" pattern="$2" out
    shift 2
    if out=$("$@" 2>&1); then
        report 1 "$name (code retour 0)" "$out"
    elif grep -q "$pattern" <<< "$out"; then
        report 0 "$name" ""
    else
        report 1 "$name" "$out"
    fi
}

if selected mpi; then

# Tailles : un seul élément, plus petite que P, non divisible par P, cas courant
for NP in 1 2 3 4 7; do
    for N in 1 5 1003 50000; do
        expect_ok "bucket_sort_mpi    P=$NP N=$N" \
            "${RUN[@]}" "$NP" "$MPI/bucket_sort_mpi" "$N"
    done
done

# K = 1, K plus grand que la part locale N/P (P >= 3), K = N
for NP in 1 3 4; do
    for K in 1 600 1003; do
        expect_ok "topk_mpi           P=$NP N=1003 K=$K" \
            "${RUN[@]}" "$NP" "$MPI/topk_mpi" 1003 "$K"
    done
done
expect_error "topk_mpi           refuse K > N" "Erreur: k" \
    "${RUN[@]}" 2 "$MPI/topk_mpi" 10 11

fi

if selected hybrid-sort; then

expect_ok "parallel_sort      T=1 à 8, données défavorables" \
    timeout 60 "$HYBRID/test_parallel_sort"

# 50000 et 100003 éléments : la part de chaque processus dépasse le seuil
# (10000) à partir duquel le tri local est réparti entre threads ; 100003 n'est
# divisible ni par P ni par T
for NP in 1 2 3; do
    for THREADS in 1 2 3 4 8; do
        for N in 5 50000 100003; do
            expect_ok "bucket_sort_hybrid P=$NP T=$THREADS N=$N" \
                "${RUN[@]}" "$NP" "$HYBRID/bucket_sort_hybrid" "$N" "$THREADS"
        done
    done
done

fi

if selected hybrid-topk; then

for NP in 1 3 4; do
    for K in 1 600 1003; do
        expect_ok "topk_hybrid       P=$NP T=2 N=1003 K=$K" \
            "${RUN[@]}" "$NP" "$HYBRID/topk_hybrid" 1003 "$K" 2
    done
    expect_ok "topk_hybrid        P=$NP T=4 N=50000 K=100" \
        "${RUN[@]}" "$NP" "$HYBRID/topk_hybrid" 50000 100 4
    expect_ok "topk_hybrid        P=$NP T=3 N=100003 K=40000" \
        "${RUN[@]}" "$NP" "$HYBRID/topk_hybrid" 100003 40000 3
done

fi

echo ""
echo "$PASS réussis, $FAIL échoués"
[ "$FAIL" -eq 0 ]
