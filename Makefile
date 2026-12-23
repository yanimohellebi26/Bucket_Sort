# Makefile racine : délègue aux deux versions (MPI/ et MPI+OpenMP/)

.PHONY: all mpi hybrid test test-mpi test-hybrid-sort test-hybrid-topk compare benchmark-fusion plot clean

all: mpi hybrid

mpi:
	$(MAKE) -C MPI

hybrid:
	$(MAKE) -C MPI+OpenMP

# Tests de non-régression des quatre programmes et du tri parallèle
# (« make -j3 test » lance les trois groupes en parallèle)
test: test-mpi test-hybrid-sort test-hybrid-topk

test-mpi: mpi
	bash tests/run_tests.sh mpi

test-hybrid-sort: hybrid
	$(MAKE) -C MPI+OpenMP sort-test
	bash tests/run_tests.sh hybrid-sort

test-hybrid-topk: hybrid
	bash tests/run_tests.sh hybrid-topk

# Comparaison MPI seul / MPI + OpenMP
compare: all
	$(MAKE) -C MPI+OpenMP compare

# Version hybride avant / après la fusion parallèle
benchmark-fusion:
	$(MAKE) -C MPI+OpenMP benchmark-fusion

# Régénère les graphiques de MPI/results/ à partir des CSV
plot:
	$(MAKE) -C MPI plot

clean:
	$(MAKE) -C MPI clean
	$(MAKE) -C MPI+OpenMP clean
