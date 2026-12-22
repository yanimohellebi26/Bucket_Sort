# Makefile racine : délègue aux deux versions (MPI/ et MPI+OpenMPI/)

.PHONY: all mpi hybrid test test-mpi test-hybrid compare plot clean

all: mpi hybrid

mpi:
	$(MAKE) -C MPI

hybrid:
	$(MAKE) -C MPI+OpenMPI

# Tests de non-régression des quatre programmes
# (« make -j2 test » lance les deux groupes en parallèle)
test: test-mpi test-hybrid

test-mpi: mpi
	bash tests/run_tests.sh mpi

test-hybrid: hybrid
	bash tests/run_tests.sh hybrid

# Comparaison MPI seul / MPI + OpenMP
compare: all
	$(MAKE) -C MPI+OpenMPI compare

# Régénère les graphiques de MPI/results/ à partir des CSV
plot:
	$(MAKE) -C MPI plot

clean:
	$(MAKE) -C MPI clean
	$(MAKE) -C MPI+OpenMPI clean
