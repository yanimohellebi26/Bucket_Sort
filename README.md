# Bucket Sort distribué avec MPI

[![CI](https://github.com/yanimohellebi26/Bucket_Sort/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/yanimohellebi26/Bucket_Sort/actions/workflows/ci.yml)

> **In English.** A distributed bucket sort and Top-K extraction in C with MPI, plus a hybrid MPI + OpenMP variant. Every program checks its output against a sequential sort of the same data. On a single machine, 10 million integers are sorted 7.73 times faster with 16 processes than with one, and the 1,000 largest are extracted 9.84 times faster. Speed-up stays close to ideal up to 4 processes, then falls away; the machine's model was not recorded, so absolute times will differ on yours.

Tri distribué et extraction des K plus grandes valeurs (Top-K) en C avec MPI, plus une variante hybride MPI + OpenMP. Chaque programme compare son résultat au tri séquentiel des mêmes données, et des scripts mesurent les temps selon le nombre de processus.

Projet de Master 1, décembre 2025.

## Démarrage rapide

Il faut GCC, `make` et OpenMPI :

```bash
# Ubuntu / Debian
sudo apt-get install build-essential openmpi-bin libopenmpi-dev
# Arch Linux
sudo pacman -S base-devel openmpi
```

Puis :

```bash
git clone https://github.com/yanimohellebi26/Bucket_Sort.git
cd Bucket_Sort
make            # compile les deux versions
make -j3 test   # 91 cas de test, en trois groupes parallèles
```

Trier 1 million d'entiers avec 4 processus :

```bash
mpirun --oversubscribe -np 4 MPI/bucket_sort_mpi 1000000
```

Extraire les 100 plus grandes valeurs :

```bash
mpirun --oversubscribe -np 4 MPI/topk_mpi 1000000 100
```

Version hybride, 2 processus de 4 threads :

```bash
mpirun --oversubscribe --bind-to none -np 2 MPI+OpenMP/bin/bucket_sort_hybrid 1000000 4
```

`--oversubscribe` autorise OpenMPI à lancer plus de processus que la machine n'a de cœurs. MPICH ne connaît pas cette option. `--bind-to none` laisse les threads se répartir sur plusieurs cœurs : avec 1 ou 2 processus, OpenMPI attache sinon chacun à un seul cœur.

## Algorithmes

### Bucket Sort

Exemple avec 3 processus et des valeurs entre 0 et 99 :

```mermaid
flowchart TB
    D["Processus 0 : 45 12 89 3 67 23"]
    D -->|MPI_Scatterv| A0["P0 : 45 12"]
    D -->|MPI_Scatterv| A1["P1 : 89 3"]
    D -->|MPI_Scatterv| A2["P2 : 67 23"]
    A0 --> X{{"MPI_Alltoallv : chaque valeur part vers le processus de son intervalle"}}
    A1 --> X
    A2 --> X
    X --> B0["P0, valeurs 0 à 33 : 12 3 23"]
    X --> B1["P1, valeurs 34 à 66 : 45"]
    X --> B2["P2, valeurs 67 à 99 : 89 67"]
    B0 -->|qsort| C0["3 12 23"]
    B1 -->|qsort| C1["45"]
    B2 -->|qsort| C2["67 89"]
    C0 -->|MPI_Gatherv| R["Processus 0 : 3 12 23 45 67 89"]
    C1 -->|MPI_Gatherv| R
    C2 -->|MPI_Gatherv| R
```

1. Le processus 0 génère les données et les répartit à parts égales (`MPI_Scatterv`).
2. Chaque processus classe sa part en P buckets, un par intervalle de valeurs.
3. Les processus échangent leurs buckets (`MPI_Alltoallv`) : le processus i reçoit toutes les valeurs de l'intervalle i.
4. Chaque processus trie son bucket avec `qsort`.
5. Le processus 0 rassemble les buckets triés, déjà dans l'ordre (`MPI_Gatherv`).

Le tri local coûte O(N/P · log(N/P)) si les valeurs sont réparties uniformément. Les étapes 1 et 5 font passer les N valeurs par le processus 0.

### Top-K

Chaque processus trie sa part en ordre décroissant et n'envoie que ses K premières valeurs. Le processus 0 trie ces K × P candidats au plus et garde les K premiers. Il n'y a pas d'échange All-to-All.

### Variante hybride

[`MPI+OpenMP/`](MPI+OpenMP/README.md) ajoute des threads OpenMP dans chaque processus et fusionne le Top-K par réduction arborescente.

Pour trier un bucket, chaque thread trie une section avec `qsort`, puis les sections sont fusionnées deux à deux ([`parallel_sort.c`](MPI+OpenMP/src/parallel_sort.c)). À chaque tour, tous les threads écrivent la même quantité de données : une recherche dichotomique donne à chacun l'endroit où commencer dans les deux sections à fusionner. Le dernier tour, qui n'a plus qu'une paire, reste donc parallèle. La fusion demande un tampon de la taille du bucket.

`make benchmark-fusion` compare ce tri à la version précédente, qui retriait tout le bucket avec `qsort`.

Médiane de 5 mesures pour 10 millions d'entiers, sur une machine au repos (2 × AMD EPYC 9254, 48 cœurs) :

| Processus × threads | Avant | Après | Gain |
|---|---|---|---|
| 1 × 1 | 1,508 s | 1,291 s | ×1,17 |
| 1 × 2 | 0,942 s | 0,669 s | ×1,41 |
| 1 × 4 | 0,687 s | 0,359 s | ×1,91 |
| 1 × 8 | 0,582 s | 0,204 s | ×2,85 |
| 2 × 4 | 0,357 s | 0,193 s | ×1,85 |
| 4 × 2 | 0,261 s | 0,200 s | ×1,30 |

Le gain vient surtout des threads : à un seul thread, il se limite au second tri supprimé. Mesures brutes et description de la machine : [`fusion_mesures.csv`](MPI+OpenMP/results/fusion_mesures.csv), [`fusion_machine.txt`](MPI+OpenMP/results/fusion_machine.txt).

## Résultats

Temps moyens sur 5 exécutions pour 10 millions d'entiers, sur une seule machine ([`MPI/results/`](MPI/results/)) :

| Processus | Bucket Sort (s) | Accélération | Top-K, K = 1000 (s) | Accélération |
|---:|---:|---:|---:|---:|
| 1 | 1,019 | 1,00 | 0,926 | 1,00 |
| 2 | 0,510 | 2,00 | 0,463 | 2,00 |
| 4 | 0,284 | 3,59 | 0,243 | 3,80 |
| 8 | 0,163 | 6,26 | 0,132 | 7,00 |
| 16 | 0,132 | 7,73 | 0,094 | 9,84 |

![Temps d'exécution et accélération du Bucket Sort pour 100 000, 1 million et 10 millions d'entiers](MPI/results/bucket_sort_performance.png)

L'accélération reste proche de l'idéal jusqu'à 4 processus, puis s'en écarte. À 16 processus, le tri de 100 000 entiers est plus lent qu'à 8.

![Temps d'exécution et accélération du Top-K pour K = 100, 1000 et 10 000](MPI/results/topk_performance.png)

La valeur de K change peu le temps, puisque chaque processus trie toute sa part quel que soit K.

![Comparaison du Bucket Sort et du Top-K sur 10 millions d'entiers](MPI/results/comparison.png)

Le Top-K gagne 9 % sur le tri complet avec 1 processus et 29 % avec 16.

Le modèle de la machine n'a pas été noté lors des mesures : les temps absolus varieront chez vous.

## Benchmarks

```bash
make -C MPI benchmark            # mesures puis graphiques, écrase MPI/results/
make -C MPI+OpenMP benchmark     # version hybride
make compare                     # MPI seul / MPI + OpenMP
make benchmark-fusion            # version hybride avant / après la fusion parallèle
make plot                        # graphiques de MPI/results/ à partir des CSV
```

Les graphiques demandent Python 3 :

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

## Structure

```
Bucket_Sort/
├── MPI/                    # version 1 : MPI seul
│   ├── src/                #   bucket_sort_mpi.c, topk_mpi.c
│   ├── scripts/            #   benchmarks et graphiques
│   └── results/            #   mesures (CSV) et graphiques (PNG)
├── MPI+OpenMP/             # version 2 : MPI + OpenMP
│   ├── src/                #   bucket_sort_hybrid.c, topk_hybrid.c, parallel_sort.c
│   └── scripts/            #   benchmarks, graphiques, comparaison des versions
├── tests/                  # tests de non-régression
├── Makefile                # compile et teste les deux versions
└── RAPPORT_PROJET.md       # rapport du projet
```

## Licence

[MIT](LICENSE)
