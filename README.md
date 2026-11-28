# Consensus ALC

Reproducible clustering of correlation matrices with an ensemble of
[Agglomerative Likelihood Clustering](#references) (ALC) runs.

ALC maximises the Giada–Marsili likelihood of a partition of correlated time series. It
needs no number of clusters and no distance, but it is stochastic: the order in which it
tries merges is random, so two runs on the same data can return different partitions.
Consensus ALC runs it many times, combines the runs into a **consensus graph**, and cuts
that graph where the likelihood of the data is highest. The result is more accurate than a
single run, and more accurate than the best of the runs, and another ensemble returns the
same answer.

## How it works

Given a correlation matrix `C` of `N` objects estimated from `L` observations:

1. **Ensemble.** Run ALC `M` times (default 100), each with its own seed.
2. **Co-association.** Count `A_ij`, the number of runs that put objects `i` and `j` in the
   same cluster, and the chance rate `p0`, the probability that two objects share a cluster
   by chance given the cluster sizes the runs produced.
3. **Consensus graph.** Normalise the counts against chance:
   `D_ij = clip((A_ij / M − p0) / (1 − p0), 0, 1)`.
   An edge of weight 1 means the pair is together in every run; 0 means no more often than
   chance.
4. **Candidate partitions.** Build the average-linkage tree on `1 − D` and cut it at every
   level the ensemble can resolve (`A_ij ≥ t` for `t = M, M − 1, …`). This gives a nested
   family of candidate partitions.
5. **The cut.** Return the candidate with the highest Giada–Marsili likelihood `L_c` on `C`.

The ensemble orders the candidates and the likelihood of the data decides where the
structure stops. Neither works as well alone: picking the single run with the best `L_c`
gains little over an average run, and cutting the consensus tree by its shape alone often
lands far from the best cut.

## Installation

Consensus ALC is a single file, `consensus_alc.py`. It needs:

- Python ≥ 3.9 with `numpy`, `scipy` and `numba`
- `joblib`, for parallel runs (`--n-jobs` > 1)
- `alc.py` (ALC v4) importable, for example in the same folder or on `PYTHONPATH`

```bash
pip install numpy scipy numba joblib
```

## Quick start

From the command line, with a correlation matrix saved as `.npy` or `.csv`:

```bash
python consensus_alc.py --corr C.npy --L 500 --out results --n-jobs 4
```

| Option | Meaning |
|---|---|
| `--corr` | correlation matrix, `.npy` or `.csv` (a CSV header row or index column of object names is detected) |
| `--L` | number of observations behind the matrix (required: ALC's screen depends on it) |
| `--out` | output folder |
| `--M` | number of ALC runs (default 100) |
| `--seed` | master seed (default 0); the results are reproducible and do not depend on `--n-jobs` |
| `--n-jobs` | number of runs in parallel (default 1) |
| `--estimate` | time the first few runs, print the projected total and exit |
| `--no-split-half` | skip the split-half reproducibility diagnostic |

From Python:

```python
import numpy as np
from consensus_alc import consensus_alc, save

R = np.load("returns.npy")             # L observations x N objects
C = np.corrcoef(R, rowvar=False)
res = consensus_alc(C, L=R.shape[0], M=100, seed=0, n_jobs=4)

res["labels"]                          # the consensus partition
res["Dt"]                              # the consensus graph (N x N)
res["runs"]                            # the M partitions of the ensemble
save(res, "results", names=tickers)    # write everything to disk
```

The matrix is used as given. Any preprocessing, such as removing a market mode or using a
shrinkage estimator, should be applied before calling the script.

## Outputs

| File | Contents |
|---|---|
| `partition.csv` | one row per object: `name`, `cluster`, `cluster_size`, `reported`, `stability` |
| `edges.csv` | the consensus graph as an edge list: `i`, `j`, `name_i`, `name_j`, `weight`, for every pair with weight > 0 |
| `consensus.npz` | `Dt` (consensus graph), `A` (co-association counts), `M`, `p0`, `names` |
| `runs.npz` | the ensemble: `labels` (M × N), `lc` (likelihood of each run), `n_clusters`, `seeds` |
| `tree.npz` | the candidate partitions: `Z` (scipy linkage), `levels`, `thresholds`, `parts`, `lc` |
| `cuts.csv` | one row per candidate: level, threshold, number of clusters, number reported, largest cluster, `L_c`, and which one was chosen |
| `summary.json` | parameters, the chosen cut, number of clusters, `L_c`, split-half reproducibility, timings |

### Reading the results

- **`reported`** marks clusters larger than `null_max_cluster(N, N/L)`, the size of the
  largest cluster ALC is expected to find in pure noise. Smaller clusters, including
  singletons, cannot be told apart from noise; on real data most objects outside the
  reported clusters are best read as unclustered.
- **`stability`** is an object's mean consensus weight to the other members of its cluster.
  Values near 1 mean the object is placed there in almost every run; low values flag
  borderline members.
- **`split_half_ari`** in `summary.json` is the adjusted Rand index between the consensus
  partitions of the two halves of the ensemble. Without ground truth, it is the best
  available check that the answer is not an accident of the seeds: values near 1 mean
  another ensemble would return the same partition. It understates the reproducibility of
  the full ensemble, which has twice as many runs.
- **Re-cutting.** `tree.npz` and `cuts.csv` hold every candidate partition, so a different
  cut can be inspected without rerunning ALC.

To work with the consensus graph in networkx:

```python
import pandas as pd
import networkx as nx

edges = pd.read_csv("results/edges.csv")
G = nx.from_pandas_edgelist(edges, "name_i", "name_j", edge_attr="weight")
```

## Performance

The running time is dominated by the `M` ALC runs. With `N = 2000` objects and `M = 100`
runs, a full run takes about 10 seconds on two cores. Use `--estimate` to price a larger
problem before launching it. Memory grows as `N²`, about 14 `N²` bytes in total: 0.06 GB at
`N = 2000` and 1.4 GB at `N = 10000`.

ALC's screen is calibrated for `L ≥ 20 ln N`. Below that the script warns and the result
should be treated as exploratory.

## Tests

```bash
python tests/test_consensus_alc.py
```

The tests check recovery of planted clusters, that results do not depend on `--n-jobs`, the
output files and the command line.

## References

- G. Giada and M. Marsili, *Data clustering and noise undressing of correlation matrices*,
  Phys. Rev. E **63**, 061101 (2001).
- L. Yelibi and T. Gebbie, *Agglomerative likelihood clustering*,
  J. Stat. Mech. (2021).
- L. Yelibi and T. Gebbie, *Consensus clustering of stochastic clustering ensembles:
  reproducible and accurate partitions from the Giada–Marsili likelihood*, in preparation.

## Citation

If you use this code, please cite the papers above.

## License

<!-- choose a license, e.g. MIT -->
