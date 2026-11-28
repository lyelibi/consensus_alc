"""
Consensus ALC: a reproducible partition from an ensemble of ALC runs.

ALC (agglomerative likelihood clustering) is stochastic: the order in which it tries merges
is random, so two runs on the same correlation matrix can return different partitions. This
script runs it M times, combines the runs into a consensus graph, and cuts the graph where
the Giada--Marsili likelihood L_c of the data is highest. It is the procedure of the paper,
step for step:

    1. M runs of ALC v4 on C (screen constant k = "auto"), one seed each.
    2. Co-association counts A_ij = number of runs that put i and j together, and the chance
       rate p0 = mean over runs of sum_c n_c (n_c - 1) / (N (N - 1)).
    3. Consensus graph  Dt_ij = clip((A_ij / M - p0) / (1 - p0), 0, 1).
    4. Average-linkage tree on 1 - Dt, cut at every count level t = M, M - 1, ..., floor(p0 M) + 1.
    5. The answer is the cut with the highest L_c on C.

Input
-----
A correlation matrix C (N x N) and the number of observations L behind it. ALC needs L for
its screen. C may come from any estimator, with any preprocessing (for instance, with the
market mode removed); the script uses it as given.

    .npy           an N x N array
    .csv           an N x N table, optionally with a header row and/or an index column of
                   object names (detected automatically)

Outputs (in --out)
------------------
    partition.csv     one row per object: name, cluster, cluster_size, reported, stability
                        reported  : the cluster is larger than ALC's null_max_cluster(N, q),
                                    the largest cluster expected from noise alone
                        stability : the object's mean Dt to the other members of its cluster
                                    (empty for singletons); low values flag borderline members
    edges.csv         the consensus graph as an edge list: i, j, name_i, name_j, weight = Dt_ij,
                      every pair with Dt_ij > 0 (loads directly into networkx or Gephi)
    consensus.npz     Dt (float32, N x N), A (uint16 counts), M, p0, names
    runs.npz          the universe of runs: labels (M x N), lc (L_c of each run),
                      n_clusters, seeds
    tree.npz          the universe of candidate cuts: Z (scipy linkage of 1 - Dt), levels,
                      thresholds, parts (one partition per cut), lc
    cuts.csv          one row per cut: level, threshold, n_clusters, n_reported, largest,
                      lc, chosen. Row 0 is all singletons (L_c = 0)
    summary.json      N, L, q, M, seed, p0, chosen level and threshold, n_clusters, L_c,
                      null_max_cluster, split-half reproducibility, timings

Split-half reproducibility is the adjusted Rand index between the consensus partitions of
the first and second halves of the runs, each cut by its own L_c. It costs two extra trees
and is the only accuracy-like diagnostic available without ground truth: values near 1 mean
another ensemble of the same size would give the same answer. (It understates the
reproducibility of the full ensemble, which has twice as many runs.)

Usage
-----
    python consensus_alc.py --corr C.npy --L 500 --out results/consensus [--M 100]
                            [--seed 0] [--n-jobs 4] [--estimate]

--estimate times the first few runs, prints the projected total and exits. Without it the
projection is printed after those runs and the run continues.

From Python:

    from consensus_alc import consensus_alc, save
    res = consensus_alc(C, L=500, M=100, seed=0, n_jobs=4)
    res["labels"]                      # consensus partition
    save(res, "results/consensus", names=tickers)

Requirements: numpy, scipy, numba, alc.py (v4) on the path; joblib for n_jobs > 1.
The results do not depend on n_jobs. Memory grows as N^2 (A, Dt and the linkage distances
together take about 14 N^2 bytes: 0.06 GB at N = 2000, 1.4 GB at N = 10000).
"""

import argparse
import csv
import json
import os
import sys
import time
import warnings

import numpy as np
from numba import njit, prange

import alc as _alc

__version__ = "1.0"
__all__ = ["consensus_alc", "consensus_from_runs", "save", "load_corr", "ari"]


# ---------------------------------------------------------------------
# Small kernels
# ---------------------------------------------------------------------

@njit(cache=True)
def relabel(labels):
    """Map non-negative integer labels to 0..K-1, in order of first appearance."""
    n = labels.shape[0]
    mx = 0
    for i in range(n):
        if labels[i] > mx:
            mx = labels[i]
    mapping = np.full(mx + 1, -1, dtype=np.int64)
    out = np.empty(n, dtype=np.int64)
    k = 0
    for i in range(n):
        v = labels[i]
        if mapping[v] == -1:
            mapping[v] = k
            k += 1
        out[i] = mapping[v]
    return out


@njit(cache=True, parallel=True)
def _coassoc(runsT):
    N, M = runsT.shape
    A = np.zeros((N, N), dtype=np.uint16)
    for i in prange(N):
        ri = runsT[i]
        for j in range(i + 1, N):
            rj = runsT[j]
            c = 0
            for m in range(M):
                if ri[m] == rj[m]:
                    c += 1
            A[i, j] = c
            A[j, i] = c
    return A


def coassociation_counts(runs):
    """A_ij = number of runs in which i and j share a cluster (uint16, zero diagonal)."""
    runs = np.asarray(runs)
    if runs.shape[0] >= 65536:
        raise ValueError("M must be < 65536")
    return _coassoc(np.ascontiguousarray(runs.T.astype(np.int64)))


@njit(cache=True)
def _chance_rate(runs):
    M, N = runs.shape
    tot = 0.0
    for m in range(M):
        sizes = np.bincount(relabel(runs[m]))
        acc = 0.0
        for c in sizes:
            acc += float(c) * (c - 1)
        tot += acc / (float(N) * (N - 1))
    return tot / M


def chance_rate(runs):
    """Probability that two objects share a cluster by chance, given each run's cluster sizes."""
    return float(_chance_rate(np.ascontiguousarray(np.asarray(runs, dtype=np.int64))))


def normalized_consensus(A, M, p0):
    """Dt = clip((A/M - p0) / (1 - p0), 0, 1) as float32, zero diagonal."""
    Dt = (A.astype(np.float32) / np.float32(M) - np.float32(p0)) / np.float32(1.0 - p0)
    np.clip(Dt, 0.0, 1.0, out=Dt)
    np.fill_diagonal(Dt, 0.0)
    return Dt


def _level_threshold(t, M, p0):
    return max(0.0, (t / M - p0) / (1.0 - p0))


def ari(a, b):
    """Adjusted Rand index between two labellings."""
    a = relabel(np.asarray(a, dtype=np.int64))
    b = relabel(np.asarray(b, dtype=np.int64))
    n = a.shape[0]
    ka, kb = int(a.max()) + 1, int(b.max()) + 1
    cont = np.bincount(a * kb + b, minlength=ka * kb).reshape(ka, kb).astype(np.float64)
    comb = lambda x: float(np.sum(x * (x - 1.0) / 2.0))           # noqa: E731
    s_ij, s_a, s_b = comb(cont), comb(cont.sum(1)), comb(cont.sum(0))
    tot = n * (n - 1.0) / 2.0
    exp = s_a * s_b / tot
    mx = 0.5 * (s_a + s_b)
    return 1.0 if mx == exp else float((s_ij - exp) / (mx - exp))


# ---------------------------------------------------------------------
# The ensemble
# ---------------------------------------------------------------------

def _one_run(C, L, seed):
    """One ALC v4 run. Single-threaded numba: the parallelism comes from the ensemble."""
    import numba
    numba.set_num_threads(1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)      # regime warning: issued once by the caller
        labels, info = _alc.alc(C, L=L, k="auto", seed=int(seed), return_info=True)
    return np.asarray(labels, dtype=np.int64), float(info["likelihood"]), int(info["n_clusters"])


def _check_input(C, L):
    C = np.asarray(C, dtype=np.float64)
    if C.ndim != 2 or C.shape[0] != C.shape[1]:
        raise ValueError(f"C must be square, got shape {C.shape}")
    if not np.all(np.isfinite(C)):
        raise ValueError("C contains NaN or inf")
    if L is None or float(L) <= 0:
        raise ValueError("L, the number of observations behind C, is required and must be positive")
    asym = float(np.max(np.abs(C - C.T)))
    if asym > 1e-8:
        warnings.warn(f"C is not symmetric (max |C - C.T| = {asym:.1e}); symmetrising", RuntimeWarning)
    if float(np.max(np.abs(np.diag(C) - 1.0))) > 1e-6:
        warnings.warn("C does not have a unit diagonal: pass a correlation matrix, not a covariance",
                      RuntimeWarning)
    N = C.shape[0]
    if float(L) < 20.0 * np.log(N):
        warnings.warn(f"L = {float(L):g} is below 20 ln N = {20 * np.log(N):.0f}: ALC's screen is "
                      f"outside its calibration; treat the result as exploratory", RuntimeWarning)
    return np.ascontiguousarray(0.5 * (C + C.T)), float(L)


def _fmt_time(s):
    return f"{s:.0f} s" if s < 120 else (f"{s / 60:.1f} min" if s < 7200 else f"{s / 3600:.1f} h")


def run_ensemble(C, L, seeds, n_jobs=1, verbose=True, estimate_only=False):
    """M ALC runs, one per seed, in batches of n_jobs so that progress and a projection of the
    total time can be printed early. The projection uses the second batch: the first one also
    pays for starting the worker processes and would overestimate.

    Returns labels (M, N), lc (M,), n_clusters (M,), seconds. Identical for any n_jobs.
    With estimate_only=True stops once the projection is printed and returns the timing only."""
    M = len(seeds)
    n_jobs = max(1, int(n_jobs))
    if hasattr(_alc, "warmup"):
        _alc.warmup()                                         # compile (and cache) before timing
    out = [None] * M
    every = max(10, M // 10)
    t0 = time.time()

    if n_jobs > 1:
        from joblib import Parallel, delayed
        par = Parallel(n_jobs=n_jobs, backend="loky")
        par.__enter__()
        run_batch = lambda idx: par(delayed(_one_run)(C, L, seeds[i]) for i in idx)   # noqa: E731
    else:
        par = None
        run_batch = lambda idx: [_one_run(C, L, seeds[i]) for i in idx]               # noqa: E731
    batch = n_jobs if n_jobs > 1 else min(4, M)
    starts = list(range(0, M, batch))
    timing_batch = 1 if (n_jobs > 1 and len(starts) > 1) else 0     # serial: no start-up cost to skip
    last_report = 0
    try:
        for b, s in enumerate(starts):
            idx = range(s, min(M, s + batch))
            tb = time.time()
            for i, r in zip(idx, run_batch(idx)):
                out[i] = r
            done, elapsed = idx[-1] + 1, time.time() - t0
            if b == timing_batch:
                per_batch = time.time() - tb
                projected = elapsed + per_batch * (len(starts) - b - 1)
                if verbose:
                    print(f"  {done} runs in {_fmt_time(elapsed)} with {n_jobs} job(s): projected total "
                          f"{_fmt_time(projected)} for {M} runs", flush=True)
                if estimate_only:
                    return {"runs_timed": done, "seconds": elapsed, "projected_seconds": projected}
            elif verbose and (done - last_report >= every or done == M) and b > timing_batch:
                last_report = done
                print(f"  {done}/{M} runs in {_fmt_time(elapsed)}; about "
                      f"{_fmt_time(elapsed / done * (M - done))} left", flush=True)
    finally:
        if par is not None:
            par.__exit__(None, None, None)

    N = C.shape[0]
    labels = np.empty((M, N), dtype=np.int32)
    for m, (lab, _, _) in enumerate(out):
        labels[m] = lab
    return {"labels": labels,
            "lc": np.array([r[1] for r in out]),
            "n_clusters": np.array([r[2] for r in out], dtype=np.int32),
            "seconds": time.time() - t0}


# ---------------------------------------------------------------------
# Consensus graph, tree and the L_c cut
# ---------------------------------------------------------------------

def consensus_from_runs(runs, C):
    """Consensus graph of an ensemble of partitions, its average-linkage tree, every cut of the
    tree at the count levels t = M .. floor(p0 M) + 1, and the cut with the highest L_c on C.

    runs : (M, N) integer labels;  C : the correlation matrix the runs were computed on.
    """
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    runs = np.asarray(runs)
    M, N = runs.shape
    A = coassociation_counts(runs)
    p0 = chance_rate(runs)
    Dt = normalized_consensus(A, M, p0)

    dist = np.clip(1.0 - Dt.astype(np.float64), 0.0, 1.0)     # float64 before subtracting, as in the paper's code
    np.fill_diagonal(dist, 0.0)
    Z = linkage(squareform(dist, checks=False), method="average")
    del dist

    t_min = min(max(int(np.floor(p0 * M)) + 1, 1), M)
    levels, thresholds, parts = [M + 1], [np.nan], [np.arange(N, dtype=np.int64)]   # all singletons
    for t in range(M, t_min - 1, -1):
        thr = _level_threshold(t, M, p0)
        lab = relabel(fcluster(Z, t=1.0 - thr, criterion="distance").astype(np.int64) - 1)
        if not np.array_equal(lab, parts[-1]):
            levels.append(t)
            thresholds.append(thr)
            parts.append(lab)
    parts = np.array(parts)

    lc = np.array([float(_alc.total_likelihood(C, p)) for p in parts])
    lc_pick = np.where(np.isfinite(lc), lc, -np.inf)
    best = int(np.argmax(lc_pick))
    return {"A": A, "p0": p0, "M": M, "Dt": Dt, "Z": Z,
            "levels": np.array(levels), "thresholds": np.array(thresholds), "parts": parts,
            "cut_lc": lc, "best": best, "labels": parts[best]}


def _stability(Dt, labels):
    """Mean Dt of each object to the other members of its cluster (NaN for singletons)."""
    out = np.full(labels.shape[0], np.nan)
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        if idx.size > 1:
            out[idx] = Dt[np.ix_(idx, idx)].sum(axis=1) / (idx.size - 1)
    return out


def consensus_alc(C, L, M=100, seed=0, n_jobs=1, split_half=True, verbose=True):
    """Run the whole procedure. Returns a dict; see save() for what each field holds."""
    C, L = _check_input(C, L)
    N = C.shape[0]
    import numba
    numba.set_num_threads(max(1, min(n_jobs, numba.config.NUMBA_NUM_THREADS)))

    seeds = np.random.SeedSequence(int(seed)).generate_state(M, dtype=np.uint32)
    if verbose:
        print(f"consensus ALC: N = {N}, L = {L:g}, M = {M}, seed = {seed}, n_jobs = {n_jobs}", flush=True)
    ens = run_ensemble(C, L, seeds, n_jobs=n_jobs, verbose=verbose)

    t0 = time.time()
    cons = consensus_from_runs(ens["labels"], C)
    labels = cons["labels"]
    n_null = float(_alc.null_max_cluster(N, N / L))
    sizes = np.bincount(labels)

    sh = None
    if split_half and M >= 4:
        h = M // 2
        a = consensus_from_runs(ens["labels"][:h], C)["labels"]
        b = consensus_from_runs(ens["labels"][h:2 * h], C)["labels"]
        sh = ari(a, b)
    t_cons = time.time() - t0

    res = {"labels": labels, "cluster_size": sizes[labels], "reported": sizes[labels] > n_null,
           "stability": _stability(cons["Dt"], labels),
           "runs": ens["labels"], "run_lc": ens["lc"], "run_n_clusters": ens["n_clusters"],
           "seeds": seeds, "N": N, "L": L, "M": M, "seed": int(seed), "null_max_cluster": n_null,
           "split_half_ari": sh, "seconds_runs": ens["seconds"], "seconds_consensus": t_cons}
    res.update({k: cons[k] for k in ("A", "p0", "Dt", "Z", "levels", "thresholds", "parts", "cut_lc", "best")})
    if verbose:
        b = cons["best"]
        print(f"  consensus: {int(labels.max()) + 1} clusters ({int(np.sum(sizes > n_null))} larger than "
              f"null_max_cluster = {n_null:.1f}), L_c = {cons['cut_lc'][b]:.4g} at level "
              f"{cons['levels'][b]}/{M}" + (f"; split-half ARI = {sh:.3f}" if sh is not None else ""),
              flush=True)
    return res


# ---------------------------------------------------------------------
# Input and output
# ---------------------------------------------------------------------

def _is_number(s):
    try:
        float(s)
        return True
    except ValueError:
        return False


def load_corr(path):
    """Read a correlation matrix from .npy or .csv. Returns (C, names); names may be None.
    A CSV may carry a header row and/or an index column of names; both are detected."""
    if path.endswith(".npy"):
        return np.load(path), None
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    names = None
    if not all(_is_number(x) for x in rows[0] if x != ""):     # header row
        header, rows = rows[0], rows[1:]
        names = header[1:] if len(header) == len(rows[0]) and not _is_number(rows[0][0]) else header
    if rows and not _is_number(rows[0][0]):                     # index column
        idx = [r[0] for r in rows]
        rows = [r[1:] for r in rows]
        names = names or idx
    C = np.array(rows, dtype=np.float64)
    if names is not None and len(names) != C.shape[0]:
        names = None
    return C, names


def save(res, out, names=None):
    """Write the outputs listed in the module docstring into the folder `out`."""
    os.makedirs(out, exist_ok=True)
    N, M = res["N"], res["M"]
    names = [str(x) for x in names] if names is not None else [str(i) for i in range(N)]

    with open(os.path.join(out, "partition.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "cluster", "cluster_size", "reported", "stability"])
        for i in range(N):
            s = res["stability"][i]
            w.writerow([names[i], int(res["labels"][i]), int(res["cluster_size"][i]),
                        int(res["reported"][i]), "" if np.isnan(s) else f"{s:.4f}"])

    Dt = res["Dt"]
    with open(os.path.join(out, "edges.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["i", "j", "name_i", "name_j", "weight"])
        for i in range(N - 1):
            js = np.flatnonzero(Dt[i, i + 1:] > 0) + i + 1
            for j in js:
                w.writerow([i, j, names[i], names[j], f"{Dt[i, j]:.4f}"])

    np.savez_compressed(os.path.join(out, "consensus.npz"), Dt=Dt, A=res["A"], M=M, p0=res["p0"],
                        names=np.array(names))
    np.savez_compressed(os.path.join(out, "runs.npz"), labels=res["runs"], lc=res["run_lc"],
                        n_clusters=res["run_n_clusters"], seeds=res["seeds"])
    np.savez_compressed(os.path.join(out, "tree.npz"), Z=res["Z"], levels=res["levels"],
                        thresholds=res["thresholds"], parts=res["parts"].astype(np.int32), lc=res["cut_lc"])

    n_null = res["null_max_cluster"]
    with open(os.path.join(out, "cuts.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["level", "threshold", "n_clusters", "n_reported", "largest", "lc", "chosen"])
        for k, p in enumerate(res["parts"]):
            sz = np.bincount(p)
            thr = res["thresholds"][k]
            w.writerow([int(res["levels"][k]), "" if np.isnan(thr) else f"{thr:.6f}", int(sz.size),
                        int(np.sum(sz > n_null)), int(sz.max()), f"{res['cut_lc'][k]:.6g}",
                        int(k == res["best"])])

    b = res["best"]
    summary = {
        "version": __version__, "alc_version": getattr(_alc, "__version__", "?"),
        "N": N, "L": res["L"], "q": N / res["L"], "M": M, "seed": res["seed"], "p0": res["p0"],
        "chosen_level": int(res["levels"][b]),
        "chosen_threshold": None if np.isnan(res["thresholds"][b]) else float(res["thresholds"][b]),
        "n_clusters": int(res["labels"].max()) + 1,
        "n_reported": int(np.sum(np.bincount(res["labels"]) > n_null)),
        "objects_in_reported": float(np.mean(res["reported"])),
        "lc": float(res["cut_lc"][b]), "null_max_cluster": n_null,
        "split_half_ari": res["split_half_ari"],
        "run_lc_mean": float(np.mean(res["run_lc"])), "run_lc_max": float(np.max(res["run_lc"])),
        "seconds_runs": res["seconds_runs"], "seconds_consensus": res["seconds_consensus"],
    }
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


# ---------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--corr", required=True, help="correlation matrix, .npy or .csv")
    p.add_argument("--L", type=float, required=True, help="number of observations behind the matrix")
    p.add_argument("--out", required=True, help="output folder")
    p.add_argument("--M", type=int, default=100, help="number of ALC runs (default 100)")
    p.add_argument("--seed", type=int, default=0, help="master seed (default 0)")
    p.add_argument("--n-jobs", type=int, default=1, help="parallel runs (default 1)")
    p.add_argument("--no-split-half", action="store_true", help="skip the split-half diagnostic")
    p.add_argument("--estimate", action="store_true", help="time the first few runs, print the projected total, exit")
    a = p.parse_args(argv)

    C, names = load_corr(a.corr)
    if a.estimate:
        C, L = _check_input(C, a.L)
        seeds = np.random.SeedSequence(a.seed).generate_state(a.M, dtype=np.uint32)
        print(f"estimating: N = {C.shape[0]}, L = {L:g}, M = {a.M}, n_jobs = {a.n_jobs}")
        run_ensemble(C, L, seeds, n_jobs=a.n_jobs, estimate_only=True)
        return 0
    res = consensus_alc(C, a.L, M=a.M, seed=a.seed, n_jobs=a.n_jobs, split_half=not a.no_split_half)
    save(res, a.out, names)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
