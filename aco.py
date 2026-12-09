"""AS / MAX-MIN Ant System for symmetric integer-distance TSPLIB TSPs.

Roles A: construction, MMAS rules 1-2, 2-opt, snapshots.
Roles B: data, diversity metrics, MMAS restart rule, evaluation support.
rho ALWAYS means evaporation. The course source was not supplied: AS is a
documented formula-based reconstruction, not a certified class-code wrapper.
"""
from pathlib import Path
from time import perf_counter
import numpy as np
from numba import njit

OPTIMA = {"eil51": 426, "berlin52": 7542, "kroA100": 21282}
DATA_DIR = Path(__file__).resolve().parent / "data"


def load_instance(name: str) -> dict:
    """Return name, (n,2) coords, symmetric int64 dist, and known optimum."""
    if name not in OPTIMA:
        raise ValueError(f"Supported instances: {list(OPTIMA)}")
    import tsplib95
    problem = tsplib95.load(str(DATA_DIR / f"{name}.tsp"))
    if problem.edge_weight_type != "EUC_2D":
        raise ValueError("This prototype implements only EUC_2D instances")
    nodes = sorted(problem.get_nodes())
    coords = np.array([problem.node_coords[i] for i in nodes], dtype=np.float64)
    dist = np.floor(np.sqrt(np.sum((coords[:, None] - coords[None, :]) ** 2, axis=2)) + .5).astype(np.int64)
    # Independently check every rounded edge against tsplib95's implementation.
    expected = np.array([[problem.get_weight(i, j) for j in nodes] for i in nodes], dtype=np.int64)
    if not np.array_equal(dist, expected):
        raise AssertionError("TSPLIB rounding mismatch")
    return {"name": name, "coords": coords, "dist": dist, "opt": OPTIMA[name]}


def load_optimal_tour(name: str) -> np.ndarray:
    import tsplib95
    p = tsplib95.load(str(DATA_DIR / f"{name}.opt.tour"))
    return np.asarray(p.tours[0], dtype=np.int64) - 1


@njit(cache=True)
def tour_length(tour: np.ndarray, dist: np.ndarray) -> int:
    total = 0
    for k in range(len(tour)):
        total += dist[tour[k], tour[(k + 1) % len(tour)]]
    return total


@njit(cache=True)
def two_opt(tour: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """First-improvement 2-opt; return a copy at a strict integer local minimum.

    With rounded EUC_2D, a zero-delta uncrossing is intentionally not applied.
    Consequently 'no geometric crossings' is not a universal integer-cost claim.
    """
    t = tour.copy()
    n = len(t)
    changed = True
    while changed:
        changed = False
        for i in range(n - 2):
            a, b = t[i], t[i + 1]
            for j in range(i + 2, n):
                if i == 0 and j == n - 1:
                    continue
                c, d = t[j], t[(j + 1) % n]
                delta = dist[a, c] + dist[b, d] - dist[a, b] - dist[c, d]
                if delta < 0:
                    lo, hi = i + 1, j
                    while lo < hi:
                        t[lo], t[hi] = t[hi], t[lo]
                        lo += 1
                        hi -= 1
                    changed = True
                    break
            if changed:
                break
    return t


@njit(cache=True)
def _count_distinct(tours):
    """Exact canonical cycles, equivalent to undirected edge-set comparison.

    Rotate node 0 to the front; choose the orientation whose next node is
    smaller. No hash collisions and no distinction by starting node/direction.
    """
    m, n = tours.shape
    canon = np.empty((m, n), dtype=np.int64)
    count = 0
    for k in range(m):
        start = 0
        for pos in range(n):
            if tours[k, pos] == 0:
                start = pos
                break
        step = 1 if tours[k, (start + 1) % n] < tours[k, (start - 1) % n] else -1
        for j in range(n):
            canon[k, j] = tours[k, (start + step * j) % n]
        duplicate = False
        for prev in range(k):
            equal = True
            for j in range(1, n):
                if canon[k, j] != canon[prev, j]:
                    equal = False
                    break
            if equal:
                duplicate = True
                break
        if not duplicate:
            count += 1
    return count


def count_distinct_tours(tours: list) -> int:
    if len(tours) == 0:
        return 0
    return int(_count_distinct(np.ascontiguousarray(tours, dtype=np.int64)))


@njit(cache=True)
def branching_factor(tau: np.ndarray, lam: float = .05) -> float:
    n = tau.shape[0]
    total = 0
    for i in range(n):
        lo, hi = np.inf, -np.inf
        for j in range(n):
            if i != j:
                lo = min(lo, tau[i, j])
                hi = max(hi, tau[i, j])
        threshold = lo + lam * (hi - lo)
        for j in range(n):
            if i != j and tau[i, j] >= threshold:
                total += 1
    return total / n


@njit(cache=True)
def is_stuck(bf: float, iters_since_improve: int, patience: int = 50) -> bool:
    return bf < 2.05 and iters_since_improve >= patience


@njit(cache=True)
def pheromone_bounds(n, best_len, rho=.02, p_best=.05):
    hi = 1. / (rho * best_len)
    root = p_best ** (1. / n)
    lo = hi * (1. - root) / ((n / 2. - 1.) * root)
    return min(lo, hi), hi


@njit(cache=True)
def _deposit(tau, tour, amount):
    for k in range(len(tour)):
        i, j = tour[k], tour[(k + 1) % len(tour)]
        tau[i, j] += amount
        tau[j, i] += amount


@njit(cache=True)
def mmas_update(tau, iteration_tour, iteration_len, global_tour, global_len, iteration, rho, tau_min, tau_max):
    """One contributor before clipping; iteration is 1-based (10,20,... use gb)."""
    out = tau * (1. - rho)
    if iteration % 10 == 0:
        _deposit(out, global_tour, 1. / global_len)
    else:
        _deposit(out, iteration_tour, 1. / iteration_len)
    return np.minimum(np.maximum(out, tau_min), tau_max)


@njit(cache=True)
def _nearest_neighbor(dist):
    n = len(dist)
    tour = np.empty(n, np.int64)
    seen = np.zeros(n, np.bool_)
    tour[0] = 0
    seen[0] = True
    for pos in range(1, n):
        last, nearest, cost = tour[pos - 1], -1, np.inf
        for j in range(n):
            if not seen[j] and dist[last, j] < cost:
                nearest, cost = j, dist[last, j]
        tour[pos] = nearest
        seen[nearest] = True
    return tour


@njit(cache=True)
def _construct(weights, n):
    tours = np.empty((n, n), np.int64)
    available = np.empty(n, np.int64)
    probs = np.empty(n, np.float64)
    # The available array is scanned in city-ID order for a reproducible roulette.
    for ant in range(n):
        start = np.random.randint(n)
        tours[ant, 0] = start
        remaining = n - 1
        c = 0
        for j in range(n):
            if j != start:
                available[c] = j
                c += 1
        for pos in range(1, n):
            prev = tours[ant, pos - 1]
            total = 0.
            for idx in range(remaining):
                probs[idx] = weights[prev, available[idx]]
                total += probs[idx]
            if total <= 0. or not np.isfinite(total):
                # Only a numerical safeguard for AS underflow; never an epsilon floor.
                chosen = np.random.randint(remaining)
            else:
                threshold = np.random.random() * total
                cumulative = 0.
                chosen = remaining - 1
                for idx in range(remaining):
                    cumulative += probs[idx]
                    if threshold < cumulative:
                        chosen = idx
                        break
            tours[ant, pos] = available[chosen]
            for idx in range(chosen, remaining - 1):
                available[idx] = available[idx + 1]
            remaining -= 1
    return tours


@njit(cache=True)
def _run_kernel(dist, mmas, seed, n_iter, use_ls, snapshot_every, alpha, beta, rho, p_best):
    np.random.seed(seed)
    n = len(dist)
    # NN is ONLY an initial scale for tau; it never seeds the recorded best tour.
    scale_len = tour_length(_nearest_neighbor(dist), dist)
    tau_min, tau_max = pheromone_bounds(n, scale_len, rho, p_best)
    tau = np.full((n, n), tau_max if mmas else 1.)
    heuristic = np.zeros((n, n), np.float64)
    for i in range(n):
        for j in range(n):
            if i != j:
                heuristic[i, j] = (1. / dist[i, j]) ** beta
    hist_best = np.empty(n_iter, np.int64)
    hist_avg = np.empty(n_iter, np.float64)
    hist_distinct = np.empty(n_iter, np.int64)
    hist_bf = np.empty(n_iter, np.float64)
    hist_bf_pre = np.empty(n_iter, np.float64)
    hist_iter = np.empty(n_iter, np.int64)
    hist_ls_gain = np.zeros(n_iter, np.int64)
    reset_mask = np.zeros(n_iter, np.bool_)
    bound_min = np.empty(n_iter, np.float64)
    bound_max = np.empty(n_iter, np.float64)
    ns = 0 if snapshot_every <= 0 else 2 + (n_iter - 1) // snapshot_every + int((n_iter - 1) % snapshot_every != 0)
    snap_tau = np.empty((ns, n, n), np.float64)
    snap_tours = np.empty((ns, n), np.int64)
    snap_iter = np.empty(ns, np.int64)
    snap_count = 0
    best_len = np.iinfo(np.int64).max
    best_tour = np.arange(n, dtype=np.int64)
    last_improve, n_resets = 0, 0
    max_bound_violation = 0.
    for it in range(n_iter):
        weights = tau ** alpha * heuristic
        tours = _construct(weights, n)
        lengths = np.empty(n, np.int64)
        for ant in range(n):
            lengths[ant] = tour_length(tours[ant], dist)
        ib = np.argmin(lengths)
        hist_avg[it] = np.mean(lengths)  # raw ant mean before the one LS call
        hist_distinct[it] = _count_distinct(tours)
        if use_ls:
            before = lengths[ib]
            tours[ib] = two_opt(tours[ib], dist)
            lengths[ib] = tour_length(tours[ib], dist)
            hist_ls_gain[it] = before - lengths[ib]
        hist_iter[it] = lengths[ib]
        if lengths[ib] < best_len:
            best_len, best_tour = lengths[ib], tours[ib].copy()
            last_improve = it + 1
            if mmas:
                tau_min, tau_max = pheromone_bounds(n, best_len, rho, p_best)
        if mmas:
            tau = mmas_update(tau, tours[ib], lengths[ib], best_tour, best_len, it + 1, rho, tau_min, tau_max)
        else:
            tau *= (1. - rho)
            for ant in range(n):
                _deposit(tau, tours[ant], 100. / lengths[ant])
        bf_before = branching_factor(tau)
        hist_bf_pre[it] = bf_before
        if mmas and is_stuck(bf_before, (it + 1) - last_improve):
            # Reset pheromone, NEVER the remembered best solution.
            tau[:, :] = tau_max
            reset_mask[it] = True
            n_resets += 1
        hist_best[it] = best_len
        hist_bf[it] = branching_factor(tau)
        bound_min[it], bound_max[it] = tau_min, tau_max
        if mmas:
            max_bound_violation = max(max_bound_violation, tau_min - np.min(tau), np.max(tau) - tau_max)
            assert tau_min <= np.min(tau) and np.max(tau) <= tau_max
        if snapshot_every > 0 and (it == 0 or (it + 1) % snapshot_every == 0 or it == n_iter - 1):
            snap_tau[snap_count] = tau
            snap_tours[snap_count] = best_tour
            snap_iter[snap_count] = it + 1
            snap_count += 1
    return (best_tour, best_len, hist_best, hist_avg, hist_distinct, hist_bf,
            n_resets, snap_tau[:snap_count], snap_tours[:snap_count], snap_iter[:snap_count],
            reset_mask, hist_bf_pre, hist_iter, hist_ls_gain, bound_min, bound_max, max_bound_violation)


def run_aco(dist, variant: str, seed: int, n_iter: int = 1000,
            local_search=None, snapshot_every=None, *, alpha=1., beta=None,
            rho=None, p_best=.05) -> dict:
    """Required interface plus explicit keyword-only diagnostic controls.

    variant is AS/MMAS. Additional controls never alter the preregistered
    four-way experiment. Construction count is exactly n_iter * n.
    runtime_s includes all histories/metrics, excludes prior JIT warm-up and I/O.
    """
    if variant not in ("AS", "MMAS"):
        raise ValueError("variant must be AS or MMAS")
    d = np.ascontiguousarray(dist, dtype=np.int64)
    n = len(d)
    if d.ndim != 2 or d.shape != (n, n) or n < 3 or not np.array_equal(d, d.T):
        raise ValueError("Need a symmetric square distance matrix, n >= 3")
    if np.any(d[np.triu_indices(n, 1)] <= 0) or np.any(np.diag(d)):
        raise ValueError("Off-diagonal distances must be positive; diagonal zero")
    if local_search is not None and local_search is not two_opt:
        raise ValueError("Supported local_search values are None and two_opt")
    if not isinstance(n_iter, int) or n_iter < 1:
        raise ValueError("n_iter must be a positive integer")
    if snapshot_every is not None and (not isinstance(snapshot_every, int) or snapshot_every < 1):
        raise ValueError("snapshot_every must be a positive integer or None")
    beta = (5. if variant == "AS" else 2.) if beta is None else float(beta)
    rho = (.5 if variant == "AS" else .02) if rho is None else float(rho)
    if alpha < 0 or beta < 0 or not 0 < rho < 1 or not 0 < p_best < 1:
        raise ValueError("Invalid ACO parameters")
    start = perf_counter()
    raw = _run_kernel(d, variant == "MMAS", int(seed), n_iter, local_search is not None,
                      0 if snapshot_every is None else snapshot_every, float(alpha), beta, rho, float(p_best))
    runtime = perf_counter() - start
    keys = ["best_tour", "best_len", "hist_best", "hist_avg", "hist_distinct", "hist_bf", "n_resets"]
    out = dict(zip(keys, raw[:7]))
    out.update(runtime_s=runtime, snapshots=[{"iteration": int(it), "tau": tau.copy(), "best_tour": t.copy()}
               for it, tau, t in zip(raw[9], raw[7], raw[8])], reset_mask=raw[10], hist_bf_pre_reset=raw[11],
               hist_iter_best=raw[12], hist_ls_gain=raw[13], hist_tau_min=raw[14], hist_tau_max=raw[15],
               max_bound_violation=float(raw[16]), tours_constructed=n * n_iter,
               ls_calls=n_iter if local_search is not None else 0,
               parameters={"alpha": float(alpha), "beta": beta, "rho_evaporation": rho,
                           "Q": 100 if variant == "AS" else 1, "p_best": p_best, "m": n,
                           "as_tau0": 1. if variant == "AS" else None})
    return out


def warm_up():
    """Call once, outside the timed benchmark, to compile every kernel path."""
    d = np.array([[0, 2, 3, 1], [2, 0, 2, 3], [3, 2, 0, 2], [1, 3, 2, 0]], dtype=np.int64)
    for v in ("AS", "MMAS"):
        for ls in (None, two_opt):
            run_aco(d, v, 0, 2, local_search=ls, snapshot_every=1)
