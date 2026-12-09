"""Requirement-driven acceptance checks, independent of the plotting code."""
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aco import (load_instance, load_optimal_tour, tour_length, two_opt,
    count_distinct_tours, branching_factor, is_stuck, pheromone_bounds,
    mmas_update, run_aco, warm_up)


def reference_as(dist, seed, rounds):
    """Transparent independent AS reconstruction; NOT the missing course code."""
    rng = np.random.RandomState(seed)
    n = len(dist)
    eta = np.zeros_like(dist, dtype=float)
    mask = dist > 0
    eta[mask] = (1. / dist[mask]) ** 5
    tau = np.ones((n, n))
    best, hist = np.inf, []
    for _ in range(rounds):
        weights = tau * eta
        tours, lengths = [], []
        for ant in range(n):
            start = int(rng.randint(n))
            tour, remaining = [start], [i for i in range(n) if i != start]
            while remaining:
                w = [weights[tour[-1], j] for j in remaining]
                u = rng.random_sample() * sum(w)
                cum, chosen = 0., len(w) - 1
                for idx, v in enumerate(w):
                    cum += v
                    if u < cum:
                        chosen = idx
                        break
                tour.append(remaining.pop(chosen))
            t = np.array(tour, dtype=np.int64)
            length = int(sum(dist[t[i], t[(i + 1) % n]] for i in range(n)))
            tours.append(t)
            lengths.append(length)
        best = min(best, min(lengths))
        hist.append(best)
        tau *= .5
        for t, length in zip(tours, lengths):
            for i in range(n):
                a, b = t[i], t[(i + 1) % n]
                tau[a, b] += 100. / length
                tau[b, a] += 100. / length
    return np.asarray(hist, np.int64)


def min_two_opt_delta(tour, d):
    values = []
    n = len(tour)
    for i in range(n - 2):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            a, b, c, e = tour[i], tour[i + 1], tour[j], tour[(j + 1) % n]
            values.append(int(d[a, c] + d[b, e] - d[a, b] - d[c, e]))
    return min(values)


def run_checks(output=None):
    warm_up()
    checks = []
    def record(name, detail):
        checks.append({"check": name, "status": "PASS", "detail": detail})
    instances = {name: load_instance(name) for name in ("eil51", "berlin52", "kroA100")}
    for name, inst in instances.items():
        t = load_optimal_tour(name)
        assert np.array_equal(np.sort(t), np.arange(len(t)))
        assert tour_length(t, inst["dist"]) == inst["opt"]
        record(f"TSPLIB {name}", f"Independent all-edge rounding check; optimal tour = {inst['opt']}")
    rng = np.random.default_rng(20261112)
    for name, inst in instances.items():
        d, n = inst['dist'], len(inst['dist'])
        for _ in range(20):
            t = rng.permutation(n).astype(np.int64)
            improved = two_opt(t, d)
            assert np.array_equal(np.sort(improved), np.arange(n))
            assert tour_length(improved, d) <= tour_length(t, d)
            assert min_two_opt_delta(improved, d) >= 0
        record(f"2-opt {name}", "20 random tours: permutation, non-increase, and full local optimality")
    t = np.array([0, 1, 2, 3, 4])
    same = [np.roll(t, i) for i in range(5)] + [np.roll(t[::-1], i) for i in range(5)]
    assert count_distinct_tours(same) == 1
    assert count_distinct_tours(same + [np.array([0, 2, 1, 3, 4])]) == 2
    record("Tour identity", "Rotation/reversal invariant, exact undirected cycle identity")
    assert branching_factor(np.ones((10, 10))) == 9.
    sparse = np.ones((10, 10)) * .001
    for i in range(10):
        sparse[i, (i + 1) % 10] = sparse[(i + 1) % 10, i] = 1.
    assert branching_factor(sparse) == 2.
    assert not is_stuck(2., 49) and is_stuck(2., 50)
    assert not is_stuck(2.05, 100) and not is_stuck(3., 100)
    record("Branching / reset trigger", "Uniform=n-1; two strong neighbors=2; strict <2.05 and >=50")
    a = np.arange(7, dtype=np.int64)
    g = np.array([0, 2, 4, 6, 1, 3, 5], np.int64)
    tau = np.full((7, 7), .5)
    for iteration, expected, length in [(1, a, 100), (10, g, 90)]:
        updated = mmas_update(tau, a, 100, g, 90, iteration, .02, .001, 1.)
        delta = updated - tau * .98
        expected_edges = {tuple(sorted((int(expected[i]), int(expected[(i + 1) % 7])))) for i in range(7)}
        positive = {(i, j) for i in range(7) for j in range(i + 1, 7) if delta[i, j] > 1e-12}
        assert positive == expected_edges and len(positive) == 7
        for i, j in positive:
            assert abs(delta[i, j] - 1. / length) < 1e-12
    record("MMAS one contributor", "Exactly n undirected edges; global-best only at iteration 10")
    lo, hi = pheromone_bounds(3, 100)
    assert lo == hi
    record("Bounds on small n", "tau_min clamped to tau_max for n=3")
    d = instances['eil51']['dist']
    for seed in (0, 1):
        r = run_aco(d, 'AS', seed, 8)
        assert np.array_equal(r['hist_best'], reference_as(d, seed, 8))
    record("AS independent formula reference", "Seeds 0 and 1 match 8 complete iterations; course equivalence UNVERIFIED")
    for variant in ('AS', 'MMAS'):
        for ls in (None, two_opt):
            r = run_aco(d, variant, 3, 12, ls, snapshot_every=5)
            r2 = run_aco(d, variant, 3, 12, ls)
            assert np.array_equal(r['hist_best'], r2['hist_best'])
            assert len(r['hist_avg']) == 12 and r['tours_constructed'] == 12 * len(d)
            assert np.all(np.diff(r['hist_best']) <= 0)
            assert tour_length(r['best_tour'], d) == r['best_len']
            assert r['max_bound_violation'] == 0.
            assert r['snapshots'][-1]['iteration'] == 12
            if len(r['snapshots']) > 1:
                previous = r['snapshots'][1]['tau'].copy()
                r['snapshots'][0]['tau'][0, 1] = -5
                assert np.array_equal(previous, r['snapshots'][1]['tau'])
    record("End-to-end invariants", "All 4 variants: repeatability, budget, monotone best, independent snapshots, bounds")
    # Direct geometric sanity check on an exact Euclidean square.
    square = np.array([[0, 0], [100, 0], [100, 100], [0, 100]])
    sd = np.floor(np.linalg.norm(square[:, None] - square[None, :], axis=2) + .5).astype(np.int64)
    crossed = np.array([0, 2, 1, 3], np.int64)
    assert tour_length(crossed, sd) == 482
    assert tour_length(two_opt(crossed, sd), sd) == 400
    record("2-opt crossing demo", "Crossed square 482 -> 400, two crossing edges removed")
    result = {"checks": checks, "passed": len(checks), "failed": 0,
              "course_equivalence": "UNVERIFIED: original course Colab not attached"}
    if output:
        Path(output).write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result


if __name__ == '__main__':
    result = run_checks(Path(__file__).resolve().parents[1] / 'results' / 'acceptance.json')
    for check in result['checks']:
        print('PASS', check['check'], '-', check['detail'])
