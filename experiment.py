"""Sequential, checkpointed benchmark. Run from any working directory.

python experiment.py --iterations 1000 --seeds 20 --control
Each run checkpoints an NPZ before fsync of the CSV row. Resume is guarded by
the algorithm-source hash and exact configuration. No parallel benchmark runs.
"""
from pathlib import Path
import argparse, csv, hashlib, json, os, platform, random, sys
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon
from aco import load_instance, run_aco, two_opt, warm_up

ROOT = Path(__file__).resolve().parent
VARIANTS = ['AS', 'AS+2opt', 'MMAS', 'MMAS+2opt']


def holm_adjust(pvalues):
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    current = 0.
    for rank, idx in enumerate(order):
        current = max(current, min(1., (len(p) - rank) * p[idx]))
        adjusted[idx] = current
    return adjusted


def summarize(results_dir=ROOT / 'results'):
    results_dir = Path(results_dir)
    df = pd.read_csv(results_dir / 'runs.csv')
    main = df[df['variant'].isin(VARIANTS)]
    summary = main.groupby(['instance', 'variant'], sort=False).agg(
        seeds=('seed', 'count'), mean_gap_pct=('gap_pct', 'mean'), std_gap_pct=('gap_pct', 'std'),
        best_gap_pct=('gap_pct', 'min'), worst_gap_pct=('gap_pct', 'max'),
        median_gap_pct=('gap_pct', 'median'), mean_runtime_s=('runtime_s', 'mean'),
        std_runtime_s=('runtime_s', 'std'), mean_resets=('n_resets', 'mean'),
        optimal_hits=('best_len', lambda s: int(np.sum(s == int(main.loc[s.index, 'opt'].iloc[0]))))).reset_index()
    summary.to_csv(results_dir / 'summary.csv', index=False)
    rng = np.random.default_rng(20261112)
    rows = []
    for name in ('eil51', 'berlin52', 'kroA100'):
        part = main[main.instance == name]
        for a, b in [('AS', 'MMAS'), ('MMAS', 'MMAS+2opt')]:
            x = part[part.variant == a].sort_values('seed').gap_pct.to_numpy()
            y = part[part.variant == b].sort_values('seed').gap_pct.to_numpy()
            u, p = mannwhitneyu(x, y, alternative='two-sided', method='asymptotic', use_continuity=True)
            diff = x - y
            w_p = 1. if np.all(diff == 0) else float(wilcoxon(diff, alternative='two-sided', zero_method='wilcox').pvalue)
            boot = np.mean(diff[rng.integers(0, len(diff), size=(10000, len(diff)))], axis=1)
            rows.append({'instance': name, 'comparison': f'{a} vs {b}', 'n_per_group': len(x),
                         'U': float(u), 'p_value_two_sided': float(p), 'paired_wilcoxon_p': w_p,
                         'mean_gap_reduction_pp': float(np.mean(diff)),
                         'paired_bootstrap_lo_pp': float(np.percentile(boot, 2.5)),
                         'paired_bootstrap_hi_pp': float(np.percentile(boot, 97.5)),
                         'prob_b_better_plus_half_tie': float(np.mean(x[:, None] > y[None, :]) + .5 * np.mean(x[:, None] == y[None, :]))})
    stats = pd.DataFrame(rows)
    stats['p_holm_6_tests'] = holm_adjust(stats.p_value_two_sided)
    stats.to_csv(results_dir / 'statistics.csv', index=False)
    if (df.variant == 'AS_beta2').any():
        df[df.variant == 'AS_beta2'].groupby('instance').agg(
            mean_gap_pct=('gap_pct', 'mean'), std_gap_pct=('gap_pct', 'std'),
            mean_runtime_s=('runtime_s', 'mean')).to_csv(results_dir / 'beta_control.csv')
    return df, summary, stats


def run_suite(n_iter=1000, seeds=20, control=True, results_dir=ROOT / 'results'):
    results_dir = Path(results_dir)
    (results_dir / 'runs').mkdir(parents=True, exist_ok=True)
    source_hash = hashlib.sha256((ROOT / 'aco.py').read_bytes()).hexdigest()
    config = {'iterations': n_iter, 'seeds': list(range(seeds)), 'variants': VARIANTS + (['AS_beta2'] if control else []),
              'instances': ['eil51', 'berlin52', 'kroA100'], 'source_sha256': source_hash,
              'budget': 'm=n, all iterations, no optimum-based early stopping',
              'timing': 'sequential wall time, warmed JIT, includes metrics, excludes files/plots',
              'distinct_definition': 'raw constructed tours before LS, canonical undirected edge cycles',
              'average_definition': 'raw constructed ant lengths before LS',
              'rho_definition': 'evaporation', 'as_tau_initial': 1., 'restart_bf_threshold': 2.05,
              'restart_patience': 50, 'lambda': .05}
    cf = results_dir / 'config.json'
    if cf.exists() and json.loads(cf.read_text()) != config:
        raise RuntimeError('Checkpoint configuration/source differs. Use a fresh results folder.')
    cf.write_text(json.dumps(config, indent=2))
    warm_up()
    import numba, scipy, tsplib95
    metadata = {'python': sys.version, 'platform': platform.platform(), 'processor': platform.processor(),
                'cpu_count': os.cpu_count(), 'numpy': np.__version__, 'numba': numba.__version__,
                'scipy': scipy.__version__, 'tsplib95': tsplib95.__version__,
                'schedule_seed': 20261112, 'benchmark_workers': 1}
    (results_dir / 'environment.json').write_text(json.dumps(metadata, indent=2))
    csv_path = results_dir / 'runs.csv'
    fields = ['instance', 'variant', 'seed', 'n_iter', 'n', 'opt', 'tours_constructed', 'ls_calls',
              'best_len', 'gap_pct', 'runtime_s', 'n_resets', 'min_distinct', 'final_distinct',
              'final_bf', 'max_bound_violation', 'artifact']
    done = set()
    if csv_path.exists():
        for row in csv.DictReader(csv_path.open()):
            if not (results_dir / row['artifact']).exists():
                raise RuntimeError('Missing checkpoint artifact: ' + row['artifact'])
            done.add((row['instance'], row['variant'], int(row['seed'])))
    instances = {name: load_instance(name) for name in config['instances']}
    jobs = [(name, v, s) for name in instances for v in config['variants'] for s in range(seeds)]
    random.Random(20261112).shuffle(jobs)  # Balance timing drift across variants.
    with csv_path.open('a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if f.tell() == 0:
            writer.writeheader()
        for idx, (name, v, seed) in enumerate(jobs):
            if (name, v, seed) in done:
                continue
            inst = instances[name]
            variant = 'MMAS' if v.startswith('MMAS') else 'AS'
            ls = two_opt if '+2opt' in v else None
            kwargs = {'beta': 2.} if v == 'AS_beta2' else {}
            r = run_aco(inst['dist'], variant, seed, n_iter, ls, **kwargs)
            assert r['best_len'] >= inst['opt']
            assert r['tours_constructed'] == n_iter * len(inst['dist'])
            artifact = f'runs/{name}__{v}__seed{seed:02d}.npz'
            arrays = {k: val for k, val in r.items() if isinstance(val, np.ndarray)}
            np.savez_compressed(results_dir / artifact, **arrays)
            row = {k: r[k] for k in ('best_len', 'runtime_s', 'n_resets', 'tours_constructed', 'ls_calls', 'max_bound_violation')}
            row.update(instance=name, variant=v, seed=seed, n_iter=n_iter, n=len(inst['dist']), opt=inst['opt'],
                       gap_pct=100. * (r['best_len'] - inst['opt']) / inst['opt'],
                       min_distinct=int(np.min(r['hist_distinct'])), final_distinct=int(r['hist_distinct'][-1]),
                       final_bf=float(r['hist_bf'][-1]), artifact=artifact)
            writer.writerow(row)
            f.flush()
            os.fsync(f.fileno())
            if idx % 8 == 0 or idx == len(jobs) - 1:
                print(f"{idx+1:3}/{len(jobs)}  {name:8} {v:12} seed {seed:2} L={r['best_len']:5} "
                      f"gap={row['gap_pct']:.3f}% time={r['runtime_s']:.2f}s resets={r['n_resets']}", flush=True)
    df, summary, stats = summarize(results_dir)
    main = df[df.variant.isin(VARIANTS)]
    assert len(main) == 3 * 4 * seeds and not main.duplicated(['instance', 'variant', 'seed']).any()
    assert main.groupby(['instance', 'variant']).size().eq(seeds).all()
    print(summary.to_string(index=False), flush=True)
    print(stats.to_string(index=False), flush=True)
    return df, summary, stats


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--iterations', type=int, default=1000)
    p.add_argument('--seeds', type=int, default=20)
    p.add_argument('--control', action='store_true')
    p.add_argument('--output', type=Path, default=ROOT / 'results')
    args = p.parse_args()
    run_suite(args.iterations, args.seeds, args.control, args.output)
