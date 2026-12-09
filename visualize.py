"""Rebuild all scientific figures, run-level diagnostic demonstrations and MP4.

All main charts use the saved measured runs. Separate alpha=5 diagnostics are
labelled and NEVER enter the 240-run table or the primary hypothesis tests.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.animation import FuncAnimation, FFMpegWriter
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from aco import load_instance, tour_length, two_opt, run_aco, branching_factor
from experiment import summarize, VARIANTS

ROOT = Path(__file__).resolve().parent
COLORS = {'AS': '#e16b4c', 'AS+2opt': '#f5b645', 'MMAS': '#158c9a', 'MMAS+2opt': '#5c55af', 'AS_beta2': '#7d8b96'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.titleweight': 'bold', 'figure.facecolor': 'white',
                     'axes.labelcolor': '#344254', 'text.color': '#18283a', 'axes.edgecolor': '#aab3bd',
                     'xtick.color': '#455468', 'ytick.color': '#455468', 'savefig.facecolor': 'white'})


def save(fig, name):
    p = ROOT / 'figures' / name
    p.parent.mkdir(exist_ok=True)
    fig.savefig(p.with_suffix('.png'), dpi=170, bbox_inches='tight')
    fig.savefig(p.with_suffix('.svg'), bbox_inches='tight')
    plt.close(fig)


def plot_tour(ax, coords, tour, color='#158c9a', title=None):
    closed = np.r_[tour, tour[0]]
    ax.plot(coords[closed, 0], coords[closed, 1], color=color, linewidth=1.4)
    ax.scatter(coords[:, 0], coords[:, 1], color='#18283a', s=9, zorder=3)
    ax.set_aspect('equal')
    ax.set_xticks([]); ax.set_yticks([])
    if title: ax.set_title(title, fontsize=10)
    for sp in ax.spines.values(): sp.set_visible(False)


def top_edges(tau, coords, k=5):
    n = len(tau)
    mask = np.ones_like(tau, dtype=bool)
    np.fill_diagonal(mask, False)
    scale = float(np.max(tau[mask]))
    edges = set()
    for i in range(n):
        ids = np.argsort(tau[i])[::-1]
        chosen = [int(j) for j in ids if j != i][:k]
        for j in chosen:
            edges.add(tuple(sorted((i, j))))
    edges = sorted(edges)
    segments = np.array([[coords[i], coords[j]] for i, j in edges])
    strengths = np.array([tau[i, j] / scale for i, j in edges])
    return segments, strengths


def make_figures():
    df, summary, stats = summarize()
    names = ['eil51', 'berlin52', 'kroA100']
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    for ax, name in zip(axes, names):
        part = df[df.instance == name]
        values = [part[part.variant == v].gap_pct.to_numpy() for v in VARIANTS]
        bp = ax.boxplot(values, tick_labels=['AS', 'AS+2opt', 'MMAS', 'MMAS+2opt'], patch_artist=True,
                        medianprops={'color': '#18283a', 'linewidth': 1.6})
        for box, v, x in zip(bp['boxes'], VARIANTS, range(1, 5)):
            box.set_facecolor(COLORS[v]); box.set_alpha(.22)
            y = part[part.variant == v].sort_values('seed').gap_pct.to_numpy()
            jitter = np.random.default_rng(0).uniform(-.12, .12, len(y))
            ax.scatter(x + jitter, y, color=COLORS[v], s=20, alpha=.8, zorder=3)
        ax.set_title(f'{name}  |  {part.n.iloc[0]} cities')
        ax.tick_params(axis='x', rotation=25)
        ax.set_ylabel('Final best gap (%)')
        ax.grid(axis='y', alpha=.15)
    fig.suptitle('Measured outcomes across 20 seeds per method', fontsize=17, fontweight='bold')
    fig.text(.5, .005, '1,000 iterations; m=n; seeds 0-19. Dots are individual runs, not synthetic samples.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, .94)); save(fig, '01_gap_boxplots')

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, name in zip(axes, names):
        inst = load_instance(name)
        for v in VARIANTS:
            records = df[(df.instance == name) & (df.variant == v)].sort_values('seed')
            histories = np.array([np.load(ROOT / 'results' / p)['hist_best'] for p in records.artifact])
            gap = 100. * (histories - inst['opt']) / inst['opt']
            x = np.arange(1, gap.shape[1] + 1) * len(inst['dist'])
            med, q1, q3 = np.median(gap, axis=0), np.quantile(gap, .25, axis=0), np.quantile(gap, .75, axis=0)
            ax.plot(x, med, color=COLORS[v], label=v, linewidth=1.9)
            ax.fill_between(x, q1, q3, color=COLORS[v], alpha=.1)
        ax.set_title(name); ax.set_xlabel('Tours constructed'); ax.set_ylabel('Best-so-far gap (%)')
        ax.set_xscale('log'); ax.grid(alpha=.15)
    axes[0].legend(fontsize=8)
    fig.suptitle('Convergence: median and interquartile range of 20 seeds', fontsize=16, fontweight='bold')
    fig.tight_layout(rect=(0, 0, 1, .92)); save(fig, '02_convergence')

    demo_dir = ROOT / 'results' / 'demos'; demo_dir.mkdir(exist_ok=True)
    kro = load_instance('kroA100')
    demos = {}
    for label, variant, alpha in [('AS', 'AS', 1.), ('MMAS', 'MMAS', 1.), ('AS_alpha5_diagnostic', 'AS', 5.)]:
        r = run_aco(kro['dist'], variant, 0, 1000, alpha=alpha)
        demos[label] = r
        np.savez_compressed(demo_dir / f'{label}.npz', **{k: v for k, v in r.items() if isinstance(v, np.ndarray)})
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.2))
    x = np.arange(1, 1001)
    for label, r, c in [('AS', demos['AS'], COLORS['AS']), ('MMAS', demos['MMAS'], COLORS['MMAS'])]:
        axes[0, 0].plot(x, r['hist_best'], color=c, label=f'{label} best-so-far')
        axes[0, 0].plot(x, r['hist_avg'], color=c, alpha=.45, linewidth=.8, label=f'{label} raw ant mean')
        axes[0, 1].plot(x, r['hist_distinct'], color=c, alpha=.8, label=label)
        axes[1, 0].plot(x, r['hist_bf_pre_reset'], color=c, alpha=.8, label=f'{label} before reset')
    diag = demos['AS_alpha5_diagnostic']
    axes[1, 1].plot(x, diag['hist_distinct'], color='#c74558', label='distinct tours (alpha=5)')
    twin = axes[1, 1].twinx(); twin.plot(x, diag['hist_bf'], color='#455468', alpha=.7, label='branching')
    twin.set_ylabel('Branching factor')
    for ax in axes.flat:
        ax.set_xlabel('Iteration'); ax.grid(alpha=.13)
    axes[0, 0].set_title('kroA100, seed 0 | best and average'); axes[0, 0].set_ylabel('Integer tour length')
    axes[0, 1].set_title('Raw constructed tour diversity'); axes[0, 1].set_ylabel('Distinct undirected tours')
    axes[1, 0].set_title('Branching before any reset'); axes[1, 0].set_ylabel('lambda=0.05 branching factor')
    axes[1, 0].axhline(2.05, color='#88929c', linestyle=':', linewidth=1)
    axes[1, 1].set_title('Stress demonstration | not in benchmark'); axes[1, 1].set_ylabel('Distinct tours')
    axes[0, 0].legend(fontsize=7, ncol=2); axes[0, 1].legend(fontsize=8); axes[1, 1].legend(fontsize=8)
    fig.tight_layout(); save(fig, '03_stagnation_evidence')

    r = demos['MMAS']; resets = np.flatnonzero(r['reset_mask'])
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    if len(resets):
        event = int(resets[0]); start, end = max(0, event - 20), min(1000, event + 30)
        xx = np.arange(start + 1, end + 1)
        axes[0].plot(xx, r['hist_bf_pre_reset'][start:end], color='#158c9a', label='Before rule 3')
        axes[0].plot(xx, r['hist_bf'][start:end], color='#5c55af', alpha=.7, label='After rule 3')
        for e in resets[(resets >= start) & (resets < end)]:
            axes[0].axvline(e + 1, color='#f5b645', alpha=.25)
        axes[0].set_title(f'First natural restart at iteration {event+1}')
        axes[0].set_xlabel('Iteration'); axes[0].set_ylabel('Branching factor'); axes[0].legend(fontsize=8)
    counts = df[df.variant.isin(['MMAS', 'MMAS+2opt'])].groupby(['instance', 'variant']).n_resets.mean().unstack()
    counts.plot.bar(ax=axes[1], color=[COLORS[v] for v in counts.columns], rot=0)
    axes[1].set_title('Measured reset frequency | mean of 20 seeds')
    axes[1].set_ylabel('Resets per 1,000 iterations'); axes[1].set_xlabel(''); axes[1].legend(fontsize=8)
    fig.text(.5, .005, 'Specification has no reset cooldown: branching is relative to the row range and can return to 2 immediately.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .06, 1, 1)); save(fig, '04_reset_behavior')

    fig, axes = plt.subplots(3, 4, figsize=(13, 10))
    for row, name in enumerate(names):
        inst = load_instance(name)
        for col, v in enumerate(VARIANTS):
            run = df[(df.instance == name) & (df.variant == v) & (df.seed == 0)].iloc[0]
            t = np.load(ROOT / 'results' / run.artifact)['best_tour']
            plot_tour(axes[row, col], inst['coords'], t, COLORS[v], f'{v} | L={run.best_len} | {run.gap_pct:.2f}%')
        axes[row, 0].set_ylabel(name, fontsize=13, fontweight='bold')
    fig.suptitle('Tour geometry: seed 0 for all methods (not best-seed selection)', fontsize=15, fontweight='bold')
    fig.tight_layout(rect=(0, 0, 1, .95)); save(fig, '05_tour_comparison')

    berlin = load_instance('berlin52')
    before = np.random.default_rng(7).permutation(52).astype(np.int64)
    after = two_opt(before, berlin['dist'])
    np.savez_compressed(demo_dir / 'two_opt.npz', before=before, after=after)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, t, c, title in [(axes[0], before, COLORS['AS'], 'Random tour'), (axes[1], after, COLORS['MMAS'], 'First-improvement 2-opt local optimum')]:
        plot_tour(ax, berlin['coords'], t, c, f"{title}\nL = {tour_length(t, berlin['dist']):,}")
    fig.suptitle('2-opt reverses a segment whenever the integer length decreases', fontsize=15, fontweight='bold')
    fig.tight_layout(rect=(0, 0, 1, .9)); save(fig, '06_two_opt')

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    for ax, name in zip(axes, names):
        s = summary[summary.instance == name].set_index('variant').loc[VARIANTS]
        ax.bar(np.arange(4), s.mean_runtime_s, color=[COLORS[v] for v in VARIANTS], alpha=.8,
               yerr=s.std_runtime_s, capsize=3)
        ax.set_xticks(np.arange(4), VARIANTS, rotation=25); ax.set_title(name)
        ax.set_ylabel('Seconds per run (mean +/- sample SD)'); ax.grid(axis='y', alpha=.15)
    fig.suptitle('Wall time includes diagnostic metrics; JIT and file writing excluded', fontsize=14, fontweight='bold')
    fig.tight_layout(rect=(0, 0, 1, .91)); save(fig, '07_runtime')

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
    for ax, name in zip(axes, names):
        part = df[df.instance == name]
        labels = ['AS', 'AS_beta2', 'MMAS']
        means = [part[part.variant == v].gap_pct.mean() for v in labels]
        sds = [part[part.variant == v].gap_pct.std() for v in labels]
        ax.bar(range(3), means, yerr=sds, capsize=3, color=[COLORS[v] for v in labels], alpha=.8)
        ax.set_xticks(range(3), ['AS beta=5', 'AS beta=2', 'MMAS beta=2'], rotation=15)
        ax.set_title(name); ax.set_ylabel('Final gap (%) | mean +/- SD'); ax.grid(axis='y', alpha=.15)
    fig.suptitle('Additional control: changing beta alone does not isolate all MMAS rules', fontsize=14, fontweight='bold')
    fig.tight_layout(rect=(0, 0, 1, .91)); save(fig, '08_beta_control')

    fig, ax = plt.subplots(figsize=(12, 4.6)); ax.axis('off')
    labels = ['Integer\nTSPLIB distances', 'Construct n tours\nroulette selection', '2-opt on one\niteration-best', 'Record best\nand raw diversity', 'Evaporate\nand deposit', 'MMAS clip\nthen reset check']
    positions = [(.01, .65), (.34, .65), (.67, .65), (.67, .17), (.34, .17), (.01, .17)]
    for k, (text, (x, y)) in enumerate(zip(labels, positions)):
        ax.add_patch(FancyBboxPatch((x, y), .28, .25, boxstyle='round,pad=.015', facecolor='#eef5f7', edgecolor='#158c9a', linewidth=1.5))
        ax.text(x + .14, y + .125, text, ha='center', va='center', fontsize=12, fontweight='bold')
        if k < 5:
            nx, ny = positions[k + 1]
            if k == 2: ends = ((x + .14, y - .02), (nx + .14, ny + .29))
            elif k < 2: ends = ((x + .295, y + .125), (nx - .02, ny + .125))
            else: ends = ((x - .02, y + .125), (nx + .295, ny + .125))
            ax.add_patch(FancyArrowPatch(*ends, arrowstyle='-|>', mutation_scale=15, color='#6b7d8f', linewidth=1.7))
    ax.text(.5, .99, 'One measured iteration: fixed tour budget, optional extra local search work', ha='center', va='top', fontsize=15, fontweight='bold')
    save(fig, '09_data_flow')

    facts = {'demo_seed': 0, 'demo_instance': 'kroA100', 'first_reset_iteration': int(resets[0] + 1) if len(resets) else None,
             'demo_mmas_resets': int(r['n_resets']),
             'as_main_min_distinct': int(np.min(demos['AS']['hist_distinct'])),
             'as_alpha5_first_single_tour_iteration': int(np.flatnonzero(diag['hist_distinct'] == 1)[0] + 1) if np.any(diag['hist_distinct'] == 1) else None,
             'two_opt_before': int(tour_length(before, berlin['dist'])), 'two_opt_after': int(tour_length(after, berlin['dist']))}
    (ROOT / 'results' / 'demo_facts.json').write_text(json.dumps(facts, indent=2))
    return facts


def make_animation(path=None, duration=30, fps=15):
    inst = load_instance('berlin52')
    records = {v: run_aco(inst['dist'], v, 0, 1000, snapshot_every=5) for v in ['AS', 'MMAS']}
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 6.5), dpi=100)
    fig.suptitle('PHEROMONE REPLAY  |  berlin52  |  seed 0', fontsize=18, fontweight='bold', y=.97)
    fig.text(.5, .045, 'Top-5 incident edges per city, deduplicated. Width = 0.1 + 3.4 x (tau / frame off-diagonal max).', ha='center', fontsize=9)
    fig.text(.5, .018, 'Widths are normalized separately in each panel. Distinct tours are counted before local search (none in this replay).', ha='center', fontsize=9)
    frames = int(duration * fps)
    def update(frame):
        idx = min(len(records['AS']['snapshots']) - 1, int(frame / max(1, frames - 1) * (len(records['AS']['snapshots']) - 1)))
        for ax, v in zip(axes, ['AS', 'MMAS']):
            ax.clear(); r = records[v]; snap = r['snapshots'][idx]
            it, tau = snap['iteration'], snap['tau']
            segments, strengths = top_edges(tau, inst['coords'])
            colors = np.tile(matplotlib.colors.to_rgba(COLORS[v]), (len(strengths), 1))
            colors[:, 3] = .08 + .82 * strengths
            ax.add_collection(LineCollection(segments, linewidths=.1 + 3.4 * strengths, colors=colors, zorder=1))
            ax.scatter(*inst['coords'].T, s=13, c='#18283a', zorder=3)
            t = snap['best_tour']; closed = np.r_[t, t[0]]
            ax.plot(*inst['coords'][closed].T, color='#18283a', linewidth=.65, alpha=.48)
            ax.set_aspect('equal'); ax.autoscale(); ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values(): sp.set_visible(False)
            resets = int(np.sum(r['reset_mask'][:it]))
            ax.set_title(f"{v} | iteration {it:04d}/1000\nBest {r['hist_best'][it-1]:,}  |  unique {r['hist_distinct'][it-1]}/52  |  branching {r['hist_bf'][it-1]:.2f}\nResets {resets}", fontsize=11, color=COLORS[v], pad=12)
        return []
    fig.tight_layout(rect=(.02, .10, .98, .89))
    anim = FuncAnimation(fig, update, frames=frames, interval=1000 / fps, blit=False)
    path = Path(path) if path else ROOT / 'media' / 'AS_vs_MMAS_Pheromone_30s.mp4'
    anim.save(str(path), writer=FFMpegWriter(fps=fps, codec='libx264', bitrate=1500,
              extra_args=['-pix_fmt', 'yuv420p', '-movflags', '+faststart']))
    plt.close(fig)
    # Compact replay data: same snapshots used in animation, with genuine histories.
    replay = {'instance': inst['name'], 'seed': 0, 'coords': inst['coords'].tolist(), 'methods': {}}
    for v, r in records.items():
        snaps = []
        for s in r['snapshots']:
            it = s['iteration']; tau = s['tau']; edges = set()
            for i in range(len(tau)):
                for j in [int(j) for j in np.argsort(tau[i])[::-1] if j != i][:5]:
                    edges.add(tuple(sorted((i, j))))
            mx = max(tau[i, j] for i, j in edges)
            snaps.append({'iteration': it, 'edges': [[i, j, round(float(tau[i, j] / mx), 5)] for i, j in sorted(edges)],
                          'best_tour': s['best_tour'].tolist(), 'best_len': int(r['hist_best'][it-1]),
                          'distinct': int(r['hist_distinct'][it-1]), 'bf': round(float(r['hist_bf'][it-1]), 3),
                          'resets': int(np.sum(r['reset_mask'][:it]))})
        replay['methods'][v] = snaps
    (ROOT / 'results' / 'replay.json').write_text(json.dumps(replay, separators=(',', ':')))
    return path


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(); p.add_argument('--no-video', action='store_true'); args = p.parse_args()
    print(make_figures(), flush=True)
    if not args.no_video: print(make_animation(), flush=True)
