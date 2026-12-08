#!/usr/bin/env python3
"""HW3 statistical analysis of the verified full-cohort LLM-vs-template experiment.

Read-only with respect to HW2 artifacts. Reads outputs/llm_sparse_full/* and the
verified FAR-Trans CSVs, recomputes per-user nDCG@10 from saved predictions and
ground truth, then reports descriptive and paired-bootstrap statistics.

Estimands are user-weighted: theta = (1/N) * sum_i d_i, d_i = llm_i - template_i.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np

METHODS = ['popularity', 'cbf', 'latest_buy', 'latest_buy_or_sell',
           'template_tfidf', 'llm_tfidf']


def parse_args(argv=None):
    here = Path(__file__).resolve().parent
    repo = here.parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=(Path.home() / 'Downloads' / 'FAR-Trans'))
    p.add_argument('--starter-dir', type=Path, default=repo.parent / 'far-trans')
    p.add_argument('--outputs-dir', type=Path, default=repo / 'outputs' / 'llm_sparse_full')
    p.add_argument('--out-dir', type=Path, default=here / 'results')
    p.add_argument('--cutoff', default='2021-06-01')
    p.add_argument('--horizon-days', type=int, default=30)
    p.add_argument('--candidate-count', type=int, default=50)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--resamples', type=int, default=10000)
    return p.parse_args(argv)


def load_bundle(args, repo):
    sys.path.insert(0, str(repo))
    import data_adapter
    loader = SimpleNamespace(
        starter_dir=args.starter_dir, data_dir=args.data_dir,
        output_dir=Path('/tmp/_hw3_unused'), cutoff=args.cutoff,
        horizon_days=args.horizon_days, max_users=10**9,
        candidate_count=args.candidate_count, model='unused', revision=None,
        device='auto', allow_download=False, on_invalid='error', cohort='sparse')
    return data_adapter.load(loader)


def read_predictions(path):
    table = defaultdict(lambda: defaultdict(dict))
    with path.open(encoding='utf-8') as f:
        reader = csv.reader(f)
        header = next(reader)
        if header != ['method', 'user_id', 'rank', 'ISIN']:
            raise ValueError(f'Unexpected predictions header: {header}')
        for method, uid, rank, isin in reader:
            table[method][uid][int(rank)] = isin
    out = defaultdict(dict)
    for method, users in table.items():
        for uid, ranks in users.items():
            if sorted(ranks) != list(range(1, 11)):
                raise ValueError(f'{method}/{uid}: ranks are not 1..10')
            out[method][uid] = [ranks[r] for r in range(1, 11)]
    return out


def quantile_ci(samples):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return float(lo), float(hi)


def user_bootstrap(diffs, resamples, seed):
    d = np.asarray(diffs, dtype=np.float64)
    n = d.size
    rng = np.random.default_rng(seed)
    means = np.empty(resamples, dtype=np.float64)
    for b in range(resamples):
        means[b] = d[rng.integers(0, n, n)].mean()
    lo, hi = quantile_ci(means)
    return {'point_estimate': float(d.mean()), 'ci95_low': lo, 'ci95_high': hi,
            'bootstrap_mean': float(means.mean()), 'bootstrap_se': float(means.std(ddof=1)),
            'resamples': resamples, 'seed': seed, 'n_units': n,
            'method': 'paired user bootstrap (users resampled with replacement)'}


def cluster_bootstrap(clusters, resamples, seed):
    """clusters: list of 1-D arrays of per-user diffs.

    Resample whole clusters with replacement; concatenate their users, preserving
    multiplicities, and compute the user-weighted mean. This keeps the estimand a
    per-user mean while respecting within-cluster dependence.
    """
    sizes = np.array([c.size for c in clusters], dtype=np.int64)
    sums = np.array([c.sum(dtype=np.float64) for c in clusters], dtype=np.float64)
    all_d = np.concatenate(clusters)
    k = len(clusters)
    rng = np.random.default_rng(seed)
    means = np.empty(resamples, dtype=np.float64)
    for b in range(resamples):
        g = rng.integers(0, k, k)
        means[b] = sums[g].sum() / sizes[g].sum()
    lo, hi = quantile_ci(means)
    return {'point_estimate': float(all_d.mean()), 'ci95_low': lo, 'ci95_high': hi,
            'bootstrap_mean': float(means.mean()), 'bootstrap_se': float(means.std(ddof=1)),
            'resamples': resamples, 'seed': seed, 'n_clusters': k,
            'n_users': int(sizes.sum()), 'cluster_size_min': int(sizes.min()),
            'cluster_size_max': int(sizes.max()), 'cluster_size_mean': float(sizes.mean()),
            'method': 'cluster bootstrap: resample whole factual_input clusters with '
                      'replacement; include every user in each drawn cluster; '
                      'user-weighted numerator/denominator'}


def grouped_clusters(diffs, users, groups):
    table = defaultdict(list)
    for uid, d in zip(users, diffs):
        table[groups[uid]].append(float(d))
    return [np.asarray(v, dtype=np.float64) for v in table.values()]


def mean(values):
    return float(np.mean(values)) if len(values) else None


def mdiff(a, b):
    return None if a is None or b is None else float(a - b)


def rel_pct(diff, base):
    return None if diff is None or not base else float(diff / base * 100.0)


def fmt(x, nd=12):
    return 'n/a' if x is None else f'{x:.{nd}f}'


def main(argv=None):
    args = parse_args(argv)
    repo = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(repo))
    import data_adapter
    import cohort

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.outputs_dir

    # ---- load verified data and recompute truth/contexts -------------------
    bundle = load_bundle(args, repo)
    starter_mod, assets, history, truth, contexts, _baseline, _events, _pop, manifest = bundle
    users = [l for l in (out / 'cohort_users.txt').read_text().splitlines() if l]
    expected_sparse = cohort.sparse_users(history, manifest['users'])
    if users != expected_sparse:
        raise ValueError('cohort_users.txt does not match freshly recomputed sparse cohort')
    if not set(users) <= set(contexts):
        raise ValueError('Cohort users missing from freshly loaded contexts')

    # factual-profile grouping from the saved LLM artifact (verified pre-cutoff only)
    factual = {}
    for line in (out / 'llm_summaries.jsonl').read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        factual[row['user_id']] = row['factual_input']
    if set(factual) != set(users):
        raise ValueError('llm_summaries.jsonl does not cover the cohort')
    profile_groups = {uid: hashlib.sha256(factual[uid].encode()).hexdigest() for uid in users}

    predictions = read_predictions(out / 'predictions.csv')
    if set(predictions) != set(METHODS):
        raise ValueError(f'Expected six methods, got {sorted(predictions)}')

    relevant = {uid: truth.get(uid, set()) & set(contexts[uid]['eligible_asset_ids'])
                for uid in users}
    ndcg = {m: {uid: starter_mod.ndcg10(predictions[m][uid], relevant[uid]) for uid in users}
            for m in METHODS}

    # cross-check against saved per_user.json (must be exact)
    saved_per_user = json.loads((out / 'per_user.json').read_text())
    worst = 0.0
    for row in saved_per_user:
        worst = max(worst, abs(row['ndcg_at_10'] - ndcg[row['method']][row['user_id']]))
    if worst > 1e-12:
        raise ValueError(f'Saved per_user.json disagrees with recomputation: {worst}')

    buy_counts = {uid: sum(history.get(uid, {}).values()) for uid in users}
    nonempty = [uid for uid in users if relevant[uid]]

    # ---- aggregates --------------------------------------------------------
    metrics = {}
    for m in METHODS:
        all_vals = [ndcg[m][u] for u in users]
        ne_vals = [ndcg[m][u] for u in nonempty]
        metrics[m] = {
            'users': len(all_vals),
            'nonempty_truth_users': len(ne_vals),
            'empty_truth_users': len(all_vals) - len(ne_vals),
            'ndcg_at_10': mean(all_vals),
            'ndcg_at_10_nonempty': mean(ne_vals),
        }

    diffs_all = np.array([ndcg['llm_tfidf'][u] - ndcg['template_tfidf'][u] for u in users])
    diffs_ne = np.array([ndcg['llm_tfidf'][u] - ndcg['template_tfidf'][u] for u in nonempty])

    def paired_stats(d):
        tol = 1e-15
        return {'wins': int(np.sum(d > tol)), 'losses': int(np.sum(d < -tol)),
                'ties': int(np.sum(np.abs(d) <= tol)),
                'users': int(d.size), 'mean_difference': float(d.mean())}

    improvement = {}
    for label, a, b in (
            ('all_users', metrics['llm_tfidf']['ndcg_at_10'], metrics['template_tfidf']['ndcg_at_10']),
            ('nonempty_truth', metrics['llm_tfidf']['ndcg_at_10_nonempty'],
             metrics['template_tfidf']['ndcg_at_10_nonempty'])):
        diff = float(a - b)
        improvement[label] = {
            'llm_tfidf': a, 'template_tfidf': b,
            'absolute_improvement': diff,
            'relative_improvement_fraction': float(diff / b),
            'relative_improvement_percent': float(diff / b * 100.0),
        }

    # ---- bootstrap ---------------------------------------------------------
    user_all = user_bootstrap(diffs_all, args.resamples, args.seed)
    user_ne = user_bootstrap(diffs_ne, args.resamples, args.seed)
    clusters_all = grouped_clusters(diffs_all, users, profile_groups)
    clusters_ne = grouped_clusters(diffs_ne, nonempty, profile_groups)
    clust_all = cluster_bootstrap(clusters_all, args.resamples, args.seed)
    clust_ne = cluster_bootstrap(clusters_ne, args.resamples, args.seed)

    cluster_sizes = np.array([c.size for c in clusters_all])
    cluster_info = {
        'all_users': {
            'n_users': len(users), 'n_clusters': len(clusters_all),
            'singleton_clusters': int(np.sum(cluster_sizes == 1)),
            'cluster_size_min': int(cluster_sizes.min()),
            'cluster_size_max': int(cluster_sizes.max()),
            'cluster_size_mean': float(cluster_sizes.mean()),
            'largest_cluster_share': float(cluster_sizes.max() / len(users)),
        },
        'nonempty_truth': {
            'n_users': len(nonempty), 'n_clusters': len(clusters_ne),
        },
    }

    # ---- descriptive by buy count -----------------------------------------
    by_k = {}
    for k in (1, 2, 3):
        ku = [u for u in users if buy_counts[u] == k]
        kne = [u for u in ku if relevant[u]]
        row = {
            'buy_count': k,
            'cohort_users': len(ku),
            'nonempty_truth_users': len(kne),
            'empty_truth_users': len(ku) - len(kne),
            'means_all_users': {m: mean([ndcg[m][u] for u in ku]) for m in METHODS},
            'means_nonempty': {m: mean([ndcg[m][u] for u in kne]) for m in METHODS},
        }
        row['llm_minus_template_all_users'] = mdiff(
            row['means_all_users']['llm_tfidf'], row['means_all_users']['template_tfidf'])
        row['llm_minus_template_nonempty'] = mdiff(
            row['means_nonempty']['llm_tfidf'], row['means_nonempty']['template_tfidf'])
        by_k[str(k)] = row

    result = {
        'metadata': {
            'generated_utc': datetime.now(timezone.utc).isoformat(),
            'script': str(Path(__file__).resolve()),
            'python': sys.version.split()[0],
            'numpy': np.__version__,
            'git_head': '0f2e5ee65104b6f1da321f1ffeec492c6a5886d9',
            'data_dir': str(args.data_dir),
            'artifacts_dir': str(out),
            'data_sha256': manifest['data_sha256'],
            'cutoff': manifest['cutoff'],
            'end_exclusive': manifest['end_exclusive'],
            'evaluated_users': len(users),
            'nonempty_truth_users': len(nonempty),
            'empty_truth_users': len(users) - len(nonempty),
            'seed': args.seed,
            'resamples': args.resamples,
            'estimand': 'user-weighted mean of paired per-user nDCG@10 differences '
                        '(llm_tfidf - template_tfidf)',
            'crosscheck_max_abs_diff_vs_per_user_json': worst,
        },
        'metrics': metrics,
        'improvement_llm_over_template': improvement,
        'paired_llm_vs_template': {
            'all_users': paired_stats(diffs_all),
            'nonempty_truth': paired_stats(diffs_ne),
        },
        'bootstrap_user': {'all_users': user_all, 'nonempty_truth': user_ne},
        'bootstrap_cluster': {'all_users': clust_all, 'nonempty_truth': clust_ne},
        'cluster_info': cluster_info,
        'by_buy_count': by_k,
    }

    json_path = args.out_dir / 'llm_sparse_full_statistics.json'
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    # tidy CSV: by buy count
    csv_path = args.out_dir / 'llm_sparse_full_by_buy_count.csv'
    with csv_path.open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['buy_count', 'cohort_users', 'nonempty_truth_users', 'empty_truth_users']
                   + [f'mean_all_{m}' for m in METHODS]
                   + [f'mean_nonempty_{m}' for m in METHODS]
                   + ['llm_minus_template_all', 'llm_minus_template_nonempty'])
        for k in ('1', '2', '3'):
            r = by_k[k]
            w.writerow([k, r['cohort_users'], r['nonempty_truth_users'], r['empty_truth_users']]
                       + [r['means_all_users'][m] for m in METHODS]
                       + [r['means_nonempty'][m] for m in METHODS]
                       + [r['llm_minus_template_all_users'], r['llm_minus_template_nonempty']])

    # ---- Markdown report ---------------------------------------------------
    L = []
    L.append('# HW3 statistical analysis: `outputs/llm_sparse_full`')
    L.append('')
    L.append(f"Generated (UTC): {result['metadata']['generated_utc']}  ")
    L.append(f"Data: `{args.data_dir}` (SHA256 verified)  ")
    L.append(f"Cutoff: {manifest['cutoff']} exclusive; future window ends "
             f"{manifest['end_exclusive']} exclusive  ")
    L.append(f"Users: {len(users)} (nonempty truth: {len(nonempty)}; empty: {len(users)-len(nonempty)})  ")
    L.append(f"Bootstrap: {args.resamples} resamples, seed {args.seed}, percentile 95% CI  ")
    L.append(f"Estimand: {result['metadata']['estimand']}")
    L.append('')
    L.append('## Mean nDCG@10 (exact, all six methods)')
    L.append('')
    L.append('| Method | All 5,943 users | Nonempty 150 users |')
    L.append('|---|---:|---:|')
    for m in METHODS:
        r = metrics[m]
        L.append(f"| `{m}` | {r['ndcg_at_10']:.12f} | "
                 f"{r['ndcg_at_10_nonempty']:.12f} |")
    L.append('')
    L.append('## LLM (`llm_tfidf`) vs template (`template_tfidf`)')
    L.append('')
    L.append('| Population | LLM mean | Template mean | Absolute diff | Relative diff |')
    L.append('|---|---:|---:|---:|---:|')
    for label, name in (('all_users', 'All 5,943'), ('nonempty_truth', 'Nonempty 150')):
        r = improvement[label]
        L.append(f"| {name} | {r['llm_tfidf']:.12f} | {r['template_tfidf']:.12f} | "
                 f"{r['absolute_improvement']:+.12f} | "
                 f"{r['relative_improvement_percent']:+.6f}% |")
    L.append('')
    L.append('### Paired wins / losses / ties (LLM vs template)')
    L.append('')
    L.append('| Population | Users | Wins | Losses | Ties | Mean paired diff |')
    L.append('|---|---:|---:|---:|---:|---:|')
    for label, name in (('all_users', 'All 5,943'), ('nonempty_truth', 'Nonempty 150')):
        r = result['paired_llm_vs_template'][label]
        L.append(f"| {name} | {r['users']} | {r['wins']} | {r['losses']} | {r['ties']} | "
                 f"{r['mean_difference']:+.12f} |")
    L.append('')
    L.append('### Paired bootstrap 95% CI for mean nDCG@10 difference')
    L.append('')
    L.append('| Population | Resampling | Point estimate | 95% CI low | 95% CI high | Bootstrap SE | Units |')
    L.append('|---|---|---:|---:|---:|---:|---:|')
    for label, name in (('all_users', 'All users'), ('nonempty_truth', 'Nonempty truth')):
        u = result['bootstrap_user'][label]
        L.append(f"| {name} | users | {u['point_estimate']:+.12f} | {u['ci95_low']:+.12f} | "
                 f"{u['ci95_high']:+.12f} | {u['bootstrap_se']:.12f} | {u['n_units']} |")
    for label, name in (('all_users', 'All users'), ('nonempty_truth', 'Nonempty truth')):
        c = result['bootstrap_cluster'][label]
        L.append(f"| {name} | clusters | {c['point_estimate']:+.12f} | {c['ci95_low']:+.12f} | "
                 f"{c['ci95_high']:+.12f} | {c['bootstrap_se']:.12f} | {c['n_clusters']} |")
    L.append('')
    L.append('Cluster bootstrap: groups are identical saved `factual_input` strings; whole groups '
             'are resampled with replacement and every user in each drawn group is included '
             '(multiplicities retained). The statistic remains the per-user mean, so larger '
             'groups contribute proportionally more users.')
    L.append('')
    L.append('## Descriptive results by valid pre-cutoff Buy count')
    L.append('')
    L.append('| Buys | Cohort users | Nonempty truth | Empty truth | LLM mean (all) | Template mean (all) | LLM-template (all) |')
    L.append('|---:|---:|---:|---:|---:|---:|---:|')
    for k in ('1', '2', '3'):
        r = by_k[k]
        L.append(f"| {k} | {r['cohort_users']} | {r['nonempty_truth_users']} | "
                 f"{r['empty_truth_users']} | {r['means_all_users']['llm_tfidf']:.12f} | "
                 f"{r['means_all_users']['template_tfidf']:.12f} | "
                 f"{r['llm_minus_template_all_users']:+.12f} |")
    L.append('')
    L.append('| Buys | Nonempty users | LLM mean (nonempty) | Template mean (nonempty) | LLM-template (nonempty) |')
    L.append('|---:|---:|---:|---:|---:|')
    for k in ('1', '2', '3'):
        r = by_k[k]
        L.append(f"| {k} | {r['nonempty_truth_users']} | "
                 f"{r['means_nonempty']['llm_tfidf']:.12f} | "
                 f"{r['means_nonempty']['template_tfidf']:.12f} | "
                 f"{r['llm_minus_template_nonempty']:+.12f} |")
    L.append('')
    L.append('## Interpretation guardrails')
    L.append('')
    L.append('- Improvements are descriptive point estimates; only the bootstrap intervals '
             'speak to sampling uncertainty, and only under the stated resampling model.')
    L.append('- The all-user mean is dominated by 5,793 users with empty ground truth scored as 0.')
    L.append('- Only 150 users have nonempty ground truth, and these users share only a few '
             'distinct factual profiles; the nonempty population is small and clustered.')
    L.append('- The cluster bootstrap widens intervals because entire shared-profile groups move '
             'together; user bootstrap intervals are anti-conservative under this dependence.')
    L.append('')
    (args.out_dir / 'llm_sparse_full_report.md').write_text('\n'.join(L) + '\n', encoding='utf-8')

    # ---- console summary ---------------------------------------------------
    print(f'Wrote {json_path}')
    print(f'Wrote {csv_path}')
    print(f'Wrote {args.out_dir / "llm_sparse_full_report.md"}')
    print(f'crosscheck max |saved-recomputed| nDCG = {worst:.3e}')
    print('metrics, all-user / nonempty:')
    for m in METHODS:
        r = metrics[m]
        print(f"  {m:20} {r['ndcg_at_10']:.12f}  {r['ndcg_at_10_nonempty']:.12f}")
    print('improvement:')
    for label in ('all_users', 'nonempty_truth'):
        r = improvement[label]
        print(f"  {label:15} abs={r['absolute_improvement']:+.12f} "
              f"rel={r['relative_improvement_percent']:+.6f}%")
    print('paired wins/losses/ties:')
    for label in ('all_users', 'nonempty_truth'):
        r = result['paired_llm_vs_template'][label]
        print(f"  {label:15} W={r['wins']} L={r['losses']} T={r['ties']} n={r['users']}")
    print('bootstrap 95% CI (user / cluster):')
    for label in ('all_users', 'nonempty_truth'):
        u = result['bootstrap_user'][label]; c = result['bootstrap_cluster'][label]
        print(f"  {label:15} user=[{u['ci95_low']:+.12f},{u['ci95_high']:+.12f}] "
              f"cluster=[{c['ci95_low']:+.12f},{c['ci95_high']:+.12f}] "
              f"(k={c['n_clusters']})")
    print('by buy count:')
    for k in ('1', '2', '3'):
        r = by_k[k]
        print(f"  k={k} users={r['cohort_users']} nonempty={r['nonempty_truth_users']} "
              f"llm={r['means_all_users']['llm_tfidf']:.12f} "
              f"template={r['means_all_users']['template_tfidf']:.12f} "
              f"diff={r['llm_minus_template_all_users']:+.12f}")


if __name__ == '__main__':
    main()
