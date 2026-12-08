"""Paired comparison of full-name vs no-name LLM summaries (HW3 ablation).

Reads the verified HW2 run and the no-name ablation run, recomputes per-user
nDCG@10 against freshly loaded ground truth, and reports paired user and
no-name-cluster bootstrap intervals. Writes only into the ablation output dir.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / 'hw3_analysis') not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / 'hw3_analysis'))

import cohort
import data_adapter
import hw3_statistics as hw3

METHOD_FULL = 'llm_tfidf'
METHOD_NO = 'llm_tfidf_no_names'
METHOD_TEMPLATE = 'template_tfidf'


def parse_args(argv=None):
    here = Path(__file__).resolve().parent
    repo = here.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path,
                        default=(Path.home() / 'Downloads' / 'FAR-Trans'))
    parser.add_argument('--starter-dir', type=Path, default=repo.parent / 'far-trans')
    parser.add_argument('--reference-dir', type=Path,
                        default=repo / 'outputs' / 'llm_sparse_full')
    parser.add_argument('--ablation-dir', type=Path,
                        default=repo / 'outputs' / 'hw3_ablation_no_names_full')
    parser.add_argument('--out-dir', type=Path, default=None)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--resamples', type=int, default=10000)
    return parser.parse_args(argv)


def paired_stats(diffs):
    values = np.asarray(diffs, dtype=np.float64)
    tol = 1e-15
    return {'wins': int(np.sum(values > tol)), 'losses': int(np.sum(values < -tol)),
            'ties': int(np.sum(np.abs(values) <= tol)), 'users': int(values.size),
            'mean_difference': float(values.mean())}


def mean(values):
    return float(np.mean(values)) if len(values) else None


def improvement(a, b):
    if a is None or b is None:
        return None
    diff = float(a - b)
    return {'a': a, 'b': b, 'absolute_difference': diff,
            'relative_percent': float(diff / b * 100.0) if b else None}


def bootstrap_block(diffs, groups, users, resamples, seed):
    user = hw3.user_bootstrap(diffs, resamples, seed)
    clusters = hw3.grouped_clusters(diffs, users, groups)
    cluster = hw3.cluster_bootstrap(clusters, resamples, seed)
    return user, cluster, clusters


def analyse(ndcg, users, nonempty, groups, resamples, seed):
    series = [METHOD_FULL, METHOD_NO, METHOD_TEMPLATE]
    metrics = {}
    for name in series:
        metrics[name] = {'users': len(users), 'nonempty_truth_users': len(nonempty),
                         'ndcg_at_10': mean([ndcg[name][u] for u in users]),
                         'ndcg_at_10_nonempty': mean([ndcg[name][u] for u in nonempty])}
    diffs_all = np.array([ndcg[METHOD_NO][u] - ndcg[METHOD_FULL][u] for u in users])
    diffs_ne = np.array([ndcg[METHOD_NO][u] - ndcg[METHOD_FULL][u] for u in nonempty])
    user_all, cluster_all, clusters_all = bootstrap_block(
        diffs_all, groups, users, resamples, seed)
    user_ne, cluster_ne, clusters_ne = bootstrap_block(
        diffs_ne, groups, nonempty, resamples, seed)

    template_diff = max(
        (abs(ndcg[METHOD_TEMPLATE][u] - ndcg['template_tfidf_reference'][u]) for u in users),
        default=0.0)
    secondary_all = np.array([ndcg[METHOD_NO][u] - ndcg[METHOD_TEMPLATE][u] for u in users])
    secondary_ne = np.array([ndcg[METHOD_NO][u] - ndcg[METHOD_TEMPLATE][u] for u in nonempty])
    sizes = np.array([c.size for c in clusters_all])

    return {
        'metrics': metrics,
        'primary_no_name_vs_full_name': {
            'all_users': {
                'paired': paired_stats(diffs_all),
                'improvement': improvement(metrics[METHOD_NO]['ndcg_at_10'],
                                           metrics[METHOD_FULL]['ndcg_at_10']),
                'bootstrap_user': user_all,
                'bootstrap_cluster_no_name': cluster_all,
            },
            'nonempty_truth': {
                'paired': paired_stats(diffs_ne),
                'improvement': improvement(metrics[METHOD_NO]['ndcg_at_10_nonempty'],
                                           metrics[METHOD_FULL]['ndcg_at_10_nonempty']),
                'bootstrap_user': user_ne,
                'bootstrap_cluster_no_name': cluster_ne,
            },
        },
        'template_equivalence': {
            'max_abs_ndcg_difference': template_diff,
            'identical': bool(template_diff <= 1e-12),
        },
        'secondary_no_name_vs_template': {
            'all_users': {'paired': paired_stats(secondary_all),
                          'bootstrap_user': hw3.user_bootstrap(secondary_all, resamples, seed)},
            'nonempty_truth': {'paired': paired_stats(secondary_ne),
                               'bootstrap_user': hw3.user_bootstrap(secondary_ne, resamples, seed)},
        },
        'cluster_info': {
            'n_users': len(users), 'n_clusters': len(clusters_all),
            'singleton_clusters': int(np.sum(sizes == 1)),
            'cluster_size_min': int(sizes.min()), 'cluster_size_max': int(sizes.max()),
            'cluster_size_mean': float(sizes.mean()),
            'largest_cluster_share': float(sizes.max() / len(users)),
            'nonempty_truth_clusters': len(clusters_ne),
        },
    }


def load_truth(args, reference_manifest):
    loader = SimpleNamespace(
        starter_dir=args.starter_dir, data_dir=args.data_dir,
        output_dir=Path('/tmp/_hw3_ablation_unused'),
        cutoff=reference_manifest['cutoff'], horizon_days=30, max_users=10**9,
        candidate_count=reference_manifest['candidate_count'], model='unused',
        revision=None, device='auto', allow_download=False, on_invalid='error',
        cohort='sparse')
    return data_adapter.load(loader)


def read_summary_groups(path, users):
    groups = {}
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        groups[row['user_id']] = row['factual_input']
    if set(groups) != set(users):
        raise ValueError(f'{path} does not cover the reference cohort')
    return {uid: hashlib.sha256(groups[uid].encode()).hexdigest() for uid in users}


def main(argv=None):
    args = parse_args(argv)
    reference_dir = Path(args.reference_dir)
    ablation_dir = Path(args.ablation_dir)
    out_dir = Path(args.out_dir) if args.out_dir else ablation_dir
    if out_dir.resolve() == reference_dir.resolve():
        raise ValueError('Refusing to write comparison output into the HW2 reference dir')
    out_dir.mkdir(parents=True, exist_ok=True)

    reference_manifest = json.loads((reference_dir / 'run_manifest.json').read_text())
    ablation_manifest = json.loads((ablation_dir / 'run_manifest.json').read_text())
    users = [line for line in
             (reference_dir / 'cohort_users.txt').read_text(encoding='utf-8').splitlines() if line]
    ablation_users = [line for line in
                      (ablation_dir / 'cohort_users.txt').read_text(encoding='utf-8').splitlines()
                      if line]
    if ablation_users != users:
        raise ValueError('Ablation cohort users do not match the full reference cohort')

    bundle = load_truth(args, reference_manifest)
    starter, _assets, history, truth, contexts, _baseline, _events, _pop, manifest = bundle
    if manifest['data_sha256'] != reference_manifest['data_sha256']:
        raise ValueError('Data SHA256 does not match the reference manifest')
    if cohort.sparse_users(history, manifest['users']) != users:
        raise ValueError('cohort_users.txt does not match the freshly loaded sparse cohort')

    relevant = {uid: truth.get(uid, set()) & set(contexts[uid]['eligible_asset_ids'])
                for uid in users}
    nonempty = [uid for uid in users if relevant[uid]]

    ref_predictions = hw3.read_predictions(reference_dir / 'predictions.csv')
    abl_predictions = hw3.read_predictions(ablation_dir / 'predictions.csv')
    missing = [m for m in (METHOD_FULL, METHOD_TEMPLATE) if m not in ref_predictions]
    missing += [m for m in (METHOD_NO, METHOD_TEMPLATE) if m not in abl_predictions]
    if missing:
        raise ValueError(f'Missing prediction methods: {sorted(set(missing))}')

    ndcg = {
        METHOD_FULL: {uid: starter.ndcg10(ref_predictions[METHOD_FULL][uid], relevant[uid])
                      for uid in users},
        METHOD_NO: {uid: starter.ndcg10(abl_predictions[METHOD_NO][uid], relevant[uid])
                    for uid in users},
        METHOD_TEMPLATE: {uid: starter.ndcg10(abl_predictions[METHOD_TEMPLATE][uid], relevant[uid])
                          for uid in users},
        'template_tfidf_reference': {
            uid: starter.ndcg10(ref_predictions[METHOD_TEMPLATE][uid], relevant[uid])
            for uid in users},
    }

    saved = json.loads((ablation_dir / 'per_user.json').read_text())
    worst = 0.0
    for row in saved:
        if row['method'] == METHOD_NO:
            worst = max(worst, abs(row['ndcg_at_10'] - ndcg[METHOD_NO][row['user_id']]))
    if worst > 1e-12:
        raise ValueError(f'Ablation per_user.json disagrees with recomputation: {worst}')

    groups = read_summary_groups(ablation_dir / 'llm_summaries.jsonl', users)
    result = analyse(ndcg, users, nonempty, groups, args.resamples, args.seed)
    result['metadata'] = {
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'script': str(Path(__file__).resolve()),
        'reference_dir': str(reference_dir.resolve()),
        'ablation_dir': str(ablation_dir.resolve()),
        'reference_git_head': reference_manifest.get('provenance', {}).get('git', {}).get('head'),
        'ablation_git_head': ablation_manifest.get('provenance', {}).get('git', {}).get('head'),
        'data_dir': str(args.data_dir),
        'data_sha256': manifest['data_sha256'],
        'cutoff': manifest['cutoff'], 'end_exclusive': manifest['end_exclusive'],
        'evaluated_users': len(users), 'nonempty_truth_users': len(nonempty),
        'empty_truth_users': len(users) - len(nonempty),
        'seed': args.seed, 'resamples': args.resamples,
        'estimand': 'user-weighted mean paired per-user nDCG@10 difference '
                    '(llm_tfidf_no_names - llm_tfidf)',
        'crosscheck_max_abs_diff_vs_ablation_per_user': worst,
    }

    json_path = out_dir / 'ablation_comparison.json'
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n',
                         encoding='utf-8')

    primary = result['primary_no_name_vs_full_name']
    lines = [
        '# HW3 ablation: no asset names in LLM factual input',
        '',
        f"Reference: `{reference_dir}`  ",
        f"Ablation: `{ablation_dir}`  ",
        f"Users: {len(users)} (nonempty truth: {len(nonempty)})  ",
        f"Bootstrap: {args.resamples} resamples, seed {args.seed}, percentile 95% CI  ",
        f"Estimand: {result['metadata']['estimand']}",
        '',
        '## Mean nDCG@10',
        '',
        '| Series | All users | Nonempty truth |',
        '|---|---:|---:|',
    ]
    for name in (METHOD_FULL, METHOD_NO, METHOD_TEMPLATE):
        row = result['metrics'][name]
        lines.append(f"| `{name}` | {row['ndcg_at_10']:.12f} | "
                     f"{row['ndcg_at_10_nonempty']:.12f} |")
    lines += ['', '## No-name vs full-name LLM (primary)', '']
    for label, title in (('all_users', 'All users'), ('nonempty_truth', 'Nonempty truth')):
        row = primary[label]
        paired = row['paired']
        boost = row['improvement']
        user = row['bootstrap_user']
        cluster = row['bootstrap_cluster_no_name']
        lines.append(f"### {title}")
        lines.append('')
        lines.append(f"- Mean difference: {paired['mean_difference']:+.12f} "
                     f"(W/L/T {paired['wins']}/{paired['losses']}/{paired['ties']})")
        if boost:
            lines.append(f"- Absolute improvement: {boost['absolute_difference']:+.12f} "
                         f"({boost['relative_percent']:+.6f}%)")
        lines.append(f"- User bootstrap 95% CI: [{user['ci95_low']:+.12f}, "
                     f"{user['ci95_high']:+.12f}]")
        lines.append(f"- No-name cluster bootstrap 95% CI: [{cluster['ci95_low']:+.12f}, "
                     f"{cluster['ci95_high']:+.12f}] (k={cluster['n_clusters']})")
        lines.append('')
    lines += [
        '## Guardrails',
        '',
        f"- Template equivalence max |difference|: "
        f"{result['template_equivalence']['max_abs_ndcg_difference']:.3e}.",
        '- No-name clusters group users with identical no-name factual inputs; whole clusters '
        'are resampled together, so shared-profile dependence is preserved.',
        '- The all-user mean is dominated by users with empty ground truth scored as 0.',
        '',
    ]
    md_path = out_dir / 'ablation_comparison.md'
    md_path.write_text('\n'.join(lines), encoding='utf-8')

    print(f'Wrote {json_path}')
    print(f'Wrote {md_path}')
    print(f'crosscheck max |saved-recomputed| = {worst:.3e}')
    for label in ('all_users', 'nonempty_truth'):
        row = primary[label]
        print(f"{label}: diff={row['paired']['mean_difference']:+.12f} "
              f"user_ci=[{row['bootstrap_user']['ci95_low']:+.12f},"
              f"{row['bootstrap_user']['ci95_high']:+.12f}] "
              f"cluster_ci=[{row['bootstrap_cluster_no_name']['ci95_low']:+.12f},"
              f"{row['bootstrap_cluster_no_name']['ci95_high']:+.12f}]")


if __name__ == '__main__':
    main()
