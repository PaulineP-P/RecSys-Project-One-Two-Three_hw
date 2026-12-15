"""Sparse-investor cohort selection without changing the instructor's evaluator."""
from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import data_adapter


MIN_BUYS = 1
MAX_BUYS = 3
FULL_COHORT_LIMIT = 10**9


def buy_counts(history, users):
    return {uid: sum(history.get(uid, {}).values()) for uid in users}


def sparse_users(history, users, min_buys=MIN_BUYS, max_buys=MAX_BUYS):
    counts = buy_counts(history, users)
    return [uid for uid in users if min_buys <= counts[uid] <= max_buys]


def restrict_bundle(bundle, users):
    starter, assets, history, truth, contexts, baseline, events, pop, manifest = bundle
    wanted = set(users)
    if len(wanted) != len(users) or not wanted <= set(contexts):
        raise ValueError('Cohort users must be unique and present in the loaded bundle')
    restricted_contexts = {uid: contexts[uid] for uid in users}
    restricted_baseline = {uid: baseline[uid] for uid in users}
    restricted_manifest = dict(manifest, users=list(users))
    return (starter, assets, history, truth, restricted_contexts,
            restricted_baseline, events, pop, restricted_manifest)


def write_users(path, users):
    path.write_text(''.join(f'{uid}\n' for uid in users), encoding='utf-8')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def attach_artifacts(bundle, args, users, full_users, info):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    details = dict(info)
    details['evaluated_users'] = len(users)
    details['users_file'] = 'cohort_users.txt'
    details['users_sha256'] = write_users(output_dir / 'cohort_users.txt', users)
    if full_users is not None:
        details['full_users_file'] = 'cohort_full_users.txt'
        details['full_users_sha256'] = write_users(output_dir / 'cohort_full_users.txt', full_users)
    manifest = dict(bundle[8])
    manifest['cohort_info'] = details
    return bundle[:8] + (manifest,)


def select_sparse_bundle(args):
    if args.max_users < 1:
        raise ValueError('max-users must be positive for the sparse cohort')
    full_args = SimpleNamespace(**vars(args))
    full_args.max_users = FULL_COHORT_LIMIT
    bundle = data_adapter.load(full_args)
    _starter, _assets, history, _truth, _contexts, _baseline, _events, _pop, manifest = bundle
    warm_users = manifest['users']
    if len(warm_users) >= FULL_COHORT_LIMIT:
        raise ValueError('Full-cohort sentinel limit was exhausted')
    sparse = sparse_users(history, warm_users)
    selected = sparse[:args.max_users]
    counts = buy_counts(history, selected)
    info = {
        'cohort': 'sparse',
        'buy_count_range': [MIN_BUYS, MAX_BUYS],
        'buy_counting': 'sum of valid pre-cutoff Buy transactions per ISIN; repeats counted',
        'selection_order': 'inherited from starter.select_users SHA256("42:"+uid) ordering',
        'prior_warm_count': len(warm_users),
        'full_sparse_count': len(sparse),
        'pilot_limit': args.max_users,
        'buy_count_distribution': {str(k): sum(1 for uid in selected if counts[uid] == k)
                                   for k in range(MIN_BUYS, MAX_BUYS + 1)},
    }
    return attach_artifacts(restrict_bundle(bundle, selected), args, selected, sparse, info)
