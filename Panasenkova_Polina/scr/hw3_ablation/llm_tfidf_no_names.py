"""HW3 ablation: LLM summaries with asset names removed from the factual input.

Everything except the LLM factual input is inherited unchanged from HW2:
the cohort, cutoff, truth, eligible assets, template summaries, TF-IDF vocabulary,
scoring, and ascending-ISIN tie-break. Only the ``name=`` field is dropped.
"""
from __future__ import annotations

import hashlib
import json
import platform
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cohort
import data_adapter
import llm_tfidf
import template_tfidf

METHOD = 'llm_tfidf_no_names'
NO_NAME_FIELDS = tuple((label, key) for label, key in template_tfidf.FIELDS if label != 'name')
REMOVED_FIELDS = tuple(key for label, key in template_tfidf.FIELDS if label == 'name')
REFERENCE_DIR = REPO_ROOT / 'outputs' / 'llm_sparse_full'
STAGES = ('pilot100', 'full')
RESULT_ARTIFACTS = ('metrics.json', 'run_manifest.json', 'predictions.csv',
                    'llm_summaries.jsonl', 'generations.jsonl',
                    'generation_failures.jsonl', 'generation_cache')
DRY_RUN_EXPECTED = {
    'pilot_unique_no_name_inputs': 50,
    'full_unique_no_name_inputs': 721,
    'full_unique_full_name_inputs': 942,
    'reference_unique_full_name_inputs': 942,
}

_NAME_FIELD = re.compile(
    r'name=.*?(?=\s+(?:category|subcategory|sector|industry|market)=|$)\s*')


def arguments(description):
    parser = llm_tfidf.arguments(description)
    for action in parser._actions:
        if '--output-dir' in action.option_strings:
            action.required = False
            action.help = 'Fresh output directory; required unless --dry-run'
        if '--on-invalid' in action.option_strings:
            action.default = 'error'
            action.choices = ['error']
            action.help = ('Invalid LLM responses always abort; the ablation never '
                           'falls back to full-name template text')
    parser.add_argument('--stage', choices=list(STAGES), default='full',
                        help='pilot100 selects the first 100 reference users; full uses all')
    parser.add_argument('--reference-dir', type=Path, default=REFERENCE_DIR,
                        help='Verified HW2 llm_sparse_full directory (read-only)')
    parser.add_argument('--dry-run', action='store_true',
                        help='Validate name-only differences and unique-input counts; write nothing')
    return parser


def asset_document_no_name(asset, cutoff):
    timestamp = str(asset.get('timestamp', ''))[:10]
    row = {} if timestamp and timestamp >= cutoff else asset
    return ' '.join(f'{label}={template_tfidf.known(row.get(key))}'
                    for label, key in NO_NAME_FIELDS)


def factual_input_no_names(counts, assets, cutoff):
    pairs = sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))
    lines = [f'As-of cutoff {cutoff}. Valid pre-cutoff Buy transactions, repeat counts retained:']
    for isin, count in pairs:
        lines.append(f'- buy_count={count}; '
                     f'{asset_document_no_name(assets.get(isin, {}), cutoff)}')
    return '\n'.join(lines)


def strip_asset_names(text):
    return _NAME_FIELD.sub('', text)


def fallback_summary_no_names(facts):
    words = facts.split()
    return ' '.join(words[:llm_tfidf.MAX_WORDS])


def reference_users(reference_dir):
    path = Path(reference_dir) / 'cohort_users.txt'
    users = [line for line in path.read_text(encoding='utf-8').splitlines() if line]
    if not users:
        raise ValueError(f'Reference cohort file is empty: {path}')
    return users


def reference_users_for_stage(users, stage):
    if stage == 'pilot100':
        return list(users[:100])
    if stage == 'full':
        return list(users)
    raise ValueError(f'Unknown stage: {stage}')


def guard_output_dir(output_dir, reference_dir=REFERENCE_DIR, repo_root=REPO_ROOT):
    if output_dir is None:
        raise ValueError('--output-dir is required unless --dry-run')
    target = Path(output_dir).resolve()
    ref = Path(reference_dir).resolve()
    root = Path(repo_root).resolve()
    outputs = root / 'outputs'
    if target == root or target == outputs:
        raise ValueError(f'Refusing to write into protected directory: {target}')
    if target == ref or target in ref.parents:
        raise ValueError(f'Refusing to write into the HW2 reference dir or an ancestor: {target}')
    if ref in target.parents:
        raise ValueError(f'Refusing to write inside the HW2 reference dir: {target}')
    if target.exists():
        found = [name for name in RESULT_ARTIFACTS if (target / name).exists()]
        if found:
            raise ValueError(f'Output directory already contains result/cache artifacts '
                             f'{found}: {target}')
    return target


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def git_provenance(repo=REPO_ROOT):
    info = {}
    try:
        info['head'] = subprocess.check_output(
            ['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
        info['branch'] = subprocess.check_output(
            ['git', '-C', str(repo), 'rev-parse', '--abbrev-ref', 'HEAD'], text=True).strip()
        info['dirty'] = bool(subprocess.check_output(
            ['git', '-C', str(repo), 'status', '--porcelain'], text=True).strip())
    except Exception as exc:
        info['error'] = f'{type(exc).__name__}: {exc}'
    return info


def environment_info():
    return {'python': sys.version.split()[0], 'platform': platform.platform(),
            'executable': sys.executable}


def ollama_provenance(model=llm_tfidf.DEFAULT_MODEL):
    name, _sep, tag = model.partition(':')
    path = (Path.home() / '.ollama' / 'models' / 'manifests' /
            'registry.ollama.ai' / 'library' / name / (tag or 'latest'))
    if not path.exists():
        return {'available': False, 'model': model, 'manifest_path': str(path)}
    manifest = json.loads(path.read_text(encoding='utf-8'))
    layers = {}
    for layer in manifest.get('layers', []):
        key = str(layer.get('mediaType', '')).rsplit('.', 1)[-1]
        layers[key] = {'digest': layer.get('digest'), 'size': layer.get('size')}
    return {'available': True, 'model': model, 'manifest_path': str(path),
            'manifest_sha256': sha256_file(path), 'config': manifest.get('config', {}),
            'layers': layers,
            'note': 'Current local manifest only; not a historical run-time verification.'}


def load_selected_bundle(args, expected_users, dry_run=False):
    run_args = SimpleNamespace(**vars(args))
    run_args.max_users = len(expected_users)
    run_args.cohort = 'sparse'
    if dry_run:
        with tempfile.TemporaryDirectory() as directory:
            run_args.output_dir = Path(directory)
            bundle = cohort.select_sparse_bundle(run_args)
    else:
        bundle = cohort.select_sparse_bundle(run_args)
    selected = list(bundle[8]['users'])
    if selected != list(expected_users):
        raise ValueError('Selected cohort does not match the reference cohort prefix')
    return bundle


def generate_summaries_no_names(bundle, args):
    _starter, assets, history, _truth, _contexts, _baseline, _events, _pop, manifest = bundle
    cache_dir = args.output_dir / 'generation_cache'
    cache_dir.mkdir(exist_ok=True)
    log_path = args.output_dir / 'generations.jsonl'
    settings = llm_tfidf.generation_settings(args)
    summaries, info = {}, {}
    for uid in manifest['users']:
        facts = factual_input_no_names(history.get(uid, {}), assets, args.cutoff)
        summary, meta = llm_tfidf.generate_summary(
            facts, args, settings, cache_dir, log_path, fallback_summary_no_names(facts))
        summaries[uid] = summary
        info[uid] = dict(meta, factual_input=facts)
    return summaries, info


def dry_run(args):
    reference_dir = Path(args.reference_dir)
    users = reference_users(reference_dir)
    bundle = load_selected_bundle(args, users, dry_run=True)
    assets, history = bundle[1], bundle[2]
    pilot = reference_users_for_stage(users, 'pilot100')
    pilot_no_name = {factual_input_no_names(history.get(uid, {}), assets, args.cutoff)
                     for uid in pilot}
    full_no_name = {factual_input_no_names(history.get(uid, {}), assets, args.cutoff)
                    for uid in users}
    full_full_name = {llm_tfidf.factual_input(history.get(uid, {}), assets, args.cutoff)
                      for uid in users}
    rows = [json.loads(line) for line in
            (reference_dir / 'llm_summaries.jsonl').read_text(encoding='utf-8').splitlines()]
    reference_names = {row['factual_input'] for row in rows}
    reference_order = [row['user_id'] for row in rows]
    violations = []
    for uid in users:
        full = llm_tfidf.factual_input(history.get(uid, {}), assets, args.cutoff)
        stripped = strip_asset_names(full)
        if stripped != factual_input_no_names(history.get(uid, {}), assets, args.cutoff):
            violations.append(uid)
    checks = {
        'reference_users': len(users),
        'pilot_users': len(pilot),
        'pilot_unique_no_name_inputs': len(pilot_no_name),
        'full_unique_no_name_inputs': len(full_no_name),
        'full_unique_full_name_inputs': len(full_full_name),
        'reference_unique_full_name_inputs': len(reference_names),
        'full_name_sets_equal': full_full_name == reference_names,
        'reference_order_matches': reference_order == users,
        'name_only_diff_violations': len(violations),
    }
    problems = [f'{key}: got {checks[key]} expected {value}'
                for key, value in DRY_RUN_EXPECTED.items() if checks[key] != value]
    if not checks['full_name_sets_equal']:
        problems.append('Recomputed full-name inputs differ from the saved reference set')
    if not checks['reference_order_matches']:
        problems.append('Saved reference user order does not match the cohort file')
    if violations:
        problems.append(f'{len(violations)} inputs differ by more than the name field, '
                        f'e.g. {violations[:3]}')
    if problems:
        raise ValueError('Dry-run validation failed: ' + '; '.join(problems))
    return checks


def run(args):
    reference_dir = Path(args.reference_dir)
    users = reference_users(reference_dir)
    expected_users = reference_users_for_stage(users, args.stage)
    guard_output_dir(args.output_dir, reference_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_selected_bundle(args, expected_users, dry_run=False)
    _starter, assets, history, _truth, _contexts, _baseline, _events, _pop, manifest = bundle

    template_predictions, _template_summaries, asset_count = template_tfidf.recommend(bundle, args)
    summaries, info = generate_summaries_no_names(bundle, args)
    ablation_predictions, _asset_count = template_tfidf.recommend_with_summaries(
        bundle, args, summaries, METHOD)
    predictions = {uid: dict(template_predictions[uid], **ablation_predictions[uid])
                   for uid in manifest['users']}

    with (args.output_dir / 'llm_summaries.jsonl').open('w', encoding='utf-8') as stream:
        for uid in manifest['users']:
            stream.write(json.dumps(dict({'user_id': uid, 'summary': summaries[uid]}, **info[uid]),
                                    ensure_ascii=False) + '\n')
    failures = [{'user_id': uid, 'error': meta['error']}
                for uid, meta in info.items() if meta.get('error')]

    metadata = {
        'adapter': 'shared raw-count smoothed-IDF TF-IDF from template_tfidf.py',
        'model': args.model,
        'endpoint': args.endpoint.rstrip('/'),
        'generation_settings': llm_tfidf.generation_settings(args),
        'max_words': llm_tfidf.MAX_WORDS,
        'cache_hits': sum(1 for meta in info.values() if meta['cache_hit']),
        'new_calls': sum(1 for meta in info.values() if not meta['cache_hit']),
        'invalid_count': len(failures),
        'on_invalid': args.on_invalid,
        'asset_count': asset_count,
        'four_baselines_and_template_retained': True,
        'ablation': 'asset_name_removed_from_llm_factual_input_only',
        'removed_fields': list(REMOVED_FIELDS),
        'retained_fields': [key for _label, key in NO_NAME_FIELDS],
        'stage': args.stage,
        'reference_dir': str(reference_dir.resolve()),
        'template_and_scoring_unchanged': True,
    }

    reference_hash = sha256_file(reference_dir / 'cohort_users.txt')
    augmented = dict(manifest)
    augmented.update({
        'ablation': {
            'name': 'no_asset_names',
            'scope': 'LLM factual input only',
            'removed_fields': list(REMOVED_FIELDS),
            'retained_fields': [key for _label, key in NO_NAME_FIELDS],
            'template_unchanged': True,
            'scoring_unchanged': True,
            'tie_break': 'ascending ISIN unchanged',
            'on_invalid': args.on_invalid,
            'stage': args.stage,
            'reference_dir': str(reference_dir.resolve()),
        },
        'provenance': {
            'git': git_provenance(),
            'environment': environment_info(),
            'ollama': ollama_provenance(args.model),
        },
        'reference': {
            'cohort_users_sha256': reference_hash,
            'users': len(users),
            'stage_users': len(expected_users),
        },
        'eligible_assets': asset_count,
    })
    bundle = bundle[:8] + (augmented,)
    data_adapter.save_results(args, bundle, predictions, failures, METHOD, metadata)


def main(argv=None):
    parser = arguments(__doc__)
    args = parser.parse_args(argv)
    if args.dry_run:
        checks = dry_run(args)
        print(json.dumps(checks, indent=2))
        return checks
    return run(args)


if __name__ == '__main__':
    main()
