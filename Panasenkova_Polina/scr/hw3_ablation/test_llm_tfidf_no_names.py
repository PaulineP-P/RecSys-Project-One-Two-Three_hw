"""Contract tests for the no-asset-names LLM ablation and comparison tooling."""
from contextlib import redirect_stderr, redirect_stdout
import csv
from io import StringIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import llm_tfidf
from test_template_tfidf import FakeStarter

from hw3_ablation import compare_ablation
from hw3_ablation import llm_tfidf_no_names as mod

CUTOFF = '2021-06-01'
METHODS = {'popularity', 'cbf', 'latest_buy', 'latest_buy_or_sell',
           'template_tfidf', 'llm_tfidf_no_names'}


class FakeResponse:
    def __init__(self, body):
        self.body = json.dumps(body).encode('utf-8')

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def fake_body(text):
    return {'message': {'content': text}, 'model': 'qwen3:1.7b', 'done': True,
            'prompt_eval_count': 42, 'eval_count': 17, 'total_duration': 1234567}


def fixture(directory, same_history=False):
    ids = [f'{i:012d}' for i in range(12)]
    assets = {ids[index]: {'assetName': f'Fund {index}', 'assetCategory': 'Equity',
                           'assetSubCategory': 'ETF', 'sector': 'Energy', 'industry': 'Oil',
                           'marketID': 'X', 'timestamp': '2021-01-01'}
              for index in range(len(ids))}
    assets[ids[0]]['sector'] = 'Technology'
    assets[ids[2]] = dict(assets[ids[2]], timestamp='2099-01-01', assetName='FUTURE_LEAK')
    history = {'u1': {ids[0]: 2, ids[1]: 1}, 'u2': {ids[2]: 1}}
    if same_history:
        history['u2'] = dict(history['u1'])
    contexts = {uid: {'eligible_asset_ids': ids} for uid in history}
    baselines = {uid: {name: ids[:10] for name in
                       ('popularity', 'cbf', 'latest_buy', 'latest_buy_or_sell')}
                 for uid in history}
    manifest = {'users': ['u1', 'u2']}
    bundle = (FakeStarter(), assets, history, {'u1': {ids[0]}}, contexts,
              baselines, {}, {}, manifest)
    args = SimpleNamespace(model=llm_tfidf.DEFAULT_MODEL, endpoint=llm_tfidf.DEFAULT_ENDPOINT,
                           timeout=5, on_invalid='error', output_dir=Path(directory),
                           cutoff=CUTOFF, max_users=2, cohort='sparse', candidate_count=50,
                           data_dir=Path('.'), horizon_days=30, stage='full',
                           reference_dir=Path('.'))
    return bundle, args, ids


class NoNameAblationTests(unittest.TestCase):
    def test_cli_defaults_and_forced_error(self):
        parser = mod.arguments('test')
        args = parser.parse_args(['--data-dir', 'x', '--reference-dir', 'r', '--dry-run'])
        self.assertIsNone(args.output_dir)
        self.assertTrue(args.dry_run)
        self.assertEqual(args.model, 'qwen3:1.7b')
        self.assertEqual(args.stage, 'full')
        self.assertEqual(args.on_invalid, 'error')
        self.assertEqual(args.reference_dir, Path('r'))
        explicit = parser.parse_args(['--data-dir', 'x', '--output-dir', 'o',
                                      '--stage', 'pilot100', '--reference-dir', 'r'])
        self.assertEqual(explicit.stage, 'pilot100')
        self.assertEqual(explicit.output_dir, Path('o'))
        with redirect_stderr(StringIO()):
            with self.assertRaises(SystemExit):
                parser.parse_args(['--data-dir', 'x', '--output-dir', 'o',
                                   '--on-invalid', 'fallback'])

    def test_asset_document_drops_name_and_hides_future(self):
        _bundle, _args, ids = fixture('.')
        asset = {'assetName': 'Named Fund', 'assetCategory': 'Equity',
                 'assetSubCategory': 'ETF', 'sector': 'Energy', 'industry': 'Oil',
                 'marketID': 'X', 'timestamp': '2021-01-01'}
        document = mod.asset_document_no_name(asset, CUTOFF)
        self.assertNotIn('name=', document)
        self.assertNotIn('Named Fund', document)
        self.assertIn('category=Equity', document)
        self.assertIn('market=X', document)
        unknown = mod.asset_document_no_name({'assetCategory': 'Not_Available',
                                              'sector': '', 'timestamp': '2021-01-01'}, CUTOFF)
        self.assertEqual(unknown.count('unknown'), len(mod.NO_NAME_FIELDS))
        future = dict(asset, timestamp='2099-01-01', assetName='FUTURE_LEAK')
        self.assertNotIn('FUTURE_LEAK', mod.asset_document_no_name(future, CUTOFF))
        self.assertEqual(mod.asset_document_no_name(future, CUTOFF).count('unknown'),
                         len(mod.NO_NAME_FIELDS))
        self.assertTrue(set(ids))

    def test_factual_input_order_counts_and_no_identifiers(self):
        bundle, args, ids = fixture('.')
        assets, history = bundle[1], bundle[2]
        facts = mod.factual_input_no_names(history['u1'], assets, args.cutoff)
        self.assertTrue(facts.startswith('As-of cutoff 2021-06-01.'))
        self.assertIn('buy_count=2', facts)
        self.assertIn('buy_count=1', facts)
        self.assertLess(facts.index('buy_count=2'), facts.index('buy_count=1'))
        self.assertNotIn('name=', facts)
        self.assertNotIn('u1', facts)
        for isin in ids:
            self.assertNotIn(isin, facts)
        future = mod.factual_input_no_names(history['u2'], assets, args.cutoff)
        self.assertNotIn('FUTURE_LEAK', future)

    def test_strip_asset_names_removes_only_name(self):
        bundle, args, _ids = fixture('.')
        assets, history = bundle[1], bundle[2]
        for uid in history:
            full = llm_tfidf.factual_input(history[uid], assets, args.cutoff)
            self.assertEqual(mod.strip_asset_names(full),
                             mod.factual_input_no_names(history[uid], assets, args.cutoff))
        spaced = '- buy_count=1; name=A Very Long Fund Name category=Equity sector=Energy'
        self.assertEqual(mod.strip_asset_names(spaced),
                         '- buy_count=1; category=Equity sector=Energy')
        once = mod.strip_asset_names(spaced)
        self.assertEqual(mod.strip_asset_names(once), once)

    def test_fallback_contains_no_names(self):
        bundle, args, _ids = fixture('.')
        facts = mod.factual_input_no_names(bundle[2]['u1'], bundle[1], args.cutoff)
        fallback = mod.fallback_summary_no_names(facts)
        self.assertNotIn('name=', fallback)
        self.assertNotIn('Fund 0', fallback)
        self.assertLessEqual(len(fallback.split()), 60)

    def test_output_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ref = root / 'outputs' / 'llm_sparse_full'
            ref.mkdir(parents=True)
            fresh = root / 'outputs' / 'ablation'
            self.assertEqual(mod.guard_output_dir(fresh, ref, root), fresh.resolve())
            for target in (ref, root / 'outputs', root, ref / 'child'):
                with self.assertRaises(ValueError):
                    mod.guard_output_dir(target, ref, root)
            with self.assertRaises(ValueError):
                mod.guard_output_dir(None, ref, root)
            fresh.mkdir(parents=True)
            (fresh / 'metrics.json').write_text('{}')
            with self.assertRaises(ValueError):
                mod.guard_output_dir(fresh, ref, root)

    def test_provenance_shapes(self):
        git = mod.git_provenance()
        self.assertIsInstance(git, dict)
        if 'error' not in git:
            self.assertEqual(len(git['head']), 40)
            self.assertTrue(git['branch'])
            self.assertIsInstance(git['dirty'], bool)
        environment = mod.environment_info()
        for key in ('python', 'platform', 'executable'):
            self.assertIn(key, environment)
        missing = mod.ollama_provenance('definitely-not-a-model:tag')
        self.assertFalse(missing['available'])
        local = mod.ollama_provenance()
        self.assertIn('available', local)
        if local['available']:
            self.assertEqual(len(local['manifest_sha256']), 64)
            self.assertIn('model', local['layers'])

    def test_generate_reuses_cache_and_enforces_error(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle, args, _ids = fixture(directory, same_history=True)
            args.on_invalid = 'error'
            body = fake_body('The investor bought one technology holding twice.')
            with patch('llm_tfidf.urllib.request.urlopen',
                       return_value=FakeResponse(body)) as call:
                summaries, info = mod.generate_summaries_no_names(bundle, args)
            self.assertEqual(call.call_count, 1)
            self.assertEqual(len(summaries), 2)
            self.assertEqual(sum(meta['cache_hit'] for meta in info.values()), 1)
            self.assertTrue(all('name=' not in meta['factual_input']
                                for meta in info.values()))
            self.assertEqual(len((Path(directory) / 'generations.jsonl')
                                 .read_text().splitlines()), 2)

        with tempfile.TemporaryDirectory() as directory:
            bundle, args, _ids = fixture(directory)
            long_text = ' '.join(['word'] * 61)
            with patch('llm_tfidf.urllib.request.urlopen',
                       return_value=FakeResponse(fake_body(long_text))):
                with self.assertRaises(ValueError):
                    mod.generate_summaries_no_names(bundle, args)

    def test_main_writes_six_methods_and_ablation_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            out = root / 'ablation'
            ref = root / 'reference'
            ref.mkdir()
            (ref / 'cohort_users.txt').write_text('u1\nu2\n')
            bundle, _args, ids = fixture(str(out))
            body = fake_body('The investor bought two holdings, one technology.')
            with patch.object(mod.cohort, 'select_sparse_bundle', return_value=bundle), \
                 patch('llm_tfidf.urllib.request.urlopen', return_value=FakeResponse(body)), \
                 redirect_stdout(StringIO()):
                mod.main(['--data-dir', 'x', '--output-dir', str(out),
                          '--reference-dir', str(ref), '--stage', 'full'])
            with (out / 'predictions.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual({row['method'] for row in rows}, METHODS)
            self.assertEqual({row['user_id'] for row in rows}, {'u1', 'u2'})
            for row in rows:
                self.assertIn(row['ISIN'], ids)
            summaries = [json.loads(line) for line in
                         (out / 'llm_summaries.jsonl').read_text().splitlines()]
            self.assertEqual(len(summaries), 2)
            self.assertTrue(all('name=' not in row['factual_input'] for row in summaries))
            manifest = json.loads((out / 'run_manifest.json').read_text())
            self.assertEqual(manifest['method'], 'llm_tfidf_no_names')
            self.assertEqual(manifest['runtime']['new_calls'], 2)
            self.assertTrue(manifest['ablation']['template_unchanged'])
            self.assertEqual(manifest['ablation']['removed_fields'], ['assetName'])
            self.assertIn('provenance', manifest)
            self.assertEqual(manifest['reference']['stage_users'], 2)
            metrics = json.loads((out / 'metrics.json').read_text())
            self.assertEqual(set(metrics), METHODS)

    def test_stage_selection_and_prefix_mismatch(self):
        users = [f'u{i}' for i in range(150)]
        self.assertEqual(mod.reference_users_for_stage(users, 'pilot100'), users[:100])
        self.assertEqual(mod.reference_users_for_stage(users, 'full'), users)
        with self.assertRaises(ValueError):
            mod.reference_users_for_stage(users, 'unknown')
        with tempfile.TemporaryDirectory() as directory:
            bundle, args, _ids = fixture(directory)
            with patch.object(mod.cohort, 'select_sparse_bundle', return_value=bundle):
                with self.assertRaises(ValueError):
                    mod.load_selected_bundle(args, ['someone-else'], dry_run=False)

    def test_main_requires_output_dir_and_refuses_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ref = root / 'reference'
            ref.mkdir()
            (ref / 'cohort_users.txt').write_text('u1\nu2\n')
            with self.assertRaises(ValueError):
                mod.main(['--data-dir', 'x', '--reference-dir', str(ref),
                          '--stage', 'full'])
            with self.assertRaises(ValueError):
                mod.main(['--data-dir', 'x', '--reference-dir', str(ref),
                          '--output-dir', str(ref), '--stage', 'full'])

    def test_dry_run_validates_name_only_difference(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ref = root / 'reference'
            ref.mkdir()
            bundle, args, _ids = fixture(str(root / 'unused'))
            assets, history = bundle[1], bundle[2]
            users = list(bundle[8]['users'])
            (ref / 'cohort_users.txt').write_text(''.join(f'{uid}\n' for uid in users))
            with (ref / 'llm_summaries.jsonl').open('w', encoding='utf-8') as stream:
                for uid in users:
                    stream.write(json.dumps({
                        'user_id': uid,
                        'factual_input': llm_tfidf.factual_input(
                            history[uid], assets, CUTOFF)}) + '\n')
            args.reference_dir = ref
            pilot = users[:100]
            facts = {uid: mod.factual_input_no_names(history[uid], assets, CUTOFF)
                     for uid in users}
            expected = {
                'pilot_unique_no_name_inputs': len({facts[u] for u in pilot}),
                'full_unique_no_name_inputs': len(set(facts.values())),
                'full_unique_full_name_inputs': len({
                    llm_tfidf.factual_input(history[u], assets, CUTOFF) for u in users}),
                'reference_unique_full_name_inputs': len({
                    llm_tfidf.factual_input(history[u], assets, CUTOFF) for u in users}),
            }
            with patch.object(mod, 'load_selected_bundle', return_value=bundle), \
                 patch.dict(mod.DRY_RUN_EXPECTED, expected, clear=True):
                checks = mod.dry_run(args)
            self.assertEqual(checks['name_only_diff_violations'], 0)
            self.assertTrue(checks['full_name_sets_equal'])
            self.assertTrue(checks['reference_order_matches'])
            wrong = dict(expected, pilot_unique_no_name_inputs=99)
            with patch.object(mod, 'load_selected_bundle', return_value=bundle), \
                 patch.dict(mod.DRY_RUN_EXPECTED, wrong, clear=True):
                with self.assertRaises(ValueError):
                    mod.dry_run(args)

    def test_compare_paired_stats_and_bootstrap(self):
        stats = compare_ablation.paired_stats([0.2, -0.1, 0.0])
        self.assertEqual((stats['wins'], stats['losses'], stats['ties'], stats['users']),
                         (1, 1, 1, 3))
        self.assertAlmostEqual(stats['mean_difference'], (0.2 - 0.1) / 3, places=12)
        users = [f'u{i}' for i in range(6)]
        ndcg = {
            compare_ablation.METHOD_FULL: {u: 0.0 for u in users},
            compare_ablation.METHOD_NO: {u: 0.1 for u in users},
            compare_ablation.METHOD_TEMPLATE: {u: 0.05 for u in users},
            'template_tfidf_reference': {u: 0.05 for u in users},
        }
        groups = {u: ('g1' if i < 3 else 'g2') for i, u in enumerate(users)}
        result = compare_ablation.analyse(ndcg, users, users[:2], groups,
                                          resamples=200, seed=42)
        primary = result['primary_no_name_vs_full_name']['all_users']
        self.assertEqual(primary['paired']['wins'], 6)
        self.assertAlmostEqual(primary['paired']['mean_difference'], 0.1, places=12)
        self.assertAlmostEqual(primary['bootstrap_user']['ci95_low'], 0.1, places=12)
        self.assertAlmostEqual(primary['bootstrap_cluster_no_name']['ci95_low'], 0.1, places=12)
        self.assertEqual(primary['bootstrap_cluster_no_name']['n_clusters'], 2)
        self.assertTrue(result['template_equivalence']['identical'])
        self.assertAlmostEqual(result['metrics'][compare_ablation.METHOD_NO]['ndcg_at_10'],
                               0.1, places=12)


if __name__ == '__main__':
    unittest.main()
