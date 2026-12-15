"""Stdlib-only contract tests for the deterministic template recommender."""
import csv
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from encoder import tfidf
import data_adapter
import template_tfidf as tt


CUTOFF = '2021-06-01'


def fixture():
    ids = [f'{i:012d}' for i in range(12)]
    assets = {i: {'assetName': f'Asset {i}', 'assetCategory': 'Equity',
                  'assetSubCategory': 'ETF', 'sector': 'Energy', 'industry': 'Oil',
                  'marketID': 'X', 'timestamp': '2021-01-01'} for i in ids}
    assets[ids[0]]['sector'] = 'Technology'
    history = {'u': {ids[0]: 2, ids[1]: 1}, 'v': {}}
    contexts = {uid: {'eligible_asset_ids': ids} for uid in ('u', 'v')}
    methods = ('popularity', 'cbf', 'latest_buy', 'latest_buy_or_sell')
    baseline = {uid: {name: ids[:10] for name in methods} for uid in contexts}
    manifest = {'users': ['u', 'v']}
    bundle = (None, assets, history, {'u': {'SECRET_TRUTH'}}, contexts,
              baseline, {}, {}, manifest)
    args = SimpleNamespace(data_dir=Path('.'), output_dir=Path('.'), cutoff=CUTOFF,
                           horizon_days=30, max_users=100, candidate_count=50,
                           starter_dir=Path('.'))
    return bundle, args, ids


class FakeStarter:
    @staticmethod
    def validate_ranking(ranking, allowed):
        if len(ranking) != 10 or len(set(ranking)) != 10 or not set(ranking) <= set(allowed):
            raise ValueError('invalid ranking')

    @staticmethod
    def ndcg10(ranking, truth):
        return 1.0 if set(ranking[:10]) & truth else 0.0

    @staticmethod
    def aggregate(records):
        values = [record['ndcg_at_10'] for record in records]
        return {'users': len(values),
                'ndcg_at_10': sum(values) / len(values) if values else None}


class TemplateTests(unittest.TestCase):
    def test_tfidf_matches_instructor_math(self):
        documents = {'A': 'ALPHA alpha beta', 'B': 'alpha', 'C': ''}
        expected = tfidf(documents)
        actual = tt.TfidfVectorizer().fit_transform(documents)
        self.assertEqual(set(actual), set(expected))
        for document_id, vector in expected.items():
            self.assertEqual(set(actual[document_id]), set(vector))
            for term, value in vector.items():
                self.assertAlmostEqual(actual[document_id][term], value, places=12)

    def test_deterministic_summary_and_ranking(self):
        bundle, args, ids = fixture()
        first = tt.recommend(bundle, args)
        self.assertEqual(tt.recommend(bundle, args), first)
        reordered = (bundle[0], bundle[1], dict(reversed(list(bundle[2].items())))) + bundle[3:]
        self.assertEqual(tt.recommend(reordered, args), first)
        summary = first[1]['u'].casefold()
        self.assertLess(summary.index('sector=technology'), summary.index('sector=energy'))

    def test_no_future_data_leakage(self):
        bundle, args, ids = fixture()
        assets = dict(bundle[1])
        future = dict(assets[ids[2]])
        future.update(timestamp='2099-01-01', assetName='FUTURE_LEAK')
        assets[ids[2]] = future
        changed = (bundle[0], assets) + bundle[2:]
        _predictions, summaries, _count = tt.recommend(changed, args)
        self.assertNotIn('FUTURE_LEAK', tt.asset_document(future, CUTOFF))
        for summary in summaries.values():
            self.assertNotIn('FUTURE_LEAK', summary)
            self.assertNotIn('SECRET_TRUTH', summary)

    def test_top_ten_unique_eligible_and_tie_break(self):
        bundle, args, ids = fixture()
        self.assertEqual(tt.top_ten({i: 0.0 for i in ids}, ids), ids[:10])
        predictions, _summaries, count = tt.recommend(bundle, args)
        self.assertEqual(count, len(ids))
        for methods in predictions.values():
            ranking = methods['template_tfidf']
            self.assertEqual(len(ranking), 10)
            self.assertEqual(len(set(ranking)), 10)
            self.assertTrue(set(ranking) <= set(ids))

    def test_same_users_and_baselines_preserved(self):
        bundle, args, _ids = fixture()
        starter, assets, history, truth, contexts, baseline, events, pop, manifest = bundle
        real_bundle = (FakeStarter(), assets, history, truth, contexts,
                       baseline, events, pop, manifest)
        predictions, _summaries, _count = tt.recommend(real_bundle, args)
        self.assertEqual(set(predictions), set(manifest['users']))
        with tempfile.TemporaryDirectory() as directory:
            save_args = SimpleNamespace(output_dir=Path(directory))
            with redirect_stdout(io.StringIO()):
                data_adapter.save_results(save_args, real_bundle, predictions, [],
                                          'template_tfidf', {'model_called': False})
            with (Path(directory) / 'predictions.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            methods = {row['method'] for row in rows}
            self.assertEqual(methods, {'popularity', 'cbf', 'latest_buy',
                                       'latest_buy_or_sell', 'template_tfidf'})
            for uid in manifest['users']:
                for name in methods:
                    self.assertEqual(sum(1 for row in rows
                                         if row['user_id'] == uid and row['method'] == name), 10)
            written = json.loads((Path(directory) / 'run_manifest.json').read_text())
            self.assertEqual(written['users'], manifest['users'])
            self.assertEqual(written['method'], 'template_tfidf')

    def test_cli_requires_no_model(self):
        args = tt.arguments('test').parse_args(['--data-dir', 'data', '--output-dir', 'out'])
        self.assertEqual(args.max_users, 100)
        self.assertEqual(args.cutoff, '2021-06-01')
        self.assertFalse(args.export_summaries)
        result = subprocess.run([sys.executable, 'template_tfidf.py', '--help'],
                                cwd=Path(__file__).parent, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--export-summaries', result.stdout)


if __name__ == '__main__':
    unittest.main()
