"""Contract tests for sparse-cohort selection and bundle restriction."""
from contextlib import redirect_stdout
import csv
import hashlib
from io import StringIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cohort
import data_adapter
import template_tfidf
from test_template_tfidf import FakeStarter


METHODS = {'popularity', 'cbf', 'latest_buy', 'latest_buy_or_sell', 'template_tfidf'}


def bundle_fixture():
    ids = [f'{i:012d}' for i in range(12)]
    assets = {i: {'assetName': f'Asset {i}', 'assetCategory': 'Equity',
                  'assetSubCategory': 'ETF', 'sector': 'Energy', 'industry': 'Oil',
                  'marketID': 'X', 'timestamp': '2021-01-01'} for i in ids}
    history = {'a': {'A': 2}, 'b': {'B': 1}, 'c': {'C': 1, 'D': 2},
               'd': {'E': 4}, 'e': {}, 'f': {'F': 3}}
    users = sorted(history, key=lambda uid: (
        hashlib.sha256(('42:' + uid).encode()).hexdigest(), uid))
    contexts = {uid: {'eligible_asset_ids': ids} for uid in users}
    baselines = {uid: {name: ids[:10] for name in
                       ('popularity', 'cbf', 'latest_buy', 'latest_buy_or_sell')}
                 for uid in users}
    truth = {'d': {ids[0]}}
    manifest = {'users': users, 'cutoff': '2021-06-01'}
    bundle = (None, assets, history, truth, contexts, baselines, {}, {}, manifest)
    return bundle, users


class CohortTests(unittest.TestCase):
    def setUp(self):
        self.bundle, self.users = bundle_fixture()
        self.history = self.bundle[2]
        self.expected = [uid for uid in self.users
                         if 1 <= sum(self.history[uid].values()) <= 3]

    def test_buy_counts_count_repeated_purchases(self):
        counts = cohort.buy_counts(self.history, self.users)
        self.assertEqual(counts['a'], 2)
        self.assertEqual(counts['c'], 3)
        self.assertEqual(counts['e'], 0)
        self.assertIn('a', self.expected)

    def test_sparse_selection_preserves_sha42_order(self):
        sparse = cohort.sparse_users(self.history, self.users)
        self.assertEqual(sparse, self.expected)
        self.assertEqual(set(sparse) & {'d', 'e'}, set())
        self.assertEqual(sparse, [uid for uid in self.users if uid in sparse])

    def test_selection_does_not_use_future_truth(self):
        truth = dict(self.bundle[3])
        truth[self.users[0]] = {'TRUTH_ONLY'}
        changed = self.bundle[:3] + (truth,) + self.bundle[4:]
        self.assertEqual(cohort.sparse_users(changed[2], changed[8]['users']), self.expected)

    def test_restrict_bundle_keeps_shared_data_and_baselines(self):
        restricted = cohort.restrict_bundle(self.bundle, self.expected)
        self.assertIs(restricted[1], self.bundle[1])
        self.assertIs(restricted[2], self.bundle[2])
        self.assertIs(restricted[3], self.bundle[3])
        self.assertIs(restricted[6], self.bundle[6])
        self.assertIs(restricted[7], self.bundle[7])
        self.assertEqual(set(restricted[4]), set(self.expected))
        self.assertEqual(set(restricted[5]), set(self.expected))
        self.assertEqual(restricted[8]['users'], self.expected)
        for uid in self.expected:
            self.assertEqual(set(restricted[5][uid]),
                             {'popularity', 'cbf', 'latest_buy', 'latest_buy_or_sell'})

    def test_limit_applied_after_filtering_with_artifacts(self):
        args = SimpleNamespace(max_users=2, output_dir=Path(tempfile.mkdtemp()),
                               data_dir=Path('.'), cutoff='2021-06-01')
        with patch.object(cohort.data_adapter, 'load', return_value=self.bundle) as load:
            result = cohort.select_sparse_bundle(args)
        self.assertEqual(load.call_args.args[0].max_users, cohort.FULL_COHORT_LIMIT)
        self.assertEqual(result[8]['users'], self.expected[:2])
        info = result[8]['cohort_info']
        self.assertEqual(info['prior_warm_count'], len(self.users))
        self.assertEqual(info['full_sparse_count'], len(self.expected))
        self.assertEqual(info['buy_count_range'], [1, 3])
        users_file = args.output_dir / 'cohort_users.txt'
        full_file = args.output_dir / 'cohort_full_users.txt'
        self.assertEqual(users_file.read_text().splitlines(), self.expected[:2])
        self.assertEqual(full_file.read_text().splitlines(), self.expected)
        self.assertEqual(info['users_sha256'], hashlib.sha256(users_file.read_bytes()).hexdigest())
        self.assertEqual(info['full_users_sha256'], hashlib.sha256(full_file.read_bytes()).hexdigest())

    def test_repeated_selection_is_deterministic(self):
        args = SimpleNamespace(max_users=3, output_dir=Path(tempfile.mkdtemp()),
                               data_dir=Path('.'), cutoff='2021-06-01')
        with patch.object(cohort.data_adapter, 'load', side_effect=[bundle_fixture()[0],
                                                                    bundle_fixture()[0]]):
            first = cohort.select_sparse_bundle(args)
            second = cohort.select_sparse_bundle(args)
        self.assertEqual(first[8]['users'], second[8]['users'])
        self.assertEqual(first[8]['cohort_info']['users_sha256'],
                         second[8]['cohort_info']['users_sha256'])

    def test_cli_flag_defaults_to_warm(self):
        parser = template_tfidf.arguments('test')
        self.assertEqual(parser.parse_args(['--data-dir', 'x', '--output-dir', 'y']).cohort, 'warm')
        args = parser.parse_args(['--data-dir', 'x', '--output-dir', 'y', '--cohort', 'sparse'])
        self.assertEqual(args.cohort, 'sparse')

    def test_main_sparse_end_to_end(self):
        fake = (FakeStarter(),) + self.bundle[1:]
        with tempfile.TemporaryDirectory() as directory:
            arguments = ['--data-dir', 'x', '--output-dir', directory,
                         '--max-users', '2', '--cohort', 'sparse']
            with patch.object(data_adapter, 'load', return_value=fake), redirect_stdout(StringIO()):
                template_tfidf.main(arguments)
            with (Path(directory) / 'predictions.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual({row['user_id'] for row in rows}, set(self.expected[:2]))
            self.assertEqual({row['method'] for row in rows}, METHODS)
            manifest = json.loads((Path(directory) / 'run_manifest.json').read_text())
            self.assertEqual(manifest['users'], self.expected[:2])
            self.assertEqual(manifest['cohort_info']['cohort'], 'sparse')


if __name__ == '__main__':
    unittest.main()
