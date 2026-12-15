"""Fake-Ollama unit tests for the LLM summary recommender."""
from contextlib import redirect_stdout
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


METHODS = {'popularity', 'cbf', 'latest_buy', 'latest_buy_or_sell',
           'template_tfidf', 'llm_tfidf'}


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


def fixture(directory):
    ids = [f'{i:012d}' for i in range(12)]
    assets = {ids[index]: {'assetName': f'Fund {index}', 'assetCategory': 'Equity',
                           'assetSubCategory': 'ETF', 'sector': 'Energy', 'industry': 'Oil',
                           'marketID': 'X', 'timestamp': '2021-01-01'}
              for index in range(len(ids))}
    assets[ids[0]]['sector'] = 'Technology'
    assets[ids[2]] = dict(assets[ids[2]], timestamp='2099-01-01', assetName='FUTURE_LEAK')
    history = {'u1': {ids[0]: 2, ids[1]: 1}, 'u2': {ids[2]: 1}}
    contexts = {uid: {'eligible_asset_ids': ids} for uid in history}
    baselines = {uid: {name: ids[:10] for name in
                       ('popularity', 'cbf', 'latest_buy', 'latest_buy_or_sell')}
                 for uid in history}
    manifest = {'users': ['u1', 'u2']}
    bundle = (None, assets, history, {}, contexts, baselines, {}, {}, manifest)
    args = SimpleNamespace(model=llm_tfidf.DEFAULT_MODEL, endpoint=llm_tfidf.DEFAULT_ENDPOINT,
                           timeout=5, on_invalid='fallback', output_dir=Path(directory),
                           cutoff='2021-06-01', max_users=2, cohort='sparse',
                           candidate_count=50, data_dir=Path('.'), horizon_days=30)
    return bundle, args, ids


class LlmTests(unittest.TestCase):
    def test_factual_input_counts_no_ids_no_future(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle, args, ids = fixture(directory)
            assets, history = bundle[1], bundle[2]
            facts = llm_tfidf.factual_input(history['u1'], assets, args.cutoff)
            self.assertIn('buy_count=2', facts)
            self.assertIn('buy_count=1', facts)
            self.assertIn('sector=Technology', facts)
            self.assertNotIn('u1', facts)
            for isin in ids:
                self.assertNotIn(isin, facts)
            future = llm_tfidf.factual_input(history['u2'], assets, args.cutoff)
            self.assertNotIn('FUTURE_LEAK', future)

    def test_cache_key_stability(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle, args, _ids = fixture(directory)
            facts = llm_tfidf.factual_input(bundle[2]['u1'], bundle[1], args.cutoff)
            prompt = llm_tfidf.build_prompt(facts)
            settings = llm_tfidf.generation_settings(args)
            key = llm_tfidf.cache_key(args.model, prompt, facts, settings)
            self.assertEqual(key, llm_tfidf.cache_key(args.model, prompt, facts, settings))
            self.assertNotEqual(key, llm_tfidf.cache_key('other', prompt, facts, settings))
            self.assertNotEqual(key, llm_tfidf.cache_key(args.model, prompt, facts,
                                                         dict(settings, temperature=0.5)))

    def test_generation_settings_and_cache_reuse(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle, args, _ids = fixture(directory)
            facts = llm_tfidf.factual_input(bundle[2]['u1'], bundle[1], args.cutoff)
            settings = llm_tfidf.generation_settings(args)
            cache_dir = Path(directory) / 'generation_cache'
            cache_dir.mkdir()
            log = Path(directory) / 'generations.jsonl'
            body = fake_body('The investor bought a technology fund twice.')
            with patch('llm_tfidf.urllib.request.urlopen',
                       return_value=FakeResponse(body)) as call:
                first, meta1 = llm_tfidf.generate_summary(facts, args, settings,
                                                          cache_dir, log, 'fallback')
                second, meta2 = llm_tfidf.generate_summary(facts, args, settings,
                                                           cache_dir, log, 'fallback')
            self.assertEqual(call.call_count, 1)
            self.assertFalse(meta1['cache_hit'])
            self.assertTrue(meta2['cache_hit'])
            self.assertEqual(first, second)
            sent = json.loads(call.call_args.args[0].data.decode('utf-8'))
            self.assertFalse(sent['think'])
            self.assertFalse(sent['stream'])
            self.assertEqual(sent['options']['temperature'], 0)
            cached = json.loads(next(cache_dir.glob('*.json')).read_text())
            self.assertEqual(cached['response']['prompt_eval_count'], 42)
            self.assertEqual(len(log.read_text().splitlines()), 2)

    def test_invalid_summary_fallback_and_error(self):
        long_text = ' '.join(['word'] * 61)
        for policy in ('fallback', 'error'):
            with tempfile.TemporaryDirectory() as directory:
                bundle, args, _ids = fixture(directory)
                args.on_invalid = policy
                facts = llm_tfidf.factual_input(bundle[2]['u1'], bundle[1], args.cutoff)
                cache_dir = Path(directory) / 'generation_cache'
                cache_dir.mkdir()
                log = Path(directory) / 'generations.jsonl'
                with patch('llm_tfidf.urllib.request.urlopen',
                           return_value=FakeResponse(fake_body(long_text))):
                    if policy == 'error':
                        with self.assertRaises(ValueError):
                            llm_tfidf.generate_summary(facts, args,
                                                       llm_tfidf.generation_settings(args),
                                                       cache_dir, log, 'fallback')
                    else:
                        summary, meta = llm_tfidf.generate_summary(
                            facts, args, llm_tfidf.generation_settings(args),
                            cache_dir, log, 'fallback')
                        self.assertEqual(summary, 'fallback')
                        self.assertIn('exceeds 60 words', meta['error'])
                failures = Path(directory) / 'generation_failures.jsonl'
                self.assertEqual(len(failures.read_text().splitlines()), 1)

    def test_main_six_methods_on_same_users(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle, _args, ids = fixture(directory)
            fake = (FakeStarter(),) + bundle[1:]
            cli = ['--data-dir', 'x', '--output-dir', directory, '--cohort', 'sparse',
                   '--max-users', '2', '--model', llm_tfidf.DEFAULT_MODEL]
            body = fake_body('The investor bought two technology holdings.')
            with patch('cohort.select_sparse_bundle', return_value=fake), \
                 patch('llm_tfidf.urllib.request.urlopen', return_value=FakeResponse(body)), \
                 redirect_stdout(StringIO()):
                llm_tfidf.main(cli)
            with (Path(directory) / 'predictions.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual({row['method'] for row in rows}, METHODS)
            self.assertEqual({row['user_id'] for row in rows}, {'u1', 'u2'})
            self.assertEqual(len({(row['user_id'], row['method']) for row in rows}), 12)
            for row in rows:
                self.assertIn(row['ISIN'], ids)
            self.assertEqual(len((Path(directory) / 'llm_summaries.jsonl').read_text().splitlines()), 2)
            manifest = json.loads((Path(directory) / 'run_manifest.json').read_text())
            self.assertEqual(manifest['runtime']['new_calls'], 2)
            self.assertEqual(manifest['runtime']['cache_hits'], 0)

    def test_cli_flags(self):
        parser = llm_tfidf.arguments('test')
        defaults = parser.parse_args(['--data-dir', 'x', '--output-dir', 'y'])
        self.assertEqual(defaults.model, 'qwen3:1.7b')
        self.assertEqual(defaults.cohort, 'warm')
        args = parser.parse_args(['--data-dir', 'x', '--output-dir', 'y',
                                  '--max-users', '1', '--cohort', 'sparse',
                                  '--candidate-count', '50', '--model', 'qwen3:1.7b'])
        self.assertEqual((args.max_users, args.cohort, args.candidate_count), (1, 'sparse', 50))


if __name__ == '__main__':
    unittest.main()
