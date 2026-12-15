"""Deterministic template-summary TF-IDF recommender; no model calls."""
from __future__ import annotations

from collections import Counter
import json
import math
import re

import cohort
import data_adapter


FIELDS = (
    ('name', 'assetName'),
    ('category', 'assetCategory'),
    ('subcategory', 'assetSubCategory'),
    ('sector', 'sector'),
    ('industry', 'industry'),
    ('market', 'marketID'),
)


def arguments(description):
    parser = data_adapter.arguments(description)
    for action in parser._actions:
        if '--model' in action.option_strings:
            action.required = False
            action.help = 'Unused; accepted for compatibility with the instructor CLIs'
    parser.add_argument('--export-summaries', action='store_true',
                        help='Write user_summaries.jsonl for inspection')
    parser.add_argument('--cohort', choices=['warm', 'sparse'], default='warm',
                        help='warm keeps the instructor cohort; sparse filters to 1-3 pre-cutoff Buys')
    return parser


def known(value):
    text = '' if value is None else str(value).strip()
    return 'unknown' if text in ('', 'Not_Available', 'nan') else text


def asset_document(asset, cutoff, fields=FIELDS):
    timestamp = str(asset.get('timestamp', ''))[:10]
    row = {} if timestamp and timestamp >= cutoff else asset
    return ' '.join(f'{label}={known(row.get(key))}' for label, key in fields)


def user_summary(counts, assets, cutoff, fields=FIELDS):
    pairs = sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))
    clauses = [f'past_buy_count={sum(counts.values())} distinct_assets={len(pairs)}']
    for isin, count in pairs:
        clauses.append(f'buy_count={count} {asset_document(assets.get(isin, {}), cutoff, fields)}')
    return ' '.join(clauses)


def _normalize(vector):
    norm = math.sqrt(sum(value * value for value in vector.values()))
    return {key: value / norm for key, value in vector.items() if value} if norm else {}


class TfidfVectorizer:
    def __init__(self):
        self.idf = {}

    def fit(self, documents):
        counts = {i: Counter(re.findall(r'\w+', text.casefold())) for i, text in documents.items()}
        df = Counter(term for terms in counts.values() for term in terms)
        n = len(documents)
        self.idf = {term: 1 + math.log((1 + n) / (1 + df[term])) for term in df}
        return self

    def transform(self, text):
        terms = Counter(re.findall(r'\w+', text.casefold()))
        return _normalize({term: count * self.idf[term]
                           for term, count in terms.items() if term in self.idf})

    def fit_transform(self, documents):
        self.fit(documents)
        return {i: self.transform(text) for i, text in documents.items()}


def cosine_scores(query, vectors):
    return {i: sum(query.get(term, 0.0) * value for term, value in vector.items())
            for i, vector in vectors.items()}


def top_ten(scores, eligible):
    ranking = sorted(eligible, key=lambda i: (-scores.get(i, 0.0), i))[:10]
    if len(ranking) != 10 or len(set(ranking)) != 10 or not set(ranking) <= set(eligible):
        raise ValueError('Expected ten unique eligible ISINs')
    return ranking


def recommend_with_summaries(bundle, args, summaries, method='template_tfidf'):
    _starter, assets, _history, _truth, contexts, _baseline, _events, _pop, manifest = bundle
    cutoff = args.cutoff
    eligible = sorted({i for context in contexts.values() for i in context['eligible_asset_ids']})
    documents = {i: asset_document(assets.get(i, {}), cutoff) for i in eligible}
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform(documents)
    predictions = {}
    for uid in manifest['users']:
        scores = cosine_scores(vectorizer.transform(summaries[uid]), vectors)
        predictions[uid] = {method: top_ten(scores, contexts[uid]['eligible_asset_ids'])}
    return predictions, len(eligible)


def recommend(bundle, args):
    _starter, assets, history, _truth, _contexts, _baseline, _events, _pop, manifest = bundle
    summaries = {uid: user_summary(history.get(uid, {}), assets, args.cutoff)
                 for uid in manifest['users']}
    predictions, asset_count = recommend_with_summaries(bundle, args, summaries)
    return predictions, summaries, asset_count


def main(argv=None):
    parser = arguments(__doc__)
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any((args.output_dir / p).exists() for p in ('metrics.json', 'run_manifest.json', 'predictions.csv')):
        raise ValueError('Output directory already contains results; use a fresh directory')
    bundle = cohort.select_sparse_bundle(args) if args.cohort == 'sparse' else data_adapter.load(args)
    predictions, summaries, asset_count = recommend(bundle, args)
    if args.export_summaries:
        with (args.output_dir / 'user_summaries.jsonl').open('w', encoding='utf-8') as stream:
            for uid, summary in summaries.items():
                stream.write(json.dumps({'user_id': uid, 'summary': summary}, ensure_ascii=False) + '\n')
    metadata = {
        'adapter': 'raw-count smoothed-IDF TF-IDF',
        'summary': 'deterministic template from pre-cutoff Buy counts and as-of asset metadata',
        'fields': [key for _label, key in FIELDS],
        'model_called': False,
        'asset_count': asset_count,
        'scoring': 'cosine(query_summary, asset_document) with ascending-ISIN tie-break',
    }
    data_adapter.save_results(args, bundle, predictions, [], 'template_tfidf', metadata)


if __name__ == '__main__':
    main()
