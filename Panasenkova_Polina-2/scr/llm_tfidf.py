"""Ollama-written investor summaries scored by the shared TF-IDF recommender."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import urllib.request

import cohort
import data_adapter
import template_tfidf


DEFAULT_MODEL = 'qwen3:1.7b'
DEFAULT_ENDPOINT = 'http://127.0.0.1:11434'
MAX_WORDS = 60

INSTRUCTION = (
    'Write a factual English summary of this investor\'s past Buy transactions. '
    'Use only the supplied facts: no outside knowledge, no future transactions, '
    'no inferred preferences, risk, returns or suitability. Keep every purchase '
    'count. Do not mention identifiers. At most 60 words. Return only the summary.'
)


def arguments(description):
    parser = template_tfidf.arguments(description)
    for action in parser._actions:
        if '--model' in action.option_strings:
            action.default = DEFAULT_MODEL
            action.help = 'Ollama model name'
        if '--on-invalid' in action.option_strings:
            action.default = 'fallback'
            action.help = 'Use deterministic template text for an invalid LLM response'
    parser.add_argument('--endpoint', default=DEFAULT_ENDPOINT, help='Ollama base URL')
    parser.add_argument('--timeout', type=int, default=120, help='HTTP timeout in seconds')
    return parser


def factual_input(counts, assets, cutoff):
    pairs = sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))
    lines = [f'As-of cutoff {cutoff}. Valid pre-cutoff Buy transactions, repeat counts retained:']
    for isin, count in pairs:
        lines.append(f'- buy_count={count}; {template_tfidf.asset_document(assets.get(isin, {}), cutoff)}')
    return '\n'.join(lines)


def build_prompt(facts):
    return INSTRUCTION + '\n\nFacts:\n' + facts


def generation_settings(args):
    return {'endpoint': args.endpoint.rstrip('/'), 'think': False,
            'stream': False, 'temperature': 0}


def cache_key(model, prompt, facts, settings):
    descriptor = {'model': model, 'prompt': prompt, 'factual_input': facts, 'settings': settings}
    return hashlib.sha256(json.dumps(descriptor, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()


def ollama_chat(prompt, model, settings, timeout):
    payload = {'model': model,
               'messages': [{'role': 'user', 'content': prompt}],
               'stream': settings['stream'],
               'think': settings['think'],
               'options': {'temperature': settings['temperature']}}
    request = urllib.request.Request(
        settings['endpoint'] + '/api/chat',
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json'}, method='POST')
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = json.loads(response.read().decode('utf-8'))
    return body['message']['content'], body


def response_stats(body):
    names = ('model', 'done', 'done_reason', 'prompt_eval_count', 'eval_count',
             'total_duration', 'load_duration', 'prompt_eval_duration', 'eval_duration')
    return {name: body[name] for name in names if name in body}


def generate_summary(facts, args, settings, cache_dir, log_path, fallback_text):
    prompt = build_prompt(facts)
    key = cache_key(args.model, prompt, facts, settings)
    target = cache_dir / (key + '.json')
    descriptor = {'model': args.model, 'prompt': prompt, 'factual_input': facts,
                  'settings': settings, 'cache_key': key}
    error = None
    words = 0
    if target.exists():
        cached = json.loads(target.read_text(encoding='utf-8'))
        summary = cached['summary']
        hit = True
    else:
        hit = False
        summary = None
        try:
            text, body = ollama_chat(prompt, args.model, settings, args.timeout)
            summary = text.strip()
            words = len(summary.split())
            if not summary:
                raise ValueError('Empty LLM summary')
            if words > MAX_WORDS:
                raise ValueError(f'Summary exceeds {MAX_WORDS} words: {words}')
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
            summary = None
        if error is None:
            result = {'summary': summary, 'word_count': words, 'provider': 'ollama',
                      'response': response_stats(body), 'cache_key': key}
            target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n',
                              encoding='utf-8')
    with log_path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(dict(descriptor, summary=summary, cache_hit=hit,
                                     error=error), ensure_ascii=False) + '\n')
    if error is not None:
        failure = {'model': args.model, 'cache_key': key, 'error': error,
                   'fallback': args.on_invalid == 'fallback'}
        with (cache_dir.parent / 'generation_failures.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(failure, ensure_ascii=False) + '\n')
        if args.on_invalid == 'error':
            raise ValueError(error)
        summary = fallback_text
    return summary, {'cache_hit': hit, 'error': error,
                     'word_count': len(summary.split()), 'cache_key': key}


def generate_summaries(bundle, args, template_summaries):
    _starter, assets, history, _truth, _contexts, _baseline, _events, _pop, manifest = bundle
    cache_dir = args.output_dir / 'generation_cache'
    cache_dir.mkdir(exist_ok=True)
    log_path = args.output_dir / 'generations.jsonl'
    settings = generation_settings(args)
    summaries, info = {}, {}
    for uid in manifest['users']:
        facts = factual_input(history.get(uid, {}), assets, args.cutoff)
        summary, meta = generate_summary(facts, args, settings, cache_dir, log_path,
                                         template_summaries[uid])
        summaries[uid] = summary
        info[uid] = dict(meta, factual_input=facts)
    return summaries, info


def main(argv=None):
    parser = arguments(__doc__)
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any((args.output_dir / p).exists() for p in ('metrics.json', 'run_manifest.json', 'predictions.csv')):
        raise ValueError('Output directory already contains results; use a fresh directory')
    bundle = cohort.select_sparse_bundle(args) if args.cohort == 'sparse' else data_adapter.load(args)
    template_predictions, template_summaries, asset_count = template_tfidf.recommend(bundle, args)
    summaries, info = generate_summaries(bundle, args, template_summaries)
    llm_predictions, _asset_count = template_tfidf.recommend_with_summaries(
        bundle, args, summaries, 'llm_tfidf')
    predictions = {uid: dict(template_predictions[uid], **llm_predictions[uid])
                   for uid in bundle[8]['users']}
    with (args.output_dir / 'llm_summaries.jsonl').open('w', encoding='utf-8') as stream:
        for uid, summary in summaries.items():
            stream.write(json.dumps(dict({'user_id': uid, 'summary': summary}, **info[uid]),
                                    ensure_ascii=False) + '\n')
    failures = [{'user_id': uid, 'error': meta['error']}
                for uid, meta in info.items() if meta['error']]
    metadata = {
        'adapter': 'shared raw-count smoothed-IDF TF-IDF from template_tfidf.py',
        'model': args.model,
        'endpoint': args.endpoint.rstrip('/'),
        'generation_settings': generation_settings(args),
        'max_words': MAX_WORDS,
        'cache_hits': sum(1 for meta in info.values() if meta['cache_hit']),
        'new_calls': sum(1 for meta in info.values() if not meta['cache_hit']),
        'invalid_count': len(failures),
        'on_invalid': args.on_invalid,
        'asset_count': asset_count,
        'four_baselines_and_template_retained': True,
    }
    data_adapter.save_results(args, bundle, predictions, failures, 'llm_tfidf', metadata)


if __name__ == '__main__':
    main()
