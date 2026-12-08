#!/usr/bin/env python3
"""
FAR-Trans, Encoder track (pilot): Template + TF-IDF  vs  LLM-profile + TF-IDF.

Research question
-----------------
For users with a short purchase history (history length below the median),
does an LLM-written profile of the user's pre-cutoff Buy history improve
nDCG@10 over a fixed template text built from the same fields?

What changes between the two methods: ONLY the user text.
What stays fixed: users, cutoff, eligible universe, asset texts, TF-IDF
vectorizer (fitted once on asset texts), similarity, tie-breaking, metric.

Pipeline
--------
 load_data -> get_pilot_users -> (template | LLM) user text -> TF-IDF cosine
 -> Top-10 -> evaluate_ndcg_at_10 -> comparison table

Usage
-----
 # 1) Plumbing check, no LLM needed (rule-based MOCK client; LLM row = "to be run"):
 python far_trans_pilot_template_vs_llm.py --data-dir /path/to/FAR-Trans

 # 2) Local model via transformers (Qwen3-1.7B, greedy decoding):
 python far_trans_pilot_template_vs_llm.py --data-dir /path/to/FAR-Trans --backend hf

 # 3) Local server (vLLM / Ollama / llama.cpp: any OpenAI-compatible endpoint):
 #    vllm serve Qwen/Qwen3-1.7B
 python far_trans_pilot_template_vs_llm.py --data-dir /path/to/FAR-Trans \
        --backend openai --base-url http://localhost:8000/v1 --model Qwen/Qwen3-1.7B

Dependencies: pandas, numpy, scikit-learn  (+ transformers/torch for --backend hf,
+ openai for --backend openai).
"""
from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Protocol, Set

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import ndcg_score
from sklearn.metrics.pairwise import cosine_similarity

# --------------------------------------------------------------------------
# Protocol constants (document these in the report)
# --------------------------------------------------------------------------
CUTOFF = "2021-06-01"          # history: timestamp < cutoff; truth: timestamp >= cutoff
K = 10                         # Top-K and nDCG@K
MAX_PROMPT_ROWS = 50           # cap on distinct assets shown to the LLM per user
INCLUDE_DATES_IN_LLM_PROMPT = True   # team protocol: purchase dates go to the LLM.
#   NOTE: the template text does NOT contain dates, so this is an information
#   asymmetry. Set to False for a strictly "same information" comparison.


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------

def _clean(v) -> Optional[str]:
    """Return a stripped string, or None for NaN / empty values."""
    if v is None or pd.isna(v):
        return None
    s = str(v).strip()
    return s or None


def _estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 characters per token) when the backend gives no usage."""
    return max(1, len(text) // 4)


# ==========================================================================
# STEP 1. Data loading
# ==========================================================================

def load_data(data_dir: str, cutoff: str = CUTOFF, eval_end: Optional[str] = None,
              drop_reconstructed: bool = True, expected_excluded: Optional[int] = None):
    """
    Read transactions.csv and asset_information.csv.

    Returns
    -------
    train  : Buy rows with timestamp <  cutoff (model input)
    test   : Buy rows with timestamp >= cutoff (evaluation truth only; if
             `eval_end` is given, also timestamp < eval_end. The lecture's
             teaching split uses 2021-06-01 .. 2021-07-01, end exclusive.)
    assets : one row per ISIN, indexed by ISIN, with the LATEST metadata record
             known BEFORE the cutoff (as-of join; no post-cutoff metadata leaks).
             The eligible universe = ISINs that have such a record.
    """
    data_dir = Path(data_dir)
    cutoff_ts = pd.Timestamp(cutoff)

    # --- transactions ---
    tx = pd.read_csv(data_dir / "transactions.csv")
    if drop_reconstructed:
        # The starter excludes "reconstructed initial positions" (its console line:
        # excluded_rows {"reconstructed_initial_position_rows": N}). ASSUMED rule here:
        # rows whose transactionID is missing or <= 0. VERIFY: the number dropped must equal
        # the starter's N (pass it via --expected-excluded); otherwise check starter.py.
        tid = pd.to_numeric(tx["transactionID"], errors="coerce")
        recon = ~(tid > 0)
        n_recon = int(recon.sum())
        tx = tx[~recon].copy()
        msg = f"[load_data] excluded {n_recon} rows with missing/non-positive transactionID (assumed reconstructed initial positions)"
        if expected_excluded is not None:
            msg += (" -> MATCHES the starter's count" if n_recon == expected_excluded
                    else f" -> DOES NOT MATCH the starter's {expected_excluded}: the rule is probably wrong")
        print(msg)
    tx["timestamp"] = pd.to_datetime(tx["timestamp"], errors="coerce")
    tx["transactionType"] = tx["transactionType"].astype(str).str.strip()
    tx = tx[(tx["transactionType"] == "Buy") & tx["timestamp"].notna()].copy()

    # --- asset metadata (several records per ISIN: 'timestamp' = update date) ---
    ai = pd.read_csv(data_dir / "asset_information.csv")
    ai["timestamp"] = pd.to_datetime(ai["timestamp"], errors="coerce")
    ai = ai.rename(columns={"timestamp": "asset_timestamp", "marketID": "asset_marketID"})
    assets = (
        ai[ai["asset_timestamp"] < cutoff_ts]
        .sort_values(["ISIN", "asset_timestamp"])
        .drop_duplicates("ISIN", keep="last")
        .set_index("ISIN")
    )

    # --- time split ---
    train = tx[tx["timestamp"] < cutoff_ts].copy()
    test = tx[tx["timestamp"] >= cutoff_ts].copy()
    if eval_end:
        test = test[test["timestamp"] < pd.Timestamp(eval_end)].copy()

    # Train rows whose asset has no pre-cutoff metadata cannot be described -> drop
    n_before = len(train)
    train = train[train["ISIN"].isin(assets.index)].copy()
    print(f"[load_data] Buy rows: train={len(train)} (dropped {n_before - len(train)} "
          f"without pre-cutoff metadata), test={len(test)}; "
          f"eligible assets={len(assets)}; cutoff={cutoff}"
          + (f"; eval_end={eval_end}" if eval_end else ""))
    return train, test, assets


def build_test_truth(test: pd.DataFrame, universe: pd.Index,
                     train: Optional[pd.DataFrame] = None,
                     exclude_seen: bool = False) -> Dict[str, Set[str]]:
    """
    user -> set of ISINs bought in the evaluation window, restricted to the
    eligible universe. If exclude_seen=True, assets the user already bought
    in train are removed from the truth (use together with exclude_seen in ranking).
    """
    t = test[test["ISIN"].isin(universe)]
    truth = {u: set(g["ISIN"]) for u, g in t.groupby("customerID")}
    if exclude_seen and train is not None:
        seen = {u: set(g["ISIN"]) for u, g in train.groupby("customerID")}
        truth = {u: s - seen.get(u, set()) for u, s in truth.items()}
        truth = {u: s for u, s in truth.items() if s}
    return truth


# ==========================================================================
# STEP 2. Pilot users
# ==========================================================================

def get_pilot_users(train: pd.DataFrame, n: int = 100, seed: int = 42,
                    selection: str = "shortest") -> List[str]:
    """
    History length = number of DISTINCT ISINs bought before the cutoff.
    Returns up to `n` customerIDs with history length strictly below the median
    (computed over users with >= 1 train purchase).

    selection="shortest": the n shortest histories (ties broken by a seeded
                          random order, so the choice is reproducible);
    selection="random"  : a seeded random sample of below-median users.
    Selection uses PAST activity only (never future hits).
    """
    hist_len = train.groupby("customerID")["ISIN"].nunique()
    median = float(hist_len.median())
    below = hist_len[hist_len < median]
    if below.empty:  # e.g. median equals the minimum
        print(f"[pilot] WARNING: no user strictly below median={median}; using <= median.")
        below = hist_len[hist_len <= median]

    below = below.sample(frac=1.0, random_state=seed)         # seeded shuffle
    if selection == "shortest":
        below = below.sort_values(kind="stable")               # stable => ties keep shuffle order
    elif selection != "random":
        raise ValueError("selection must be 'shortest' or 'random'")

    pilot = below.index[:n].tolist()
    print(f"[pilot] users with train history={len(hist_len)}, median history length={median}, "
          f"below-median users={len(below)}, pilot size={len(pilot)} "
          f"(history lengths {int(hist_len[pilot].min())}..{int(hist_len[pilot].max())})")
    return pilot


def _ids_from_json(obj, col: str) -> List[str]:
    """Find a list of customer IDs inside an arbitrary JSON structure."""
    if isinstance(obj, list):
        if all(isinstance(x, (str, int)) for x in obj):
            return [str(x) for x in obj]
        if all(isinstance(x, dict) and col in x for x in obj):
            return [str(x[col]) for x in obj]
    if isinstance(obj, dict):
        for key in (col, "users", "user_ids", "customer_ids", "customerIDs", "selected_users"):
            if key in obj:
                try:
                    return _ids_from_json(obj[key], col)
                except ValueError:
                    pass
        for v in obj.values():                       # last resort: look one level down
            try:
                return _ids_from_json(v, col)
            except ValueError:
                continue
    raise ValueError("could not find a list of customer IDs in this JSON; use --users-col or a CSV/TXT file")


def load_users_file(path: str, train: pd.DataFrame, col: Optional[str] = None) -> List[str]:
    """
    Load the course's deterministic user sample (the 100 users used by the starter)
    instead of selecting a pilot ourselves.
    Accepts .csv (column `customerID` or --users-col, else the first column),
    .json (list of IDs / list of records / dict containing such a list) or .txt (one ID per line).
    Order is preserved, duplicates dropped. Users are NOT removed if they lack train
    history (the homework says not to remove difficult users); a warning is printed.
    """
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(p, dtype=str)
        c = col or ("customerID" if "customerID" in df.columns else df.columns[0])
        ids = df[c].dropna().astype(str).tolist()
    elif suffix == ".json":
        with open(p, encoding="utf-8") as f:
            ids = _ids_from_json(json.load(f), col or "customerID")
    else:
        ids = [line.strip() for line in open(p, encoding="utf-8") if line.strip()]
    ids = list(dict.fromkeys(ids))
    have = set(train["customerID"].astype(str))
    missing = [u for u in ids if u not in have]
    print(f"[users-file] {len(ids)} unique users from {p.name}; "
          f"{len(ids) - len(missing)} have pre-cutoff Buy history, {len(missing)} do not")
    if missing:
        print("[users-file] WARNING: users without history get an empty profile (kept in evaluation).")
    return ids


# ==========================================================================
# Shared asset space (used by BOTH methods -> only the user text differs)
# ==========================================================================

def _asset_sentence(name: Optional[str], category: Optional[str], sector: Optional[str]) -> str:
    parts = []
    if category:
        parts.append(f"category: {category}")
    if sector:
        parts.append(f"sector: {sector}")
    attrs = f" ({', '.join(parts)})" if parts else ""
    return f"{name or 'unknown asset'}{attrs}"


def build_asset_documents(asset_info: pd.DataFrame) -> pd.Series:
    """One text per eligible asset, same fields as the template profile."""
    docs = {
        isin: _asset_sentence(_clean(r.get("assetName")), _clean(r.get("assetCategory")),
                              _clean(r.get("sector")))
        for isin, r in asset_info.iterrows()
    }
    return pd.Series(docs)


def fit_asset_space(asset_info: pd.DataFrame):
    """Fit TF-IDF on asset documents only; return (vectorizer, asset_matrix, asset_isins)."""
    docs = build_asset_documents(asset_info)
    vec = TfidfVectorizer(lowercase=True, sublinear_tf=True)
    mat = vec.fit_transform(docs.values)
    return vec, mat, docs.index.to_numpy()


def rank_top_k(user_texts: Dict[str, str], vectorizer: TfidfVectorizer, asset_matrix,
               asset_isins: np.ndarray, k: int = K,
               exclude: Optional[Dict[str, Set[str]]] = None) -> Dict[str, List[str]]:
    """
    Cosine similarity between user texts and asset documents -> Top-k unique ISINs.
    Ties (many zero similarities for short texts) are broken deterministically by
    ISIN, so results do not depend on row order.
    """
    users = list(user_texts)
    U = vectorizer.transform([user_texts[u] for u in users])
    sims = cosine_similarity(U, asset_matrix)
    recs: Dict[str, List[str]] = {}
    for i, u in enumerate(users):
        s = sims[i].copy()
        if exclude and u in exclude and exclude[u]:
            s[np.isin(asset_isins, list(exclude[u]))] = -np.inf
        order = np.lexsort((asset_isins, -s))       # primary: -score, secondary: ISIN
        recs[u] = asset_isins[order[:k]].tolist()
    return recs


# ==========================================================================
# STEP 3. Template + TF-IDF baseline
# ==========================================================================

def build_template_profile(user_history: pd.DataFrame, asset_info: pd.DataFrame) -> str:
    """
    One user's text. For every Buy in train:
        "User bought [assetName] (category: [assetCategory], sector: [sector])."
    Repeated purchases produce repeated sentences (frequency is kept implicitly).
    Missing attributes (e.g. sector for bonds) are omitted, not invented.
    """
    sentences = []
    for isin in user_history.sort_values("timestamp")["ISIN"]:
        if isin not in asset_info.index:
            continue
        a = asset_info.loc[isin]
        sentences.append(
            "User bought "
            + _asset_sentence(_clean(a.get("assetName")), _clean(a.get("assetCategory")),
                              _clean(a.get("sector")))
            + "."
        )
    return " ".join(sentences)


def run_template_baseline(users: List[str], train_by_user: Dict[str, pd.DataFrame],
                          asset_info: pd.DataFrame, vectorizer, asset_matrix, asset_isins,
                          exclude=None):
    """Template profile for each user -> TF-IDF cosine -> Top-10."""
    texts = {u: build_template_profile(train_by_user[u], asset_info) for u in users}
    return rank_top_k(texts, vectorizer, asset_matrix, asset_isins, exclude=exclude), texts


# ==========================================================================
# STEP 4. LLM profile (zero-shot)
# ==========================================================================

LLM_PROMPT = """Summarize the observed investment patterns of this user.
Use only the supplied past purchases and asset attributes.
Cite supporting asset IDs (use the ISIN values exactly as given).
Do not infer unknown risk tolerance or future returns.
Output: JSON with keys "observed_patterns" (list of short factual sentences),
"supporting_assets" (list of ISINs from the input), "unknowns" (list of strings).
Return only the JSON, nothing else.

<purchases>
{purchases_json}
</purchases>"""


@dataclass
class Generation:
    text: str
    prompt_tokens: Optional[int] = None       # None -> estimated from characters
    completion_tokens: Optional[int] = None


class LLMClient(Protocol):
    name: str
    is_mock: bool

    def generate(self, prompt: str) -> Generation: ...


class MockLLMClient:
    """
    Rule-based stand-in so the whole pipeline runs without a model.
    It just counts categories/sectors in the prompt. NOT an LLM:
    its nDCG must never be reported as an LLM result.
    """
    name = "mock-rule-based"
    is_mock = True

    def generate(self, prompt: str) -> Generation:
        m = re.search(r"<purchases>\s*(.*?)\s*</purchases>", prompt, flags=re.S)
        rows = json.loads(m.group(1)) if m else []
        cat, sec = Counter(), Counter()
        for r in rows:
            n = int(r.get("n_buys", 1))
            if r.get("assetCategory"):
                cat[r["assetCategory"]] += n
            if r.get("sector"):
                sec[r["sector"]] += n
        patterns = [f"{n} recorded buys in category {c}" for c, n in cat.most_common(3)]
        patterns += [f"{n} recorded buys in sector {s}" for s, n in sec.most_common(3)]
        out = {"observed_patterns": patterns,
               "supporting_assets": [r["ISIN"] for r in rows][:10],
               "unknowns": ["investment goals", "reasons for trading", "risk tolerance"]}
        return Generation(json.dumps(out), None, None)


class HFLocalClient:
    """Local model through transformers (greedy decoding, thinking disabled for Qwen3)."""
    is_mock = False

    def __init__(self, model_name: str = "Qwen/Qwen3-1.7B", max_new_tokens: int = 400):
        from transformers import AutoModelForCausalLM, AutoTokenizer  # lazy import
        self.name = model_name
        self.max_new_tokens = max_new_tokens
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype="auto", device_map="auto")

    def generate(self, prompt: str) -> Generation:
        messages = [{"role": "user", "content": prompt}]
        try:  # Qwen3 chat template supports enable_thinking
            text = self.tok.apply_chat_template(messages, tokenize=False,
                                                add_generation_prompt=True,
                                                enable_thinking=False)
        except TypeError:
            text = self.tok.apply_chat_template(messages, tokenize=False,
                                                add_generation_prompt=True)
        inputs = self.tok(text, return_tensors="pt").to(self.model.device)
        out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                  do_sample=False)           # deterministic
        gen = out[0, inputs["input_ids"].shape[1]:]
        return Generation(self.tok.decode(gen, skip_special_tokens=True),
                          int(inputs["input_ids"].shape[1]), int(gen.shape[0]))


class OpenAICompatClient:
    """Any OpenAI-compatible endpoint: vLLM, Ollama, llama.cpp server, hosted APIs."""
    is_mock = False

    def __init__(self, model: str, base_url: str = "http://localhost:8000/v1",
                 api_key: str = "EMPTY", max_tokens: int = 400):
        from openai import OpenAI  # lazy import
        self.name = model
        self.model = model
        self.max_tokens = max_tokens
        self.client = OpenAI(base_url=base_url, api_key=api_key)

    def generate(self, prompt: str) -> Generation:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0, max_tokens=self.max_tokens,
            # vLLM + Qwen3: switch off the thinking mode (ignored by other servers)
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        u = getattr(resp, "usage", None)
        return Generation(resp.choices[0].message.content or "",
                          getattr(u, "prompt_tokens", None),
                          getattr(u, "completion_tokens", None))


def _history_rows_for_prompt(user_history: pd.DataFrame, asset_info: pd.DataFrame,
                             max_rows: int = MAX_PROMPT_ROWS) -> List[dict]:
    """One row per distinct asset: ISIN, name, category, sector, n_buys (+ last_buy)."""
    rows = []
    for isin, g in user_history.groupby("ISIN"):
        if isin not in asset_info.index:
            continue
        a = asset_info.loc[isin]
        row = {"ISIN": isin,
               "assetName": _clean(a.get("assetName")),
               "assetCategory": _clean(a.get("assetCategory")),
               "sector": _clean(a.get("sector")),
               "n_buys": int(len(g))}
        if INCLUDE_DATES_IN_LLM_PROMPT:
            row["last_buy"] = g["timestamp"].max().strftime("%Y-%m-%d")
        rows.append(row)
    rows.sort(key=lambda r: (-r["n_buys"], r.get("last_buy", ""), r["ISIN"]))
    return rows[:max_rows]


def parse_llm_json(raw: str) -> Optional[dict]:
    """Extract the first JSON object from the model output (tolerates <think> and ``` fences)."""
    txt = re.sub(r"<think>.*?</think>", "", raw, flags=re.S)
    m = re.search(r"\{.*\}", txt, flags=re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def _as_list(x) -> List[str]:
    if x is None:
        return []
    if isinstance(x, str):
        return [x]
    return [str(i) for i in x]


def build_llm_profile(user_history: pd.DataFrame, asset_info: pd.DataFrame,
                      client: LLMClient, use_unknowns_in_text: bool = False) -> dict:
    """
    Zero-shot LLM profile for ONE user from the same train history.

    Text used downstream by TF-IDF = observed_patterns only. `unknowns` is
    excluded by default: it lists things that are NOT known (risk tolerance...)
    and would add noise words to the similarity.
    If the output is unparseable or empty, the user falls back to the template
    text and the failure is recorded (fallback=True).
    """
    rows = _history_rows_for_prompt(user_history, asset_info)
    prompt = LLM_PROMPT.replace("{purchases_json}", json.dumps(rows, ensure_ascii=False, indent=1))
    gen = client.generate(prompt)

    parsed = parse_llm_json(gen.text)
    patterns = _as_list(parsed.get("observed_patterns")) if parsed else []
    cited = _as_list(parsed.get("supporting_assets")) if parsed else []
    unknowns = _as_list(parsed.get("unknowns")) if parsed else []

    shown = {r["ISIN"] for r in rows}
    invalid_ids = [i for i in cited if i not in shown]       # hallucinated / not in input

    text = " ".join(patterns + (unknowns if use_unknowns_in_text else [])).strip()
    fallback = not text
    if fallback:
        text = build_template_profile(user_history, asset_info)

    return {
        "text": text, "raw": gen.text, "parsed_ok": parsed is not None, "fallback": fallback,
        "cited_ids": cited, "invalid_ids": invalid_ids,
        "prompt_tokens": gen.prompt_tokens if gen.prompt_tokens is not None else _estimate_tokens(prompt),
        "completion_tokens": gen.completion_tokens if gen.completion_tokens is not None else _estimate_tokens(gen.text),
        "tokens_estimated": gen.prompt_tokens is None,
    }


def run_llm_encoder(users: List[str], train_by_user: Dict[str, pd.DataFrame],
                    asset_info: pd.DataFrame, client: LLMClient, vectorizer, asset_matrix,
                    asset_isins, exclude=None):
    """LLM profile for each user -> TF-IDF cosine -> Top-10 (+ per-user diagnostics)."""
    profiles = {}
    for i, u in enumerate(users, 1):
        profiles[u] = build_llm_profile(train_by_user[u], asset_info, client)
        if i % 10 == 0 or i == len(users):
            print(f"[llm] profiles {i}/{len(users)}")
    texts = {u: p["text"] for u, p in profiles.items()}
    return rank_top_k(texts, vectorizer, asset_matrix, asset_isins, exclude=exclude), profiles


# ==========================================================================
# STEP 5. Evaluation
# ==========================================================================

def per_user_ndcg_at_10(recommendations: Dict[str, List[str]],
                        test_truth: Dict[str, Set[str]]) -> Dict[str, float]:
    """
    nDCG@10 per user with sklearn.metrics.ndcg_score on the final Top-10.
    Label space = recommended ISINs U truth ISINs (all other assets have gain 0
    and score 0, so they cannot change nDCG@10). y_score = 10..1 by rank.
    Users with EMPTY truth are skipped: nDCG is undefined for them.
    """
    out: Dict[str, float] = {}
    for u, recs in recommendations.items():
        truth = test_truth.get(u, set())
        if not truth:
            continue
        assert len(recs) == len(set(recs)) == K, f"user {u}: need {K} unique IDs"
        labels = list(dict.fromkeys(list(recs) + sorted(truth)))
        pos = {l: i for i, l in enumerate(labels)}
        y_true = np.zeros((1, len(labels)))
        y_score = np.zeros((1, len(labels)))
        for l in truth:
            y_true[0, pos[l]] = 1.0
        for rank, item in enumerate(recs):
            y_score[0, pos[item]] = len(recs) - rank
        out[u] = float(ndcg_score(y_true, y_score, k=K))
    return out


def evaluate_ndcg_at_10(recommendations: Dict[str, List[str]],
                        test_truth: Dict[str, Set[str]]) -> float:
    """Mean nDCG@10 over pilot users that have >= 1 future purchase (NaN if none)."""
    scores = per_user_ndcg_at_10(recommendations, test_truth)
    return float(np.mean(list(scores.values()))) if scores else float("nan")


def mean_ndcg_all_users(per_user: Dict[str, float], users: List[str]) -> float:
    """Course primary metric: average over ALL selected users; empty truth counts as 0."""
    return float(np.mean([per_user.get(u, 0.0) for u in users])) if users else float("nan")


def paired_bootstrap_ci(a: Dict[str, float], b: Dict[str, float],
                        n_boot: int = 10000, seed: int = 0):
    """Mean(a-b) over common users + 95% paired bootstrap CI."""
    common = sorted(set(a) & set(b))
    if len(common) < 2:
        return float("nan"), (float("nan"), float("nan")), len(common)
    d = np.array([a[u] - b[u] for u in common])
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    return float(d.mean()), tuple(np.percentile(means, [2.5, 97.5])), len(common)


# ==========================================================================
# STEP 6. Comparison
# ==========================================================================

def make_client(args) -> LLMClient:
    if args.backend == "mock":
        return MockLLMClient()
    if args.backend == "hf":
        return HFLocalClient(args.model, args.max_new_tokens)
    if args.backend == "openai":
        return OpenAICompatClient(args.model, args.base_url, args.api_key, args.max_new_tokens)
    raise ValueError(args.backend)


TABLE_COLUMNS = ["Method", "Users", "Users with future purchases", "nDCG@10: all users",
                 "nDCG@10: nonempty truth", "Runtime", "Failed cases"]


def _fmt4(v) -> str:
    """Four decimals for numbers; anything else (e.g. 'to be run') is kept as text."""
    try:
        return f"{float(v):.4f}"
    except (TypeError, ValueError):
        return str(v)


def load_baseline_rows(path: str) -> List[List[str]]:
    """
    Rows for the four provided baselines, READ from the starter's results (never recomputed here).
    CSV with exactly the columns of TABLE_COLUMNS; nDCG columns are re-printed with 4 decimals.
    """
    df = pd.read_csv(path, dtype=str)
    missing = [c for c in TABLE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}; expected {TABLE_COLUMNS}")
    rows = []
    for _, r in df[TABLE_COLUMNS].iterrows():
        row = [str(r[c]) for c in TABLE_COLUMNS]
        row[3], row[4] = _fmt4(row[3]), _fmt4(row[4])
        rows.append(row)
    return rows


def print_results_table(rows: List[List[str]], out_dir: Path) -> None:
    """Print the table in the homework format and save it as .md and .csv."""
    w = [max(len(str(x)) for x in [TABLE_COLUMNS[i]] + [r[i] for r in rows]) for i in range(len(TABLE_COLUMNS))]
    line = lambda cells: "| " + " | ".join(str(c).ljust(w[i]) for i, c in enumerate(cells)) + " |"
    md = [line(TABLE_COLUMNS), "|" + "|".join("-" * (x + 2) for x in w) + "|"] + [line(r) for r in rows]
    print("\n" + "\n".join(md))
    (out_dir / "results_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    pd.DataFrame(rows, columns=TABLE_COLUMNS).to_csv(out_dir / "results_table.csv", index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, help="folder with transactions.csv and asset_information.csv")
    ap.add_argument("--cutoff", default=CUTOFF)
    ap.add_argument("--eval-end", default=None, help="optional exclusive end of eval window, e.g. 2021-07-01")
    ap.add_argument("--pilot-size", type=int, default=100)
    ap.add_argument("--selection", choices=["shortest", "random"], default="shortest")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--users-file", default=None,
                    help="CSV/JSON/TXT with the course's 100 users (overrides get_pilot_users)")
    ap.add_argument("--baseline-rows", default=None,
                    help="CSV with the starter's four baseline rows (columns = homework table); "
                         "they are printed above my methods")
    ap.add_argument("--keep-reconstructed", action="store_true",
                    help="do NOT drop rows with non-positive transactionID (not the starter's behaviour)")
    ap.add_argument("--expected-excluded", type=int, default=None,
                    help="the starter's excluded_rows count (e.g. 38019) to check the filter against")
    ap.add_argument("--users-col", default=None, help="column / key holding customerID in --users-file")
    ap.add_argument("--exclude-seen", action="store_true",
                    help="do not recommend assets already bought in train (and drop them from truth)")
    ap.add_argument("--backend", choices=["mock", "hf", "openai"], default="mock")
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--max-new-tokens", type=int, default=400)
    ap.add_argument("--price-in", type=float, default=0.0, help="USD per 1M input tokens (0 for local)")
    ap.add_argument("--price-out", type=float, default=0.0, help="USD per 1M output tokens (0 for local)")
    ap.add_argument("--out-dir", default="far_trans_out")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- Steps 1-2: data and pilot ----
    train, test, assets = load_data(args.data_dir, args.cutoff, args.eval_end,
                                    not args.keep_reconstructed, args.expected_excluded)
    if args.users_file:
        pilot = load_users_file(args.users_file, train, args.users_col)
    else:
        pilot = get_pilot_users(train, args.pilot_size, args.seed, args.selection)
    train_by_user = {u: g for u, g in train[train["customerID"].isin(pilot)].groupby("customerID")}
    for u in pilot:                                   # keep users without history (empty profile)
        train_by_user.setdefault(u, train.iloc[0:0])

    exclude = None
    if args.exclude_seen:
        exclude = {u: set(g["ISIN"]) for u, g in train_by_user.items()}
    truth_all = build_test_truth(test, assets.index, train, args.exclude_seen)
    truth = {u: truth_all[u] for u in pilot if u in truth_all}
    print(f"[eval] pilot users with >=1 future purchase in the eligible universe: "
          f"{len(truth)}/{len(pilot)}  (the rest are skipped: nDCG undefined)")

    # ---- shared asset space ----
    t0 = time.perf_counter()
    vec, asset_matrix, asset_isins = fit_asset_space(assets)
    fit_time = time.perf_counter() - t0

    # ---- Template + TF-IDF ----
    t0 = time.perf_counter()
    recs_t, texts_t = run_template_baseline(pilot, train_by_user, assets, vec, asset_matrix,
                                            asset_isins, exclude)
    rt_template = time.perf_counter() - t0
    scores_t = per_user_ndcg_at_10(recs_t, truth)

    # ---- LLM profile + TF-IDF ----
    client = make_client(args)
    t0 = time.perf_counter()
    recs_l, profiles = run_llm_encoder(pilot, train_by_user, assets, client, vec, asset_matrix,
                                       asset_isins, exclude)
    rt_llm = time.perf_counter() - t0
    scores_l = per_user_ndcg_at_10(recs_l, truth)

    tok_in = sum(p["prompt_tokens"] for p in profiles.values())
    tok_out = sum(p["completion_tokens"] for p in profiles.values())
    est = any(p["tokens_estimated"] for p in profiles.values())
    usd = tok_in / 1e6 * args.price_in + tok_out / 1e6 * args.price_out
    n_fallback = sum(p["fallback"] for p in profiles.values())
    n_parse_fail = sum(not p["parsed_ok"] for p in profiles.values())
    n_invalid = sum(bool(p["invalid_ids"]) for p in profiles.values())

    m_t, m_l = evaluate_ndcg_at_10(recs_t, truth), evaluate_ndcg_at_10(recs_l, truth)      # non-empty truth only
    a_t, a_l = mean_ndcg_all_users(scores_t, pilot), mean_ndcg_all_users(scores_l, pilot)  # all users, empty = 0
    llm_all = "to be run (mock)" if client.is_mock else f"{a_l:.4f}"
    llm_ne = "to be run (mock)" if client.is_mock else f"{m_l:.4f}"
    llm_cost = f"{'~' if est else ''}{tok_in + tok_out} tok, ${usd:.4f}"

    # ---- results table (homework format; 4 decimals) ----
    n_u, n_f = str(len(pilot)), str(len(scores_t))
    mine = [
        ["Template + TF-IDF (mine)", n_u, n_f, _fmt4(a_t), _fmt4(m_t), f"{rt_template:.2f} s", "0"],
        [f"LLM profile + TF-IDF (mine, {client.name})", n_u, n_f,
         "to be run (mock)" if client.is_mock else _fmt4(a_l),
         "to be run (mock)" if client.is_mock else _fmt4(m_l),
         f"{rt_llm:.2f} s", str(n_fallback)],
    ]
    base = load_baseline_rows(args.baseline_rows) if args.baseline_rows else []
    if not base:
        print("[table] NOTE: the four provided baselines are not in this table. Take them from the "
              "starter's output (python starter.py run ...) and pass them with --baseline-rows.")
    print_results_table(base + mine, out_dir)
    print(f"LLM tokens: {llm_cost}")
    print("Runtime of my rows = my profile construction + ranking only (TF-IDF fit shared, not included). "
          "Failed cases for the LLM row = outputs that were unparseable/empty and fell back to the template text.")
    print(f"\nPilot={len(pilot)}, evaluated users (truth non-empty)={len(scores_t)}; "
          f"shared TF-IDF fit on {len(asset_isins)} assets: {fit_time:.2f}s (not in runtime above)")
    print(f"LLM diagnostics: parse failures={n_parse_fail}, template fallbacks={n_fallback}, "
          f"users citing IDs not in input={n_invalid}")
    if client.is_mock:
        print("NOTE: --backend mock is a rule-based stub for plumbing checks. "
              "LLM nDCG@10 is 'to be run' with --backend hf/openai.")
    else:
        d, (lo, hi), n = paired_bootstrap_ci(scores_l, scores_t)
        print(f"Paired difference LLM - Template: {d:+.4f}, 95% bootstrap CI "
              f"[{lo:+.4f}, {hi:+.4f}] on {n} users")

    # ---- save everything needed to reproduce / audit ----
    for name, recs in (("template", recs_t), ("llm", recs_l)):
        pd.DataFrame([(u, r + 1, isin) for u, lst in recs.items() for r, isin in enumerate(lst)],
                     columns=["customerID", "rank", "ISIN"]).to_csv(
            out_dir / f"recommendations_{name}.csv", index=False)
    with open(out_dir / "llm_profiles.jsonl", "w", encoding="utf-8") as f:
        for u, p in profiles.items():
            f.write(json.dumps({"customerID": u, **p}, ensure_ascii=False) + "\n")
    report = {
        "settings": {**vars(args), "k": K, "include_dates_in_llm_prompt": INCLUDE_DATES_IN_LLM_PROMPT,
                     "llm_client": client.name, "llm_is_mock": client.is_mock},
        "pilot_size": len(pilot), "n_evaluated": len(scores_t),
        "ndcg10_template": m_t, "ndcg10_llm": None if client.is_mock else m_l,
        "ndcg10_all_users_template": a_t, "ndcg10_all_users_llm": None if client.is_mock else a_l,
        "runtime_s": {"template": rt_template, "llm": rt_llm, "tfidf_fit": fit_time},
        "tokens": {"prompt": tok_in, "completion": tok_out, "estimated": est, "usd": usd},
        "llm_failures": {"parse": n_parse_fail, "fallback": n_fallback, "invalid_ids": n_invalid},
    }
    with open(out_dir / "report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=float)
    print(f"Saved outputs to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
