# Learning from one to three purchases

Investor profiles for top-ten asset recommendation

Valerii Bobrov   ·   Polina Panasenkova   ·   Dinh Thi Hong Anh

HSE University · LLM4Rec final project · December 2026

## Abstract

Can a language model turn one to three past purchases into a better top-ten ranking? On the June 2021 FAR-Trans development cohort, a Qwen3 profile and a fixed template saw the same transaction facts. Across 5,943 investors, the mean nDCG@10 difference was +0.000154 (paired 95% interval −0.000436 to +0.000782). Removing asset names lowered both scores. We kept the names and fixed the team method before evaluating the official 433-user GSB benchmark. The Qwen hybrid scored 0.502285 against 0.502818 for its matched template. A single investor accounted for the entire difference.

## 1. Research question and prior work

FAR-Trans records investor transactions and the assets available to buy [1]. Zhang’s guided profile generation turns a user’s context into text for personalization [2]. LLM-Rec enriches item text through prompting [3]. The course’s supplied Encoder likewise rewrites asset descriptions. We change the investor profile, asking whether generated wording improves a fixed lexical scorer. A separate course example uses external news in a reranker [4].

## 2. Data and matched comparison

The June study selected 5,943 of 10,404 warm users with one to three eligible pre-cutoff Buy events. Of these, 3,604 had one, 1,514 had two and 825 had three. We removed exact duplicates and reconstructed initial positions. We used the latest metadata available before 1 June and required a positive pre-cutoff closing price. This left 767 candidate assets.

Both profiles use purchase counts, asset names, categories, subcategories, sectors, industries and markets. The template renders these fields directly. Qwen3-1.7B generates a profile of up to 60 words. Asset documents, vocabulary, raw term counts, smoothed IDF, L2 normalization and cosine similarity stay fixed. Ascending ISIN breaks score ties.

Distinct eligible assets bought in June form each investor’s target set. Repeat buys count. Binary nDCG@10 discounts later hits and divides by the best possible gain for the same targets. An investor without an eligible future buy contributes zero to the primary mean.

### References

[[1] Sanz-Cruzado, Droukas & McCreadie (2024). FAR-Trans. University of Glasgow.](https://researchdata.gla.ac.uk/1658/)

[[2] Jiarui Zhang (2024). Guided Profile Generation Improves Personalization with Large Language Models.](https://aclanthology.org/2024.findings-emnlp.231/)

[[3] Lyu et al. (2024). LLM-Rec: Personalized Recommendation via Prompting Large Language Models.](https://aclanthology.org/2024.findings-naacl.39/)

[[4] LLM4Rec course project. External news RAG, HW3 worked example.](https://github.com/dryjins/RecSys-LLMs/tree/main/project/far-trans-news-rag)

## 3. What changed the June ranking?

Only 150 investors bought an eligible asset in June. They generated 188 distinct investor–asset pairs: 64 repeated an earlier purchase and 124 were new to that investor. Table 1 counts a hit once per pair. Its two nDCG columns also account for the positions of those hits.

| Method | All 5,943 | 150 buyers | Repeat / 64 | New / 124 |
| --- | --- | --- | --- | --- |
| Latest Buy | 0.01118177 | 0.443022 | 64 | 29 |
| Template with names | 0.01003974 | 0.397774 | 63 | 21 |
| Qwen3 with names | 0.01019424 | 0.403896 | 63 | 21 |
| Template without names | 0.00616380 | 0.244210 | 51 | 15 |
| Qwen3 without names | 0.00776761 | 0.307753 | 54 | 21 |

Table 1. Mean nDCG@10 by user and number of relevant investor–asset pairs retrieved in the top ten. The 5,793 investors without June purchases contribute zero to the all-user column.

### Wording and asset names

With names, Qwen and the template hit 63 repeats and 21 new purchases each. Twelve users’ nDCG scores increased, 14 decreased and 5,917 tied. The mean advantage was +0.000154 [−0.000436, +0.000782]. The count of hits alone cannot tell whether the two methods retrieved the same assets at the same ranks.

Removing asset names from the profile input reduced nDCG@10 for both methods. The differences were −0.003876 [−0.005292, −0.002543] for the template and −0.002427 [−0.003790, −0.001094] for Qwen. Against the stripped template, the stripped Qwen profile gained +0.001604 [+0.000808, +0.002489]. This last comparison is exploratory. The asset documents retained their names in every condition.

All intervals use 10,000 paired user bootstrap resamples, seed 42, and the 2.5th and 97.5th percentiles. A separate bootstrap grouped identical inputs for the original named comparison and likewise gave an interval spanning zero.

### Why a recency rule wins here

Latest Buy fills its ten slots with the investor’s most recent purchases, then with popular assets. All one to three historical purchases fit. It retrieved every repeat and 29 new pairs. Other June reference means on all users were 0.011025 for Latest Buy or Sell, 0.007717 for CBF and 0.004680 for Popularity.

June evidence: Panasenkova_Polina/results/dev_june_profiles.json. The script scr/check_june_profiles.py reconstructs the cohort from FAR-Trans and checks the saved Qwen rankings.

## 4. What two pilot cases show

The teaching cohort had 100 investors, of whom 11 made eligible purchases in June. These pilots used different history rules and Qwen versions. The individual comparisons below each keep their own users and catalog fixed.

### A rank change below the display cutoff

Valerii Bobrov changed the profile for 54 users with short histories. The other 46 received identical CBF rankings. Qwen3 changed the top-ten order for 23 of the 54 and membership for 18. Both methods scored 0.0201 on all 100 at 30 days and 0.0500 at 90 days using the same frozen rankings. Only one and two short-history users respectively had eligible targets.

User 47 had bought a balanced fund and a corporate bond. A later money-market fund ranked 171st under the template and 25th under Qwen. Twenty-three assets scored strictly higher and two shared ranks 24–25. The best possible tie-break still missed the top ten, so both scores were zero for this purchase.

### A repeat purchase and an unsupported citation

Dinh Thi Hong Anh compared full history, Qwen2.5-1.5B and a latest-purchase-only template on the same 100 teaching users. Their scores were 0.029562, 0.010974 and 0.006131. Among the 11 buyers they were 0.268745, 0.099764 and 0.055741. Qwen minus full history was −0.0186 on all users (paired 95% interval [−0.0392, −0.0029]).

For user 870E814D, Piraeus was the last buy before the cutoff and one of two June targets. It ranked 1st in the latest-only template, 3rd with full history and 4th in the saved Qwen ranking. The other target, Ellaktor, missed all three top tens. Dividing the single rank-4 gain by the two-target ideal gives nDCG@10 of 0.26407.

Three of 100 original profiles cited an ISIN absent from the input, with zero parsing failures and zero template fallbacks. Only the aggregate counters and downstream rankings were available. A separately labeled validator test supplied US38141G1040 as a citation for 870E814D. That ISIN ranked 2nd as a recommendation and was absent from all five historical inputs. The raw citations for the three original failures and their effects on ranking remain unknown.

### Evidence and interpretation

Polina Panasenkova reviewed 12 named and 12 no-name summaries. Purchase counts survived in 12/12 and 11/12 respectively. The full June run logged 886 new generations, 5,057 cache hits and zero invalid outputs in about 50 minutes. The historical model tag lacks a weight digest. The two June pilots and the short-history study measure observed buying behavior. Suitability and investment returns require different labels.

### Contributions and verification

Polina implemented the June sparse-user comparison, the asset-name ablation and the paired uncertainty estimates. Valerii pinned the CPU model, compared horizons and traced the rank-25 miss. Anh implemented the history ablation and checked the two-target example by hand. Automated checks reconstructed the June cohort, rescored the saved Qwen rankings, regenerated template scores, ran the citation test and scored both official CSVs with the course evaluator.

## 5. Official GSB result and evidence

GSB v2 fixes 433 users and 785 assets at 1 September 2021. Every user made an eligible buy from June through August and bought at least three distinct eligible assets from 1 September through 30 October (60 days). All 433 have targets. Selection by future buying activity and a different horizon preclude a direct comparison of score levels with June.

Before scoring, we fixed the named Qwen profile for one to three lifetime eligible prior buys and course Latest Buy for longer histories. The matched control substitutes only the deterministic named profile on the short branch. Both branches share the eligible catalog and ranking logic across conditions.

| Method | Mean nDCG@10, 433 users |
| --- | --- |
| Team  ·  Qwen3 with names + Latest Buy | 0.50228492 |
| Team control  ·  Named template + Latest Buy | 0.50281805 |
| Course  ·  Latest Buy | 0.501732 |
| Course  ·  Latest Buy or Sell | 0.487530 |
| Course  ·  Qwen3 asset-side Encoder | 0.353697 |
| Course  ·  Original asset-text TF-IDF control | 0.349868 |
| Course  ·  Popularity | 0.216381 |
| Course  ·  CBF | 0.191892 |

Table 2. The two team rows isolate the user-profile rewrite. A comparison with course Latest Buy also changes the short-history scorer. The supplied Encoder enriches asset descriptions and has its own original-text control.

Qwen minus template was −0.00053313 (95% paired user bootstrap [−0.00159938, 0], 10,000 resamples, seed 42). Of 433 user scores, 432 tied and one fell. Only 16 users qualified for the profile branch. Their mean was 0.249433 for Qwen and 0.263861 for the template. All 16 ordered lists changed and 14 changed membership. The other 417 received identical Latest Buy rankings. This one score change provides no evidence of a general benefit from rewriting profiles. The CPU run took 74.65 s, including 12.77 s of setup and checks. Eight distinct prompts generated eight responses, eight repeated prompts used the cache and no profile fell back. Training time was zero.

### Reproducing and checking the scores

Team_Final/predict.py and method.json specify Qwen3-1.7B Q8_0, llama.cpp b12904 on CPU, temperature 0, seed 42, thinking disabled and 192 output tokens. Empty, truncated or over-60-word output falls back to the named template. The generator reads pre-cutoff inputs with a zero-day target horizon.

Each scored CSV has 4,330 rows. In Team_Final, predictions.csv maps to results/evaluator_team.json and results/matched_control.csv to results/evaluator_control.json. Both reports record prediction hashes. See results/paired_comparison.json for paired scores, results/run.json for hashes and timing, and the README for generation commands.

[Generating code and scored files  ·  5ab1e4b0b4ffe741478c195bef6fc6860dcea7e9](https://github.com/PaulineP-P/RecSys-Project-One-Two-Three_hw/tree/5ab1e4b0b4ffe741478c195bef6fc6860dcea7e9)

From Team_Final, set GSB, DATA, GGUF and SERVER to local paths. The evaluator command checks the archived submission and control. The generation command writes a fresh pair to rerun/.

```bash
python evaluate.py --course-dir "$GSB" --data-dir "$DATA" --out replay
python predict.py --course-dir "$GSB" --data-dir "$DATA" --weights "$GGUF" \
    --server "$SERVER" --output rerun
```

[Submitted predictions](../predictions.csv) · [Team evaluator output](../results/evaluator_team.json) · [Control predictions](../results/matched_control.csv) · [Control evaluator output](../results/evaluator_control.json) · [Paired comparison](../results/paired_comparison.json) · [Run manifest](../results/run.json) · [Method settings](../method.json)
