# Learning from one to three purchases

Investor profiles for top-ten asset recommendation

Valerii Bobrov   ·   Polina Panasenkova   ·   Dinh Thi Hong Anh

HSE University · LLM4Rec final project · December 2026

## Abstract

Can a language model turn one to three past purchases into a better top-ten ranking? On the June 2021 FAR-Trans development cohort, a Qwen3 profile and a fixed template saw the same transaction facts. Across 5,943 investors, the mean nDCG@10 difference was +0.000154 (paired 95% interval −0.000436 to +0.000782). Withholding names from Qwen lowered its score by 23.8%. We kept the names and fixed the team method before evaluating the official 433-user GSB benchmark. The Qwen hybrid scored 0.502285 against 0.502818 for its matched template. A single investor accounted for the entire difference.

## 1. Research question and prior work

FAR-Trans records investor transactions and the assets available to buy [1]. Zhang’s guided profile generation turns a user’s context into text for personalization [2]. LLM-Rec enriches item text through prompting [3]. The course’s supplied Encoder likewise rewrites asset descriptions. We ask whether Qwen can emphasize distinctive asset terms in a short investor history and improve nDCG@10 over a fixed template. We use zero-shot inference without fine-tuning or the external news in the course example [4].

## 2. Data and matched comparison

The 10,404 investors with a purchase history had a median of three buys before 1 June 2021. We included all 5,943 users with one to three eligible buys across their full prior history, counting repeats. Including the median raised the number of June buyers from 113 to 150. We fixed this rule before the official test. After excluding duplicates and reconstructed positions, we ranked 767 assets with metadata and a positive closing price before 1 June 2021.

Both profiles use purchase counts, asset names, categories, subcategories, sectors, industries and markets. The template renders these fields directly. Qwen/Qwen3-1.7B (1.7 billion parameters) writes up to 60 words. Asset documents, vocabulary, raw term counts, smoothed IDF, L2 normalization and cosine similarity stay fixed. Ascending ISIN breaks score ties.

Distinct eligible assets bought in June form each investor’s target set. Repeat buys count. Binary nDCG@10 discounts later hits and divides by the best possible gain for the same targets. An investor without an eligible future buy contributes zero to the primary mean.

### References

[[1] Sanz-Cruzado, Droukas & McCreadie (2024). FAR-Trans. University of Glasgow.](https://researchdata.gla.ac.uk/1658/)

[[2] Jiarui Zhang (2024). Guided Profile Generation Improves Personalization with Large Language Models.](https://aclanthology.org/2024.findings-emnlp.231/)

[[3] Lyu et al. (2024). LLM-Rec: Personalized Recommendation via Prompting Large Language Models.](https://aclanthology.org/2024.findings-naacl.39/)

[[4] LLM4Rec course project. External news RAG, HW3 worked example.](https://github.com/dryjins/RecSys-LLMs/tree/main/project/far-trans-news-rag)

## 3. What changed the June ranking?

We scored the same 5,943 investors across all seven methods. In June, 150 bought at least one eligible asset. The other 5,793 contributed zero to the primary mean. The last column shows how the methods ranked purchases among those who bought an asset.

| Method | All 5,943 | 150 buyers |
| --- | --- | --- |
| Latest Buy | 0.011182 | 0.443022 |
| Latest Buy or Sell | 0.011025 | 0.436817 |
| Named template | 0.010040 | 0.397774 |
| Named Qwen3 profile | 0.010194 | 0.403896 |
| Qwen3 without names | 0.007768 | 0.307753 |
| Content-based filtering | 0.007717 | 0.305748 |
| Popularity | 0.004680 | 0.185413 |

Table 1. Mean nDCG@10 for June. The highlighted rows use the same facts, catalog and scoring algorithm.

### Does the wording improve the ranking?

The named Qwen profile gained 0.000154 over the template. Twelve scores rose, 14 fell and 5,917 tied. The paired 95% interval [−0.000436, +0.000782] includes zero. We resampled investors 10,000 times with seed 42. A separate bootstrap grouping identical inputs also gave an interval spanning zero.

### Why keep names in the prompt?

Removing only the asset names from Qwen’s input lowered mean nDCG@10 by 0.002427 (23.8%), with a paired 95% interval of [−0.003790, −0.001094]. Names stayed in the asset catalog. Exact name matches could help a lexical scorer. This experiment measures the effect of supplying names and leaves the mechanism open.

### How development evidence informed the submission

Latest Buy led in June. It puts recent buys first and fills open slots by popularity. We kept it as the classical benchmark and used it outside the short-history population. Among the two Qwen variants, the named version ranked higher. We fixed that version for the short-history group before scoring September and retained the same routing for the matched template.

Evidence in Panasenkova_Polina/results includes dev_sparse_metrics.json, dev_llm_vs_template_statistics.json and dev_ablation_comparison.json.

## 4. What two pilot cases show

The teaching cohort had 100 investors, of whom 11 made eligible purchases in June. These pilots used different history rules and Qwen versions. The individual comparisons below each keep their own users and catalog fixed.

### A rank change below the display cutoff

Valerii Bobrov changed the profile for 54 users with short histories. The other 46 received identical CBF rankings. Qwen3 changed the top-ten order for 23 of the 54 and membership for 18. Both methods scored 0.0201 on all 100 at 30 days and 0.0500 at 90 days using the same frozen rankings. Only one and two short-history users respectively had eligible targets.

User 47 had bought a balanced fund and a corporate bond. A later money-market fund ranked 171st under the template and 25th under Qwen. Twenty-three assets scored strictly higher and two shared ranks 24–25. The best possible tie-break still missed the top ten, so both scores were zero for this purchase.

### A repeat purchase and an unsupported citation

Dinh Thi Hong Anh tested full history, Ollama qwen2.5:1.5b (1.54 billion parameters) and a latest-only template on 100 users. Their scores were 0.029562, 0.010974 and 0.006131. Among the 11 buyers they were 0.268745, 0.099764 and 0.055741. Qwen minus full history was −0.0186 on all users (paired 95% interval [−0.0392, −0.0029]).

For user 870E814D, Piraeus was the last buy before the cutoff and one of two June targets. It ranked 1st in the latest-only template, 3rd with full history and 4th in the saved Qwen ranking. The other target, Ellaktor, missed all three top tens. Dividing the single rank-4 gain by the two-target ideal gives nDCG@10 of 0.26407.

Three of 100 original profiles cited an ISIN absent from the input, with zero parsing failures and zero template fallbacks. Only the aggregate counters and downstream rankings were available. The format check accepts a well-formed response even when it cites an unsupported asset. The raw citations for the three original failures and their effects on ranking remain unknown.

### Evidence and interpretation

Polina Panasenkova reviewed 12 named and 12 no-name summaries. Purchase counts survived in 12/12 and 11/12 respectively. The full June run logged 886 new generations, 5,057 cache hits and zero invalid outputs in about 50 minutes. The historical model tag lacks a weight digest. The two June pilots and the short-history study measure observed buying behavior. Suitability and investment returns require different labels.

### Contributions and verification

Polina implemented the June sparse-user comparison, the asset-name ablation and the paired uncertainty estimates. Valerii pinned the CPU model, compared horizons and traced the rank-25 miss. Anh implemented the history ablation and checked the two-target example by hand. Automated checks reconstructed the June cohort, rescored the saved Qwen rankings, regenerated template scores, verified the published metrics and scored both official CSVs with the course evaluator.

## 5. Official GSB result and evidence

GSB v2 fixes 433 users and 785 assets at 1 September 2021. Every user made an eligible buy from June through August and bought at least three distinct eligible assets from 1 September through 30 October (60 days). All 433 have targets. Selection by future buying activity and a different horizon preclude a direct comparison of score levels with June.

Before scoring, we fixed the named Qwen profile for one to three observed prior buys and course Latest Buy for longer histories. The matched control substitutes only the deterministic named profile on the short branch. For a given investor, both variants use the same ranking algorithm and catalog.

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

Table 2. The first two rows isolate the user-profile rewrite. A comparison with course Latest Buy also changes the short-history scorer. The course Encoder combines original and Qwen-rewritten asset descriptions using TF-IDF.

The named template led on GSB. Qwen scored 0.000533 lower (paired 95% interval [−0.001599, 0]) and 0.000552 above Latest Buy. Only 16 investors had short histories. Their mean was 0.249433 for Qwen versus 0.263861 for the template. All 16 lists changed order, and 14 changed membership. One score fell and 15 tied. The other 417 received identical rankings. This comparison shows no clear benefit from rewriting these short histories under TF-IDF. The small number of affected investors limits generalization. The CPU run took 74.65 s including 12.77 s of setup. Eight unique prompts and eight cache hits covered 16 users. Invalid outputs, fallbacks and training time were all zero.

### Reproducing and checking the scores

The final Qwen/Qwen3-1.7B-GGUF (Q8_0, 1,720,574,976 parameters) ran on CPU via llama.cpp b12904, temperature 0, seed 42, thinking off, 192-token limit. Empty, truncated or over-60-word output falls back to the named template. The generator reads pre-cutoff inputs with a zero-day target horizon.

In Team_Final, predictions.csv maps to results/evaluator_team.json and results/matched_control.csv to results/evaluator_control.json. Both files have 4,330 rows. The reports record CSV hashes. See results/run.json for timing and method.json for settings.

[Generating code and scored files  ·  5ab1e4b0b4ffe741478c195bef6fc6860dcea7e9](https://github.com/PaulineP-P/RecSys-Project-One-Two-Three_hw/tree/5ab1e4b0b4ffe741478c195bef6fc6860dcea7e9)

From Team_Final, set GSB, DATA, GGUF and SERVER to local paths. The evaluator command checks the archived submission and control. The generation command writes a fresh pair to rerun/.

```bash
python evaluate.py --course-dir "$GSB" --data-dir "$DATA" --out replay
python predict.py --course-dir "$GSB" --data-dir "$DATA" --weights "$GGUF" \
    --server "$SERVER" --output rerun
```

[Team predictions](../predictions.csv) · [Team evaluator output](../results/evaluator_team.json) · [Control predictions](../results/matched_control.csv) · [Control evaluator output](../results/evaluator_control.json) · [Paired comparison](../results/paired_comparison.json) · [Run manifest](../results/run.json) · [Method settings](../method.json)
