# Investor profiles for the GSB FAR-Trans benchmark

Team One Two Three · Valerii Bobrov, Polina Panasenkova, Dinh Thi Hong Anh

The file prepared for submission is [predictions.csv](predictions.csv). The official evaluator returned **0.5022849182581365 mean nDCG@10** across all 433 investors. The file has 4,330 data rows. All 433 have future purchases by the GSB v2 selection rule. [Raw evaluator output](results/evaluator_team.json)

## What generated the recommendations

We fixed both methods from the June development results before scoring the September rankings. For one to three eligible purchases over the full available pre-cutoff history, a pretrained Qwen3-1.7B summarizes the purchase counts, asset names and as-of metadata. We fit TF-IDF to the original 785 asset descriptions, then rank them by cosine similarity to the profile, breaking ties by ascending ISIN. For histories above three purchases both methods return the course Latest Buy ranking, with popularity filling any open slots. The matched control replaces the Qwen paragraph with a deterministic template containing the same facts. Features use dates strictly before 1 September 2021. Repeated purchases remain eligible. The generator loads the data with a zero-day target horizon, and only the separate evaluator opens the September outcome window.

The June named-profile experiment used Polina’s Ollama configuration. For the official run we used the same factual fields and prompt, with Valerii’s pinned Q8_0 runtime. Eight distinct prompts covered 16 short-history investors, with eight within-run cache hits. All eight responses passed the output checks. A blank, truncated or over-60-word response would use the named template; zero users required fallback. The other 417 received Latest Buy as their defined route. Greedy generation used seed 42, thinking disabled and a 192-token ceiling. No fine-tuning, external news or outside retrieval was used. [Frozen configuration](method.json) · [Measured run](results/run.json)

## Why this LLM and this population

Three buys was the median in the June development cohort of 10,404 investors with purchase histories. Including the median increased the number with later purchases from 113 to 150. We count every eligible prior Buy, including repeats. On those same 5,943 short histories the named Qwen profile scored 0.010194 versus 0.007768 without names. We retained the named LLM variant and kept Latest Buy as the strongest June classical baseline. The official matched template was the highest-scoring non-LLM comparison and serves as the direct test of the rewrite.

The final [Qwen/Qwen3-1.7B-GGUF](https://huggingface.co/Qwen/Qwen3-1.7B-GGUF) Q8_0 file has 1,720,574,976 parameter elements across 310 tensors. The June comparison used Ollama `qwen3:1.7b` (1.7B), and Anh’s separate pilot used `qwen2.5:1.5b` (1.54B). All fall below the course limit of eight billion parameters. The evidence applies to profile rewriting under this fixed TF-IDF scorer. The official cohort contains only 16 investors exposed to the rewrite.

## Reading the comparison
The team kept its original submission choice after the course allowed a non-LLM entry. The selection rationale uses the June study. September results measure the frozen choice. The June named template and Qwen rows hold inputs and ranking fixed. The official template uses the same long-history rule as the team model. A comparison with Latest Buy changes the scoring rule for short histories, so it cannot isolate the effect of Qwen.

## Official results

| Method | Mean nDCG@10 on 433 GSB users | Evidence |
|---|---:|---|
| Team Qwen profile + Latest Buy | 0.502285 | [Evaluator](results/evaluator_team.json) |
| Matched named template + Latest Buy | 0.502818 | [Evaluator](results/evaluator_control.json) · [Scored input](results/matched_control.csv) |
| Latest Buy | 0.501732 | [Classical rerun](results/classical_reproduced.json) |
| Latest Buy or Sell | 0.487530 | [Classical rerun](results/classical_reproduced.json) |
| Course Qwen asset Encoder | 0.353697 | [Checked course prediction file](results/reference_checks.json) |
| Course original-text TF-IDF control | 0.349868 | [Verified release scores](results/course_references.json) |
| Popularity | 0.216381 | [Classical rerun](results/classical_reproduced.json) |
| Content-based filtering | 0.191892 | [Classical rerun](results/classical_reproduced.json) |

Qwen changed all 16 sparse users’ ordered lists and 14 sets of top-ten assets. One user’s nDCG fell and 15 tied in this group. Across all users the Qwen–template difference was −0.000533. Its paired 95% bootstrap interval was [−0.001599, 0]. The marginal score advantage over Latest Buy alone does not establish a benefit from rewriting the user profile. The supplied Encoder enriches *asset* descriptions and uses original and rewritten text. Its design and the team’s routing differ. [Paired results](results/paired_comparison.json)

## Reproduce from the registered repository

Use Python 3.12 (recorded 3.12.10). The official predictor and evaluator use the standard library. The source imports the team’s tracked `Panasenkova_Polina/scr` and the starter from the official ZIP. Obtain these inputs:

1. Extract the four CSVs from the [FAR-Trans release](https://researchdata.gla.ac.uk/1658/). Use the directory containing `transactions.csv`.
2. Extract the instructor’s **FAR_Trans_GSB_Final_433_v2.zip** from the course chat. Its SHA-256 is `2fa82442a28661377ad5742e029357fd8d8e0a9f16c1f9a33f0ec1283a53e43b`. The extracted course directory must contain `users.txt`, `protocol.json` and `fkn_final_evaluate.py`. The evaluator retains that filename in the GSB release.
3. Use [Qwen3-1.7B Q8_0 GGUF, revision 90862c4](https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/tree/90862c4b9d2787eaed51d12237eafdfe7c5f6077) with [llama.cpp b12904](https://github.com/ggml-org/llama.cpp/releases/tag/b12904). The script checks the model SHA-256 and server build. It starts a CPU-only service on localhost and closes it after generation.

From the repository root, replace the quoted paths with your local ones. For a cold reproduction choose an empty output directory.

```text
python Team_Final/predict.py --course-dir "/path/to/FAR_Trans_GSB_Final_433_v2" --data-dir "/path/to/FAR-Trans" --server "/path/to/llama-server" --weights "/path/to/Qwen3-1.7B-Q8_0.gguf" --output rerun
python Team_Final/evaluate.py --course-dir "/path/to/FAR_Trans_GSB_Final_433_v2" --data-dir "/path/to/FAR-Trans" --predictions rerun/predictions.csv --control rerun/matched_control.csv --out rerun/scores
```

To validate the published input directly, without running a model:

```text
python "/path/to/FAR_Trans_GSB_Final_433_v2/fkn_final_evaluate.py" --data-dir "/path/to/FAR-Trans" --predictions Team_Final/predictions.csv
```

The submitted CSV SHA-256 is `fd2701de0001de29295b5d078e40ff755c04bc7b5a0a05a67b77db7aa6a9ce80`. The reported cold run took 74.65 seconds including verification of weights, preprocessing, local model startup, inference, ranking and CSV output. Preprocessing and initial checks accounted for 12.77 seconds; training time was zero. Keep the generation cache with its run directory to resume an interrupted run. The separate scoring time is excluded.

## Individual evidence

- **Polina Panasenkova** studied 5,943 short June histories, held the catalog and scorer fixed, and tested the effect of removing names. The extended analysis splits targets into repeat and new assets and adds the no-name template. [June counts, metrics and commands](../Panasenkova_Polina/results/june_profiles.md)
- **Dinh Thi Hong Anh** compared full and latest-only histories, verified a concrete investor’s ranks and checked how the citation validator behaves. Her historical logs record three affected profiles. The worked validator example explicitly labels its constructed input. [Case and verification](../Dinh_Thi_Hong_Anh/results/dev_grounding_case.json)
- **Valerii Bobrov** compared 30- and 90-day June pilot windows, traced a money-market fund from rank 171 to 25 and pinned the local runtime used for the final team run. [Pilot results and scripts](../Bobrov_Valery/README.md)
