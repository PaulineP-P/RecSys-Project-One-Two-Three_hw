# Do generated purchase profiles improve sparse-history recommendations?

**Valerii Bobrov · Team One Two Three · FAR-Trans development experiments**

For investors with one to three eligible purchases, I compared a Qwen3 summary of their pre-cutoff purchases with a deterministic template built from the same fields. Both profiles score the same 767 assets using TF-IDF and cosine similarity. Users with longer histories receive the course CBF ranking in both conditions.

## What changed in the top ten?

The teaching cohort contains 100 users with purchases before 1 June 2021. Of these, 54 have short histories. Qwen changed the order of the top ten for 23 of those 54 users and changed which assets appeared for 18. The two profiles tied on nDCG@10 in both evaluation windows. Among the short-history users, one had an eligible purchase within 30 days and two within 90 days. The two targets moved from ranks 171 to 25 and 184 to 90 under Qwen. Both remained outside the top ten.

| Purchase window | Users with future purchases | Template, all 100 | Qwen, all 100 | Template, buyers only | Qwen, buyers only |
|---|---:|---:|---:|---:|---:|
| 30 days | 11 | 0.0201 | 0.0201 | 0.1827 | 0.1827 |
| 90 days | 20 | 0.0500 | 0.0500 | 0.2501 | 0.2501 |

Both windows use the same users, catalog and frozen rankings. The primary mean counts users without an eligible future purchase as zero. Each comparison file includes all seven methods and the short-history subgroup. These results belong to the June development cohort. The GSB v2 final benchmark uses a separate 433-user cohort.

- [30-day comparison](results/dev_30d/comparison.json) and [90-day comparison](results/dev_90d/comparison.json) give full-precision values.
- [30-day course baselines](results/dev_30d/metrics.json) and [90-day course baselines](results/dev_90d/metrics.json) are the starter's original aggregate outputs.
- [Run summary](results/dev_30d/run_summary.json) records the model revision, weight checksum, generation settings, timing and fallback count. The live run took 306.8 seconds including server startup. All 54 generated profiles were used.

## Reproduce the development run

Use Python 3.12. Download and unpack [FAR-Trans](https://researchdata.gla.ac.uk/1658/), [Qwen3-1.7B Q8_0 GGUF](https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/tree/90862c4b9d2787eaed51d12237eafdfe7c5f6077) and [llama.cpp b12904](https://github.com/ggml-org/llama.cpp/releases/tag/b12904). The server runs locally on CPU. The launcher checks the GGUF checksum before generation.

Start in `Bobrov_Valery/scr/` with a fresh `rerun/` directory. Replace the three quoted paths with your data directory, GGUF file and llama-server executable. These commands apply to PowerShell or a shell on macOS/Linux.

```text
python -m pip install -r requirements.txt
python starter.py run --data-dir "/path/to/FAR-Trans" --output-dir rerun/baseline
python run_live.py --weights "/path/to/model.gguf" --server "/path/to/llama-server" --data-dir "/path/to/FAR-Trans" --baseline rerun/baseline --output rerun/live
python verify.py --data-dir "/path/to/FAR-Trans" --output rerun/live
python starter.py run --data-dir "/path/to/FAR-Trans" --horizon-days 90 --output-dir rerun/days90
python windows_eval.py --data-dir "/path/to/FAR-Trans" --results rerun
python inspect_ranks.py --data-dir "/path/to/FAR-Trans" --results rerun
```

Compare `groups` in the generated `rerun/live/experiment.json` and `rerun/days90/analysis.json` with the two published comparison files. To replay a prior local run, use `python run.py` with the same data and baseline, a fresh output directory and `--replay` pointing to that run's `profiles.jsonl`. Prompts, generated profiles and user-level rankings stay in the local run directory.

The shared classical implementations come from the [course starter](https://github.com/dryjins/RecSys-LLMs/tree/main/project/far-trans). The [archived course comparison](scr/course_reference.md) identifies the separate, supplied LLM baselines. My experiment and verification scripts are in [scr](scr/).

## Team final benchmark

The GSB submission uses Qwen for the 16 users with one to three eligible pre-cutoff purchases and the course Latest Buy rule for the other 417. The matched template uses the same routing. [Run configuration, commands and official scores](../Team_Final/README.md)
