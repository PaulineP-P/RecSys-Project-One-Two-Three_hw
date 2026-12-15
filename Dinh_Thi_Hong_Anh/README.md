# FAR-Trans development experiment — Dinh Thi Hong Anh

Does a Qwen-generated user profile improve the top-ten ranking over a template built from the same purchase history? This HW2/HW3 pilot compares a full-history template, a template using the latest eligible purchase, and a Qwen2.5-1.5B profile. All use TF-IDF and cosine similarity. The cohort has 100 teaching users. Histories use purchases before 1 June 2021. Evaluation covers 1–30 June 2021, with repeat purchases allowed. Eleven users bought an eligible asset in that window.

| Profile | Mean nDCG@10, all 100 | Mean nDCG@10, 11 with purchases |
|---|---:|---:|
| Full-history template | 0.0296 | 0.2687 |
| Latest-purchase template | 0.0061 | 0.0557 |
| Qwen2.5-1.5B profile | 0.0110 | 0.0998 |

The full-history template ranked purchases highest on this sample. Users without eligible future purchases contribute zero to the all-user mean. The two template rows were reproduced from FAR-Trans and the supplied code. The Qwen row was independently rescored from 1,000 saved recommendations. Both original ranking files have the same SHA-256 digest. The prompt includes the last purchase date for each asset. The templates express history through asset names, attributes and repetition, with the latest-only template retaining just the most recent asset.

## What did the unsupported-ID check catch?

Both saved run reports count **3 of 100 profiles** with at least one entry in `supporting_assets` absent from that user's prompt. The count is per profile. Neither report supplies the number of individual offending strings. The parser accepted all 100 outputs and the code used zero template fallbacks. An earlier homework report attributed fallbacks to these citations. The saved counters and the code agree that a nonempty `observed_patterns` text was retained. The scorer receives that text. The list of supporting IDs is checked separately.

The author's files preserve the counters and the downstream rankings. This package includes both reports and one ranking excerpt. The original per-user `llm_profiles.jsonl` required to identify the three affected users and quote their exact completions was missing from the available author materials. There is consequently no measured change in rank attributable to any one of these citations. If the original run folder is recovered, its flagged JSONL records contain the user ID, raw completion, cited IDs and invalid IDs. The input rows can then be rebuilt from the cutoff and that user's purchases.

**Validator demonstration.** The five input rows for user `870E814D` were reconstructed from pre-cutoff transactions and metadata. One row records 19 buys of Piraeus Financial Holdings (`GRS014003032`), most recently on 31 May 2021. A constructed JSON response cites Piraeus and `US38141G1040`. The latter is a real eligible asset that this investor had never bought before the cutoff. The original validator returns `parsed_ok=true`, `invalid_ids=["US38141G1040"]` and `fallback=false`. This example tests the validator. The individual Qwen response for this user is unknown. The five input rows, the complete constructed response and the expected validator fields are in the [case record](results/dev_grounding_case.json).

**Observed ranking for the same investor.** Two June purchases were relevant, Piraeus and Ellaktor (`GRS191213008`). Only Piraeus appeared in any of the three top tens. The Qwen ranking also included `US38141G1040` at rank 2. Suggesting an eligible asset the customer has never bought is allowed. Citing it as an earlier purchase would be a factual error.

| Method | Piraeus rank | nDCG@10 for this user | Evidence |
|---|---:|---:|---|
| Latest-purchase template | 1 | 0.613147 | Rebuilt from the 31 May purchase |
| Full-history template | 3 | 0.306574 | Rebuilt from all five assets |
| Qwen profile | 4 | 0.264068 | Original saved ranking |

With two relevant assets the ideal discounted gain is `1 + 1/log2(3) = 1.63093`. A single hit at rank 4 gives `(1/log2(5))/1.63093 = 0.264068`. For this investor, the most recent purchase happened to be bought again in June. Other users account for the full-history template's higher overall mean.

The Session 3 report (Tables 2–3 and its validity check) gives a paired 95% bootstrap interval of [−0.0392, −0.0029] for Qwen minus the full template over all 100 users (difference −0.0186). For Qwen minus the latest-only template the interval spans zero, [−0.0070, +0.0200] (difference +0.0048). All 11 users with eligible June purchases had previously bought more than one distinct asset.

## Files

- `scr/far_trans_pilot_template_vs_llm.py` runs the full-history template and LLM comparison. `scr/far_trans_pilot_latest_only.py` runs the latest-purchase variant.
- `scr/diagnose_pilot.py` inspects saved recommendations. `scr/validate_against_starter.py` independently checks Popularity and Latest Buy.
- `scr/paired_bootstrap.py` computes paired intervals on the 11 users with purchases. `scr/paired_bootstrap_all.py` covers all 100.
- `scr/verify_dev_evidence.py` rebuilds the five prompt rows, runs the citation fixture through the original profile code, and checks the ranks and nDCG in the worked example. Its optional full-cohort check accepts either byte-identical source file, `recommendations_llm.csv` or `recommendations_llm (2).csv`.
- `results/dev_comparison.csv` contains all three methods at full saved precision. The two pairs of `dev_*_report.json` and `dev_*_results.csv` retain the aggregate outputs of the original runs. In the shared JSON copies the data path is portable and the API-key setting was removed. `results/baselines.csv` contains the four course reference rows.

## Reproduce the teaching experiment

Run the following commands in a macOS/Linux terminal from this README's directory. Use Python 3.12. Download and extract FAR-Trans under `~/Downloads/FAR-Trans` so that it contains the four dataset CSVs. The paired-bootstrap scripts read this path directly. [FAR-Trans dataset](https://researchdata.gla.ac.uk/1658/)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
DATA="$HOME/Downloads/FAR-Trans"
```

Verify the case offline with the public data. To verify all three aggregate rows, add `--recommendations /path/to/recommendations_llm.csv` using either original ranking file from the homework.

```bash
python scr/verify_dev_evidence.py --data-dir "$DATA"
```

The historical June run used the starter distributed in `FAR_Trans_FKN_Final.zip`. The team's GSB v2 course package contains a byte-identical `far_trans_starter/starter.py`. Extract `FAR_Trans_GSB_Final_433_v2.zip` and use that starter with the June dates below to regenerate the teaching cohort. Keep the generated outputs local.

```bash
STARTER="/path/to/FAR_Trans_GSB_Final_433_v2/far_trans_starter/starter.py"
python "$STARTER" run --data-dir "$DATA" --output-dir dev_starter --cohort warm --max-users 100 --cutoff 2021-06-01 --horizon-days 30
python -c "import json; from pathlib import Path; u=json.loads(Path('dev_starter/protocol.json').read_text())['users']; assert len(u)==len(set(u))==100; Path('users.txt').write_text('\n'.join(u)+'\n')"
```

For the original model configuration, start a local Ollama server at `http://localhost:11434` and make the `qwen2.5:1.5b` model available (`ollama pull qwen2.5:1.5b` if needed). The saved reports record the Ollama model tag. They do not record a weight digest, so a fresh inference run can differ.

```bash
python scr/far_trans_pilot_template_vs_llm.py --data-dir "$DATA" --users-file users.txt --eval-end 2021-07-01 --expected-excluded 38019 --baseline-rows results/baselines.csv --backend openai --base-url http://localhost:11434/v1 --model qwen2.5:1.5b --out-dir far_trans_out_full
python scr/far_trans_pilot_latest_only.py --data-dir "$DATA" --users-file users.txt --eval-end 2021-07-01 --expected-excluded 38019 --baseline-rows results/baselines.csv --backend openai --base-url http://localhost:11434/v1 --model qwen2.5:1.5b --out-dir far_trans_out_latest
```

Then run the paired checks. Each script reads both local output folders and writes the same default CSV filename, so keep each result under a distinct name.

```bash
python scr/paired_bootstrap.py
mv per_user_ablation.csv far_trans_out_full/paired_nonempty.csv
python scr/paired_bootstrap_all.py
mv per_user_ablation.csv far_trans_out_full/paired_all.csv
```

The results in this README describe the June teaching cohort. The team's official GSB v2 final benchmark uses the 433 investors in the package's `users.txt` and a catalogue of 785 eligible assets. Each investor had at least one eligible purchase between 1 June and 31 August 2021 and bought at least three distinct eligible assets between 1 September and 30 October 2021 inclusive. Final predictions use information available before 1 September.
