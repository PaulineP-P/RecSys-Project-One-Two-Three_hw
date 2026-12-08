# FAR-Trans development experiment — Dinh Thi Hong Anh

Does a Qwen-generated user profile improve the top-ten ranking over a template built from the same purchase history? This HW2/HW3 pilot compares a full-history template, a template using the latest eligible purchase, and a Qwen2.5-1.5B profile. All use TF-IDF and cosine similarity. The cohort has 100 teaching users. Histories use purchases before 1 June 2021. Evaluation covers 1–30 June 2021, with repeat purchases allowed. Eleven users bought an eligible asset in that window.

| Profile | Mean nDCG@10, all 100 | Mean nDCG@10, 11 with purchases |
|---|---:|---:|
| Full-history template | 0.0296 | 0.2687 |
| Latest-purchase template | 0.0061 | 0.0557 |
| Qwen2.5-1.5B profile | 0.0110 | 0.0998 |

The full-history template ranked purchases highest on this sample. The LLM row was recalculated from the saved 1,000 recommendations. Both runs produced byte-identical LLM recommendation files. The generation logs in the two aggregate reports record three profiles with unsupported IDs and zero fallbacks. Users without eligible future purchases contribute zero to the all-user mean.

## Files

- `scr/far_trans_pilot_template_vs_llm.py` runs the full-history template and LLM comparison. `scr/far_trans_pilot_latest_only.py` runs the latest-purchase variant.
- `scr/diagnose_pilot.py` inspects saved recommendations. `scr/validate_against_starter.py` independently checks Popularity and Latest Buy.
- `scr/paired_bootstrap.py` computes paired intervals on the 11 users with purchases. `scr/paired_bootstrap_all.py` covers all 100.
- `results/dev_comparison.csv` contains all three methods at full saved precision. The two pairs of `dev_*_report.json` and `dev_*_results.csv` retain the aggregate outputs of the original runs. In the shared JSON copies the data path is portable and the API-key setting was removed. `results/baselines.csv` contains the four course reference rows.

## Reproduce the teaching experiment

Run the following commands in a macOS/Linux terminal from this README's directory. Use Python 3.12. Download and extract FAR-Trans under `~/Downloads/FAR-Trans` so that it contains the four dataset CSVs. The paired-bootstrap scripts read this path directly. [FAR-Trans dataset](https://researchdata.gla.ac.uk/1658/)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
DATA="$HOME/Downloads/FAR-Trans"
```

Extract the course package `FAR_Trans_FKN_Final.zip` and set `STARTER` to the actual path of its `far_trans_starter/starter.py`. The command below regenerates the June teaching cohort. Keep the generated outputs local.

```bash
STARTER="/path/to/FAR_Trans_FKN_Final/far_trans_starter/starter.py"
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

These are development results. The final team benchmark uses a separate 500-user cohort and September cutoff.
