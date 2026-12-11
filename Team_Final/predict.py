"""Generate the frozen GSB submission and its matched control using only pre-cutoff inputs."""

import argparse
import csv
import hashlib
import json
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "method.json").read_text(encoding="utf-8"))
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


@contextmanager
def local_model(executable, weights, log_file):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    endpoint = f"http://127.0.0.1:{port}"
    command = [str(executable.resolve()), "-m", str(weights.resolve()), "--alias", CONFIG["model"],
               "--host", "127.0.0.1", "--port", str(port), "-ngl", "0", "-t", str(CONFIG["threads"]),
               "-c", str(CONFIG["context"]), "-np", str(CONFIG["slots"]), "--jinja"]
    with log_file.open("w", encoding="utf-8") as log:
        with subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as server:
            try:
                for _ in range(120):
                    if server.poll() is not None:
                        raise RuntimeError(f"Local model exited. See {log_file}")
                    try:
                        with HTTP.open(endpoint + "/health", timeout=1) as response:
                            if response.status == 200:
                                break
                    except (OSError, urllib.error.URLError):
                        time.sleep(1)
                else:
                    raise TimeoutError("Local model startup timed out")
                yield endpoint
            finally:
                server.terminate()
                try:
                    server.wait(20)
                except subprocess.TimeoutExpired:
                    server.kill()


def generate(prompt, endpoint):
    payload = {"model": CONFIG["model"], "messages": [{"role": "user", "content": prompt}],
               "temperature": CONFIG["temperature"], "seed": CONFIG["seed"], "max_tokens": CONFIG["max_tokens"],
               "chat_template_kwargs": {"enable_thinking": CONFIG["enable_thinking"]}}
    request = urllib.request.Request(endpoint + "/v1/chat/completions",
                                     data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
    with HTTP.open(request, timeout=180) as response:
        choice = json.load(response)["choices"][0]
    text = (choice["message"].get("content") or "").strip()
    reason = choice["finish_reason"]
    valid = reason == "stop" and 0 < len(text.split()) <= CONFIG["max_words"]
    return {"text": text, "finish_reason": reason, "valid": valid}


def write_rankings(path, name, users, rankings):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", "user_id", "rank", "ISIN"])
        for user in users:
            writer.writerows((name, user, i, asset) for i, asset in enumerate(rankings[user], 1))
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("course-dir", "data-dir", "weights", "server", "output"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--polina-src", type=Path, default=HERE.parent / "Panasenkova_Polina" / "scr")
    args = parser.parse_args()
    sys.path[:0] = [str(args.polina_src.resolve()), str((args.course_dir / "far_trans_starter").resolve())]
    import llm_tfidf
    import starter
    import template_tfidf as template

    start = time.perf_counter()
    version = subprocess.run([str(args.server.resolve()), "--version"], capture_output=True, text=True, check=True)
    if CONFIG["llama_cpp_build"].lstrip("b") not in version.stdout + version.stderr:
        raise ValueError("Unexpected llama.cpp build")
    if digest(args.weights) != CONFIG["gguf_sha256"]:
        raise ValueError("Wrong quantized model")
    protocol = json.loads((args.course_dir / "protocol.json").read_text(encoding="utf-8"))
    cutoff = CONFIG["cutoff"]
    user_file = args.course_dir / protocol["users_file"]
    if (cutoff != protocol["cutoff"] or protocol["protocol_id"] != CONFIG["protocol_id"]
            or digest(user_file) != CONFIG["users_sha256"] or protocol["users_sha256"] != CONFIG["users_sha256"]):
        raise ValueError("Unexpected cutoff or user list")
    # A zero-day horizon makes the target set empty even inside the course loader.
    assets, profiles, history, truth, _, _ = starter.load_data(args.data_dir, cutoff, 0)
    assert not truth
    users = starter.select_users(profiles, history, "warm", None, user_file)
    assert len(assets) == protocol["eligible_assets"] == 785 and len(users) == protocol["users"] == 433
    assert all(history[u] for u in users)
    events = starter.scan_recent_events(args.data_dir, cutoff, assets)
    contexts = {u: {"eligible_asset_ids": assets.keys()} for u in users}
    latest = starter.recency_rankings(contexts, starter.popularity_scores(history, assets), events)
    vectorizer = template.TfidfVectorizer()
    vocabulary = vectorizer.fit_transform({i: template.asset_document(a, cutoff) for i, a in assets.items()})

    def rank(profile):
        return template.top_ten(template.cosine_scores(vectorizer.transform(profile), vocabulary), assets)

    folder = args.output.resolve()
    cache = folder / "private_cache"
    cache.mkdir(parents=True, exist_ok=True)
    policy_hash = hashlib.sha256((HERE / "method.json").read_bytes()).hexdigest()
    rankings, controls, counts = {}, {}, Counter()
    setup_seconds = time.perf_counter() - start
    with local_model(args.server, args.weights, folder / "private_server.log") as endpoint:
        for index, user in enumerate(users, 1):
            low, high = CONFIG["short_history"]
            if low <= sum(history[user].values()) <= high:
                counts["sparse_users"] += 1
                baseline = template.user_summary(history[user], assets, cutoff)
                facts = llm_tfidf.factual_input(history[user], assets, cutoff)
                prompt = llm_tfidf.build_prompt(facts)
                key = hashlib.sha256((policy_hash + prompt).encode()).hexdigest()
                path = cache / (key + ".json")
                if path.exists():
                    outcome = json.loads(path.read_text(encoding="utf-8"))
                    counts["cache_hits"] += 1
                else:
                    outcome = generate(prompt, endpoint)
                    save_json(path, outcome)
                    counts["generated"] += 1
                    counts["invalid_generations"] += int(not outcome["valid"])
                counts["fallback_users"] += int(not outcome["valid"])
                controls[user] = rank(baseline)
                rankings[user] = rank(outcome["text"]) if outcome["valid"] else controls[user]
            else:
                counts["long_users"] += 1
                controls[user] = rankings[user] = latest[user]["latest_buy"]
            if index % 25 == 0:
                print(f"{index}/{len(users)} users processed", flush=True)
    write_rankings(folder / "predictions.csv", CONFIG["submission"], users, rankings)
    write_rankings(folder / "matched_control.csv", CONFIG["control"], users, controls)
    elapsed = time.perf_counter() - start
    counts["ordered_top10_changed"] = sum(rankings[u] != controls[u] for u in users)
    counts["top10_set_changed"] = sum(set(rankings[u]) != set(controls[u]) for u in users)
    save_json(folder / "run.json", {"method": CONFIG["submission"], "policy_sha256": policy_hash,
              "counts": dict(counts), "end_to_end_seconds": elapsed, "preprocessing_seconds": setup_seconds,
              "training_seconds": 0, "eligible_assets": len(assets), "users": len(users),
              "model_sha256": CONFIG["gguf_sha256"], "llama_version": (version.stdout + version.stderr).strip(),
              "python": sys.version.split()[0], "predictions_sha256": digest(folder / "predictions.csv"),
              "control_sha256": digest(folder / "matched_control.csv")})


if __name__ == "__main__":
    main()
