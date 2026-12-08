"""Launch a verified local Qwen GGUF, run the experiment, then release the server."""
import argparse
import hashlib
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

import requests

from run import WEIGHTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with args.weights.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != WEIGHTS:
            raise ValueError("GGUF checksum mismatch")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    endpoint = f"http://127.0.0.1:{port}"
    args.output.parent.mkdir(exist_ok=True, parents=True)
    logs = args.output.with_name(args.output.name + "-server.log")
    command = [str(args.server.resolve()), "-m", str(args.weights.resolve()), "--alias", "qwen3-1.7b-q8",
               "--host", "127.0.0.1", "--port", str(port), "-ngl", "0", "-t", "6",
               "-c", "2048", "-np", "1", "--jinja"]
    start = time.perf_counter()
    with logs.open("w", encoding="utf-8") as log:
        server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(120):
                if server.poll() is not None:
                    raise RuntimeError(f"Server failed to start, see {logs}")
                try:
                    if requests.get(endpoint+"/health", timeout=1).ok:
                        break
                except requests.ConnectionError:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("Model did not become ready")
            subprocess.run([sys.executable, str(Path(__file__).with_name("run.py")),
                            "--data-dir", str(args.data_dir), "--baseline", str(args.baseline),
                            "--output", str(args.output), "--endpoint", endpoint], check=True)
        finally:
            server.terminate()
            server.wait(timeout=30)
    (args.output/"runtime.json").write_text(json.dumps({
        "wall_seconds_including_server_startup": time.perf_counter()-start,
        "server_version": subprocess.run([str(args.server.resolve()), "--version"],
            capture_output=True, text=True).stderr.strip(), "server_args":command[3:],
        "weights_sha256": WEIGHTS}, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
