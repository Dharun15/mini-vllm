"""Head-to-head: mini-vllm (native Windows) vs official vLLM (WSL2), same GPU.

    python -m bench.compare

Runs the identical serving suite (bench/run_suite.py) against each server,
one at a time so they never share the GPU, and writes a markdown table.

Fairness checks before anything runs:
  * laptop must be on AC power (on battery the GPU is power-capped);
  * GPU must be otherwise idle (e.g. no Ollama model loaded).

vLLM can't run on native Windows, so it runs in WSL2 (the supported way on
a Windows machine): Ubuntu-24.04 with vLLM in /opt/vllm-env.
"""

import json
import subprocess
import sys
import time
import urllib.request
from datetime import datetime

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
WSL = ["wsl", "-d", "Ubuntu-24.04", "-u", "root", "-e", "bash", "-c"]
VLLM_CMD = ("export HF_HUB_CACHE=/mnt/c/Users/dharu/.cache/huggingface/hub; "
            ". /opt/vllm-env/bin/activate; "
            f"exec vllm serve {MODEL} --host 0.0.0.0 --port 8001 --dtype bfloat16 "
            "--max-model-len 2048 --max-num-seqs 64 --gpu-memory-utilization 0.85")


def sh(cmd: str) -> str:
    return subprocess.run(["powershell", "-NoProfile", "-Command", cmd],
                          capture_output=True, text=True).stdout.strip()


def check_fair():
    status = sh("(Get-CimInstance Win32_Battery).BatteryStatus")
    if status and status != "2":
        sys.exit(f"Laptop is on battery (BatteryStatus={status}). Plug in the charger.")
    used = int(sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits"))
    if used > 600:
        sys.exit(f"GPU already has {used} MiB in use (Ollama?). Free it first.")


def wait_healthy(url: str, timeout: int = 900):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            urllib.request.urlopen(url + "/health", timeout=2)
            return
        except Exception:
            time.sleep(3)
    raise TimeoutError(f"{url} never became healthy")


def run_suite(url: str, label: str, out: str):
    subprocess.run([sys.executable, "-m", "bench.run_suite", "--base-url", url,
                    "--label", label, "--out", out], check=True)


def bench_mini(out: str):
    proc = subprocess.Popen([sys.executable, "-m", "mini_vllm.api.server", "--port", "8000"])
    try:
        wait_healthy("http://127.0.0.1:8000")
        run_suite("http://127.0.0.1:8000", "mini-vllm", out)
    finally:
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
        time.sleep(3)


def bench_vllm(out: str):
    proc = subprocess.Popen(WSL + [VLLM_CMD], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_healthy("http://127.0.0.1:8001")
        run_suite("http://127.0.0.1:8001", "vllm", out)
    finally:
        subprocess.run(WSL + ["pkill -f 'vllm serve'"], capture_output=True)
        proc.wait(timeout=60)
        time.sleep(3)


def table(out: str) -> str:
    rows = [json.loads(line) for line in open(out)]
    by = {(r["label"], r["max_concurrency"]): r for r in rows}
    lines = ["| Users | mini-vllm tok/s | vLLM tok/s | Throughput | mini-vllm TTFT (median) "
             "| vLLM TTFT (median) | mini-vllm TPOT (median) | vLLM TPOT (median) |",
             "|---|---|---|---|---|---|---|---|"]
    for c in sorted({r["max_concurrency"] for r in rows}):
        m, v = by.get(("mini-vllm", c)), by.get(("vllm", c))
        if not (m and v):
            continue
        diff = (m["output_throughput"] / v["output_throughput"] - 1) * 100
        lines.append(f"| {c} | {m['output_throughput']:.0f} | {v['output_throughput']:.0f} "
                     f"| {diff:+.0f}% | {m['median_ttft_ms']:.0f} ms | {v['median_ttft_ms']:.0f} ms "
                     f"| {m['median_tpot_ms']:.2f} ms | {v['median_tpot_ms']:.2f} ms |")
    return "\n".join(lines)


def main():
    check_fair()
    out = f"bench/results/compare-{datetime.now():%Y%m%d-%H%M}.jsonl"
    bench_mini(out)
    check_fair()
    bench_vllm(out)
    md = table(out)
    print("\n" + md)
    with open(out.replace(".jsonl", ".md"), "w") as f:
        f.write(md + "\n")


if __name__ == "__main__":
    main()
