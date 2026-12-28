"""Run the same serving benchmark suite against one server.

    python -m bench.run_suite --base-url http://127.0.0.1:8000 --label mini-vllm
    python -m bench.run_suite --base-url http://127.0.0.1:8001 --label vllm

Each config: random 256-token prompts, exactly 256 output tokens
(ignore_eos), streamed, greedy. Results are appended to
bench/results/results.jsonl, one JSON line per config.
"""

import argparse
import asyncio
import json
import os
from types import SimpleNamespace

from bench.serve_bench import run

CONFIGS = [  # (concurrency, number of prompts)
    (1, 20),
    (8, 96),
    (32, 192),
    (64, 256),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--input-len", type=int, default=256)
    ap.add_argument("--output-len", type=int, default=256)
    ap.add_argument("--out", default="bench/results/results.jsonl")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    for conc, n in CONFIGS:
        cfg = SimpleNamespace(base_url=args.base_url, model=None, label=args.label,
                              num_prompts=n, input_len=args.input_len,
                              output_len=args.output_len, max_concurrency=conc,
                              request_rate=float("inf"), seed=0)
        s = asyncio.run(run(cfg))
        print(f"{args.label:>10} c={conc:<3} out={s['output_throughput']:7.1f} tok/s  "
              f"TTFT med={s['median_ttft_ms']:7.1f} ms  TPOT med={s['median_tpot_ms']:6.2f} ms  "
              f"p99 TPOT={s['p99_tpot_ms']:6.2f} ms", flush=True)
        with open(args.out, "a") as f:
            f.write(json.dumps(s) + "\n")


if __name__ == "__main__":
    main()
