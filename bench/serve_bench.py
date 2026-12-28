"""Serving benchmark for ANY OpenAI-compatible server (mini-vllm or vLLM).

Modeled on vLLM's benchmarks/benchmark_serving.py "random" dataset:
every request sends `input_len` random token ids, asks for exactly
`output_len` tokens (ignore_eos), and streams the answer.

    python -m bench.serve_bench --base-url http://127.0.0.1:8000 \
        --num-prompts 200 --input-len 256 --output-len 256 --max-concurrency 32

Metrics (same definitions as vLLM):
    TTFT  time to first token
    TPOT  time per output token after the first = (latency - TTFT) / (out - 1)
    ITL   inter-token latency: gap between consecutive streamed chunks
"""

import argparse
import asyncio
import json
import random
import statistics
import time

import httpx


def percentile(xs, p):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


async def one_request(client, url, model, prompt, output_len):
    payload = {"model": model, "prompt": prompt, "max_tokens": output_len,
               "temperature": 0.0, "ignore_eos": True, "stream": True,
               "stream_options": {"include_usage": True}}
    start = time.perf_counter()
    ttft, last, itl, out_tokens = None, start, [], None
    async with client.stream("POST", url, json=payload) as r:
        r.raise_for_status()
        async for line in r.aiter_lines():
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            body = json.loads(data)
            if body.get("usage"):
                out_tokens = body["usage"]["completion_tokens"]
            if body.get("choices") and body["choices"][0].get("text"):
                now = time.perf_counter()
                if ttft is None:
                    ttft = now - start
                else:
                    itl.append(now - last)
                last = now
    latency = time.perf_counter() - start
    out_tokens = out_tokens or output_len
    tpot = (latency - ttft) / (out_tokens - 1) if out_tokens > 1 else 0.0
    return {"ttft": ttft, "tpot": tpot, "itl": itl, "latency": latency, "out": out_tokens}


async def run(args):
    rng = random.Random(args.seed)
    # Random token ids from the "normal text" part of Qwen's vocab.
    prompts = [[rng.randint(1000, 100000) for _ in range(args.input_len)]
               for _ in range(args.num_prompts)]
    url = args.base_url.rstrip("/") + "/v1/completions"
    sem = asyncio.Semaphore(args.max_concurrency)
    limits = httpx.Limits(max_connections=args.max_concurrency + 8)

    async with httpx.AsyncClient(timeout=None, limits=limits) as client:
        model = args.model
        if model is None:
            model = (await client.get(args.base_url.rstrip("/") + "/v1/models")).json()["data"][0]["id"]

        # Warm-up so we don't measure first-call overheads.
        await one_request(client, url, model, prompts[0], 8)

        async def limited(p):
            async with sem:
                return await one_request(client, url, model, p, args.output_len)

        async def schedule():
            tasks = []
            for p in prompts:
                tasks.append(asyncio.create_task(limited(p)))
                if args.request_rate != float("inf"):
                    await asyncio.sleep(rng.expovariate(args.request_rate))
            return await asyncio.gather(*tasks)

        t0 = time.perf_counter()
        results = await schedule()
        duration = time.perf_counter() - t0

    ttft = [r["ttft"] * 1000 for r in results]
    tpot = [r["tpot"] * 1000 for r in results]
    itl = [x * 1000 for r in results for x in r["itl"]]
    total_out = sum(r["out"] for r in results)
    summary = {
        "label": args.label, "base_url": args.base_url, "num_prompts": args.num_prompts,
        "input_len": args.input_len, "output_len": args.output_len,
        "max_concurrency": args.max_concurrency, "request_rate": args.request_rate,
        "duration_s": duration,
        "request_throughput": len(results) / duration,
        "output_throughput": total_out / duration,
        "total_token_throughput": (total_out + args.input_len * len(results)) / duration,
        "mean_ttft_ms": statistics.mean(ttft), "median_ttft_ms": statistics.median(ttft),
        "p99_ttft_ms": percentile(ttft, 99),
        "mean_tpot_ms": statistics.mean(tpot), "median_tpot_ms": statistics.median(tpot),
        "p99_tpot_ms": percentile(tpot, 99),
        "mean_itl_ms": statistics.mean(itl) if itl else float("nan"),
        "p99_itl_ms": percentile(itl, 99),
    }
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default=None)
    ap.add_argument("--label", default="")
    ap.add_argument("--num-prompts", type=int, default=200)
    ap.add_argument("--input-len", type=int, default=256)
    ap.add_argument("--output-len", type=int, default=256)
    ap.add_argument("--max-concurrency", type=int, default=32)
    ap.add_argument("--request-rate", type=float, default=float("inf"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="append JSON result to this file")
    args = ap.parse_args()

    s = asyncio.run(run(args))
    print(f"\n==== {s['label'] or s['base_url']} ====")
    print(f"prompts={s['num_prompts']} in={s['input_len']} out={s['output_len']} "
          f"concurrency={s['max_concurrency']} rate={s['request_rate']}")
    print(f"duration            : {s['duration_s']:.2f} s")
    print(f"request throughput  : {s['request_throughput']:.2f} req/s")
    print(f"output throughput   : {s['output_throughput']:.1f} tok/s")
    print(f"TTFT  mean/med/p99  : {s['mean_ttft_ms']:.1f} / {s['median_ttft_ms']:.1f} / {s['p99_ttft_ms']:.1f} ms")
    print(f"TPOT  mean/med/p99  : {s['mean_tpot_ms']:.2f} / {s['median_tpot_ms']:.2f} / {s['p99_tpot_ms']:.2f} ms")
    print(f"ITL   mean/p99      : {s['mean_itl_ms']:.2f} / {s['p99_itl_ms']:.2f} ms")
    if args.out:
        with open(args.out, "a") as f:
            f.write(json.dumps(s) + "\n")


if __name__ == "__main__":
    main()
