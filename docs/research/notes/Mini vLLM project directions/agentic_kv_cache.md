# Open Problems in KV Cache Management for Agentic and Multi-Turn LLM Workloads (as of Dec 2026)

Note on sourcing: items marked [bg] are well-known background papers cited by their arXiv IDs from prior knowledge. They were not re-fetched this session, and their figures are the authors' own claims. Everything else was retrieved this session (Dec 2026). Most 2026 arXiv items are preprints whose numbers have not been independently replicated.

## Q1. How do agentic workloads stress inference differently from single-shot chat? What do traces show?

### Takeaway
Agentic traffic is dominated by prefill of very long, mostly cached, append-only contexts. Each request has a tiny uncached delta and a short output, and there are idle gaps between calls. Tool gaps are short (seconds) and almost always hit the cache. Human pauses are long (about 1.5 min median) and are where most misses happen. Rare context mutations such as compaction or edits cause most of the fresh prefill. Benchmarks like SWE-Bench understate all of these effects by several times.

### Cited Findings
- FreeInference production coding-agent trace (Harvard, "From Requests to Sessions", arXiv 2612.11778): about 12K sessions, about 1.2M requests, about 209B input tokens over 3.7 months, 13 agent harnesses. The trace is public, with block-level prefix hashes for replay but no message text. — [Harvard blog](https://systems.seas.harvard.edu/blog/agentic-traces-freeinference/); [GitHub trace](https://github.com/HarvardMadSys/freeinference_agentic_trace); [arXiv 2612.11778](https://arxiv.org/pdf/2612.11778)
- Same trace: cached input is 97.4% of input-token volume. Median input per request is 129.1K tokens, of which only about 491 are uncached. Median output is about 227 tokens, roughly 570 input tokens per output token. — [Harvard blog](https://systems.seas.harvard.edu/blog/agentic-traces-freeinference/)
- Mean cache hit ratio by preceding gap: about 97.5% after tool steps, 92% after ask-user tools, 91% after subagent gaps, 84% after user idle. Median gap is 1.8 s after a tool step and 96.5 s after a user turn. — [Harvard blog](https://systems.seas.harvard.edu/blog/agentic-traces-freeinference/)
- Session time breakdown: user idle 50.3%, tools 21.7%, decode 18.1%, prefill 9.9%. — [Harvard blog](https://systems.seas.harvard.edu/blog/agentic-traces-freeinference/)
- Context mutations occur in only 4% of step transitions but cause 62.5% of fresh prefill under infinite retention. Context grows mostly by appending. — [Harvard blog](https://systems.seas.harvard.edu/blog/agentic-traces-freeinference/)
- Retention: 15-minute retention minimizes provider cost (0.42x the 1-minute baseline). One-day retention captures nearly all reuse but needs 25.6x the storage. In SWE-Bench, 5-minute retention is within 3% of optimal, while production needs about a one-day window. Production sessions are about 9.4x longer (median 30.2 min vs 3.2 min) with 5.1x larger inputs than the benchmark. — [Harvard blog](https://systems.seas.harvard.edu/blog/agentic-traces-freeinference/)
- The blog's stated implications: cache management should be session-aware (tool loop vs user pause), harnesses should expose pause, finish and mutation signals, and serving should optimize the cost of serving hits, not just reduce misses. — [Harvard blog](https://systems.seas.harvard.edu/blog/agentic-traces-freeinference/)
- Microsoft M365 traces (Deep Research, Enterprise Assistant, Coding Agent, Enterprise Chat; over 121M model calls):
  - In Deep Research, median context grows from about 10K to 68K tokens by the 30th call, and about 80% of context tokens are served from the prefix cache.
  - Holding all live sessions would need an estimated 501.8 TB of HBM, while inference occupies only 5.6% of retention time.
  - A 1-hour idle cap cuts the memory ceiling by 3.6x, while calls that recompute rise only from 4.07% to 4.53%.
  — [arXiv 2610.22863](https://arxiv.org/abs/2610.22863)
- Continuum (arXiv 2511.02230): waiting time can be up to 58.2% of an agentic program's total delay because of scheduling bubbles. Engines evict a finished request's KV when others are waiting, which breaks cross-turn reuse. — [arXiv 2511.02230](https://arxiv.org/html/2511.02230v2)
- NVIDIA Dynamo's analysis:
  - Claude Code sessions get 85–97% cache hits after the first call. One 42-call session had an 11.7x read/write ratio.
  - Reasoning blocks are about 40% of generated tokens and become near-zero reuse once the reasoning loop closes.
  - Tool pauses run 2–30 s. A summarization example compressed about 175K tokens to about 40K.
  - Many of these numbers come from managed API providers, not Dynamo deployments.
  — [Dynamo agentic inference blog](https://docs.nvidia.com/dynamo/v1.0.0/blog/agentic-inference.md)
- Other characterizations:
  - TraceLab (arXiv 2606.30560) reports that tool latency and human think time are significant and that prefix-cache management under them needs more research. — [TraceLab](https://arxiv.org/pdf/2606.30560)
  - "Agentic AI Workload Characterization" (arXiv 2605.26297) traces serving plus tool execution end to end. — [arXiv 2605.26297](https://arxiv.org/html/2605.26297v2)
  - The UT Austin "Storage View of KV Cache" covers 11 workloads and argues that current stores use workload-agnostic LRU and fixed TTLs. — [UT Austin](https://www.cs.utexas.edu/~vijay/papers/kv-cache-analysis.pdf)
- Subagents appear in 10.4% of sessions, and 67% of subagent calls are synchronous. 84.5% of tool-calling requests issue only one call. — [Harvard blog](https://systems.seas.harvard.edu/blog/agentic-traces-freeinference/)

### Inferences
- For a small engine, the workload to optimize is "very long prefix, small delta, short decode, with gaps." That makes prefill avoidance and TTFT on cache hits the main metrics, not decode throughput.
- The dominant miss sources are (a) long human pauses and (b) context mutations or compaction. Tool gaps are largely solved if KV is simply not evicted immediately.

### Gaps
- I could not open the full PDFs of 2612.11778, 2610.22863 or 2611.25112 (the fetch returned binary), so the numbers above come from the abstract or blog.
- I found no public trace data for small or local-model agent workloads.

## Q2. Prefix caching, offloading and tiering, and session-aware retention: what exists and what is unsolved?

### Takeaway
Exact-prefix caching (radix tree or hashed blocks) plus GPU→CPU→SSD tiering is mature and widely deployed. What remains open:
- when to retain, demote or prefetch, given knowledge of tool-call and session timing;
- portable retention APIs and contracts;
- placement and routing;
- handling context mutation;
- safe non-prefix reuse.

### Cited Findings
- [bg] SGLang RadixAttention keeps KV in a radix tree with LRU eviction for automatic prefix reuse. — [arXiv 2312.07104](https://arxiv.org/abs/2312.07104). [bg] vLLM Automatic Prefix Caching hashes KV blocks. — [vLLM docs](https://docs.vllm.ai/en/latest/design/prefix_caching.html)
- [bg] CachedAttention / AttentionStore (USENIX ATC 2024) saves multi-turn conversation KV to a host/disk hierarchy with layer-wise prefetch and scheduler-aware eviction. — [arXiv 2403.19708](https://arxiv.org/abs/2403.19708). [bg] Mooncake (Kimi) is a KV-centric disaggregated architecture with a distributed KV pool. — [arXiv 2407.00079](https://arxiv.org/abs/2407.00079)
- NVIDIA Dynamo:
  - KVBM is a unified memory layer and write-through cache for vLLM and TRT-LLM, and SGLang HiCache extends KV to host memory. — [Dynamo KVBM guide](https://docs.nvidia.com/dynamo/v1.0.2/components/kvbm/kvbm-guide.md); [Dynamo agents guide](https://docs.nvidia.com/dynamo/v1.0.0/user-guides/agents)
  - Dynamo adds `nvext.agent_hints` (priority, expected output length, speculative_prefill) and `cache_control` (ephemeral TTL pinning, matching Anthropic's API). Pinned HiCache nodes are demoted to host memory instead of deleted. — [Dynamo agentic blog](https://docs.nvidia.com/dynamo/v1.0.0/blog/agentic-inference.md)
- Dynamo's own stated limitations and future work:
  - The hints API is v1 and still evolving.
  - Retention is local to one worker; cross-storage pins are not built yet.
  - Prefetch hooks are in development.
  - There is no settled design for session-level tagging of subagent KV.
  - Ephemeral KV (subagent output, closed reasoning, pre-summarization history) should be evicted first.
  — [Dynamo agentic blog](https://docs.nvidia.com/dynamo/v1.0.0/blog/agentic-inference.md)
- Continuum / CacheTTL (Li et al., incl. Stoica; ICLR 2026 submission):
  - Pins a request's KV in GPU memory for a TTL derived from predicted tool duration and turn count. If the TTL expires, the KV is evicted, which keeps the system robust to mispredictions.
  - Combined with program-level FCFS, it reports 1.12–3.66x lower delay and 1.10–3.22x higher throughput (SWE-Bench, BFCL; Llama-3.1 8B/70B).
  - Built in about 1K lines on vLLM.
  - It critiques InferCept for static preservation and Autellix for end-of-turn eviction.
  — [arXiv 2511.02230](https://arxiv.org/html/2511.02230v2); [ICLR page](https://iclr.cc/virtual/2026/10012473)
- TripleKV (Jaiswal et al., UIUC/IBM; arXiv 2611.25112v2, Nov 2026):
  - The blocks a returning agent needs are known in advance; only the timing is uncertain. A tool-aware latency predictor prefetches SSD→DRAM. It deduplicates DRAM copies of GPU-resident blocks and uses a victim cache.
  - Critical-path SSD reads drop from 45–76% of requests to under 10%. P95 TTFT is up to 49% lower than vLLM with DRAM and SSD tiers, and 1.5–7x lower than recent agent-aware systems.
  — [arXiv 2611.25112](https://arxiv.org/abs/2611.25112)
- KV residency study (Microsoft, arXiv 2610.22863):
  - At 1/10 of peak memory demand, the share of Deep Research calls that recompute is 63% under LRU, 31% under clairvoyant furthest-next-use, and 13.6% under multi-resolution retention, which compresses the LRU session's KV to int4 instead of evicting it.
  - When a session's next call lands on a different deployment, reuse drops from 89% to 29%.
  - Treating KV as deployment-local raises the recompute floor from 5.4% to 20.2%.
  - The authors plan to release AgenticTraceSim and a residency replay framework.
  — [arXiv 2610.22863](https://arxiv.org/abs/2610.22863)
- Retention API and contract gap: "Resident KV Claims" (arXiv 2605.24259, May 2026) argues that priority, duration, offload and routing knobs define no portable contract for future-reuse state under pressure.
  - In vLLM probes, active allocation can silently evict "retained" blocks.
  - A prototype with hard claims turns that silent loss into an explicit, attributable refusal of the active request.
  - The paper explicitly does not claim a speedup.
  - It also references an emerging vLLM retention RFC that proposes token-range priority and duration, with eviction priority separated from scheduling priority. I did not find the RFC link.
  — [arXiv 2605.24259](https://arxiv.org/abs/2605.24259)
- Non-prefix reuse:
  - CacheBlend reuses KV chunks at non-prefix positions by selectively recomputing a subset of tokens. It reports 2.2–3.3x lower TTFT and 2.8–5x higher throughput versus full recompute (RAG/QA). The code lives under LMCache. — [arXiv 2405.16444](https://arxiv.org/abs/2405.16444)
  - KV-Repurpose (arXiv 2610.13060) characterizes when naive non-prefix reuse preserves quality and when it fails. It notes that mainstream engines still support only exact-prefix reuse. — [KV-Repurpose](https://arxiv.org/pdf/2610.13060)
  - Tessera (arXiv 2609.32999) does demand-driven KV management for RAG serving. — [Tessera](https://arxiv.org/pdf/2609.32999)
  - KV-LTM (arXiv 2611.21998) keeps persistent per-session KV as long-term memory for assistants, using prefix-exact reuse only. — [KV-LTM](https://arxiv.org/pdf/2611.21998)
- Context mutation and compaction (very active in late 2026):
  - More than 90% of harness rewrites invalidate resident KV.
  - Batched observation masking keeps 95–98% prefix reuse while cutting context by up to 50%.
  - ObsDrop releases stale tool-observation KV while keeping the logical prefix.
  - RECAP compacts only when the cache has already expired.
  - CliffCompaction invalidates the cache only at compaction points.
  - CARTA coordinates admission, compaction and eviction under memory limits.
  - Callo speculatively decodes on invalidated KV.
  - Aggron compresses agent KV during head-of-line stalls.
  — [CliffCompaction 2609.26779](https://arxiv.org/pdf/2609.26779); [Persistent Context Graphs / RECAP 2609.40118](https://arxiv.org/pdf/2609.40118); [CARTA 2612.14381](https://arxiv.org/pdf/2612.14381); [Callo 2611.18459](https://arxiv.org/pdf/2611.18459); [Aggron 2611.26435](https://arxiv.org/pdf/2611.26435); [Cache Engineering for Agents 2610.28577](https://arxiv.org/pdf/2610.28577); [ObsDrop / batched masking](https://www.researchsquare.com/article/rs-11684582). These come from search snippets only; individual papers were not opened.

### Inferences
- Open problems in priority order, judged by how often recent papers recur on them:
  1. Retention and eviction driven by gap type (tool vs human), with predicted return time. Continuum, TripleKV and the Harvard trace all point here.
  2. Degrading instead of evicting: compress idle sessions to int4 rather than dropping them (the 13.6% vs 63% result).
  3. Making cache mutation cheap or avoidable (compaction-aware KV).
  4. Retention-API semantics and observability.
  5. Cross-node placement. This one is not relevant to a single GPU.
- Non-prefix reuse (CacheBlend) matters more for RAG than for append-only agent loops.

### Gaps
- I did not verify current LMCache or Mooncake feature status in their own docs this session.
- I found no direct link to a vLLM retention RFC.

## Q3. KV compression, quantization and eviction: adoption in production engines and gaps

### Takeaway
FP8 KV cache is the de facto production default; quantized KV (e.g. TurboQuant variants) is reportedly entering vLLM. Token-eviction methods (H2O, StreamingLLM, SnapKV, PyramidKV) remain mostly research or hand-integrated. For agentic workloads they interact badly with prefix caching, because a pruned KV is query-specific and not reusable. Two directions are just emerging: compressing idle-session KV for retention, and compression that is safe under prefix sharing.

### Cited Findings
- [bg] H2O (heavy-hitter eviction) — [arXiv 2306.14048](https://arxiv.org/abs/2306.14048); StreamingLLM (attention sinks) — [arXiv 2309.17453](https://arxiv.org/abs/2309.17453); SnapKV — [arXiv 2404.14469](https://arxiv.org/abs/2404.14469); KIVI (2-bit asymmetric KV quantization) — [arXiv 2402.02750](https://arxiv.org/abs/2402.02750); PyramidKV — [arXiv 2406.02069](https://arxiv.org/abs/2406.02069).
- FP8 E4M3 KV (`--kv-cache-dtype fp8`) is described as the best default as of May 2026, with about 2x compression. vLLM reportedly merged TurboQuant KV variants, and SGLang support is WIP. This comes from an unofficial GitHub landscape document that I did not verify against upstream. — [turboquant LANDSCAPE_2026](https://github.com/OnlyTerp/turboquant/blob/master/LANDSCAPE_2026.md)
- KVCC (arXiv 2612.16243) "compiles" KV optimizations into engines. It lists SnapKV as hand-integrated in vLLM and SGLang and reports that token eviction raises output throughput by up to 3.28x on vLLM and 3.05x on SGLang (LongBench). Those are the paper's numbers, not vendor statements. — [KVCC](https://arxiv.org/pdf/2612.16243)
- Microsoft residency study: multi-resolution retention (int4 for cold sessions) cut recompute from 63% (LRU) to 13.6% at a tight budget, beating even the clairvoyant eviction oracle (31%). — [arXiv 2610.22863](https://arxiv.org/abs/2610.22863)
- 2026 eviction research is still active:
  - EVICPRESS: joint compression and eviction — [EVICPRESS](https://arxiv.org/pdf/2512.14946)
  - AutoCache: agentic search for prefix-cache compression — [AutoCache](https://arxiv.org/pdf/2612.03651)
  - Layer-wise eviction design space — [arXiv 2606.15157](https://arxiv.org/pdf/2606.15157)
  - Mid-depth layer scoring — [arXiv 2611.02230](https://arxiv.org/pdf/2611.02230)
  - Monte Carlo eviction — [arXiv 2610.07643](https://arxiv.org/pdf/2610.07643)
  - KV offloading for context-intensive tasks — [arXiv 2604.08426](https://arxiv.org/pdf/2604.08426)
- Dynamo: reasoning tokens (about 40% of output) have near-zero reuse after the loop closes, which makes them natural candidates for early eviction. — [Dynamo agentic blog](https://docs.nvidia.com/dynamo/v1.0.0/blog/agentic-inference.md)

### Inferences
- The gap is lifecycle-aware compression: keep the active turn in full precision, demote idle-session KV to int8/int4 (or partially prune it), and restore on return. Evaluating this needs both a TTFT/recompute metric and a quality metric.
- Query-aware pruning (SnapKV) conflicts with prefix reuse across turns. This is likely why production engines avoid it.

### Gaps
- I did not find official vLLM or SGLang docs confirming the SnapKV or TurboQuant status.

## Q4. Program-aware and workflow-aware serving

### Takeaway
Systems now exist that schedule whole agent programs (Autellix, Parrot, the SGLang frontend) or use workflow graphs to drive eviction and prefetch (KVFlow, PBKV). Their limitations:
- They assume a known or predictable workflow structure, or a harness that cooperates.
- Most are evaluated on synthetic or benchmark workloads, which production traces show are 5–10x shorter.
- Most mainly target multi-GPU, multi-tenant clusters.

### Cited Findings
- [bg] Parrot (OSDI 2024) exposes "semantic variables" so the engine can see dependencies between LLM calls. — [arXiv 2405.19888](https://arxiv.org/abs/2405.19888). [bg] InferCept (ICML 2024) preserves, swaps or discards KV during "interceptions" such as tool calls. — [arXiv 2402.01869](https://arxiv.org/abs/2402.01869)
- Autellix (Feb 2025):
  - Treats programs as the scheduling unit, with PLAS for single-threaded and ATLAS for multi-threaded programs. Both are non-clairvoyant and attack program-level head-of-line blocking.
  - Adds a locality-aware load balancer.
  - Claims 4–15x program throughput over vLLM at the same latency.
  - Continuum criticizes its end-of-turn eviction.
  — [arXiv 2502.13965](https://arxiv.org/abs/2502.13965); [Continuum](https://arxiv.org/html/2511.02230v2)
- KVFlow (NeurIPS 2025):
  - An Agent Step Graph gives each agent a steps-to-execution value. Agents furthest from execution are evicted first, and KV for next-step agents is prefetched CPU→GPU in the background.
  - Reports up to 1.83x (single workflow) and 2.19x (concurrent) speedups over SGLang HiCache.
  - Successor PBKV (NeurIPS 2026, arXiv 2605.06472) handles dynamic workflows with prediction. It reports up to 1.85x over LRU and 1.26x over KVFlow.
  — [arXiv 2507.07400](https://arxiv.org/html/2507.07400v1); [PBKV](https://arxiv.org/pdf/2605.06472)
- Continuum: tool-call TTL plus program-level FCFS (details in Q2). — [arXiv 2511.02230](https://arxiv.org/html/2511.02230v2)
- Dynamo: agent hints carry priority and expected output length. Priority tagging cut p50 TTFT by up to 63% under moderate memory pressure, and an online-learning router cut p50 TTFT by 4x. — [Dynamo agentic blog](https://docs.nvidia.com/dynamo/v1.0.0/blog/agentic-inference.md)
- Harvard trace: in 10.4% of sessions with subagents, the slowest sibling can take more than 5x as long as the fastest, so straggler coordination is still open. — [Harvard blog](https://systems.seas.harvard.edu/blog/agentic-traces-freeinference/)

### Inferences
- Common limitations: they rely on predictors (tool latency, next agent) whose errors are handled only by TTL fallbacks, few evaluate on real human-in-the-loop traces, and the interface between harness and engine (what signals to send) is not standardized.

### Gaps
- I found no study of program-aware scheduling at single-user or local scale.

## Q5. Feasibility on one consumer GPU with a 0.5B–1.5B model; benchmarks and metrics

### Takeaway
Session- and tool-aware KV lifecycle management is very feasible: retain, demote to CPU or int4, prefetch on predicted return, and handle compaction. A small model makes KV cheap per token, so the developer must create artificial memory pressure (cap the KV pool) and replay realistic traces. The convincing deliverable is a trace-driven comparison against LRU and fixed TTL on recompute tokens and TTFT, with a quality check for any lossy step.

### Cited Findings
- Continuum needed only about 1K lines of Python on vLLM, so the mechanism is small. — [arXiv 2511.02230](https://arxiv.org/html/2511.02230v2)
- The public FreeInference trace includes block-level prefix hashes and inter-request gaps for replaying KV reuse. — [GitHub trace](https://github.com/HarvardMadSys/freeinference_agentic_trace)
- Microsoft plans to release AgenticTraceSim plus a residency replay framework. — [arXiv 2610.22863](https://arxiv.org/abs/2610.22863)
- The metrics used in the literature:
  - share of calls or tokens recomputed (63% → 13.6%) — [2610.22863](https://arxiv.org/abs/2610.22863)
  - P95 TTFT and the share of requests with critical-path storage reads — [TripleKV](https://arxiv.org/abs/2611.25112)
  - per-program delay and throughput — [Continuum](https://arxiv.org/html/2511.02230v2)
  - hit ratio by gap type, and storage cost vs retention window — [Harvard blog](https://systems.seas.harvard.edu/blog/agentic-traces-freeinference/)

### Inferences (feasibility analysis; my reasoning, not sourced)
- KV size for Qwen2.5-0.5B: 24 layers, 2 KV heads, head dim 64, so 24 × 2 × 2 × 64 × 2 B ≈ 12 KB per token in fp16. 1M tokens is about 12 GB. Qwen2.5-1.5B (28 layers, 2 KV heads, head dim 128) is about 28 KB per token. These dimensions are from model configs as I recall them, so verify against config.json.
  - Consequence: on an 8–16 GB card, a few dozen concurrent 30–100K-token agent sessions already overflow memory. Realistic pressure is achievable, especially with an artificial cap on the GPU KV pool.
- Ranked project candidates for mini-vllm:
  1. **Gap-aware retention plus tiering.** Use a paged KV pool with a block-hash prefix cache. Sessions are tagged active-tool-wait, user-wait or done, with a TTL or predicted return time. Idle sessions are demoted GPU → pinned CPU RAM (→ disk optionally), and prefetched when a tool-result request is predicted or announced.
     - Baselines: no cache, LRU prefix cache, fixed TTL (Continuum-style), and the oracle.
     - Metrics: recompute tokens, TTFT p50/p95, hit rate split by gap type, GPU-memory-seconds.
     - This combines Continuum and TripleKV at small scale. It is novel at the "harness-signal API" level, since Dynamo's hints and the vLLM RFC remain unsettled.
  2. **Multi-resolution retention.** Quantize cold-session KV to int8/int4 (KIVI-style per-channel K, per-token V) instead of evicting it, and dequantize on return.
     - Measure recompute avoided vs quality drift: perplexity or exact-match on continued generation, or greedy-output agreement against full-precision KV.
     - This directly reproduces the Microsoft finding on a single GPU.
  3. **Compaction-aware caching.** Implement ObsDrop-style "drop stale tool-observation KV while keeping logical positions," or measure batched-compaction policies against prefix-reuse loss.
     - This is very current, and small models make quality testing cheap.
  4. **Retention API with explicit claims.** An OpenAI-compatible extension, e.g. `cache_control` with ttl/priority plus a session_id, with observable eviction events (in the spirit of Resident KV Claims).
     - Cheap to build and good for an engine demo, but weak as a performance result on its own.
- Lower priority on one GPU: cross-node routing and placement, disaggregated prefill, RDMA tiering (Mooncake, Dynamo KVBM). CacheBlend-style non-prefix reuse is feasible but needs RoPE re-rotation and selective recompute, and its benefit is mainly for RAG, not append-only agents.
- Benchmark harness idea:
  - Replay the FreeInference trace's structure (gaps, context growth, prefix hashes) with synthetic tokens, scaled down. Alternatively, run a real tool-calling loop (e.g. a SWE-style or BFCL-style agent) driven by Qwen2.5-Instruct, with injected tool latencies drawn from the trace distributions.
  - Report the share of prefill tokens avoided, TTFT distributions per gap type, and memory-time cost.
  - Use Windows/consumer-GPU caveats as limitations. Pinned-memory transfer bandwidth over PCIe needs measuring, because it determines whether CPU-tier reload beats recompute for a 0.5B model. This crossover is a genuine, measurable question: for tiny models recompute is cheap, so tiering may only pay off for long contexts.

### Gaps
- I found no published result on the reload-vs-recompute crossover for sub-2B models on consumer PCIe GPUs. It would be a worthwhile measurement.
- I found no small-model agentic benchmark designed specifically for KV lifecycle studies.
