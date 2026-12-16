# Open Problems in LLM Serving: Scheduling, SLOs, Fairness, Multi-Tenancy (incl. Multi-LoRA), Preemption, Observability (as of Dec 2026)

Scope note: About 15 searches and fetches, mostly arXiv abstracts or HTML and search-result snippets. Numbers quoted from papers are the authors' own claims and were not independently verified. Items marked "(older)" are from 2024 or earlier and are background.

## 1. SLO/latency-aware scheduling: what's solved in production engines, and what's still open?

### Takeaway
Production engines have the basic tools: chunked prefill, FCFS plus a static priority policy, and prefill/decode disaggregation. They do not ship SLO-driven scheduling: per-request deadlines, length-aware ordering with starvation control, or SLO-aware admission. Research keeps producing schedulers that combine length prediction with SLOs, which suggests the problem is still open. The metrics themselves (TTFT/TPOT vs. "smooth goodput") are also contested, and that gives a small engine a cheap angle.

### Cited Findings
- (older) DistServe (OSDI'24) defines **goodput**: the request rate served while meeting both TTFT and TPOT SLOs. It disaggregates prefill and decode onto separate GPUs and reports up to 7.4x more requests or 12.6x tighter SLOs. It argues that colocated systems must favor one latency or over-provision — [DistServe arXiv](https://arxiv.org/abs/2401.09670); [OSDI PDF](https://usenix.org/system/files/osdi24-zhong-yinmin.pdf)
- (older) Sarathi-Serve uses chunked prefills to build "stall-free" batches. New prefills join a batch without pausing ongoing decodes, and a per-iteration token budget caps the interference. The cost is a marginal increase in TTFT — [Sarathi-Serve arXiv](https://arxiv.org/html/2403.02310v1)
- vLLM V1 supports FCFS and **priority** scheduling (`--scheduling-policy`). Priority mode orders by a user-supplied priority value, with arrival time breaking ties — [vLLM V1 guide](https://docs.vllm.ai/en/stable/usage/v1_guide/); [scheduler config](https://docs.vllm.ai/en/v0.10.2/api/vllm/config/scheduler.html)
- In a March 2025 vLLM forum thread, maintainers said V1 chunked prefill is "currently FCFS, but we plan to support more scheduling policies." A user asked how long prefills avoid starvation under shortest-first; no maintainer answer was found — [vLLM forum](https://discuss.vllm.ai/t/v1-chunked-prefill-scheduling-policy-how-prefill-would-be-scheduled/146)
- An arXiv paper (2606.09061, mid-2026) notes that shortest-prefill-first "can indefinitely delay long requests when short requests keep arriving." It proposes aging-based ordering of prefill chunks. This is academic work, not merged into vLLM as far as found — [Fairness-Aware and Latency-Controllable Scheduling for Chunked-Prefill](https://arxiv.org/pdf/2606.09061)
- (older) "Efficient LLM Scheduling by Learning to Rank" (2024) ranks requests by predicted *relative* output length to approximate SJF and reduce head-of-line blocking, instead of predicting exact lengths — [arXiv 2408.15792](https://arxiv.org/pdf/2408.15792)
- SLO-Aware Scheduling (arXiv 2504.14966, 2025) maps each request to a priority using its SLO, input length, and predicted output length, solved with simulated annealing. Its length predictor is only a per-task mean and std of past outputs, and the authors say a better predictor would help — [arXiv 2504.14966](https://arxiv.org/html/2504.14966v2)
- Tempo (arXiv 2504.20068, 2025) serves mixed SLO requirements that depend on the application, and refines imprecise response-length estimates online — [Tempo](https://arxiv.org/html/2504.20068v1)
- SCORPIO (arXiv 2505.23022) targets heterogeneous TTFT/TPOT SLOs through queue management, admission control, and batching — [SCORPIO PDF](https://arxiv.org/pdf/2505.23022v1.pdf)
- ARES (arXiv 2510.13668) predicts *remaining* length from the LLM's hidden states. It claims 49.42% lower MAE than prior predictors and uses the prediction to reschedule decode work under P/D disaggregation — [ARES](https://arxiv.org/html/2510.13668v1)
- "Revisiting SLOs and System Level Metrics" (Wang et al., NJU/Alibaba, rev. Oct 2025) makes three claims:
  - TPOT is too loose: one long mid-stream stall gets averaged away. TBT is too strict: it penalizes stalls users wouldn't notice.
  - A "delay every token to the TBT threshold" trick games TBT-based SLO attainment while making every token arrive later.
  - It proposes reading-speed deadlines d_i = V·i, plus **user idle latency** and **smooth goodput**, which gives partial credit instead of rewarding abandoned requests. Chunked prefill reaches peak smooth goodput at a higher QPS than vanilla vLLM.
  - Experiments used vLLM 0.6.3, Llama-3.1-8B and Qwen2.5-14B on an A100, with ShareGPT and LooGLE workloads.
  — [arXiv 2410.14257v2](https://arxiv.org/html/2410.14257v2)

### Inferences
- These parts are largely solved in production engines: continuous batching, chunked prefill, static priority, and P/D disaggregation. These parts are open:
  - (a) deadline/SLO-aware ordering inside a single engine,
  - (b) length-predictor quality and how robust schedulers are to prediction error,
  - (c) starvation-free SJF approximations under chunked prefill,
  - (d) SLO-aware admission control and load shedding,
  - (e) agreeing on the right user-facing metric.
- Disaggregation (DistServe, Mooncake) needs multiple GPUs. It is out of scope on one consumer GPU and should not be the project's focus.
- A single-GPU engine with a 0.5B model can still show the scheduling effects. With a small model, prefill of long prompts is cheap per token but still blocks decodes in a naive engine, so head-of-line blocking can be shown by mixing long and short prompts.
- Likely the most feasible differentiated contribution is a pluggable scheduler: FCFS vs. priority vs. predicted-SJF vs. EDF on per-token deadlines vs. EDF with aging. It would be evaluated on goodput, SLO attainment, *and* smooth goodput or user-idle-latency, and it would explicitly test sensitivity to predictor error (inject noise into an oracle length).

### Gaps
- I could not confirm the exact state of SGLang or TensorRT-LLM scheduler policies (priority, SLO-aware) as of late 2026; no sources were retrieved for them.
- No vLLM RFC number was found for SLO- or deadline-aware scheduling. Whether aging or fairness logic was merged into the V1 scheduler is unverified.
- I found no independent head-to-head evaluation of the length-prediction schedulers on common traces.

## 2. Fairness, multi-tenant isolation, and preemption: where are the gaps?

### Takeaway
Fairness research has moved from long-run token-count fairness (VTC, 2024) toward multi-objective and latency-level fairness. The latest example is Token Latency Fairness (Sep 2026), which argues that throughput fairness still lets noisy neighbors cause token-latency spikes. Preemption policy is still decided heuristically. vLLM V1 defaults to recompute, and papers argue for per-preemption cost models. Both areas are open, and both can be benchmarked on one GPU.

### Cited Findings
- (older) VTC, from "Fairness in Serving LLMs" (2024): defines fairness with a cost function weighted over input and output tokens, and adds a Virtual Token Counter fair scheduler to continuous batching — [arXiv 2401.00588](https://arxiv.org/html/2401.00588v2)
- FairServe (arXiv 2411.15997) analyzes real traffic from a Microsoft multi-tenant platform. It proposes a Weighted Service Counter that favors the clients who have received the least service, plus abuse prevention — [arXiv 2411.15997](https://arxiv.org/html/2411.15997v1)
- Equinox (arXiv 2508.16646, Aug 2025) argues that token count can't be a universal fairness metric because serving metrics conflict. It proposes multi-objective fairness and claims, relative to VTC, up to 1.3x throughput, 60% lower TTFT, and 13% higher fairness at 94% GPU utilization on production traces — [Equinox](https://arxiv.org/html/2508.16646v1)
- ExFairS (AAAI 2026) proposes "experiential fairness," which combines per-user SLO compliance with resource-based measures. It describes VTC and DLPM as max-min approximations, with DLPM trading some fairness for prefix-cache locality — [AAAI paper](https://ojs.aaai.org/index.php/AAAI/article/view/40946/44907)
- Token Latency Fairness / FairInference (Bali, Ponnapalli, Wang, Crooks, Shenker, Zaharia; arXiv 2609.18112, Sep 16 2026):
  - Problem: long-run throughput fairness still lets heavy clients cause token-level latency spikes for well-behaved ones. Prior approaches "assume near-instantaneous redistribution of resources."
  - Guarantee: a token that takes d time in isolation takes at most d+δ under sharing.
  - Mechanism: enforced through per-token deadlines, while accounting for KV-cache memory contention.
  - The abstract gives no numbers.
  — [arXiv 2609.18112](https://arxiv.org/abs/2609.18112)
- (older) PagedAttention / vLLM paper: on preemption, the KV cache is either *swapped* to CPU or *recomputed*. Recompute can be cheaper than the original run because generated tokens are re-processed as one prompt — [arXiv 2309.06180](https://arxiv.org/pdf/2309.06180)
- vLLM V1 uses recompute as the default and preferred preemption mode because it has lower overhead than swap. Maintainers say swap is being re-evaluated (forum source, not peer-reviewed) — [vLLM forum](https://discuss.vllm.ai/t/request-preemption-option/1672)
- CacheOPT (arXiv 2503.13773) chooses per preemption: swap when KV size exceeds an observed "sweet spot" sequence length, recompute otherwise — [arXiv 2503.13773](https://arxiv.org/html/2503.13773v2)
- "Saving GPU Hours…" (arXiv 2411.07447) finds recompute generally more efficient today. Swap could win with faster PCIe, small caches, or **multi-tenancy** — [arXiv 2411.07447](https://arxiv.org/pdf/2411.07447)
- Stream2LLM (arXiv 2604.16395, 2026) evaluates swap and recompute cost models at preemption time and picks whichever has lower predicted latency — [arXiv 2604.16395](https://arxiv.org/pdf/2604.16395)
- ConServe (arXiv 2410.01228) checkpoints KV for offline requests to host memory incrementally, so preempted requests resume without full recompute. This is an online/offline co-serving pattern — [ConServe](https://arxiv.org/pdf/2410.01228)
- (older) FastServe (arXiv 2305.05920) uses preemptive skip-join MLFQ scheduling with proactive KV swapping — [FastServe](https://arxiv.org/pdf/2305.05920)
- A Stanford CS244C (Winter 2026) course project on fair LLM serving shows this is an active student-project topic — [project PDF](https://www.scs.stanford.edu/26wi-cs244c/proj/fair_llm.pdf)

### Inferences
- The fairness field has no agreed metric: token counts (VTC), least-served (FairServe), multi-objective (Equinox), experiential/SLO (ExFairS), δ-token latency (FairInference). A small engine that implements several of these policies behind one interface and runs them on the same noisy-neighbor workloads would be a useful, differentiated artifact. Examples of such workloads: one tenant flooding long prompts, or one tenant with very long outputs.
- On a consumer GPU (e.g., 8–16 GB) with a 0.5B model, KV memory is plentiful for short contexts. To make preemption and noisy-neighbor effects show up, the engine should cap the KV block pool artificially. This is a legitimate, documented experimental knob.
- Swap vs. recompute is a good small-scale study. Consumer PCIe bandwidth, the Windows driver overhead, and the very cheap recompute of a 0.5B model will likely favor recompute. The interesting result would be finding the crossover sequence length on this hardware and implementing a CacheOPT/Stream2LLM-style cost-model chooser.
- Preemption interacts with fairness. *Whom* to preempt (newest, as in vLLM; the most over-quota tenant; the least-cost-to-recompute) is a policy choice. Small engines can explore it easily; large engines change it slowly.

### Gaps
- No quantitative results for FairInference were available from the abstract.
- I could not confirm whether vLLM or SGLang ship any per-tenant fairness or quota scheduler natively as of late 2026. The impression from the sources is that they don't, and that quotas live in gateways, but no source confirms this.
- I found no data on swap-vs-recompute crossover on consumer GPUs or Windows.

## 3. Multi-LoRA serving: adapter swapping, heterogeneous-adapter scheduling, cold starts

### Takeaway
Batched heterogeneous-LoRA kernels are solved (S-LoRA, Punica; vLLM and SGLang support). Activity in 2025–2026 has moved to cold-start and prefetching, memory-aware co-scheduling of adapters and KV cache, and serverless or cluster placement. A single-GPU engine can credibly study adapter-aware scheduling and prefetching with a small model and many synthetic adapters.

### Cited Findings
- (older) CaraServe (arXiv 2401.11240) uses CPU-assisted prefill to hide adapter cold-start latency while the adapter loads to GPU. It is the base many later systems build on — [CaraServe](https://arxiv.org/html/2401.11240v1)
- vLLM multi-LoRA uses two cache levels:
  - `max_loras` is the number of distinct adapters per batch (GPU slots); `max_cpu_loras` is an LRU cache in host memory.
  - Anyscale advises setting `max_cpu_loras` above `max_loras`.
  - A v0.12 worker raised a RuntimeError when a batch needed more distinct LoRAs than there were slots.
  - vLLM docs describe eviction inconsistently across versions.
  — [Anyscale multi-LoRA docs](https://docs.anyscale.com/llm/serving/multi-lora.md); [Ray Serve LLM multi-LoRA](https://docs.ray.io/en/latest/serve/llm/user-guides/multi-lora.html); [vLLM worker manager](https://docs.vllm.ai/en/stable/api/vllm/lora/worker_manager/)
- SGLang exposes a LoRA eviction policy (LRU default, FIFO alternative) and requires the CPU-side limit to be at least the per-batch limit — [SGLang LoRA docs](https://sgl-project.github.io/advanced_features/lora.html)
- (older) "Compress then Serve" (arXiv 2407.00066) serves thousands of LoRAs by jointly compressing them — [arXiv 2407.00066](https://arxiv.org/pdf/2407.00066)
- ServerlessLoRA (arXiv 2505.14468, May 2025) shares the backbone across LoRA functions and preloads artifacts to cut cold starts — [ServerlessLoRA](https://arxiv.org/html/2505.14468v1)
- Predictive-LoRA (arXiv 2512.20210, Dec 2025) uses an LSTM traffic predictor to prefetch adapters from host to GPU and handles memory fragmentation from swapping. It claims up to 68% lower cold-start latency — [P-LoRA](https://arxiv.org/html/2512.20210v1)
- LoRAServe (arXiv 2511.22880, Nov 2025) is a cluster orchestrator that tracks where adapters reside and fetches from peers — [LoRAServe](https://arxiv.org/pdf/2511.22880v1)
- InfiniLoRA (arXiv 2604.07173, Apr 2026) is a disaggregated multi-LoRA design that overlaps adapter loading with execution, using prefetching driven by the scheduler — [InfiniLoRA](https://arxiv.org/html/2604.07173)
- M-LoRA (IJCAI 2026) targets a **single GPU**. A memory-aware speculative scheduler predicts output length and KV/adapter demand. It claims 87% lower average per-token latency and up to 1.7x throughput — [IJCAI 2026](https://www.ijcai.org/proceedings/2026/502)
- ELORA (HPCA 2026) uses a cost model to decide which LoRAs *and* KV caches to swap in or out, and claims 45.7% lower TTFT — [ELORA PDF](https://cse.hkust.edu.hk/~weiwa/papers/elora-hpca26.pdf)

### Inferences
- Open problems in multi-LoRA serving:
  - (a) joint memory budgeting of adapter weights and KV blocks (ELORA, M-LoRA show it's live),
  - (b) prefetching or prediction of adapter demand,
  - (c) fairness across adapters or tenants when adapter popularity is skewed (adapter = tenant is natural),
  - (d) batching policy: grouping same-adapter requests helps kernel efficiency but hurts latency for rare adapters,
  - (e) cold-start TTFT spikes.
- Feasibility: Qwen2.5-0.5B LoRA adapters are tiny (a few MB at low rank). Hundreds can be generated synthetically with random weights, since quality is irrelevant to systems metrics. Popularity can follow a Zipf distribution.
- Without custom kernels, the engine could implement batched LoRA as gathered per-request matmuls in PyTorch (Punica/S-LoRA-style semantics). Performance will lag real kernels, but *scheduling* comparisons remain valid if documented.
- M-LoRA is the closest single-GPU prior work and would be the natural baseline to cite.

### Gaps
- (older, from memory, not re-fetched this session) S-LoRA (arXiv 2311.03285), Punica (arXiv 2310.18547), and dLoRA (OSDI'24) are the foundational works. Their specifics were not re-verified here.
- I could not confirm current (late 2026) vLLM multi-LoRA scheduler behavior beyond the docs. In particular, it's unclear whether the scheduler is adapter-aware (grouping or prefetch) or just LRU plus a slot limit.

## 4. Observability and explainability of serving decisions; simulators and trace-driven evaluation

### Takeaway
vLLM exposes aggregate request-phase histograms (queue, prefill, decode), a preemption counter, and optional OpenTelemetry spans. Nothing found gives a per-request causal explanation of *why* a request was slow: which other requests or policy decisions delayed it, how many times it was preempted, or what it lost to chunking. Research such as LatencyPrism and XPerf shows that decomposing request latency is valuable and still unsettled. Simulators (Vidur, LLMServingSim 2.0) exist, but Vidur's public code tracks the older vLLM V0 path.

### Cited Findings
- vLLM's metrics design docs:
  - Prometheus histograms `vllm:request_queue_time_seconds`, `vllm:request_prefill_time_seconds`, `vllm:request_decode_time_seconds`, computed from engine events. Queue time runs QUEUED→SCHEDULED; prefill runs SCHEDULED→first NEW_TOKENS.
  - A `vllm:num_preemptions_total` counter.
  - The docs describe how a preemption folds into the TTFT, prefill, or decode intervals instead of being reported separately.
  — [vLLM metrics design](https://docs.vllm.ai/en/stable/design/metrics.html); [v0.8.2 V1 metrics](https://docs.vllm.ai/en/v0.8.2/_sources/design/v1/metrics.md)
- vLLM OTel tracing is an optional extra (`vllm[otel]`). It emits span attributes such as `gen_ai.latency.time_in_model_prefill` / `time_in_model_decode`, and the tracing flag is silently ignored without the extra. NVIDIA's NeMo-RL integration notes that queue time and preemptions aren't kept in its default metric pipeline — [NeMo-RL vLLM tracing](https://docs.nvidia.com/nemo/rl/nightly/observability/vllm-tracing.html); [Dash0 blog](https://www.dash0.com/blog/observing-vllm-with-opentelemetry-and-dash0)
- LatencyPrism (Alibaba Cloud, arXiv 2601.09258, 2026) argues that request-level metrics hide internal bottlenecks. It separates scheduling overhead from on-device step time, separates workload-driven variation from true anomalies, and claims 0.98 F1 for anomaly detection — [LatencyPrism](https://arxiv.org/html/2601.09258v2)
- XPerf (arXiv 2608.20370, 2026), on agentic workloads, reports two findings. Queuing accounts for up to 69% of end-to-end latency under heavy overload, while decode dominates when the system isn't saturated. Tail latency is driven by agents that don't converge — [XPerf](https://arxiv.org/pdf/2608.20370)
- "Floor-First Triage" (arXiv 2607.05876, 2026) recommends comparing P50 TPOT to resource floors to diagnose the engine, and reserving P99 for SLO validation, because queueing sits outside the resource account — [arXiv 2607.05876](https://arxiv.org/pdf/2607.05876)
- A practitioner post traced an 11-second TTFT on a "healthy" vLLM server to a CPU-side scheduling stall and head-of-line blocking with prefix caching, which GPU metrics such as nvidia-smi could not show — [DEV Community](https://dev.to/ingero/11-second-time-to-first-token-on-a-healthy-vllm-server-e0c)
- DigitalOcean tutorial: p99 TTFT is mostly caused by queueing, batching, prompt length, KV allocation, and routing. It recommends tracing queueing and compute separately per request — [DigitalOcean](https://www.digitalocean.com/community/tutorials/debugging-p99-ttft-llm-inference)
- Vidur (Microsoft, MLSys'24) profiles operators and predicts per-batch latency with models. The authors claim under 9% latency error — [Vidur arXiv](https://arxiv.org/abs/2405.05465v1); [MSR page](https://www.microsoft.com/en-us/research/publication/vidur-a-large-scale-simulation-framework-for-llm-inference/)
- A third-party paper reports that Vidur uses a random-forest batch-latency model and that its public code "follows an earlier vLLM-V0 engine path" — [arXiv 2511.07229](https://arxiv.org/pdf/2511.07229v1)
- LLMServingSim 2.0 adds trace-driven, profile-based operator modeling. No fidelity number was found — [arXiv 2602.23036](https://arxiv.org/pdf/2602.23036v2)
- LLM-Emu (arXiv 2605.00616, 2026) emulates the native runtime using profile-driven sampling — [LLM-Emu](https://arxiv.org/pdf/2605.00616)

### Inferences
- There is a clear, under-served niche: **per-request "latency receipts" or blame attribution**. For each request, the engine would emit a timeline with:
  - queue wait, split into "waiting behind requests X, Y" and "blocked by KV memory",
  - prefill chunks and their batch co-tenants,
  - each decode step's batch size and step time,
  - preemption events and the cost of recompute or swap,
  - the policy that made each decision.
  Aggregate histograms can't answer "why was *this* request slow," and a from-scratch engine can instrument every scheduler decision cheaply. Counterfactual replay ("what would this request's TTFT have been under FCFS or with no tenant X?") is a natural extension.
- Combining the engine with a *built-in* discrete-event simulator, fit on that engine's own profiled step times, would allow simulator-vs-real validation on one GPU. That gives a convincing fidelity number (sim error %) and fast policy sweeps. It is feasible with a small model because profiling is cheap.
- Emitting OTel spans with GenAI semantic conventions would make it interoperable with Jaeger or Grafana tooling, which is a credible engineering signal.

### Gaps
- I found no tool or paper that provides per-request causal attribution of delay to specific co-scheduled requests or policy decisions. This is absence of evidence from limited searching, not proof of novelty.
- I found no independent cross-simulator fidelity comparison (Vidur vs. LLMServingSim vs. others).

## 5. Workload traces available for benchmarking

### Takeaway
Several real arrival and length traces are public: Azure LLM inference 2023 and 2024 (Splitwise/DynamoLLM), BurstGPT (Azure OpenAI, 10.31M requests over 213 days), and Mooncake (Kimi; FAST'25). They give timestamps and token counts but not prompt text, so they're usually paired with ShareGPT-like prompts. None found has tenant or adapter IDs suitable for fairness or multi-LoRA studies, so those need synthetic tenant assignment.

### Cited Findings
- Azure LLM Inference Dataset 2023 is a sample from Azure LLM services collected Nov 11, 2023, and accompanies Splitwise (ISCA'24). The Azure Public Dataset repo also hosts traces for DynamoLLM, listed as a 2024 dataset. A commit titled "Removing conversation 2024 trace" appears in a mirror, so the 2024 file's status should be checked — [Azure Public Dataset](https://www.github.com/Azure/AzurePublicDataset); [2023 trace description (mirror)](https://source-hub.etos-pro.ru/Azure/AzurePublicDataset/src/commit/84a4892dc2e15fb7751b1d7df544d9f37b49f720/AzureLLMInferenceDataset2023.md); [Splitwise](https://arxiv.org/html/2311.18677v2)
- BurstGPT: 10.31M traces from regional Azure OpenAI GPT services over 213 days. Release v1.1 has versions with and without failure records, and the authors describe scaling the trace to a target average RPS — [BurstGPT GitHub](https://github.com/hpmll/burstgpt); [BurstGPT arXiv](https://arxiv.org/html/2401.17644v5)
- Mooncake traces: a JSONL trace was open-sourced July 2024, and updated traces used in the FAST'25 paper were released Feb 2025. The URL found is a swiss-ai mirror; the canonical repo is believed to be kvcache-ai/Mooncake but was not verified — [Mooncake mirror](https://github.com/swiss-ai/Mooncake)
- The ShareGPT and LooGLE workloads are used for length distributions in SLO-metric studies — [arXiv 2410.14257v2](https://arxiv.org/html/2410.14257v2)
- FairServe analyzed real multi-tenant traffic from a Microsoft platform. It is unclear whether that trace is public — [FairServe](https://arxiv.org/html/2411.15997v1)

### Inferences
- A practical recipe:
  - arrival times and burstiness from BurstGPT or the Azure traces, scaled down to what one GPU can handle;
  - input and output lengths from the trace, clipped to the model's context;
  - prompt text from ShareGPT;
  - tenants and adapters assigned synthetically (Zipf), with documented noisy-neighbor scenarios.
- Because traces record lengths, an "oracle length" baseline is free. It is ideal for measuring how much a length predictor's error costs a scheduler.

### Gaps
- Exact schemas and licenses for each trace were not retrieved.
- I found no public trace with tenant or LoRA-adapter identifiers.

## 6. What's feasible on one consumer GPU with a 0.5B–1.5B model, and which metrics show a win?

### Takeaway
Scheduling, fairness, preemption, multi-LoRA scheduling, and observability are all policy problems. Their effects show up at small scale if memory and load are controlled (artificial KV caps, scaled traces). Disaggregation, multi-GPU placement, and kernel-level wins are not feasible or credible. The strongest differentiated options are:
- an explainable, pluggable SLO and fairness scheduler with per-request latency attribution, or
- a single-GPU multi-LoRA scheduler studying adapter/KV co-management,

both evaluated on real traces with goodput, smooth goodput, and fairness metrics, plus sensitivity to predictor error.

### Cited Findings
- Metrics used in the literature:
  - goodput under TTFT+TPOT SLOs — [DistServe](https://arxiv.org/abs/2401.09670)
  - smooth goodput and user idle latency — [arXiv 2410.14257v2](https://arxiv.org/html/2410.14257v2)
  - TTFT improvements and fairness relative to VTC — [Equinox](https://arxiv.org/html/2508.16646v1)
  - δ-bounded token-latency inflation versus isolation — [FairInference](https://arxiv.org/abs/2609.18112)
  - cold-start latency for LoRA — [P-LoRA](https://arxiv.org/html/2512.20210v1)
  - per-token latency and throughput on one GPU — [M-LoRA](https://www.ijcai.org/proceedings/2026/502)
- Single-GPU multi-LoRA is a published research setting (M-LoRA, IJCAI 2026) — [M-LoRA](https://www.ijcai.org/proceedings/2026/502)
- Recompute vs. swap tradeoffs depend on hardware (PCIe) and multi-tenancy — [arXiv 2411.07447](https://arxiv.org/pdf/2411.07447)

### Inferences
Ranked candidate directions for mini-vllm (author's judgment):

1. **"Why was my request slow?": an explainable scheduler.** Feasibility: high. Differentiation: high.
   - Per-request latency receipts that attribute queue, prefill, decode, and preemption time, including which co-tenants or decisions caused the delay.
   - Counterfactual replay under alternative policies.
   - OTel export.
   - Demonstrated by injecting known pathologies (long-prompt flood, KV pressure, a starving SJF policy) and showing the tool attributes them correctly. Report attribution accuracy against injected ground truth.
2. **SLO-aware scheduling with honest predictor-error analysis.** Feasibility: high.
   - Compare FCFS, priority, predicted-SJF (learning-to-rank style, e.g., a tiny classifier on prompt features or the 0.5B model's own hidden state, as in ARES), EDF on reading-speed token deadlines, and EDF with aging.
   - Metrics: goodput at an SLO, smooth goodput, P50/P99 TTFT, max user idle latency, starvation (max wait for long requests).
   - Sweep predictor noise from oracle to random.
3. **Multi-tenant fairness and noisy-neighbor isolation.** Feasibility: high.
   - Implement VTC, a least-served counter (FairServe-like), and a deadline-based δ-latency policy (FairInference-like) in one engine.
   - Metrics: per-tenant TTFT/TPOT inflation vs. running in isolation, Jain's fairness index over service, and throughput cost.
   - Pair with tenant-aware preemption victim selection.
4. **Preemption policy study.** Feasibility: high. Scope: narrow.
   - Measure the swap-vs-recompute crossover on consumer PCIe and Windows, then implement a cost-model chooser.
   - Metrics: preemption overhead per event, and P99 TPOT under memory pressure.
   - Better as a component of 2 or 3 than a standalone project.
5. **Single-GPU multi-LoRA scheduling.** Feasibility: medium, because it needs a batched LoRA path.
   - Hundreds of synthetic adapters with Zipf popularity, a GPU slot budget, LRU vs. predictive prefetch, adapter-grouping vs. fairness-aware batching.
   - Metrics: cold-start TTFT spikes, P99 TTFT per adapter popularity tier, throughput.
   - Baselines: vLLM `max_loras`/LRU semantics, M-LoRA-style memory-aware scheduling.

Methodology for credibility:
- Run vLLM (or SGLang) as a reference baseline on the same GPU and model, if it runs on Windows/WSL, to show the engine isn't a strawman.
- Use real traces scaled to capacity.
- Report the load-latency curve, not single points.
- Cap KV blocks to create realistic memory pressure.
- Validate any built-in simulator against real runs (error %).

### Gaps
- I did not verify whether vLLM runs natively on Windows as of late 2026. Historically it required Linux or WSL2, but no source was retrieved this session. This matters for baseline comparisons.
- No sources quantify consumer-GPU (e.g., RTX 30/40/50-series) step-time characteristics for 0.5B models under continuous batching.
