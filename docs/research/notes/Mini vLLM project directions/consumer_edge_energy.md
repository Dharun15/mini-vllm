# Consumer/Edge LLM Inference, Local Multi-User Serving, and Energy-Aware Inference: Open Problems (as of Dec 2026)

Scope: where datacenter engines (vLLM, SGLang, TensorRT-LLM) and local engines (llama.cpp, Ollama, LM Studio, ExLlamaV2/V3, MLC-LLM) leave gaps, and what a solo developer with "mini-vllm" (Python/PyTorch, Qwen2.5-0.5B-Instruct, one consumer NVIDIA GPU on Windows, FastAPI streaming, custom KV-cached decoder) could realistically build and measure.

Source-quality note: many hits were 2026 arXiv preprints (not peer reviewed unless stated) and third-party blogs. Two PDFs (2605.30571, 2606.27457) could not be parsed; their numbers come from the arXiv abstract pages only.

---

## Q1. What do local engines do poorly? (concurrency/batching, multi-agent, Windows, VRAM, CPU-GPU offload, GPU sharing)

### Takeaway
Local engines are built for one user, one request at a time. Ollama's throughput stays flat as concurrency grows. llama.cpp has slots and continuous batching, but batching breaks when requests use different configs. vLLM/SGLang still have no official native Windows build. Nothing coordinates VRAM across separate local apps. The underserved niche is several agents or apps sharing one consumer GPU. 2026 research systems (AgentServe, Nixie) show it is real, and both are Linux-only or single-purpose prototypes.

### Cited Findings
**Ollama concurrency**
- Red Hat benchmark (Aug 2025; A100-40GB, Llama-3.1-8B, vLLM 0.9.1 vs Ollama 0.9.2, GuideLLM, 1–256 concurrent users): peak throughput was 793 tok/s for vLLM vs 41 tok/s for Ollama, and P99 latency at peak was 80 ms vs 673 ms. Ollama's throughput stayed flat with concurrency while vLLM's scaled — [Red Hat Developer](https://developers.redhat.com/articles/2025/08/08/ollama-vs-vllm-deep-dive-performance-benchmarking)
- Even when tuned (`OLLAMA_NUM_PARALLEL=32`, the highest stable value), Ollama plateaued far below vLLM. Its TTFT rose sharply with load and its ITL became "erratic with large spikes". The authors suggest head-of-line blocking. They also note that Ollama is designed for single-user use, has a default cap of 4 parallel requests, and queues extra requests — [Red Hat Developer](https://developers.redhat.com/articles/2025/08/08/ollama-vs-vllm-deep-dive-performance-benchmarking)
- Blogs disagree on the `OLLAMA_NUM_PARALLEL` default: 1 per [SSD Nodes](https://www.ssdnodes.com/learn/ollama-num-parallel-and-max-queue), 4 (or 1 under memory pressure) per [glukhov.org](https://www.glukhov.org/llm-performance/ollama/how-ollama-handles-parallel-requests/). Each parallel request gets its own KV cache. A 30B-model sweep found aggregate throughput rose slightly at parallel=3 and then flattened, while per-request speed dropped sharply — [rockyrunnr blog](https://rockyrunnr.github.io/posts/ollama-parallel-benchmark-cliff)
- A July 2026 report says Ollama's newer MLX runner on macOS serialized requests even with `OLLAMA_NUM_PARALLEL=8` (an unverified blog report) — [popularai.org](https://www.popularai.org/p/ollama-num-parallel-mac-mlx?open=false)

**llama.cpp server**
- The KV cache is split across `-np` slots. Continuous batching exists (`-cb`), but older READMEs list it as disabled by default — [Debian llama.cpp server README](https://sources.debian.org/src/llama.cpp/7965%2Bdfsg-1/tools/server/README.md); [DeepWiki (community)](https://deepwiki.com/qualcomm/llama.cpp/6.2-server-internals:-context-slots-and-task-queue)
- Slots are batched together only if their configurations are compatible. Requests with different LoRA configs are not batched — [llama-server dev docs mirror](https://huggingface.co/OpenTransformer/llama.cpp-prismml/blob/main/tools/server/README-dev.md); [unofficial Q&A dataset](https://huggingface.co/datasets/ping98k/llama-cpp-server-doc-qa/viewer/default/train?p=13)
- With a unified KV pool (`--kv-unified`, on when slot count is auto), per-slot context can be smaller than expected, which hurts long-prompt agents — [Medium, llama-server on Apple Silicon](https://medium.com/@michael.hannecke/tuning-llama-server-on-apple-silicon-9b3e778ab100)

**Multi-agent workloads on one consumer GPU**
- AgentServe (Zhang et al., arXiv 2603.10342; Mar 2026, rev. Nov 2026; accepted to IEEE Transactions on Computers) is a single consumer-GPU serving system for concurrent tool-using small-model agents. It identifies three request types: cold prefills (long system prompts), resume prefills (tool outputs appended to cached context), and short latency-critical decodes. These cause head-of-line blocking. AgentServe isolates prefills from decodes, dynamically budgets resume prefills, and partitions the GPU with CUDA Green Context slots. It reports up to 2.8x better TTFT and 2.7x better TPOT vs unnamed "state-of-the-art baselines" — [arXiv 2603.10342](https://arxiv.org/abs/2603.10342)
- Datacenter-side agent-serving work (cluster scale): SAGA (HPDC '26) reports vLLM v0.6.0 spends 38% of execution time regenerating KV between agent steps, and gets 1.64x lower task completion time. Continuum adds a KV TTL across tool-call pauses (1.12–3.66x JCT). Other related systems are KVFlow, TOPAS and PackServe — [SAGA arXiv 2605.00528](https://arxiv.org/html/2605.00528); [Continuum arXiv 2511.02230](https://arxiv.org/pdf/2511.02230v6); [KVFlow arXiv 2507.07400](https://arxiv.org/pdf/2507.07400); [TOPAS arXiv 2608.25523](https://arxiv.org/pdf/2608.25523) (figures from search excerpts, full texts not read)

**Sharing one GPU among several local apps**
- Nixie (arXiv 2601.11743) targets one user running LLMs, image generation and editing whose working sets each nearly fill VRAM. Current options are poor:
  - llama-swap stop/restart costs seconds per switch.
  - Ollama's swapping cannot coordinate with other apps.
  - NVIDIA UVM thrashes and uses a lot of pinned CPU memory.
- Nixie's approach: an LD_PRELOAD CUDA shim, 2 MB-chunk memory via the CUDA VMM API, a GPU→pinned→pageable→disk hierarchy, and an MLFQ scheduler that infers interactivity from kernel-launch patterns.
- Nixie's results on 2x RTX 5090: TTFT 44–82% lower for Ollama, up to 3.8x better interactive code-completion latency vs nvshare, and 1.3–1.6x multi-app throughput.
- Nixie's stated limitations: Linux-only (Windows "feasible but untested"); idle detection by a 100 ms heuristic because NVML signals are slow (~600 ms) and noisy; small-model spatial multiplexing not integrated; semantic (white-box) hints not explored — [arXiv 2601.11743](https://arxiv.org/html/2601.11743v1)
- Ollama's `OLLAMA_MAX_LOADED_MODELS` (default 1) controls how many models stay resident. When VRAM runs out, Ollama offloads layers to RAM at large latency cost. llama-swap is a process-swapping proxy — [SitePoint](https://www.sitepoint.com/multiple-local-models-memory-management/); [Better Stack llama-swap guide](https://betterstack.com/community/guides/ai/llama-swap/)
- Prism (OSDI '26) combines space- and time-sharing of a GPU across models (datacenter-oriented) — [OSDI '26 paper](https://www.usenix.org/system/files/osdi26-xu-yechen.pdf) (title/summary from search only)

**Windows support for vLLM/SGLang**
- As of May 2026 vLLM has no official native Windows support and no public roadmap for it (third-party claim) — [fazm.ai](https://fazm.ai/t/vllm-windows-support-2026); [dasroot.net](https://dasroot.net/posts/2026/05/run-vllm-natively-windows-without-wsl/)
- The community fork SystemPanic/vllm-windows ships native wheels (v0.20.0: Python 3.12, CUDA 13, PyTorch 2.11; v0.22.1 adds experimental NCCL TP/PP on Windows). Community ports lack FlashInfer, FA3/4, DeepGEMM and NIXL — [GitHub releases](https://github.com/SystemPanic/vllm-windows/releases); [fazm.ai](https://fazm.ai/t/vllm-windows-support-2026)
- Docker Model Runner added vLLM on Windows, but through WSL2 — [Docker blog](https://www.docker.com/blog/docker-model-runner-vllm-windows)
- An NVIDIA forum user found native Windows ARM64 vLLM, as shipped, ran slower than WSL2 on one workload, while a tuned native build ran faster — [NVIDIA forums](https://forums.developer.nvidia.com/t/native-vllm-for-rtx-spark-on-windows-arm64-w-qwen3-8-flash-next-fp4-local/387069)

**CPU-GPU hybrid / MoE offload**
- Standard MoE offload keeps active parameters on the GPU and the rest in DRAM. Fetching experts over PCIe is the bottleneck. Proposed fixes:
  - ProMoE prefetches experts into a GPU cache.
  - Fiddler runs missed experts on the CPU; one paper found 2 CPU cores can beat GPU offloading for Mixtral-8x7B.
  - FloE does on-the-fly MoE inference on consumer GPUs.
  - MoBiLE (big/little experts) reports up to 1.72x speedup on consumer GPUs — [ProMoE arXiv 2410.22134](https://arxiv.org/html/2410.22134v1); [FloE arXiv 2505.05950](https://arxiv.org/pdf/2505.05950); [MoBiLE arXiv 2510.12357](https://arxiv.org/pdf/2510.12357); [Eliseev & Mazur arXiv 2312.17238](https://arxiv.org/pdf/2312.17238)
- KTransformers is called the SOTA CPU-GPU system. It reaches about 22 tok/s decode on INT4, rerouted DeepSeek-V3/R1 — [arXiv 2606.10493](https://arxiv.org/html/2606.10493); [arXiv 2610.23006](https://arxiv.org/pdf/2610.23006)

### Inferences
- The clearest local gap is a scheduler for several concurrent requests (agents, IDE completion and chat at once) on one consumer GPU, with predictable per-request latency. Ollama scales poorly, llama.cpp only batches compatible slots, and the research answers (AgentServe, Nixie) are not shipped as usable Windows tools.
- mini-vllm already has a request queue and sequence abstraction (`engine/request_queue.py`, `engine/sequence.py`). A local agent-aware scheduler is the natural next step: prefill/decode separation, a budget for "resume prefills", and prefix/KV retention across tool calls. It would be measured against Ollama and llama-server on the same model and GPU.
- MoE offload and Nixie-style cross-app memory virtualization are high-value but heavy: they need C++/CUDA, VMM APIs and an LD_PRELOAD equivalent (Windows has no LD_PRELOAD; DLL injection or Detours would be needed). They are poor fits for a Python solo project and for a 0.5B dense model.
- Windows-native continuous batching is a real but narrow differentiator. It is only defensible if paired with measurement, since forks already exist.

### Gaps
- I did not find primary llama.cpp or Ollama GitHub issue threads quantifying multi-agent slowdowns. The evidence is blogs plus Red Hat.
- AgentServe's baselines, GPU model and model sizes are not named in its abstract. I could not read the full text.
- PowerInfer (sparse-activation hot/cold neuron split) did not appear in search results this session. Its current status is unverified.
- I found no data on how many local users actually run multiple AI apps at once. Nixie says its user-behaviour claims are qualitative.

---

## Q2. Energy/power-aware inference: what is open, and what can be measured on a consumer GPU (NVML)?

### Takeaway
Datacenter energy work is mature: DynamoLLM, GreenLLM, throttLL'eM, Zeus and the ML.ENERGY benchmark all exploit the fact that decode is memory-bound and tolerates lower clocks. Consumer-GPU energy studies are few and early. They are mostly "run Ollama, sample nvidia-smi at 2 Hz". I found no published frequency or power-limit sweep of energy per token on consumer RTX cards. A rigorous, engine-integrated, per-request energy accounting and SLO-aware DVFS/power-cap controller for a single consumer GPU is open and measurable with NVML.

### Cited Findings
- **DynamoLLM** (Microsoft/UIUC, HPCA 2025) tunes instance count, parallelism and GPU frequency per request-type pool. It reports 53% energy savings, 38% less operational carbon and 61% lower cost while meeting SLOs. Key observation: long-input requests are frequency-sensitive (compute-bound prefill), while short-input, long-output requests are not — [arXiv 2408.00741](https://arxiv.org/abs/2408.00741); [MSR page](https://www.microsoft.com/en-us/research/?p=1083432)
- **GreenLLM** (2025) does SLO-aware DVFS with separate prefill and decode control. It reports up to 34% energy reduction vs NVIDIA default DVFS on Alibaba/Azure trace replays — [arXiv 2508.16449](https://arxiv.org/html/2508.16449v1)
- **throttLL'eM** argues dynamic frequency scaling beats static power management for LLM serving — [arXiv 2408.05235](https://arxiv.org/pdf/2408.05235v2)
- **Zeus** provides `GlobalPowerLimitOptimizer` (minimize time, minimize energy, or at most 10% slowdown) and `ZeusMonitor`. "Lowering the power limit may make computation slightly slower, but saves disproportionately more energy" (vendor/project claim) — [PyTorch blog: Zeus](https://pytorch.org/blog/zeus/)
- **ML.ENERGY Benchmark** (NeurIPS 2025, arXiv 2505.06371) reports energy per run, per response or per token, and warns that per-token alone misses model- and task-specific behaviour. Leaderboard v3.0 was released 4 Feb 2026 (GPT-OSS, DeepSeek, reasoning models, B200). Older leaderboard versions reported J/request — [arXiv 2505.06371](https://arxiv.org/html/2505.06371v2); [v3.0 newsletter](https://buttondown.com/ml-energy/archive/release-the-mlenergy-leaderboard-v30); [HF leaderboard docs](https://huggingface.co/spaces/ml-energy/leaderboard/blob/main/docs/leaderboard.md)
- **B200 energy-per-token study:** reasoning tasks have higher J/token, partly because memory pressure limits batch size — [arXiv 2601.22076](https://www.arxiv.org/pdf/2601.22076)
- **Blackwell agent profiling (2026):** a 300 W per-GPU cap on a 27B model cut GPU energy per token by 16.4% with only a 1.8% throughput drop. System-level savings were smaller (at most 4.9% for another model). This shows GPU-only NVML numbers overstate wall-level savings — [arXiv 2609.29707](https://arxiv.org/pdf/2609.29707)
- **Consumer benchmark** (Zähl et al., arXiv 2608.00008; Jun 2026, rev. Sep 2026, explicitly "preliminary"):
  - Setup: RTX 4060 Ti 16GB, 18 models from 0.5B to 7B via Ollama, nvidia-smi sampled at 2 Hz.
  - qwen2.5:0.5b was most efficient at 0.2747 J/token (>325 tok/s), with tinyllama 1.1B at 0.3234 J/token.
  - A 7B Mistral used up to 8.6x more J/token.
  - A reasoning model (qwen3.5:0.8b) had anomalously high J/prompt because of long thinking — [arXiv 2608.00008](https://arxiv.org/abs/2608.00008)
- **Consumer Blackwell study:** RTX 5060 Ti/5070 Ti/5090, 4 models, 79 configurations on vLLM, reporting Wh/MTok and electricity cost per MTok — [arXiv 2601.09527](https://arxiv.org/html/2601.09527)
- **NVML methodology:**
  - Prefer the cumulative energy counter (`nvmlDeviceGetTotalEnergyConsumption`, differenced over the window). `nvmlDeviceGetPowerUsage` is averaged over about 1 s — [arXiv 2608.28044](https://arxiv.org/pdf/2608.28044)
  - Another paper samples at 100 ms, subtracts an idle draw (46.82 W in its setup), and integrates — [arXiv 2609.33918](https://arxiv.org/pdf/2609.33918)
  - An RTX 4060 fine-tuning study found NVML telemetry unavailable because of driver limits, so check the card and driver first — [arXiv 2509.12229](https://arxiv.org/pdf/2509.12229v1)
  - Nixie reports GPU-level NVML signals are slow (~600 ms) and noisy — [arXiv 2601.11743](https://arxiv.org/html/2601.11743v1)
- **Large-scale energy characterization:** 32,500+ measurements, 21 GPU configs, 155 architectures, on vLLM (not consumer-focused) — [arXiv 2511.05597](https://arxiv.org/pdf/2511.05597v1)
- **"Watt Counts"** is an energy-aware benchmark for heterogeneous GPUs (2026) — [alphaxiv 2604.09048](https://www.alphaxiv.org/abs/2604.09048) (search title only)

### Inferences
- What is open for consumer hardware:
  1. Per-request energy attribution under continuous batching. Whole-GPU NVML energy must be split across co-batched sequences, for example in proportion to token-steps and prefill FLOPs.
  2. An SLO-aware power-cap or clock controller in a single-GPU local server. It would lower clocks during decode-heavy phases and raise them for prefill, following DynamoLLM's and GreenLLM's prefill/decode sensitivity findings.
  3. Energy vs batch-size vs latency Pareto curves for small models on consumer cards. None were found.
  4. Idle-power accounting. Consumer GPUs idle at tens of watts, so for a 0.5B model "energy per token" at low load may be dominated by idle and static power. That is a strong argument for batching or consolidation.
- Feasibility on Windows: NVML ships with the NVIDIA driver (`nvml.dll`) and is reachable from Python via `pynvml`/`nvidia-ml-py`. Reading power and energy is unprivileged. Setting power limits (`nvidia-smi -pl`) or locked clocks (`nvidia-smi -lgc`) usually needs admin and may be unsupported or restricted on some GeForce SKUs or laptop GPUs, so verify on the target card before relying on it. Zeus (Linux-first) may not fully support Windows. This is an inference; Windows support was not verified.
- A defensible headline metric: J/token (GPU, minus idle) and J/request at a fixed P95 TPOT SLO, across power limits {100%, 80%, 60%} × batch sizes {1, 2, 4, 8, 16}, optionally cross-checked with a wall-plug meter.
- Carbon-aware serving (shifting batch jobs to low-carbon hours) is cheap to prototype with a carbon-intensity API plus a deferred-job queue. Its research value on one desktop is modest.

### Gaps
- I did not verify "Offline energy-optimal LLM serving" or Splitwise's power-related results this session.
- I found no published consumer-RTX frequency or power-limit sweep of J/token.
- I found no study comparing NVML against a wall-plug meter for local inference.
- Whether GeForce cards on Windows allow `-lgc`/`-pl` under a given driver is unverified.
- The ML.ENERGY v3 per-token figures for small models were not retrieved.

---

## Q3. Small-model-specific issues: CPU/Python/kernel-launch overhead, CUDA graphs, torch.compile

### Takeaway
Batch-1 decode is called "memory-bound", but on fast GPUs it is largely launch- and overhead-bound. The effect is larger for small models: a 0.5B model's per-layer kernels take microseconds, while Python dispatch and launch take tens of microseconds. CUDA graphs give about 1.03x on slow GPUs, about 1.26x on H100 for 7B models, and up to 2.5x on unusual small models. Choosing the right kernel matters even more: the same int4 idea ranged from 1.05x to 3.6x. A careful overhead study on a 0.5B model on a consumer GPU is a cheap, publishable-quality engineering contribution.

### Cited Findings
- Chen, "Memory-Bound but Not Bandwidth-Limited: The Physical AI Inference Gap in Batch-1 LLM Decode" (arXiv 2605.30571, May 2026):
  - Setup: H100, A100, L40S and L4, with 7–8B GQA models (incl. Qwen-2.5-7B), bf16 SDPA.
  - Achieved fraction of the analytic memory floor (ctx 2048): about 81% on L4 vs about 27% on H100. The fraction falls as peak bandwidth rises.
  - CUDA Graphs speedup: 1.259x on H100 vs 1.028x on L4.
  - Quantized decode on L4 (ms/step): bf16 62.32; bnb-nf4 59.36 (1.05x); AWQ+Marlin 45.24 (1.38x); GPTQ+ExLlamaV2 17.36 (3.6x). Memory savings only help if the runtime realizes them — [arXiv 2605.30571](https://arxiv.org/abs/2605.30571)
- NVIDIA reports CUDA graphs in llama.cpp gave up to 1.2x (Llama 7B, H100) and are on by default for batch-1 on NVIDIA GPUs — [NVIDIA Developer Blog](https://developer.nvidia.com/blog/optimizing-llama-cpp-ai-inference-with-cuda-graphs)
- CUDA graph capture raised a 2.6B looped model's AR throughput by 148% (6.74 → 16.72 tok/s) but another model's by only 3%, so overhead sensitivity varies by architecture — [WaveFront Decoding arXiv 2609.23033](https://arxiv.org/pdf/2609.23033)
- TaxBreak: MoE models dispatch 8–11x more kernels per output token than dense models, which makes them more host-bound — [arXiv 2603.12465](https://arxiv.org/pdf/2603.12465) (from search excerpt)
- Practical constraints on graphs: they need static shapes. Engines capture graphs for a set of batch sizes and pad to the nearest one. Each capture reserves memory. vLLM V1 uses piecewise capture so attention runs outside the graph — [DEV Community deep dive](https://dev.to/sfahad/cuda-graphs-in-llm-inference-deep-dive-36pb)

### Inferences
- For Qwen2.5-0.5B on a consumer GPU (mid-range bandwidth, fast CPU), the decode step is likely dominated by host overhead: about 24 layers × ~10+ kernels plus HF/Python dispatch. The prediction is large gains from:
  1. A static KV cache with CUDA graph capture per batch-size bucket.
  2. torch.compile (`mode="reduce-overhead"`).
  3. Fused QKV/MLP.
  4. Moving sampling onto the GPU, avoiding `.item()` syncs.
  5. Overlapping CPU scheduling with GPU execution (an async or "zero-overhead" scheduler). This last item is background knowledge, not sourced this session.
- Windows caveat: torch.compile's Inductor/Triton backend historically had limited Windows support. Check what the installed PyTorch version supports (the user's vLLM fork targets PyTorch 2.11). Raw `torch.cuda.CUDAGraph` capture works on Windows independently of Triton. Neither point was verified this session.
- A contribution that is easy to measure: an overhead breakdown (Python, launch, GPU kernel time via torch.profiler / Nsight Systems) for a 0.5B model, before and after each optimization, at batch 1–32, on a consumer GPU. Compare tok/s against llama.cpp, Ollama and HF `generate`. This mirrors 2605.30571 but for small models and consumer GPUs, which it did not cover.

### Gaps
- I found no paper focused specifically on 0.5–1.5B model serving overhead on consumer GPUs. 2605.30571 used 7–8B models on datacenter/pro GPUs.
- Current Windows support for torch.compile/Triton as of late 2026 is unverified.

---

## Q4. Model routing / cascades and local-cloud hybrid: gaps an engine-level implementation could address

### Takeaway
RouteLLM and FrugalGPT optimize API price, not latency or energy on the user's own hardware. The 2026 CRE-Router paper is the first strong move toward "cost = measured compute time on your hardware under concurrency", and it is still A100-based. An engine-integrated local cascade has not been explored in the sources found. Such a cascade would share KV and prefix state between a small and a larger local model (or cloud), and use the engine's own load and energy telemetry to decide escalation.

### Cited Findings
- RouteLLM routes each query to one model (strong or weak) using a router trained on preference data. Code and data are open-source — [arXiv 2406.18665](https://arxiv.org/html/2406.18665v3)
- FrugalGPT is a cascade: the cheap model answers, then a scorer decides whether to escalate. It claims up to 98% cost reduction at best-model accuracy. Cost is measured in commercial API prices, not self-hosted latency — [Stanford review blog](https://web.stanford.edu/~shuhuiq/blog/review-routing-cascades.html)
- Cascades add latency because the weak model must finish generating before escalation is decided — [arXiv 2603.04445](https://arxiv.org/html/2603.04445)
- CRE-Router ("Cluster, Route, Escalate", Moslem et al., arXiv 2606.27457, 2026):
  - Clusters queries and routes each cluster under a TPOT or end-to-end-latency budget, then escalates queries the quality estimator rejects.
  - Defines on-prem cost as "the compute time it takes on that hardware under concurrent requests".
  - Setup: 1–2 A100s per model, pools of 2–9 models, TeleMath/TeleQnA/AIME.
  - Routing beat a random split by up to 5.7 points at 4 of 8 budgets; escalation added up to 10.2 points.
  - The best routing changed between 1 and 2 A100s at 11 of 15 budgets, so routing policy is hardware-dependent — [arXiv 2606.27457](https://arxiv.org/abs/2606.27457)
- Other 2026 routing work: "Routing Should Pay for Itself" (sparse supervision) and "Smart Model Routing for Order-of-Magnitude Cost Reduction" — [arXiv 2609.37402](https://arxiv.org/pdf/2609.37402); [arXiv 2611.15911](https://arxiv.org/pdf/2611.15911) (titles only, not read)

### Inferences
- Engine-level opportunities that router libraries cannot reach:
  1. Early-exit escalation: stream the 0.5B model's tokens and use token-level confidence (entropy, logprob) during decode to abort and escalate mid-generation. This reduces the cascade latency penalty.
  2. Reuse the already-computed prompt prefill. This is only possible within one model family sharing a tokenizer. KV is not transferable across sizes, but the prompt or partial answer can seed the larger model, for example as speculative-decoding draft tokens. The Qwen2.5 0.5B/1.5B/3B family makes this natural.
  3. Escalation driven by load and energy: escalate less when the GPU is busy or a power budget is hit.
- A local-cloud hybrid (small local model, cloud API on escalation) is easy to build. Measure quality (pass rate on a verifiable benchmark such as GSM8K subsets), the fraction of queries kept local, P50/P95 latency, local J/query and cloud $ per query, and compare against "always local" and "always cloud".
- On a single consumer GPU, two local models (0.5B + 1.5B, or 0.5B + 3B quantized) fit in VRAM simultaneously, so a fully local cascade is feasible.

### Gaps
- I did not find a paper that implements a cascade inside the serving engine with shared scheduling or energy telemetry, or one that evaluates local-cloud hybrid with energy as a cost term. This may exist but did not surface.
- The comparison of CRE-Router with RouteLLM/FrugalGPT is not in its abstract.

---

## Q5. What is feasible on one consumer GPU on Windows, which benchmarks show a meaningful result, and what has the best portfolio/research value?

### Takeaway
The strongest differentiated directions for mini-vllm, ranked by value and feasibility for a solo Python developer:
- **(A)** A local multi-agent / multi-client scheduler with SLO-aware prefill/decode isolation and KV retention across tool calls, benchmarked against Ollama and llama-server.
- **(B)** An energy-aware local server: per-request NVML energy accounting plus SLO-constrained power-cap/clock control, reporting J/token Pareto curves on a consumer GPU.
- **(C)** A small-model overhead study (CUDA graphs, static KV, fused ops, async scheduling) with a rigorous breakdown.
- **(D)** An engine-integrated cascade with confidence-based mid-stream escalation.

A combined "energy- and SLO-aware local agent server" (A+B, with C as the enabling engineering) is the most distinctive. Each piece is grounded in a 2025–2026 paper that left the consumer or Windows case open.

### Cited Findings (evidence that each niche is open)
- **A:** AgentServe shows the single consumer-GPU agent problem is recognized (2.8x TTFT, 2.7x TPOT gains) — [arXiv 2603.10342](https://arxiv.org/abs/2603.10342). Ollama's flat scaling and HOL-induced ITL spikes give a clear baseline to beat — [Red Hat](https://developers.redhat.com/articles/2025/08/08/ollama-vs-vllm-deep-dive-performance-benchmarking). Cluster work shows a large share of agent time goes to KV regeneration between steps — [SAGA](https://arxiv.org/html/2605.00528); [Continuum](https://arxiv.org/pdf/2511.02230v6).
- **B:** Consumer energy studies are preliminary and engine-agnostic (Ollama with nvidia-smi at 2 Hz) — [arXiv 2608.00008](https://arxiv.org/abs/2608.00008). DVFS/power-cap gains are proven in datacenters — [DynamoLLM](https://arxiv.org/abs/2408.00741); [GreenLLM](https://arxiv.org/html/2508.16449v1); [arXiv 2609.29707](https://arxiv.org/pdf/2609.29707). No consumer sweep was found.
- **C:** Launch overhead depends on hardware, and kernel choice dominates — [arXiv 2605.30571](https://arxiv.org/abs/2605.30571); [NVIDIA blog](https://developer.nvidia.com/blog/optimizing-llama-cpp-ai-inference-with-cuda-graphs).
- **D:** Hardware-measured routing cost changes the best policy — [arXiv 2606.27457](https://arxiv.org/abs/2606.27457).
- **Windows angle:** vLLM has no official native Windows support, Nixie is Linux-only, and community vLLM ports lack key kernels — [fazm.ai](https://fazm.ai/t/vllm-windows-support-2026); [Nixie](https://arxiv.org/html/2601.11743v1).

### Inferences: concrete benchmark designs
- **A (multi-agent local serving).**
  - Workload: N = 1–16 simulated agents, each with a long shared system prompt (cold prefill), tool-call pauses of 0.5–5 s, then resume prefills of 200–2,000 tokens and short decodes. Mix in one interactive chat client.
  - Metrics: P50/P95/P99 TTFT and TPOT per class, goodput (requests meeting SLO per second), end-to-end task completion time, and the prefill tokens recomputed.
  - Baselines: Ollama (default and tuned `NUM_PARALLEL`), llama-server (`-np`, `-cb`), and HF `generate`, all on the same Qwen2.5-0.5B and the same GPU.
  - Ablations: FCFS vs chunked prefill vs prefill/decode priority, and with or without prefix-KV retention (TTL).
- **B (energy).**
  - Instrument the decode loop with `nvmlDeviceGetTotalEnergyConsumption` deltas per scheduler step and attribute energy per sequence.
  - Sweep power limit (or locked clocks) × batch size × prompt/output mix.
  - Report J/token (net of idle) and J/request vs P95 TPOT, and show the Pareto frontier.
  - Add a simple controller (e.g., GreenLLM-style: high clocks for prefill-heavy steps, capped for decode) and show X% energy saved at no SLO violation. Cross-check with a wall-plug meter if one is available.
- **C (overhead).**
  - Use torch.profiler / Nsight Systems timelines to show the share of the decode step spent in Python, launch and GPU.
  - Report tok/s at batch 1/8/32 for: eager HF, custom decoder, static KV + CUDA graphs, and + fused kernels / on-GPU sampling.
  - Compare to llama.cpp (fp16 and Q8) on the same GPU.
- **D (cascade).**
  - Run 0.5B → 1.5B/3B locally, optionally → cloud. Measure accuracy on a verifiable set (GSM8K/MBPP subset) vs % escalated, latency and J/query.
  - Compare pre-generation routing, a full cascade, and mid-stream confidence-based escalation.

### Inferences: portfolio value and risk
- A+B is the most distinctive. "Measured, SLO-aware, energy-accounted multi-agent serving on a consumer Windows GPU" is a story datacenter engines and Ollama do not tell, and it produces plots, not just features.
- C is low-risk and needed anyway. It shows systems depth (profiling, CUDA graphs).
- D is attractive to applied-ML audiences but crowded at the algorithm level. It differentiates only if it is engine-integrated (mid-stream escalation, load- or energy-aware).
- Things to avoid as a solo Python developer: Nixie-style cross-process GPU virtualization (needs a driver/CUDA interception layer; Windows lacks LD_PRELOAD), MoE expert offload (a 0.5B dense model is irrelevant, and it needs C++ kernels), and PagedAttention/vLLM-parity features (a clone with no differentiation).
- Risks:
  - A 0.5B model may saturate a modern GPU at small batch, making energy differences small; include 1.5B/3B for contrast.
  - NVML power-control permissions on GeForce under Windows may block (B)'s controller; fall back to measurement-only plus `nvidia-smi -pl` sweeps run as admin.
  - Windows torch.compile limitations may cap (C).

### Gaps
- I found no reliable r/LocalLLaMA or Hacker News threads quantifying user pain this session. The pain-point evidence is from blogs, Red Hat and papers.
- No source confirms GeForce power-limit or clock-lock support under Windows for current drivers.
- I could not determine whether anyone has published a Windows-native continuous-batching Python engine with energy accounting. None surfaced.
