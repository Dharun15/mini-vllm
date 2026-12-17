# Decoding-Level Open Problems in LLM Inference (speculative decoding, structured output, deterministic inference) — state as of Dec 2026

Scope note: research done 2026-12-15. ~16 tool calls. Dates of each source are given; anything from 2024–2025 is marked "older". Numbers are the authors' own unless stated otherwise; little independent replication was found.

## Q1. Speculative decoding: what is in production, and where are the gaps?

### Takeaway
Speculative decoding (EAGLE/EAGLE-3, MTP, n-gram, draft model, SuffixDecoding) ships in vLLM/SGLang/TRT-LLM. The well-documented gaps as of 2026 are: speedups fall as batch size grows (trees can go below 1x at batch 64); acceptance length swings a lot across requests, positions and datasets, so a fixed speculation length leaves 30%+ of the speedup unused; batched spec-decoding is hard to get correct (ragged acceptance); and spec-decode does not yet mix well with grammar constraints or determinism. Adaptive per-request proposer/length selection and *measuring* speculation under realistic load are open and fit a small engine well.

### Cited Findings
**Production status / realistic evaluation**
- "Speculative Decoding: Performance or Illusion?" (Liu, Yu, Park, Stoica, Cheung; v1 Dec 31 2025, v2 Mar 18 2026) is the first systematic study on a production engine (vLLM) of n-gram, EAGLE/EAGLE-3, draft model and MTP. It argues prior evaluations used prototypes and unrealistically small batch sizes — [arXiv 2601.11580](https://arxiv.org/abs/2601.11580)
- Speedup falls with batch size. EAGLE on Llama3.1-8B/GSM8K: 1.73x at batch 1, 1.21x at batch 128. Llama3-70B/ShareGPT: 1.96x to 1.72x at batch 32 — [arXiv 2601.11580v2](https://arxiv.org/html/2601.11580v2)
- Tree drafts help at batch 1 (Qwen3-8B GSM8K: chain 1.65x, k=21 tree 1.85x) but **at batch 64 the k=21 tree is below 1x on all workloads**. With a k=21 tree the per-token acceptance rate drops from 0.415 (chain) to 0.095 — [arXiv 2601.11580v2](https://arxiv.org/html/2601.11580v2)
- Verification takes 42–95% of execution time. Drafting: n-gram under 2%; EAGLE 12–20% at batch 1; draft model (Qwen3-0.6B for Qwen3-8B) 47% at batch 1, 16% at batch 512. Rejection sampling is under 1.7% — [arXiv 2601.11580v2](https://arxiv.org/html/2601.11580v2)
- Mean accepted length depends heavily on the workload. n-gram: 7.27 on InstructCoder but 1.41 on GSM8K. EAGLE-3: about 3 on most datasets. n-gram is up to 100% faster than EAGLE when prompt overlap is high (code editing) — [arXiv 2601.11580v2](https://arxiv.org/html/2601.11580v2)
- An oracle proposal length gives about 2.75x vs about 2.1x for the best fixed k=5 (n-gram, InstructCoder, batch 1). Oracle-combining EAGLE and n-gram gives up to 2.2x more over the best fixed strategy. The paper claims 4.9x end-to-end for an adaptive combination, but the body does not show how that figure is derived — [arXiv 2601.11580v2](https://arxiv.org/html/2601.11580v2)
- Research opportunities the authors name: verify only tokens likely to be accepted; combine proposers adaptively by token position; a lightweight predictor of acceptance per workload/request/position; better MTP (MTP acceptance by position falls 0.92 → 0.68 → 0.38) — [arXiv 2601.11580v2](https://arxiv.org/html/2601.11580v2)
- Draft-model memory cost: a Qwen3-0.6B draft raises per-token KV for Qwen3-8B by 1.77x (144 to 256 KiB) — [arXiv 2601.11580v2](https://arxiv.org/html/2601.11580v2)
- Large batches leave fewer idle compute cycles, which shrinks the usable draft tree (AAAI 2026) — [arXiv 2511.20340](https://arxiv.org/pdf/2511.20340)
- Older (2024): MagicDec argues that at long context the KV cache becomes the bottleneck, so spec-decode can help *more* at large batch (2.51x on LLaMA-3.1-8B) — [arXiv 2408.11049](https://arxiv.org/pdf/2408.11049)

**Correctness of batched speculative decoding**
- "Batch Speculative Decoding Done Right" (Zhang et al.; v1 Oct 2025, v3 Feb 2026, v4 Aug 2026) says **all existing batch spec-decoding implementations break output equivalence**, producing anything from repeated tokens to gibberish. The cause is the "ragged tensor problem": sequences accept different numbers of tokens, so position IDs, attention masks and KV state get out of sync — [arXiv 2510.22876v3](https://arxiv.org/abs/2510.22876v3)
- Their EQSPEC guarantees equivalence, but its alignment overhead can take up to 40% of compute. EXSPEC groups sequences of the same length and reaches up to 3x throughput at batch 8, with about 95% decoding-equivalence. The remaining divergence is attributed to floating-point nondeterminism. Model pairs: Qwen3-8B/0.6B, GLM-4-9B/0.6B, Vicuna-7B/68M — [arXiv 2510.22876v3](https://arxiv.org/abs/2510.22876v3)
- The same paper says that above batch 8, throughput falls as same-length grouping succeeds less often, and that vLLM spec-decode underperforms its non-spec baseline at higher batch sizes — [arXiv 2510.22876 (search summary)](https://arxiv.org/abs/2510.22876v1)

**Agent / repetitive workloads (SuffixDecoding)**
- SuffixDecoding (CMU/Snowflake) is model-free. It keeps suffix trees over prompts and previous outputs and adapts draft length to match length. The paper reports up to 5.3x on SWE-Bench and Text-to-SQL — [arXiv 2411.04975](https://arxiv.org/pdf/2411.04975)
- CMU blog: 1.8–4.5x speculative speedup in a live OpenHands run on SWE-Bench Verified — [CMU CSD blog](https://www.cs.cmu.edu/~csd-phd-blog/2025/suffix-decoding/)
- It ships in Arctic Inference and is integrated into vLLM, single-sequence speculation only. Originally it beat n-gram at low concurrency but was **worse than n-gram at concurrency 64**. In Dec 2025 Snowflake added custom hashmaps (3.4x faster speculation) and a faster top-child lookup (2.2x), and now claims it beats n-gram at all concurrency levels — [Snowflake engineering blog](https://www.snowflake.com/en/engineering-blog/suffixdecoding-arctic-inference-vllm/)
- Older (2024): SSSD reports 4x throughput with no latency cost for short-context continuous batching — [arXiv 2411.05894](https://arxiv.org/abs/2411.05894v1)

### Inferences
- The most open sub-problem a solo developer can work on is **adaptive speculation control**: per-request and per-position choice of k, and of which proposer to use (n-gram/suffix vs a 0.5B draft vs none), driven by online acceptance statistics and current batch size. Oracle-vs-fixed headroom of about 30% is documented. A full engine can show the tradeoff end to end; a toy benchmark cannot.
- On one consumer GPU with Qwen2.5-0.5B drafting for Qwen2.5-1.5B/3B, verification probably dominates even more, and the draft model is relatively expensive (the paper's 0.6B→8B pair spent 47% of time drafting at batch 1; a 0.5B→1.5B ratio is much worse). Model-free proposers (n-gram, suffix) are probably the better fit at this scale, and the draft-model pair is a useful "negative/size-ratio" data point. I believe all Qwen2.5 sizes share one tokenizer, which makes a draft/target pair possible, but I did not verify this in this session.
- A correctness harness for batched spec-decode (greedy output must equal non-spec output token for token across batch sizes) is a cheap, credible contribution, given that published work found existing implementations broken.
- Cheap, measurable benchmark: tokens/s and accept-length vs batch size (1–32) and vs workload (code-editing/agent-repeat vs chat vs math), comparing fixed k against adaptive k, plus a greedy-equivalence pass rate.

### Gaps
- I did not fetch current vLLM/SGLang docs for EAGLE-3, DFlash or MTP support status, or whether vLLM now has dynamic speculation length by default. Whether vLLM ships adaptive k in late 2026 is unverified.
- No consumer-GPU (RTX-class) spec-decode benchmarks were found. All numbers above are datacenter GPUs and 8B+ targets.
- Self-speculation (LayerSkip), lookahead decoding and Medusa were not researched in this session; their production status is unverified here.

## Q2. Structured output / constrained decoding: overheads, correctness, interaction with spec-decode and batching

### Takeaway
Per-token mask overhead is largely solved for common JSON (XGrammar/XGrammar-2 claim near-zero overhead, and vLLM/SGLang/TRT-LLM integrate XGrammar-2). What stays open is **correctness/faithfulness** (local masking samples from a distorted distribution; non-canonical tokenization "drift"; token-boundary problems) and **composition with speculative decoding** (grammar-state rollback, tree drafts, draft/target vocab mismatch, CPU-side grammar cost). A 2026 line of work uses the grammar *as* a drafter, and its gains shrink at high batch.

### Cited Findings
- XGrammar-2 (arXiv v2 Mar 26 2026; MLC blog May 2026) adds TagDispatch (dynamic structural dispatch) and a Cross-Grammar Cache. It claims over 6x faster tool-calling grammar compilation than prior SOTA and "near-zero" end-to-end overhead. It targets the OpenAI Harmony format and is integrated into SGLang, vLLM, TRT-LLM and MLC-LLM. The motivation is that tool calling can involve dozens to hundreds of tools per session — [arXiv 2601.04426](https://arxiv.org/abs/2601.04426); [MLC blog](https://blog.mlc.ai/2026/05/04/xgrammar-2-fast-customizable-structured-generation)
- JSONSchemaBench (Geng et al., ICML 2025, older) has 10K real-world JSON schemas and evaluates Guidance, Outlines, llama.cpp, XGrammar, OpenAI and Gemini on efficiency, coverage and quality. It finds "ample room for improvement". One summary says constrained decoding can *speed up* generation by about 50% (via forced tokens) — [arXiv 2501.10868](https://arxiv.org/html/2501.10868v3)
- **Distribution distortion, formalized for speculative decoding (May 2026 preprint):** any speculative decoder with local mask access, Leviathan rejection and rollback soundness samples from a locally projected distribution, not the grammar-conditional one. The TV gap reaches 0.996 on Dyck grammars with Qwen3-8B. The missing statistic is "future validity" Φ (the probability that a valid completion exists from this prefix). A cheap OneStep estimate cuts TV by 14% at under 1% throughput cost; exact DP cuts it by 97%; finite-language correction closes JSON gaps. Limitation: exact Φ is intractable for general CFGs — [arXiv 2605.07698](https://arxiv.org/abs/2605.07698)
- **Grammar-as-a-Drafter (GaaD), Nov–Dec 2026:** merges grammar-forced tokens with the drafter's proposal (MTP, DFlash, n-gram). Accept length on JSON profiles rises from 1.30–2.06 to 3.64–5.43. Speedup: 2.66–2.81x at batch 1 but **1.14–1.70x at batch 64**. On real JSON suites (JSONSchemaBench, BFCL v4, GSM8K-JSON) only 1.05–1.58x, with accuracy preserved. The paper also quantifies "tokenization drift": grammar-masked greedy picks non-canonical tokenizations of forced text — [arXiv 2611.28349](https://arxiv.org/abs/2611.28349)
- TensorRT-LLM/NVIDIA say combining guided decoding with one-model spec-decode is "the most challenging" case for several reasons. Draft proposal and rejection are invisible to the grammar, so grammar state must be rolled back. Tree drafts require traversing the tree with grammar state. Grammar backends run on CPU, which adds significant overhead. Unconstrained drafts get forcibly rejected. EAGLE-3 drafts use a pruned vocabulary, so the target-vocab mask cannot be applied directly — [TRT-LLM tech blog 12](https://nvidia.github.io/TensorRT-LLM/1.3.0/blogs/tech_blog/blog12_Combining_Guided_Decoding_and_Speculative_Decoding.html)
- Token healing (prompt-boundary fix): back up one token and constrain the next token to start with the removed text — [Mistral cookbook](https://docs.mistral.ai/cookbooks/concept-deep-dive-tokenization-boundaries). Critiques: backing up one token can't fix some bad tokenizations, and a correct version needs constrained beam search — [arXiv 2403.06988 (older, 2024)](https://arxiv.org/pdf/2403.06988)
- A 2026 IJCAI paper (StructureBench) criticizes JSONSchemaBench for being limited to one output format (JSON) and focusing on compliance and efficiency — [IJCAI 2026](https://www.ijcai.org/proceedings/2026/0267.pdf)

### Inferences
- A small engine won't beat XGrammar on mask speed; don't attempt that. Feasible differentiated contributions:
  1. A **"grammar-aware speculation" study at small scale**: grammar-forced tokens + n-gram/suffix drafting for tool-call/JSON outputs from Qwen2.5-0.5B/1.5B, with correct grammar-state rollback in the engine's own loop. Measure accept length and tokens/s by batch size, and output distribution vs unconstrained-then-rejection-sampled ground truth.
  2. A **distortion measurement harness**: for small finite grammars (enums, short JSON) the exact grammar-conditional distribution can be computed by enumeration with a 0.5B model on one GPU. Report the TV distance of local masking vs a Φ-corrected sampler, and canonical vs non-canonical tokenization rates. This is cheap and rigorous, and the area is only covered by 2026 preprints.
- The engine already has its own sampling loop, so adding a logits-processor hook with mask + rollback is natural. Using XGrammar or llguidance as a library (Python bindings) avoids writing a grammar compiler.

### Gaps
- I did not fetch the llguidance or Outlines docs/papers for current (2026) claims, or the JSONSchemaBench per-framework numbers.
- DOMINO (subword-aligned constraints) was mentioned only in a search snippet and was not verified.
- No data found on structured-output overhead at small model size, where CPU mask time is a larger fraction of a fast forward pass. This is plausibly worse for 0.5B models (inference, unverified).

## Q3. Deterministic / batch-invariant inference

### Takeaway
The root cause is lack of batch invariance in reduction kernels (RMSNorm, matmul split-K, attention split-KV), not "GPU concurrency" (Thinking Machines, Sep 2025, older but foundational). vLLM (`VLLM_BATCH_INVARIANT=1`, beta) and SGLang ship deterministic modes. Overhead is about 24–61% depending on the system. 2026 work attacks the cost (LLM-42: verify-and-rollback, about 1–8% overhead) and the scope (SamePath: bit-identical across GPU generations and vendors). Still open: determinism + speculative decoding, + prefix caching, + mixed per-request determinism without global stalls, and cheaper kernels.

### Cited Findings
- Thinking Machines (Sep 10 2025): the forward pass is run-to-run deterministic; nondeterminism comes from server load changing the batch size, combined with non-batch-invariant kernels. Fixes: data-parallel RMSNorm, one fixed matmul config (about 20% slower than cuBLAS), and attention with a *fixed split size* rather than a fixed number of splits — [Thinking Machines blog](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)
- Experiment: Qwen3-235B, 1000 runs at temperature 0. Without batch-invariant kernels there were 80 unique completions, diverging at token 103 ("Queens, New York" vs "New York City"). With them, all 1000 were identical. Performance on Qwen3-8B, 1000 sequences: 26 s default, 55 s naive deterministic, 42 s with an improved attention kernel — [Thinking Machines blog](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)
- RL motivation: in RLVR (Qwen2.5-VL 8B, BigMath), without importance weighting the reward collapsed around step 318. Bitwise-identical sampler/trainer ("true on-policy") kept KL at exactly 0. Determinism is not portable across GPU or PyTorch versions — [Thinking Machines blog](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)
- vLLM: `VLLM_BATCH_INVARIANT=1`, beta (tracked in issue #27433). Requires NVIDIA CC ≥ 8.0 (earlier versions such as v0.14 required ≥ 9.0), AMD Instinct, or Intel XPU. Qwen2.5 is a tested family. No overhead numbers are published. The docs don't say whether spec-decode or prefix caching is supported. Under TP it uses fixed-order custom all-reduce — [vLLM docs](https://docs.vllm.ai/usage/batch_invariance.html); [vLLM v0.14.1 docs](https://docs.vllm.ai/en/v0.14.1/features/batch_invariance/)
- SGLang (Sep 2025): deterministic mode with CUDA graphs has about 34.35% overhead vs TML's 61.5% (Qwen3-8B, H100). Goal: under 20% — [LMSYS blog](https://lmsys.org/blog/2025-09-22-sglang-deterministic/)
- LLM-42 (Microsoft Research/UW, Jan 2026) applies a spec-decoding idea to determinism. It decodes fast with dynamic batching, then verifies fixed-size windows with a fixed-shape reduction schedule, releases only verified tokens, and rolls back on mismatch. Results: SGLang's deterministic mode costs 24–36% offline and up to 56% when one deterministic request is mixed with 11 others. LLM-42 is within 1–8% of non-deterministic throughput at 5–50% deterministic traffic, with worst-case recompute of 10.97%. Stated limits: a global pause during verification, unbatched prefill, **no prefix-cache sharing, no integration with speculative decoding**, no multi-GPU evaluation — [arXiv 2601.17768](https://arxiv.org/html/2601.17768)
- Determinism across TP sizes (Nov 2025): the batch-invariant ops alone cost about 10–33% over BF16, and TP-invariant kernels add another 5–30% (Qwen3-8B, 4x H20) — [arXiv 2511.17826](https://arxiv.org/pdf/2511.17826)
- SamePath (Dec 7 2026) claims the first bit-identical BF16 outputs across NVIDIA and AMD and across four NVIDIA generations. It keeps 60–81% of default throughput within a GPU family and up to 55% across vendors, and is up to 2.6x faster than SGLang's deterministic mode — [arXiv 2612.11575](https://arxiv.org/abs/2612.11575)
- Batched spec-decode equivalence tops out at about 95% because of floating-point nondeterminism — [arXiv 2510.22876v3](https://arxiv.org/abs/2510.22876v3). This directly links Q1 and Q3.

### Inferences
- This is probably the **most tractable research direction for a single consumer GPU**. The phenomenon shows up at small scale (the batch-size dependence is a kernel property, not a model-size property). A from-scratch engine can control every reduction, and the measurements are crisp: unique completions out of N, first-divergence token index, throughput overhead.
- Concrete open intersections that a 0.5B/1.5B engine can demonstrate:
  1. **Deterministic speculative decoding.** LLM-42 lists this as open, and batched spec-decode equivalence is about 95%. Goal: spec-decode output bit-identical to non-spec greedy and invariant to batch size. The verify pass processes k+1 tokens, so its shapes differ from plain decode, which is exactly the invariance issue.
  2. **Determinism + prefix caching** (LLM-42 cannot share prefixes because prefill and decode reductions differ). Making prefill and decode reductions match lets cached and uncached prefixes give identical logits.
  3. **Per-request determinism cost curve:** overhead vs fraction of deterministic traffic, in the engine's own continuous batching.
- Windows caveat (inference, unverified): Triton/FlexAttention support on native Windows is limited, so batch-invariant kernels may need plain PyTorch ops (e.g. fixed-config matmul via padding to fixed shapes, or torch's deterministic flags) or WSL2. Achieving invariance in pure PyTorch with cuBLAS is itself a non-trivial and documentable problem, because cuBLAS chooses kernels per shape.

### Gaps
- No overhead numbers for vLLM's batch-invariant mode were found in its docs.
- I did not verify whether vLLM/SGLang deterministic modes support spec-decode or prefix caching as of Dec 2026.
- No consumer-GPU (Ada/Ampere RTX) determinism benchmarks were found.

## Q4. Other decoding-side ideas (sampling correctness tests, logit processors, early exit, token healing)

### Takeaway
Little dedicated 2026 literature was found in this session. The strongest adjacent evidence is that correctness problems (batched spec-decode gibberish, local-mask distortion, tokenization drift) are routinely found only when someone tests distributions or equivalence explicitly. A **sampling-correctness test suite** for inference engines is therefore a plausible under-served contribution.

### Cited Findings
- Existing batch spec-decode implementations produced corrupted output that went unnoticed until explicitly tested — [arXiv 2510.22876v3](https://arxiv.org/abs/2510.22876v3)
- Grammar-constrained spec-decode is distributionally unfaithful by construction (TV up to 0.996) — [arXiv 2605.07698](https://arxiv.org/abs/2605.07698)
- Grammar-masked greedy produces non-canonical tokenizations ("tokenization drift") — [arXiv 2611.28349](https://arxiv.org/abs/2611.28349)
- Token healing is a heuristic with known incompleteness — [Mistral cookbook](https://docs.mistral.ai/cookbooks/concept-deep-dive-tokenization-boundaries); [arXiv 2403.06988](https://arxiv.org/pdf/2403.06988)

### Inferences
- A "distribution conformance" test suite would be credible: chi-squared/TV tests comparing the engine's sampled token distributions against reference softmax(logits/T) after top-k/top-p/min-p, across batch sizes, spec-decode on/off and grammar on/off. It can be cheap on a 0.5B model.
- The suite could double as a deliverable that plugs into vLLM/SGLang through their OpenAI-compatible APIs (logprobs). That broadens its impact beyond mini-vllm.

### Gaps
- Early exit / LayerSkip self-speculation, Medusa and lookahead decoding were not researched in this session; their 2026 status is unknown here.
- I found no existing published "sampling correctness test suite" for inference engines. That could mean none exists or that the search was insufficient; it was not specifically searched.

## Q5. Feasibility on one consumer GPU (Qwen2.5 0.5B–3B) and what benchmark would be meaningful

### Takeaway
All three areas can be demonstrated at small scale, because the phenomena are algorithmic or kernel-level rather than scale-dependent. Ranked by novelty × feasibility: (1) deterministic + speculative decoding (bit-exact, batch-invariant spec-decode with prefix caching), (2) adaptive speculation length/proposer under varying batch on repetitive agent-like workloads, (3) a grammar-faithfulness measurement harness or grammar-forced drafting. Absolute speedups at small scale won't impress; correctness/equivalence rates and overhead-vs-baseline curves will.

### Cited Findings
- Published spec-decode results use draft/target pairs such as Qwen3-0.6B/8B and Llama3.2-1B/70B, all on datacenter GPUs — [arXiv 2601.11580v2](https://arxiv.org/html/2601.11580v2); [arXiv 2510.22876v3](https://arxiv.org/abs/2510.22876v3)
- Thinking Machines' nondeterminism demo needs only repeated sampling of one prompt under varying batch load. Its performance experiment used a single GPU (Qwen3-8B) — [Thinking Machines blog](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)
- vLLM's batch invariance requires CC ≥ 8.0 (Ampere+), which covers RTX 30/40/50 consumer cards — [vLLM docs](https://docs.vllm.ai/usage/batch_invariance.html)
- Model-free drafting (n-gram/suffix) has under 2% drafting cost and long accept lengths on overlap-heavy workloads — [arXiv 2601.11580v2](https://arxiv.org/html/2601.11580v2); [Snowflake blog](https://www.snowflake.com/en/engineering-blog/suffixdecoding-arctic-inference-vllm/)

### Inferences
Suggested benchmark designs:
- **Determinism:** N=1000 temperature-0 runs of a fixed prompt while background load varies the batch size (1–32). Report unique completions, first-divergence index, and the throughput overhead of invariant mode. Repeat with spec-decode on and prefix-cache on. The headline is "1 unique completion with spec-decode + prefix cache at X% overhead," which LLM-42 lists as unsolved.
- **Adaptive speculation:** workloads = code-edit (InstructCoder-like), multi-turn agent traces with repeated tool outputs, chat (ShareGPT), math (GSM8K). Compare no-spec / fixed-k n-gram / suffix / 0.5B-draft / adaptive. Report tokens/s vs batch size and gap to an oracle k.
- **Structured output:** BFCL-style tool calls or JSONSchemaBench subset with Qwen2.5-1.5B. Report accept length and tokens/s with grammar-forced drafting, plus TV distance to the exact grammar-conditional distribution on small enumerable schemas.
- Caveat (inference): with a 0.5B/1.5B target on a consumer GPU, decode is memory-bound at low batch and per-step Python/CPU overhead (sampling loop, grammar masks) may dominate. Report CPU vs GPU time breakdowns. CUDA graphs may be needed for credible numbers.

### Gaps
- No benchmarks found for any of these techniques on consumer GPUs or for models under 1B targets.
- Windows-specific tooling limits (Triton, FlashAttention, CUDA graphs on WSL vs native) were not researched.
