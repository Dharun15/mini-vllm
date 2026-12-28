"""A request as the engine sees it: prompt tokens, generated tokens,
sampling settings, status and timestamps (for latency metrics)."""

import itertools
import time
from dataclasses import dataclass, field
from enum import Enum, auto


class SequenceStatus(Enum):
    WAITING = auto()  # queued, no KV cache yet (or preempted and dropped it)
    RUNNING = auto()  # has KV cache, decoding one token per step
    FINISHED = auto()


@dataclass
class SamplingParams:
    max_tokens: int = 128
    temperature: float = 0.0  # 0 = greedy
    top_p: float = 1.0
    ignore_eos: bool = False  # keep going past EOS (used by benchmarks)
    stop_token_ids: tuple = ()


_ids = itertools.count()


@dataclass
class Sequence:
    prompt_token_ids: list
    params: SamplingParams = field(default_factory=SamplingParams)
    seq_id: int = field(default_factory=lambda: next(_ids))
    output_token_ids: list = field(default_factory=list)
    status: SequenceStatus = SequenceStatus.WAITING
    finish_reason: str | None = None  # "stop" | "length"
    num_preemptions: int = 0
    # Tokens whose K/V are already in the cache. Each step feeds the gap
    # num_computed_tokens..num_tokens: 1 token while decoding, a prompt
    # chunk while prefilling (chunked prefill).
    num_computed_tokens: int = 0
    # Async scheduling: the newest output token may still be on the GPU.
    # It sits in output_token_ids as -1 until the step is read back;
    # pending_row is its row in that step's sampled-token tensor.
    pending_row: int | None = None

    arrival_time: float = field(default_factory=time.perf_counter)
    first_token_time: float | None = None
    finish_time: float | None = None

    @property
    def all_token_ids(self) -> list:
        return self.prompt_token_ids + self.output_token_ids

    @property
    def num_tokens(self) -> int:
        return len(self.prompt_token_ids) + len(self.output_token_ids)

    @property
    def is_finished(self) -> bool:
        return self.status == SequenceStatus.FINISHED

    def __repr__(self):
        return (f"Sequence(id={self.seq_id}, {self.status.name}, "
                f"prompt={len(self.prompt_token_ids)}, out={len(self.output_token_ids)})")
