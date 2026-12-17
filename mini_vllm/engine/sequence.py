from enum import Enum, auto


class SequenceStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


class Sequence:

    def __init__(self, prompt: str, token_ids: list[int]):

        self.prompt = prompt

        # Complete token history
        self.token_ids = list(token_ids)

        # Generated tokens only
        self.generated_token_ids = []

        # Current status
        self.status = SequenceStatus.WAITING

        # KV cache (filled during decoding)
        self.past_key_values = None

    @property
    def num_prompt_tokens(self):

        return len(self.token_ids)

    @property
    def num_generated_tokens(self):

        return len(self.generated_token_ids)

    @property
    def total_tokens(self):

        return len(self.token_ids) + len(self.generated_token_ids)

    def append_token(self, token_id: int):

        self.generated_token_ids.append(token_id)

    def get_all_tokens(self):

        return self.token_ids + self.generated_token_ids

    def set_running(self):

        self.status = SequenceStatus.RUNNING

    def set_finished(self):

        self.status = SequenceStatus.FINISHED

    def __repr__(self):

        return (
            f"Sequence("
            f"status={self.status.name}, "
            f"prompt_tokens={self.num_prompt_tokens}, "
            f"generated={self.num_generated_tokens}"
            f")"
        )