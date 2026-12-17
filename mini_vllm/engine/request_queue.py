from collections import deque

from mini_vllm.engine.sequence import Sequence


class RequestQueue:

    def __init__(self):

        self.waiting = deque()

    def add(self, sequence: Sequence):

        self.waiting.append(sequence)

    def pop(self):

        if self.empty():
            return None

        return self.waiting.popleft()

    def empty(self):

        return len(self.waiting) == 0

    def size(self):

        return len(self.waiting)

    def peek(self):

        if self.empty():
            return None

        return self.waiting[0]

    def __len__(self):

        return len(self.waiting)

    def __repr__(self):

        return (
            f"RequestQueue("
            f"waiting={len(self.waiting)})"
        )