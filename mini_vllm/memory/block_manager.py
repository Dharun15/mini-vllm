"""Block manager: the bookkeeping half of the paged KV cache.

GPU memory for the KV cache is cut into fixed-size *blocks* (e.g. 16 tokens
each). A sequence doesn't get one big contiguous chunk; it gets a list of
block ids, its *block table*, and grows one block at a time.

This file only does bookkeeping (which block belongs to whom). It never
touches GPU tensors; that's KVPool's job. Keeping them apart makes this part
easy to unit-test and, later, easy to log (every allocate/free is a
scheduler-relevant event for latency receipts).

Analogy: a binder with numbered pages. Each sequence owns some pages, in
order. When a page fills up it gets the next free page, from anywhere in the
binder.
"""

from collections import deque


class OutOfBlocks(Exception):
    """Raised when a sequence needs a new block and none are free."""


class BlockManager:
    def __init__(self, num_blocks: int, block_size: int):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self._free = deque(range(num_blocks))
        self._tables: dict[int, list[int]] = {}  # seq_id -> block ids, in order
        self._lengths: dict[int, int] = {}  # seq_id -> tokens stored

    # ----- queries -------------------------------------------------------

    @property
    def num_free_blocks(self) -> int:
        return len(self._free)

    @property
    def num_used_blocks(self) -> int:
        return self.num_blocks - len(self._free)

    def num_tokens(self, seq_id: int) -> int:
        return self._lengths.get(seq_id, 0)

    def block_table(self, seq_id: int) -> list[int]:
        return self._tables.get(seq_id, [])

    def has(self, seq_id: int) -> bool:
        return seq_id in self._tables

    def blocks_needed(self, seq_id: int, num_new_tokens: int) -> int:
        """How many *extra* blocks storing num_new_tokens more would take."""
        have = len(self.block_table(seq_id))
        total = self.num_tokens(seq_id) + num_new_tokens
        need = -(-total // self.block_size)  # ceil division
        return max(0, need - have)

    def can_append(self, seq_id: int, num_new_tokens: int) -> bool:
        return self.blocks_needed(seq_id, num_new_tokens) <= self.num_free_blocks

    def slot(self, seq_id: int, token_index: int) -> int:
        """Global slot (position in the flat pool) of a sequence's token."""
        block = self._tables[seq_id][token_index // self.block_size]
        return block * self.block_size + token_index % self.block_size

    # ----- updates -------------------------------------------------------

    def append(self, seq_id: int, num_new_tokens: int) -> list[int]:
        """Reserve room for num_new_tokens more tokens of seq_id.

        Returns the slot for each new token, i.e. where KVPool should write
        its key/value. All-or-nothing: on OutOfBlocks nothing changes.
        """
        extra = self.blocks_needed(seq_id, num_new_tokens)
        if extra > self.num_free_blocks:
            raise OutOfBlocks(
                f"seq {seq_id} needs {extra} more blocks, only {self.num_free_blocks} free"
            )
        table = self._tables.setdefault(seq_id, [])
        for _ in range(extra):
            table.append(self._free.popleft())

        start = self._lengths.get(seq_id, 0)
        self._lengths[seq_id] = start + num_new_tokens
        return [self.slot(seq_id, i) for i in range(start, start + num_new_tokens)]

    def free(self, seq_id: int) -> int:
        """Give all of seq_id's blocks back. Returns how many were freed."""
        table = self._tables.pop(seq_id, [])
        self._lengths.pop(seq_id, None)
        self._free.extend(table)
        return len(table)

    def __repr__(self):
        return (
            f"BlockManager(used={self.num_used_blocks}/{self.num_blocks} blocks, "
            f"block_size={self.block_size}, seqs={len(self._tables)})"
        )
