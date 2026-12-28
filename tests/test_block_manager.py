"""F2 bookkeeping tests. Pure Python, no GPU, run in milliseconds."""

import pytest

from mini_vllm.memory import BlockManager, OutOfBlocks


def test_blocks_allocated_on_demand():
    m = BlockManager(num_blocks=10, block_size=4)
    m.append(0, 5)  # 5 tokens -> 2 blocks (4 + 1)
    assert len(m.block_table(0)) == 2
    m.append(0, 3)  # 8 tokens -> still 2 blocks (exactly full)
    assert len(m.block_table(0)) == 2
    m.append(0, 1)  # 9 tokens -> 3 blocks
    assert len(m.block_table(0)) == 3
    assert m.num_free_blocks == 7


def test_slots_follow_block_table():
    m = BlockManager(num_blocks=10, block_size=4)
    m.append(1, 2)  # seq 1 takes block 0
    slots = m.append(2, 6)  # seq 2 takes blocks 1, 2
    assert m.block_table(2) == [1, 2]
    assert slots == [4, 5, 6, 7, 8, 9]  # block * block_size + offset


def test_no_block_shared_between_sequences():
    m = BlockManager(num_blocks=20, block_size=4)
    for sid, n in enumerate([3, 9, 1, 16, 7]):
        m.append(sid, n)
    all_blocks = [b for sid in range(5) for b in m.block_table(sid)]
    assert len(all_blocks) == len(set(all_blocks))


def test_free_returns_blocks_for_reuse():
    m = BlockManager(num_blocks=3, block_size=4)
    m.append(0, 12)  # uses all 3 blocks
    assert m.num_free_blocks == 0
    assert m.free(0) == 3
    assert m.num_free_blocks == 3
    m.append(1, 12)  # fits again
    assert not m.has(0) and m.num_tokens(1) == 12


def test_out_of_blocks_changes_nothing():
    m = BlockManager(num_blocks=2, block_size=4)
    m.append(0, 6)  # 2 blocks
    with pytest.raises(OutOfBlocks):
        m.append(0, 5)  # would need a 3rd block
    assert m.num_tokens(0) == 6 and len(m.block_table(0)) == 2
    assert not m.can_append(1, 1)
