from typing import Iterator, Sized

from torch.utils.data import Sampler


_UINT64_MASK = (1 << 64) - 1


def _random_uint64(value: int) -> int:
    """Soma's SplitMix64 finalizer for deterministic epoch permutations."""
    value = (value + 0x9E3779B97F4A7C15) & _UINT64_MASK
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9
    value &= _UINT64_MASK
    value = (value ^ (value >> 27)) * 0x94D049BB133111EB
    value &= _UINT64_MASK
    return value ^ (value >> 31)


def _permute(index: int, size: int, seed: int) -> int:
    """Soma's six-round Feistel permutation with cycle walking."""
    if size == 1:
        return 0
    half_bits = ((size - 1).bit_length() + 1) // 2
    mask = (1 << half_bits) - 1
    keys = [_random_uint64(seed + round_index) for round_index in range(6)]
    while True:
        left, right = index >> half_bits, index & mask
        for key in keys:
            left, right = right, left ^ (_random_uint64(right ^ key) & mask)
        index = (left << half_bits) | right
        if index < size:
            return index


class ResumableEpochSampler(Sampler[int]):
    def __init__(self, dataset: Sized, seed: int, batch_size: int, num_processes: int):
        self.dataset = dataset
        self.seed = int(seed)
        self.batch_size = int(batch_size)
        self.num_processes = int(num_processes)
        self.epoch = 0
        self.epoch_offset = 0
        self.resume_batch_offset = 0

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def set_epoch_offset(self, epoch_offset: int):
        self.epoch_offset = int(epoch_offset)

    def set_resume_batch_offset(self, batch_in_epoch: int):
        self.resume_batch_offset = int(batch_in_epoch)

    def clear_resume_batch_offset(self):
        self.resume_batch_offset = 0

    def __iter__(self) -> Iterator[int]:
        size = len(self.dataset)
        epoch_seed = _random_uint64(
            (self.seed & _UINT64_MASK) ^ (self.epoch + self.epoch_offset)
        )
        start = 0
        if self.epoch == 0 and self.resume_batch_offset > 0:
            start = self.resume_batch_offset * self.batch_size * self.num_processes
        indices = (_permute(position, size, epoch_seed) for position in range(start, size))
        # Carry epoch in the index so worker processes (including persistent
        # workers) use the same reproducible source subset as the sampler.
        epoch_index = getattr(self.dataset, "index_for_epoch", None)
        if epoch_index is not None:
            return (epoch_index(index, self.epoch + self.epoch_offset) for index in indices)
        return indices

    def __len__(self) -> int:
        return len(self.dataset)
