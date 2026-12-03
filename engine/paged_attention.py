"""Decode attention that reads each sequence's KV blocks in place (D-025).

The gather path (``PagedBatchCache._gather``) copies every sequence's blocks into one padded
tensor and masks the padding, so the batch costs as much as its longest sequence. The functions
here take the pool tensors, the block tables and the lengths directly and touch only the positions
each sequence really has.

Two implementations share one signature (:data:`DecodeAttention`):

* :func:`decode_attention_reference` is plain PyTorch in float64. It is the yardstick the kernel
  is checked against, and it also runs on a CPU, so the plumbing around it can be tested without
  a GPU.
* ``engine.triton_paged_attention.paged_decode_attention`` is the Triton kernel (GPU only; Triton
  is imported only when it is asked for).

Conventions, the same as ``PagedBatchCache``: ``k_pool`` and ``v_pool`` are one layer's pool,
``[num_blocks, kv_heads, block_size, head_dim]``; ``tables`` is ``[batch, width]`` block ids, padded
with block 0 beyond a sequence's own blocks; ``lengths`` is the number of tokens each sequence had
cached **before** the new one, so the new token's key and value (already written to the pool) sit
at index ``lengths`` and each sequence attends over ``lengths + 1`` positions.
"""

from __future__ import annotations

import argparse
import functools
import math
from collections.abc import Callable

import torch
from torch import Tensor

# (q [batch, heads, 1, head_dim], k_pool, v_pool, tables, lengths) -> [batch, heads, 1, head_dim]
DecodeAttention = Callable[[Tensor, Tensor, Tensor, Tensor, Tensor], Tensor]


def decode_attention_reference(
    q: Tensor,
    k_pool: Tensor,
    v_pool: Tensor,
    tables: Tensor,
    lengths: Tensor,
    dtype: torch.dtype | None = None,
) -> Tensor:
    """Decode attention for each sequence alone, in float64, reading only its own positions.

    Slow (a Python loop over the batch) and meant as ground truth. The result has ``q``'s dtype
    unless ``dtype`` says otherwise (the correctness gate asks for float64, to measure another
    implementation's error without this one's final rounding). Table entries past a sequence's
    last block are never indexed, so whatever they point at (block 0 in the engine) cannot leak
    in.
    """
    batch, heads, new, head_dim = q.shape
    if new != 1:
        raise ValueError("decode attention takes one new token per sequence")
    kv_heads, block_size = k_pool.shape[1], k_pool.shape[2]
    group = heads // kv_heads
    out_dtype = q.dtype if dtype is None else dtype
    out = torch.empty(q.shape, dtype=out_dtype, device=q.device)
    for row in range(batch):
        count = int(lengths[row]) + 1
        blocks = tables[row, : math.ceil(count / block_size)]
        keys = k_pool[blocks].permute(1, 0, 2, 3).reshape(kv_heads, -1, head_dim)[:, :count]
        values = v_pool[blocks].permute(1, 0, 2, 3).reshape(kv_heads, -1, head_dim)[:, :count]
        keys = keys.double().repeat_interleave(group, dim=0)  # [heads, count, head_dim]
        values = values.double().repeat_interleave(group, dim=0)
        query = q[row, :, 0, :].double()  # [heads, head_dim]
        scores = torch.einsum("hd,htd->ht", query, keys) / math.sqrt(head_dim)
        weights = torch.softmax(scores, dim=-1)
        out[row, :, 0, :] = torch.einsum("ht,htd->hd", weights, values).to(out_dtype)
    return out


def split_blocks(num_blocks: int, splits: int, split: int) -> range:
    """The blocks, of a sequence with ``num_blocks`` of them, that split number ``split`` walks.

    The blocks are dealt out in order, ``ceil(num_blocks / splits)`` to each split; the last splits
    may get fewer or none. Both the reference below and the split-KV Triton kernel
    (``engine.triton_split_attention``) use exactly this rule.
    """
    per_split = -(-num_blocks // splits)
    start = min(split * per_split, num_blocks)
    return range(start, min(num_blocks, start + per_split))


def split_decode_attention_reference(
    q: Tensor,
    k_pool: Tensor,
    v_pool: Tensor,
    tables: Tensor,
    lengths: Tensor,
    splits: int,
    dtype: torch.dtype | None = None,
) -> Tensor:
    """Decode attention computed the split-KV way, in float64, for checking the algorithm on a CPU.

    Each sequence's blocks are divided over ``splits`` partial computations, each producing a
    running maximum, a running sum of exponentials and a weighted sum of values (an online softmax
    over its own blocks only, empty for a split with no blocks), and the partial results are merged
    by rescaling to the largest maximum. The answer must equal :func:`decode_attention_reference`'s.
    """
    batch, heads, new, head_dim = q.shape
    if new != 1:
        raise ValueError("decode attention takes one new token per sequence")
    if splits < 1:
        raise ValueError("splits must be at least 1")
    kv_heads, block_size = k_pool.shape[1], k_pool.shape[2]
    group = heads // kv_heads
    out_dtype = q.dtype if dtype is None else dtype
    out = torch.empty(q.shape, dtype=out_dtype, device=q.device)
    for row in range(batch):
        count = int(lengths[row]) + 1
        num_blocks = math.ceil(count / block_size)
        query = q[row, :, 0, :].double()  # [heads, head_dim]
        partials: list[tuple[Tensor, Tensor, Tensor]] = []
        for split in range(splits):
            blocks = split_blocks(num_blocks, splits, split)
            if len(blocks) == 0:
                shape = (heads,)
                empty = (
                    torch.full(shape, -math.inf, dtype=torch.float64, device=q.device),
                    torch.zeros(shape, dtype=torch.float64, device=q.device),
                    torch.zeros(heads, head_dim, dtype=torch.float64, device=q.device),
                )
                partials.append(empty)
                continue
            first, last = blocks.start * block_size, min(blocks.stop * block_size, count)
            ids = tables[row, blocks.start : blocks.stop]
            keys = (
                k_pool[ids].permute(1, 0, 2, 3).reshape(kv_heads, -1, head_dim)[:, : last - first]
            )
            values = v_pool[ids].permute(1, 0, 2, 3).reshape(kv_heads, -1, head_dim)
            values = values[:, : last - first]
            keys = keys.double().repeat_interleave(group, dim=0)
            values = values.double().repeat_interleave(group, dim=0)
            scores = torch.einsum("hd,htd->ht", query, keys) / math.sqrt(head_dim)
            peak = scores.max(dim=-1).values  # [heads]
            weights = torch.exp(scores - peak[:, None])
            partials.append(
                (peak, weights.sum(dim=-1), torch.einsum("ht,htd->hd", weights, values))
            )
        peaks = torch.stack([p[0] for p in partials])  # [splits, heads]
        overall = peaks.max(dim=0).values
        scale = torch.exp(peaks - overall[None, :])  # 0 for an empty split
        sums = torch.stack([p[1] for p in partials])  # [splits, heads]
        values_sum = torch.stack([p[2] for p in partials])  # [splits, heads, head_dim]
        total = (scale * sums).sum(dim=0)
        merged = (scale[:, :, None] * values_sum).sum(dim=0)
        out[row, :, 0, :] = (merged / total[:, None]).to(out_dtype)
    return out


SPLIT_CHOICES = (1, 2, 4, 8)  # splits of each sequence's blocks; 1 is the unsplit kernel
WARP_CHOICES = (1, 2, 4, 8)
DEFAULT_WARPS = 2  # what the engine has always launched the kernel with


def add_kernel_options(parser: argparse.ArgumentParser) -> None:
    """``--decode-splits`` and ``--decode-warps``, the launch options of the decode kernel (D-034).

    The defaults (1 split, 2 warps) are the kernel the engine has always used. They only have an
    effect together with the option that turns the kernel on in each tool.
    """
    parser.add_argument(
        "--decode-splits",
        type=int,
        choices=SPLIT_CHOICES,
        default=1,
        help="split each sequence's blocks over this many programs, then merge (split-KV, D-031, "
        "D-034); 1 is the unsplit kernel and the default",
    )
    parser.add_argument(
        "--decode-warps",
        type=int,
        choices=WARP_CHOICES,
        default=DEFAULT_WARPS,
        help="warps per program of the Triton decode kernel (default 2)",
    )


def kernel_options_are_default(splits: int, warps: int) -> bool:
    return splits == 1 and warps == DEFAULT_WARPS


def resolve_from_args(name: str, args: argparse.Namespace) -> DecodeAttention:
    """``resolve_kernel`` with the ``--decode-splits`` and ``--decode-warps`` a tool parsed."""
    return resolve_kernel(name, args.decode_splits, args.decode_warps)


def resolve_kernel(name: str, splits: int = 1, warps: int = DEFAULT_WARPS) -> DecodeAttention:
    """The decode-attention function called ``name``: ``"triton"`` or ``"reference"``.

    ``splits`` (1, 2, 4 or 8) divides each sequence's blocks over that many programs whose partial
    results are merged afterwards (split-KV); 1 is the original kernel. ``warps`` is the Triton
    launch option. With the defaults the original kernel function itself is returned, unchanged.
    The ``"reference"`` function is float64 PyTorch: with ``splits`` above 1 it computes the split
    algorithm (so the plumbing can be tested on a CPU) and it ignores ``warps``.

    ``"triton"`` needs a CUDA GPU and Triton and says so if either is missing, rather than
    quietly falling back (a benchmark run with the flag on must really use the kernel).
    """
    if splits not in SPLIT_CHOICES:
        raise ValueError(f"splits must be one of {SPLIT_CHOICES}, got {splits}")
    if warps not in WARP_CHOICES:
        raise ValueError(f"warps must be one of {WARP_CHOICES}, got {warps}")
    if name == "reference":
        if splits == 1:
            return decode_attention_reference
        return functools.partial(split_decode_attention_reference, splits=splits)
    if name == "triton":
        if not torch.cuda.is_available():
            raise RuntimeError("the Triton paged-attention kernel needs a CUDA GPU")
        try:
            from engine.triton_paged_attention import paged_decode_attention

            if splits > 1:  # the split-KV module is only imported when it is asked for
                from engine.triton_split_attention import split_variant
        except ImportError as error:  # pragma: no cover - depends on the machine
            raise RuntimeError(
                "the Triton paged-attention kernel needs Triton installed"
            ) from error
        if splits > 1:
            return split_variant(splits, warps)
        if warps == DEFAULT_WARPS:
            return paged_decode_attention
        return functools.partial(paged_decode_attention, num_warps=warps)
    raise ValueError(f"unknown paged-attention implementation {name!r}")
