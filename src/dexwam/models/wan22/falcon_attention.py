"""Falcon-style packed FlashAttention; no SDPA on this path."""
from functools import lru_cache
from typing import NamedTuple

import torch


class PackedKeyMask(NamedTuple):
    """Caption metadata prepared once outside the denoising/compile loop."""

    mask: torch.Tensor
    indices: torch.Tensor
    cu_lengths: torch.Tensor
    nonempty: torch.Tensor
    all_valid: bool = False


def prepare_key_mask(mask: torch.Tensor) -> PackedKeyMask:
    """Resolve dynamic boolean indexing once, including empty captions."""
    if mask.ndim != 2 or mask.dtype != torch.bool or mask.shape[1] == 0:
        raise ValueError("Expected nonempty boolean key padding mask [B,K]")
    nonempty = mask.any(-1)
    safe_mask = mask.clone()
    safe_mask[:, 0] |= ~nonempty
    lengths = safe_mask.sum(-1, dtype=torch.int32)
    indices = safe_mask.flatten().nonzero().flatten()
    return PackedKeyMask(
        mask, indices,
        torch.cat((lengths.new_zeros(1), lengths.cumsum(0, dtype=torch.int32))),
        nonempty,
        indices.numel() == mask.numel() and mask.shape[1] > 1,
    )


@lru_cache(maxsize=16)
def flash_varlen_kernel(device=None):
    # This CuTe revision supports SM90/100/110; RTX 5090 is SM120.
    major, _ = torch.cuda.get_device_capability(device)
    # ss-falcon prefers FA3 when installed. Restrict it to supported Hopper
    # hardware; retain FA4/FA2 dispatch for other GPU generations.
    if major == 9:
        try:
            from flash_attn_interface import flash_attn_varlen_func
            return flash_attn_varlen_func
        except ImportError:
            pass
    if major in (9, 10, 11):
        from flash_attn.cute import flash_attn_varlen_func
    else:
        from flash_attn import flash_attn_varlen_func
    return flash_attn_varlen_func


@lru_cache(maxsize=128)
def _cached_uniform_cu_lengths(batch, length, device):
    return torch.arange(batch + 1, device=device, dtype=torch.int32) * length


def uniform_cu_lengths(batch, length, device):
    # Compiled graphs own their tensors; keep Python cache mutation outside them.
    if torch.compiler.is_compiling():
        return torch.arange(batch + 1, device=device, dtype=torch.int32) * length
    return _cached_uniform_cu_lengths(batch, length, device)


def packed_attention(q, k, v, num_heads, key_mask=None):
    """Attend to all valid keys per sample, without a quadratic mask.

    CPU math is a small-model test reference. CUDA always calls FlashAttention
    and fails explicitly if its package, dtype or GPU is unsupported.
    """
    batch, nq, width = q.shape
    nk = k.shape[1]
    q = q.reshape(batch, nq, num_heads, width // num_heads)
    k = k.reshape(batch, nk, num_heads, width // num_heads)
    v = v.reshape_as(k)
    metadata = key_mask if isinstance(key_mask, PackedKeyMask) else None
    mask = metadata.mask if metadata is not None else key_mask
    if mask is not None:
        if mask.shape != (batch, nk) or mask.dtype != torch.bool:
            raise ValueError('Expected boolean key padding mask [B,K]')
    if not q.is_cuda:
        scores = torch.einsum('bqhd,bkhd->bhqk', q, k) * (q.shape[-1] ** -0.5)
        if mask is not None:
            scores = scores.masked_fill(~mask[:, None, None, :], float('-inf'))
            scores = torch.where(mask.any(-1)[:, None, None, None], scores, 0)
        probabilities = scores.softmax(-1)
        if mask is not None:
            probabilities = probabilities.masked_fill(~mask[:, None, None, :], 0)
        return torch.einsum('bhqk,bkhd->bqhd', probabilities, v).reshape(batch, nq, width)
    if q.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError('FlashAttention requires fp16 or bf16 CUDA Q/K/V')
    if key_mask is None:
        packed_k, packed_v = k.flatten(0, 1), v.flatten(0, 1)
        nonempty = None
        cu_k = uniform_cu_lengths(batch, nk, q.device)
    else:
        if metadata is None:
            metadata = prepare_key_mask(key_mask)
        cu_k = metadata.cu_lengths
        if metadata.all_valid:
            # Wan's zero-padded caption embeddings still have an all-true mask.
            # Preserve that visibility, but avoid copying every K/V tensor.
            nonempty = None
            packed_k, packed_v = k.flatten(0, 1), v.flatten(0, 1)
        else:
            nonempty = metadata.nonempty
            packed_k = k.flatten(0, 1).index_select(0, metadata.indices)
            packed_v = v.flatten(0, 1).index_select(0, metadata.indices)
    cu_q = uniform_cu_lengths(batch, nq, q.device)
    result = flash_varlen_kernel(q.device)(
        q.flatten(0, 1).contiguous(), packed_k.contiguous(), packed_v.contiguous(),
        cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
        max_seqlen_q=nq, max_seqlen_k=nk, causal=False,
    )
    # FA4 revisions may return (output, lse), while FA2 returns output alone.
    output = result[0] if isinstance(result, tuple) else result
    output = output.reshape(batch, nq, width)
    if nonempty is not None:
        output = output * nonempty[:, None, None]
    return output


def video_attention(q, k, v, num_heads, view_shapes=None, action_kv=None):
    """Condition frames across views see only each other; future sees all."""
    if view_shapes is None:
        return packed_attention(q, k, v, num_heads)
    conditions, futures = [], []
    offset = 0
    for t, h, w in view_shapes:
        n = h * w
        conditions.append((offset, offset + n))
        if t > 1:
            futures.append((offset + n, offset + t*n))
        offset += t*n
    if offset != q.shape[1]:
        raise ValueError("View shapes do not match video tokens")
    def gather(x, ranges):
        return torch.cat([x[:, start:end] for start, end in ranges], dim=1)
    cond = packed_attention(gather(q, conditions), gather(k, conditions),
                            gather(v, conditions), num_heads)
    future_k, future_v = k, v
    if action_kv is not None:
        future_k = torch.cat((k, action_kv[0]), dim=1)
        future_v = torch.cat((v, action_kv[1]), dim=1)
    future = packed_attention(gather(q, futures), future_k, future_v, num_heads) if futures else None
    chunks, ci, fi = [], 0, 0
    for t, h, w in view_shapes:
        n = h*w
        chunks.append(cond[:, ci:ci+n])
        ci += n
        if t > 1:
            nf = (t-1)*n
            chunks.append(future[:, fi:fi+nf])
            fi += nf
    return torch.cat(chunks, dim=1)


def joint_attention_split(qv, kv, vv, qa, ka, va, num_heads, bridge, video_shapes=None, bidirectional=False,
                          state_tokens=0):
    """Bridge action to video; optionally let future video attend action."""
    if state_tokens:
        # DreamZero conditioning topology: the current state is an action-expert
        # prefix. It sees itself only; future video and actions always see it.
        if state_tokens != 1 or video_shapes is None:
            raise ValueError("State conditioning requires one current-state token and view shapes")
        qs, ks, vs = qa[:, :1], ka[:, :1], va[:, :1]
        qa, ka, va = qa[:, 1:], ka[:, 1:], va[:, 1:]
        future_kv = (torch.cat((ks, ka), 1), torch.cat((vs, va), 1)) if bidirectional and bridge else (ks, vs)
        video = video_attention(qv, kv, vv, num_heads, video_shapes, future_kv)
        action_k, action_v = torch.cat((ks, ka), 1), torch.cat((vs, va), 1)
        if bridge:
            action_k, action_v = torch.cat((kv, action_k), 1), torch.cat((vv, action_v), 1)
        state = packed_attention(qs, ks, vs, num_heads)
        action = packed_attention(qa, action_k, action_v, num_heads)
        return video, torch.cat((state, action), 1)
    if bidirectional and bridge and video_shapes is None:
        raise ValueError("Bidirectional bridges require condition-frame view shapes")
    video = video_attention(qv, kv, vv, num_heads, video_shapes,
                            (ka, va) if bidirectional and bridge else None)
    if bridge:
        ka, va = torch.cat((kv, ka), dim=1), torch.cat((vv, va), dim=1)
    action = packed_attention(qa, ka, va, num_heads)
    return video, action


def joint_attention(qv, kv, vv, qa, ka, va, num_heads, bridge):
    """Compatibility interface for callers needing a combined token stream."""
    return torch.cat(joint_attention_split(qv, kv, vv, qa, ka, va, num_heads, bridge), dim=1)
