# MIT License
#
# Copyright (c) Authors of
# "Cameras as Relative Positional Encoding" https://arxiv.org/pdf/2507.10496
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

# How to use PRoPE attention for self-attention:
#
# 1. Easiest way (fast):
#    attn = PropeDotProductAttention(...)
#    o = attn(q, k, v, viewmats, Ks)
#
# 2. More flexible way (fast):
#    attn = PropeDotProductAttention(...)
#    attn._precompute_and_cache_apply_fns(viewmats, Ks)
#    q = attn._apply_to_q(q)
#    k = attn._apply_to_kv(k)
#    v = attn._apply_to_kv(v)
#    o = scaled_dot_product_attention(q, k, v, **kwargs)
#    o = attn._apply_to_o(o)
#
# 3. The most flexible way (but slower because repeated computation of RoPE coefficients):
#    o = prope_dot_product_attention(q, k, v, ...)
#
# How to use PRoPE attention for cross-attention:
#
#    attn_src = PropeDotProductAttention(...)
#    attn_tgt = PropeDotProductAttention(...)
#    attn_src._precompute_and_cache_apply_fns(viewmats_src, Ks_src)
#    attn_tgt._precompute_and_cache_apply_fns(viewmats_tgt, Ks_tgt)
#    q_src = attn_src._apply_to_q(q_src)
#    k_tgt = attn_tgt._apply_to_kv(k_tgt)
#    v_tgt = attn_tgt._apply_to_kv(v_tgt)
#    o_src = scaled_dot_product_attention(q_src, k_tgt, v_tgt, **kwargs)
#    o_src = attn_src._apply_to_o(o_src)

from functools import partial
import math
from typing import Callable, Optional, Tuple, List

import mindspore as ms
from mindspore import mint, nn, ops

def flash_attention(q, k, v, compatibility_mode=False):
    del compatibility_mode
    scale = 1.0 / math.sqrt(q.shape[-1])
    if (
        hasattr(ops, "flash_attention_score")
        and ms.get_context("device_target") == "Ascend"
        and q.shape[-1] <= 768
    ):
        # q/k/v keep the original BNSD layout. Scaling q explicitly avoids
        # version differences in the FlashAttentionScore scale argument.
        return ops.flash_attention_score(
            q * scale,
            k,
            v,
            q.shape[1],
            input_layout="BNSD",
        )

    scores = ops.matmul(
        q.astype(ms.float32),
        k.swapaxes(-1, -2).astype(ms.float32),
    ) * scale
    probabilities = ops.softmax(scores, axis=-1).astype(v.dtype)
    return ops.matmul(probabilities, v)


class PropeDotProductAttention(nn.Cell):
    """PRoPE attention with precomputed RoPE coefficients."""

    coeffs_x_0: ms.Tensor
    coeffs_x_1: ms.Tensor
    coeffs_y_0: ms.Tensor
    coeffs_y_1: ms.Tensor

    def __init__(
        self,
        head_dim: int,
        patches_x: int,
        patches_y: int,
        image_width: int,
        image_height: int,
        freq_base = 100.0,
        freq_scale = 1.0,
    ):
        super().__init__()
        self.head_dim = head_dim
        self.patches_x = patches_x
        self.patches_y = patches_y
        self.image_width = image_width
        self.image_height = image_height

        coeffs_x: Tuple[ms.Tensor, ms.Tensor] = _rope_precompute_coeffs(
            ops.tile(mint.arange(0, patches_x, 1, dtype=ms.float32), (patches_y,)),
            freq_base=freq_base,
            freq_scale=freq_scale,
            feat_dim=head_dim // 4,
        )
        coeffs_y: Tuple[ms.Tensor, ms.Tensor] = _rope_precompute_coeffs(
            ops.repeat_interleave(
                mint.arange(0, patches_y, 1, dtype=ms.float32), patches_x
            ),
            freq_base=freq_base,
            freq_scale=freq_scale,
            feat_dim=head_dim // 4,
        )
        # Do not save coeffs to checkpoint as `cameras` might change during testing.
        self.coeffs_x_0 = coeffs_x[0]
        self.coeffs_x_1 = coeffs_x[1]
        self.coeffs_y_0 = coeffs_y[0]
        self.coeffs_y_1 = coeffs_y[1]

    # override load_state_dict to not load coeffs if they exist (for backward compatibility)
    def load_state_dict(self, state_dict, strict=True):
        # remove coeffs from state_dict
        state_dict.pop("coeffs_x_0", None)
        state_dict.pop("coeffs_x_1", None)
        state_dict.pop("coeffs_y_0", None)
        state_dict.pop("coeffs_y_1", None)
        return ms.load_param_into_net(self, state_dict, strict_load=strict)

    def construct(
        self,
        q: ms.Tensor,  # (batch, num_heads, seqlen, head_dim)
        k: ms.Tensor,  # (batch, num_heads, seqlen, head_dim)
        v: ms.Tensor,  # (batch, num_heads, seqlen, head_dim)
        viewmats: ms.Tensor,  # (batch, cameras, 4, 4)
        Ks: Optional[ms.Tensor],  # (batch, cameras, 3, 3)
        **kwargs,
    ) -> ms.Tensor:
        return prope_dot_product_attention(
            q,
            k,
            v,
            viewmats=viewmats,
            Ks=Ks,
            patches_x=self.patches_x,
            patches_y=self.patches_y,
            image_width=self.image_width,
            image_height=self.image_height,
            coeffs_x=(self.coeffs_x_0, self.coeffs_x_1),
            coeffs_y=(self.coeffs_y_0, self.coeffs_y_1),
            **kwargs,
        )

    def _precompute_and_cache_apply_fns(
        self, viewmats: ms.Tensor, Ks: Optional[ms.Tensor]
    ):
        (batch, cameras, _, _) = viewmats.shape
        assert viewmats.shape == (batch, cameras, 4, 4)
        assert Ks is None or Ks.shape == (batch, cameras, 3, 3)
        self.cameras = cameras

        self.apply_fn_q, self.apply_fn_kv, self.apply_fn_o = _prepare_apply_fns(
            head_dim=self.head_dim,
            viewmats=viewmats,
            Ks=Ks,
            patches_x=self.patches_x,
            patches_y=self.patches_y,
            image_width=self.image_width,
            image_height=self.image_height,
            coeffs_x=(self.coeffs_x_0, self.coeffs_x_1),
            coeffs_y=(self.coeffs_y_0, self.coeffs_y_1),
        )

    def _apply_to_q(self, q: ms.Tensor) -> ms.Tensor:
        (batch, num_heads, seqlen, head_dim) = q.shape
        assert seqlen == self.cameras * self.patches_x * self.patches_y
        assert head_dim == self.head_dim
        assert q.shape == (batch, num_heads, seqlen, head_dim)
        assert self.apply_fn_q is not None
        return self.apply_fn_q(q)

    def _apply_to_kv(self, kv: ms.Tensor) -> ms.Tensor:
        (batch, num_heads, seqlen, head_dim) = kv.shape
        assert seqlen == self.cameras * self.patches_x * self.patches_y
        assert head_dim == self.head_dim
        assert kv.shape == (batch, num_heads, seqlen, head_dim)
        assert self.apply_fn_kv is not None
        return self.apply_fn_kv(kv)

    def _apply_to_o(self, o: ms.Tensor) -> ms.Tensor:
        (batch, num_heads, seqlen, head_dim) = o.shape
        assert seqlen == self.cameras * self.patches_x * self.patches_y
        assert head_dim == self.head_dim
        assert o.shape == (batch, num_heads, seqlen, head_dim)
        assert self.apply_fn_o is not None
        return self.apply_fn_o(o)


def prope_dot_product_attention(
    q: ms.Tensor,  # (batch, num_heads, seqlen, head_dim)
    k: ms.Tensor,  # (batch, num_heads, seqlen, head_dim)
    v: ms.Tensor,  # (batch, num_heads, seqlen, head_dim)
    *,
    viewmats: ms.Tensor,  # (batch, cameras, 4, 4)
    Ks: Optional[ms.Tensor],  # (batch, cameras, 3, 3)
    patches_x: int,  # How many patches wide is each image?
    patches_y: int,  # How many patches tall is each image?
    image_width: int,  # Width of the image. Used to normalize intrinsics.
    image_height: int,  # Height of the image. Used to normalize intrinsics.
    coeffs_x: Optional[Tuple[ms.Tensor, ms.Tensor]] = None,
    coeffs_y: Optional[Tuple[ms.Tensor, ms.Tensor]] = None,
    **kwargs,
) -> ms.Tensor:
    """Similar to torch.nn.functional.scaled_dot_product_attention, but applies PRoPE-style
    positional encoding.

    Currently, we assume that the sequence length is equal to:

        cameras * patches_x * patches_y

    And token ordering allows the `(seqlen,)` axis to be reshaped into
    `(cameras, patches_x, patches_y)`.
    """
    # We're going to assume self-attention: all inputs are the same shape.
    (batch, num_heads, seqlen, head_dim) = q.shape

    cameras = viewmats.shape[1]
    assert q.shape == k.shape == v.shape
    assert viewmats.shape == (batch, cameras, 4, 4)
    assert Ks is None or Ks.shape == (batch, cameras, 3, 3)
    # print(seqlen,cameras,patches_x,patches_y)
    assert seqlen == cameras * patches_x * patches_y

    apply_fn_q, apply_fn_kv, apply_fn_o = _prepare_apply_fns(
        head_dim=head_dim,
        viewmats=viewmats,
        Ks=Ks,
        patches_x=patches_x,
        patches_y=patches_y,
        image_width=image_width,
        image_height=image_height,
        coeffs_x=coeffs_x,
        coeffs_y=coeffs_y,
    )

    out = flash_attention(
        q=apply_fn_q(q),
        k=apply_fn_kv(k),
        v=apply_fn_kv(v),
        **kwargs,
    ).astype(ms.bfloat16)

    # out = flash_attention(
    #     q=apply_fn_q(q).astype(ms.bfloat16),
    #     k=apply_fn_kv(k).astype(ms.bfloat16),
    #     v=apply_fn_kv(v).astype(ms.bfloat16),
    #     **kwargs,
    # ).astype(ms.bfloat16)
    out = apply_fn_o(out).astype(ms.bfloat16)
    assert out.shape == (batch, num_heads, seqlen, head_dim)
    return out


def _prepare_apply_fns(
    head_dim: int,  # Q/K/V will have this last dimension
    viewmats: ms.Tensor,  # (batch, cameras, 4, 4)
    Ks: Optional[ms.Tensor],  # (batch, cameras, 3, 3)
    patches_x: int,  # How many patches wide is each image?
    patches_y: int,  # How many patches tall is each image?
    image_width: int,  # Width of the image. Used to normalize intrinsics.
    image_height: int,  # Height of the image. Used to normalize intrinsics.
    coeffs_x: Optional[ms.Tensor] = None,
    coeffs_y: Optional[ms.Tensor] = None,
) -> Tuple[
    Callable[[ms.Tensor], ms.Tensor],
    Callable[[ms.Tensor], ms.Tensor],
    Callable[[ms.Tensor], ms.Tensor],
]:
    """Prepare transforms for PRoPE-style positional encoding."""
    (batch, cameras, _, _) = viewmats.shape

    # Normalize camera intrinsics.
    if Ks is not None:
        Ks = Ks.astype(ms.bfloat16)
        viewmats = viewmats.astype(ms.bfloat16)
        Ks_norm = ops.zeros_like(Ks).astype(ms.bfloat16)
        Ks_norm[..., 0, 0] = Ks[..., 0, 0] / image_width
        Ks_norm[..., 1, 1] = Ks[..., 1, 1] / image_height
        Ks_norm[..., 0, 2] = Ks[..., 0, 2] / image_width - 0.5
        Ks_norm[..., 1, 2] = Ks[..., 1, 2] / image_height - 0.5
        Ks_norm[..., 2, 2] = 1.0
        del Ks

        # Compute the camera projection matrices we use in PRoPE.
        # - K is an `image<-camera` transform.
        # - viewmats is a `camera<-world` transform.
        # - P = lift(K) @ viewmats is an `image<-world` transform.
        P = ops.matmul(
            _lift_K(Ks_norm).astype(ms.float32),
            viewmats.astype(ms.float32),
        ).astype(ms.bfloat16)
        P_T = P.transpose(-1, -2)
        P_inv = ops.matmul(
            _invert_SE3(viewmats).astype(ms.float32),
            _lift_K(_invert_K(Ks_norm)).astype(ms.float32),
        ).astype(ms.bfloat16)

    else:
        # GTA formula. P is `camera<-world` transform.
        P = viewmats
        P_T = P.transpose(-1, -2)
        P_inv = _invert_SE3(viewmats)

    assert P.shape == P_inv.shape == (batch, cameras, 4, 4)

    # Precompute cos/sin terms for RoPE. We use tiles/repeats for 'row-major'
    # broadcasting.
    if coeffs_x is None:
        coeffs_x = _rope_precompute_coeffs(
            ops.tile(mint.arange(0, patches_x, 1, dtype=ms.float32), (patches_y * cameras,)),
            freq_base=100.0,
            freq_scale=1.0,
            feat_dim=head_dim // 4,
        )
    if coeffs_y is None:
        coeffs_y = _rope_precompute_coeffs(
            ops.tile(
                ops.repeat_interleave(
                    mint.arange(0, patches_y, 1, dtype=ms.float32), patches_x
                ),
                (cameras,),
            ),
            freq_base=100.0,
            freq_scale=1.0,
            feat_dim=head_dim // 4,
        )

    # Block-diagonal transforms to the inputs and outputs of the attention operator.
    assert head_dim % 4 == 0
    transforms_q = [
        (partial(_apply_tiled_projmat, matrix=P_T), head_dim // 2),
        (partial(_rope_apply_coeffs, coeffs=coeffs_x), head_dim // 4),
        (partial(_rope_apply_coeffs, coeffs=coeffs_y), head_dim // 4),
    ]
    transforms_kv = [
        (partial(_apply_tiled_projmat, matrix=P_inv), head_dim // 2),
        (partial(_rope_apply_coeffs, coeffs=coeffs_x), head_dim // 4),
        (partial(_rope_apply_coeffs, coeffs=coeffs_y), head_dim // 4),
    ]
    transforms_o = [
        (partial(_apply_tiled_projmat, matrix=P), head_dim // 2),
        (partial(_rope_apply_coeffs, coeffs=coeffs_x, inverse=True), head_dim // 4),
        (partial(_rope_apply_coeffs, coeffs=coeffs_y, inverse=True), head_dim // 4),
    ]

    apply_fn_q = partial(_apply_block_diagonal, func_size_pairs=transforms_q)
    apply_fn_kv = partial(_apply_block_diagonal, func_size_pairs=transforms_kv)
    apply_fn_o = partial(_apply_block_diagonal, func_size_pairs=transforms_o)
    return apply_fn_q, apply_fn_kv, apply_fn_o


def _apply_tiled_projmat(
    feats: ms.Tensor,  # (batch, num_heads, seqlen, feat_dim)
    matrix: ms.Tensor,  # (batch, cameras, D, D)
) -> ms.Tensor:
    """Apply projection matrix to features."""
    # - seqlen => (cameras, patches_x * patches_y)
    # - feat_dim => (feat_dim // 4, 4)
    (batch, num_heads, seqlen, feat_dim) = feats.shape
    cameras = matrix.shape[1]
    assert seqlen > cameras and seqlen % cameras == 0
    D = matrix.shape[-1]
    assert matrix.shape == (batch, cameras, D, D)
    assert feat_dim % D == 0
    vectors = feats.reshape((batch, num_heads, cameras, -1, feat_dim // D, D))
    matrix_t = matrix.transpose(0, 1, 3, 2)[:, None, :, None, :, :]
    return ops.matmul(
        vectors.astype(ms.float32), matrix_t.astype(ms.float32)
    ).reshape(feats.shape).astype(feats.dtype)


def _rope_precompute_coeffs(
    positions: ms.Tensor,  # (seqlen,)
    freq_base,
    freq_scale,
    feat_dim,
) -> Tuple[ms.Tensor, ms.Tensor]:
    """Precompute RoPE coefficients."""
    assert len(positions.shape) == 1
    assert feat_dim % 2 == 0
    num_freqs = feat_dim // 2
    freqs = freq_scale * (
        freq_base
        ** (
            -mint.arange(0, num_freqs, 1, dtype=ms.float32)[None, None, None, :]
            / num_freqs
        )
    )
    angles = positions[None, None, :, None] * freqs
    # Shape should be: `(batch, num_heads, seqlen, num_freqs)`; we're
    # broadcasting across `batch` and `num_heads`.
    assert angles.shape == (1, 1, positions.shape[0], num_freqs)
    return ops.cos(angles), ops.sin(angles)


def _rope_apply_coeffs(
    feats: ms.Tensor,  # (batch, num_heads, seqlen, feat_dim)
    coeffs: Tuple[ms.Tensor, ms.Tensor],
    inverse: bool = False,
) -> ms.Tensor:
    """Apply RoPE coefficients to features. We adopt a 'split' ordering
    convention. (in contrast to 'interleaved')"""
    cos, sin = coeffs
    # We allow (cos, sin) to be either with shape (1, 1, seqlen, feat_dim // 2),
    # or (1, 1, seqlen_per_image, feat_dim // 2) and we repeat it to
    # match the shape of feats.
    if cos.shape[2] != feats.shape[2]:
        n_repeats = feats.shape[2] // cos.shape[2]
        cos = ops.tile(cos, (1, 1, n_repeats, 1))
        sin = ops.tile(sin, (1, 1, n_repeats, 1))
    assert len(feats.shape) == len(cos.shape) == len(sin.shape) == 4
    assert cos.shape[-1] == sin.shape[-1] == feats.shape[-1] // 2
    x_in = feats[..., : feats.shape[-1] // 2]
    y_in = feats[..., feats.shape[-1] // 2 :]
    blocks = (
        (cos * x_in + sin * y_in, -sin * x_in + cos * y_in)
        if not inverse
        else (cos * x_in - sin * y_in, sin * x_in + cos * y_in)
    )
    return ops.cat(blocks, axis=-1)


def _apply_block_diagonal(
    feats: ms.Tensor,  # (..., dim)
    func_size_pairs: List[Tuple[Callable[[ms.Tensor], ms.Tensor], int]],
) -> ms.Tensor:
    """Apply a block-diagonal function to an input array.

    Each function is specified as a tuple with form:

        ((Tensor) -> Tensor, int)

    Where the integer is the size of the input to the function.
    """
    funcs, block_sizes = zip(*func_size_pairs)
    assert feats.shape[-1] == sum(block_sizes)
    x_blocks = mint.split(feats, block_sizes, dim=-1)
    out = ops.cat(
        tuple(f(x_block) for f, x_block in zip(funcs, x_blocks)),
        axis=-1,
    )
    assert out.shape == feats.shape, "Input/output shapes should match."
    return out


def _invert_SE3(transforms: ms.Tensor) -> ms.Tensor:
    """Invert a 4x4 SE(3) matrix."""
    assert transforms.shape[-2:] == (4, 4)
    Rinv = transforms[..., :3, :3].transpose(-1, -2)
    out = ops.zeros_like(transforms).astype(ms.bfloat16)
    out[..., :3, :3] = Rinv
    translation = transforms[..., :3, 3].unsqueeze(-1)
    out[..., :3, 3] = -ops.matmul(
        Rinv.astype(ms.float32), translation.astype(ms.float32)
    ).squeeze(-1).astype(out.dtype)
    out[..., 3, 3] = 1.0
    return out


def _lift_K(Ks: ms.Tensor) -> ms.Tensor:
    """Lift 3x3 matrices to homogeneous 4x4 matrices."""
    assert Ks.shape[-2:] == (3, 3)
    out = mint.zeros(Ks.shape[:-2] + (4, 4), dtype=Ks.dtype)
    out[..., :3, :3] = Ks
    out[..., 3, 3] = 1.0
    return out


def _invert_K(Ks: ms.Tensor) -> ms.Tensor:
    """Invert 3x3 intrinsics matrices. Assumes no skew."""
    assert Ks.shape[-2:] == (3, 3)
    out = ops.zeros_like(Ks)
    out[..., 0, 0] = 1.0 / Ks[..., 0, 0]
    out[..., 1, 1] = 1.0 / Ks[..., 1, 1]
    out[..., 0, 2] = -Ks[..., 0, 2] / Ks[..., 0, 0]
    out[..., 1, 2] = -Ks[..., 1, 2] / Ks[..., 1, 1]
    out[..., 2, 2] = 1.0
    return out
