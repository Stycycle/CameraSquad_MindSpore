import math
from typing import Tuple, Optional
import mindspore as ms
from mindspore import mint, nn, ops
from .wan_video_camera_controller import SimpleAdapter
from ..prope.mindspore import prope_dot_product_attention
def block_causal_mask(x, block_size):
    # params
    b, n, s, _ = x.shape
    assert s % block_size == 0
    num_blocks = s // block_size

    # build mask
    mask = mint.zeros((b, n, s, s), dtype=ms.bool_)
    for i in range(num_blocks):
        mask[:, :,
             i * block_size:(i + 1) * block_size, :(i + 1) * block_size] = 1
    return mask





def calculate_attention_map(q, k):
    # 这里实现计算注意力图的逻辑
    # 例如，计算点积并进行归一化
    q = q.transpose(0, 2, 1, 3).astype(ms.float32)
    k = k.transpose(0, 2, 1, 3).astype(ms.float32)
    attention_scores = ops.matmul(q, k.transpose(-2, -1))  # 计算注意力分数
    print('plus',q.shape, k.transpose(-2, -1).shape)
    attention_scores = ops.softmax(attention_scores, axis=-1)  # 归一化
    return attention_scores  # 返回注意力图


def flash_attention(q: ms.Tensor, k: ms.Tensor, v: ms.Tensor, num_heads: int, compatibility_mode=False,save_attention_map=False, attention_map_path='attention_map.pt'):
    del compatibility_mode, save_attention_map, attention_map_path
    q_batch, q_sequence, channels = q.shape
    k_batch, k_sequence, k_channels = k.shape
    v_batch, v_sequence, v_channels = v.shape
    if q_batch != k_batch or k_batch != v_batch:
        raise ValueError(
            f"Attention batch mismatch: q={q.shape}, k={k.shape}, v={v.shape}"
        )
    if channels != k_channels or k_channels != v_channels:
        raise ValueError(
            f"Attention channel mismatch: q={q.shape}, k={k.shape}, v={v.shape}"
        )
    if k_sequence != v_sequence:
        raise ValueError(
            f"Attention key/value length mismatch: k={k.shape}, v={v.shape}"
        )
    if channels % num_heads != 0:
        raise ValueError(
            f"Attention channels {channels} are not divisible by {num_heads} heads"
        )
    head_dim = channels // num_heads
    q = q.reshape((q_batch, q_sequence, num_heads, head_dim)).transpose(0, 2, 1, 3)
    k = k.reshape((k_batch, k_sequence, num_heads, head_dim)).transpose(0, 2, 1, 3)
    v = v.reshape((v_batch, v_sequence, num_heads, head_dim)).transpose(0, 2, 1, 3)
    scale = 1.0 / math.sqrt(head_dim)
    if (
        hasattr(ops, "flash_attention_score")
        and ms.get_context("device_target") == "Ascend"
        and head_dim <= 768
    ):
        x = ops.flash_attention_score(
            q * scale, k, v, num_heads, input_layout="BNSD"
        )
    else:
        scores = ops.matmul(
            q.astype(ms.float32), k.swapaxes(-1, -2).astype(ms.float32)
        ) * scale
        x = ops.matmul(ops.softmax(scores, axis=-1).astype(v.dtype), v)
    x = x.transpose(0, 2, 1, 3).reshape((q_batch, q_sequence, channels))

    # if save_attention_map:
    #     # attention_map = calculate_attention_map(q, k)  # 假设你有一个函数来计算注意力图
    #     torch.save(q.detach(), 'q.pt')  # 保存为 .pt 文件
    #     torch.save(k.detach(), 'k.pt')  # 保存为 .pt 文件
        

    return x


def modulate(x: ms.Tensor, shift: ms.Tensor, scale: ms.Tensor):
    return (x * (1 + scale) + shift)


def sinusoidal_embedding_1d(dim, position):
    source_dtype = position.dtype
    position = position.astype(ms.float32)
    frequencies = mint.arange(0, dim // 2, 1, dtype=ms.float32) / (dim // 2)
    sinusoid = ops.outer(position, ops.pow(10000.0, -frequencies))
    x = ops.cat((ops.cos(sinusoid), ops.sin(sinusoid)), axis=1)
    return x.astype(source_dtype)


def precompute_freqs_cis_3d(dim: int, end: int = 1024, theta: float = 10000.0):
    # 3d rope precompute
    f_freqs_cis = precompute_freqs_cis(dim - 2 * (dim // 3), end, theta)
    h_freqs_cis = precompute_freqs_cis(dim // 3, end, theta)
    w_freqs_cis = precompute_freqs_cis(dim // 3, end, theta)
    return f_freqs_cis, h_freqs_cis, w_freqs_cis

def precompute_freqs_cis_4d(dim: int, end: int = 1024, theta: float = 10000.0):
    # 4d rope precompute: f, h, w, v (frame, height, width, view)
    dim_per_axis = dim // 4  # 每个轴分配的维度
    
    f_freqs_cis = precompute_freqs_cis(dim_per_axis, end, theta)
    v_freqs_cis = precompute_freqs_cis(dim_per_axis, end, theta)
    h_freqs_cis = precompute_freqs_cis(dim_per_axis, end, theta)
    w_freqs_cis = precompute_freqs_cis(dim_per_axis, end, theta) # 新增view维度
    
    return f_freqs_cis, v_freqs_cis, h_freqs_cis, w_freqs_cis

def precompute_freqs_cis(dim: int, end: int = 1024, theta: float = 10000.0):
    # 1d rope precompute
    indices = mint.arange(0, dim, 2, dtype=ms.float32)[:dim // 2]
    frequencies = 1.0 / (theta ** (indices / dim))
    return ops.outer(mint.arange(0, end, 1, dtype=ms.float32), frequencies)


def rope_apply(x, freqs, num_heads):
    batch, sequence, channels = x.shape
    x = x.reshape((batch, sequence, num_heads, channels // num_heads))
    source_dtype = x.dtype
    pairs = x.astype(ms.float32).reshape((batch, sequence, num_heads, -1, 2))
    real, imag = pairs[..., 0], pairs[..., 1]
    cosine = ops.cos(freqs).astype(ms.float32)
    sine = ops.sin(freqs).astype(ms.float32)
    x_out = ops.stack(
        (real * cosine - imag * sine, real * sine + imag * cosine), axis=-1
    )
    return x_out.reshape((batch, sequence, channels)).astype(source_dtype)


class RMSNorm(nn.Cell):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = ms.Parameter(mint.ones((dim,), dtype=ms.float32))

    def norm(self, x):
        return x * ops.rsqrt(x.pow(2).mean(axis=-1, keep_dims=True) + self.eps)

    def construct(self, x):
        dtype = x.dtype
        return self.norm(x.astype(ms.float32)).astype(dtype) * self.weight


# class AttentionModule(nn.Cell):
#     def __init__(self, num_heads):
#         super().__init__()
#         self.num_heads = num_heads
        
#     def forward(self, q, k, v,use_prope = False,rel_cam = None,target_intrinsics=None,height = 480,width = 832):
#         if not use_prope:
#             x = flash_attention(q=q, k=k, v=v, num_heads=self.num_heads)
#         else:
#             q = rearrange(q, "b s (n d) -> b n s d", n=self.num_heads)
#             k = rearrange(k, "b s (n d) -> b n s d", n=self.num_heads)
#             v = rearrange(v, "b s (n d) -> b n s d", n=self.num_heads)
#             x = prope_dot_product_attention(q = q,k=k,v=v,viewmats = rel_cam,Ks = target_intrinsics,patches_x=width//32,patches_y=height//32,image_width = width,image_height=height)
#             # hard coding
#             x = rearrange(x, "b n s d -> b s (n d)", n=self.num_heads)
#         return x
class AttentionModule(nn.Cell):
    def __init__(self, num_heads):
        super().__init__()
        self.num_heads = num_heads

    def construct(
        self,
        q,
        k,
        v,
        use_prope=False,
        rel_cam=None,
        target_intrinsics=None,
        height=480,
        width=832,
        attention_sink: dict | None = None,
        attention_key: str | None = None,
        attention_before_softmax: bool = False,
    ):
        if not use_prope:
            x = flash_attention(q=q, k=k, v=v, num_heads=self.num_heads)
        else:
            batch, sequence, channels = q.shape
            head_dim = channels // self.num_heads
            q = q.reshape((batch, sequence, self.num_heads, head_dim)).transpose(0, 2, 1, 3)
            k = k.reshape((batch, sequence, self.num_heads, head_dim)).transpose(0, 2, 1, 3)
            v = v.reshape((batch, sequence, self.num_heads, head_dim)).transpose(0, 2, 1, 3)

            # Optionally record attention (memory-efficient: only record center query row)
            if attention_sink is not None and attention_key is not None:
                # 只记录中心 token 的 query 行，避免存储整个 [S,S] 矩阵
                # 假设 q shape: [B, H, S, D]  k shape: [B, H, S, D]
                B, H, S, D = q.shape
                
                # 从 sink 中读取元数据
                metadata = attention_sink.get('__metadata__', {})
                num_views = metadata.get('num_views', 6)
                h_patches = metadata.get('h', 15)
                w_patches = metadata.get('w', 26)
                tokens_per_view = h_patches * w_patches

                query_view = int(metadata.get('query_view', 0))
                query_xy = metadata.get('query_xy', None)
                if query_xy is None:
                    qy = h_patches // 2
                    qx = w_patches // 2
                else:
                    qy, qx = int(query_xy[0]), int(query_xy[1])
                    qy = max(0, min(h_patches - 1, qy))
                    qx = max(0, min(w_patches - 1, qx))

                query_token = qy * w_patches + qx
                q_idx = query_view * tokens_per_view + query_token
                
                # 只计算这一行: [B, H, 1, D] @ [B, H, D, S] -> [B, H, 1, S]
                q_center = q[:, :, q_idx:q_idx+1, :]  # [B, H, 1, D]
                logits_row = ops.matmul(q_center.astype(ms.float32), k.astype(ms.float32).transpose(-2, -1))  # [B, H, 1, S]
                attn_row = logits_row if attention_before_softmax else ops.softmax(logits_row, axis=-1)
                
                # 存储为 [B, H, S]，省略了 query 维度（因为只有一行）
                attention_sink[attention_key] = attn_row.squeeze(2).asnumpy()

            x = prope_dot_product_attention(
                q=q,
                k=k,
                v=v,
                viewmats=rel_cam,
                Ks=target_intrinsics,
                patches_x=width//32,
                patches_y=height//32,
                image_width=width,
                image_height=height,
            )
            x = x.transpose(0, 2, 1, 3).reshape((batch, sequence, channels))
        return x

    def calculate_attention_map(self, q, k):
        # 这里实现计算注意力图的逻辑
        # 例如，计算点积并进行归一化
        attention_scores = ops.matmul(q, k.transpose(-2, -1))  # 计算注意力分数
        attention_scores = ops.softmax(attention_scores, axis=-1)  # 归一化
        return attention_scores  # 返回注意力图

class CausalAttentionModule(nn.Cell):
    def __init__(self, num_heads):
        super().__init__()
        self.num_heads = num_heads
        
    def construct(self, q, k, v,view,height,width):
        batch, sequence, channels = q.shape
        head_dim = channels // self.num_heads
        q = q.reshape((batch, sequence, self.num_heads, head_dim)).transpose(0, 2, 1, 3)
        k = k.reshape((batch, sequence, self.num_heads, head_dim)).transpose(0, 2, 1, 3)
        v = v.reshape((batch, sequence, self.num_heads, head_dim)).transpose(0, 2, 1, 3)
        scores = ops.matmul(q.astype(ms.float32), k.swapaxes(-1, -2).astype(ms.float32)) / math.sqrt(head_dim)
        mask = block_causal_mask(q, block_size=view * height * width)
        scores = ops.where(mask, scores, ops.full_like(scores, float("-inf")))
        x = ops.matmul(ops.softmax(scores, axis=-1).astype(v.dtype), v)
        x = x.transpose(0, 2, 1, 3).reshape((batch, sequence, channels))
        return x

class CausalAttention(nn.Cell):
    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q = nn.Dense(dim, dim)
        self.k = nn.Dense(dim, dim)
        self.v = nn.Dense(dim, dim)
        self.o = nn.Dense(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)
        
        self.attn = CausalAttentionModule(self.num_heads)

    def construct(self, x, freqs,view,height,width):
        q = self.norm_q(self.q(x))
        k = self.norm_k(self.k(x))
        v = self.v(x)
        q = rope_apply(q, freqs, self.num_heads)
        k = rope_apply(k, freqs, self.num_heads)
        x = self.attn(q, k, v,view,height,width)
        return self.o(x)

class SelfAttention(nn.Cell):
    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q = nn.Dense(dim, dim)
        self.k = nn.Dense(dim, dim)
        self.v = nn.Dense(dim, dim)
        self.o = nn.Dense(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)

        self.attn = AttentionModule(self.num_heads)

        # set by caller (e.g., pipeline) when you want to record attention
        self.attention_sink = None
        self.attention_key = None
        self.attention_before_softmax = False

    def construct(self, x, freqs, use_prope=False, rel_cam=None, target_intrinsics=None, height=480, width=832):
        if not use_prope:
            q = self.norm_q(self.q(x))
            k = self.norm_k(self.k(x))
            v = self.v(x)
            q = rope_apply(q, freqs, self.num_heads)
            k = rope_apply(k, freqs, self.num_heads)
            x = self.attn(q, k, v)
        else:
            q = self.norm_q(self.q(x))
            k = self.norm_k(self.k(x))
            v = self.v(x)
            x = self.attn(
                q,
                k,
                v,
                use_prope,
                rel_cam,
                target_intrinsics,
                height,
                width,
                attention_sink=self.attention_sink,
                attention_key=self.attention_key,
                attention_before_softmax=self.attention_before_softmax,
            )
        return self.o(x)


class CrossAttention(nn.Cell):
    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6, has_image_input: bool = False, mv_mode: bool = False):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q = nn.Dense(dim, dim)
        self.k = nn.Dense(dim, dim)
        self.v = nn.Dense(dim, dim)
        self.o = nn.Dense(dim, dim)
        self.q.to_float(ms.bfloat16)
        self.k.to_float(ms.bfloat16)
        self.v.to_float(ms.bfloat16)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)
        self.has_image_input = has_image_input
        if has_image_input:
            self.k_img = nn.Dense(dim, dim)
            self.v_img = nn.Dense(dim, dim)
            self.norm_k_img = RMSNorm(dim, eps=eps)
            
        self.attn = AttentionModule(self.num_heads)
        self.mv_mode = mv_mode

        self.attention_sink = None
        self.attention_key = None
        self.attention_before_softmax = False
    def construct(self, x: ms.Tensor, y: ms.Tensor):
        if self.has_image_input:
            img = y[:, :257]
            ctx = y[:, 257:]
        else:
            ctx = y
        q = self.norm_q(self.q(x))
        k = self.norm_k(self.k(ctx))
        # if self.mv_mode:
        #     print('mv_mode',k.shape)
        # else:
        #     print('normal mode',k.shape)
        v = self.v(ctx)
        if self.mv_mode and self.attention_sink is not None and self.attention_key is not None:
            batch, sequence_q, channels = q.shape
            sequence_k = k.shape[1]
            head_dim = channels // self.num_heads
            q_attn = q.reshape((batch, sequence_q, self.num_heads, head_dim)).transpose(0, 2, 1, 3)
            k_attn = k.reshape((batch, sequence_k, self.num_heads, head_dim)).transpose(0, 2, 1, 3)

            metadata = self.attention_sink.get('__metadata__', {})
            h_patches = int(metadata.get('h', 15))
            w_patches = int(metadata.get('w', 26))
            tokens_per_frame = h_patches * w_patches
            # For mvs_ca_attn: key comes from input video, so use query_video_xy to pick key position
            query_video_xy = metadata.get('query_video_xy', None)
            if query_video_xy is None:
                query_video_xy = metadata.get('query_xy', None)
            record_frame_idx = int(metadata.get('record_frame_idx', 0))

            if query_video_xy is None:
                qy = h_patches // 2
                qx = w_patches // 2
            else:
                qy, qx = int(query_video_xy[0]), int(query_video_xy[1])
                qy = max(0, min(h_patches - 1, qy))
                qx = max(0, min(w_patches - 1, qx))

            query_token = qy * w_patches + qx
            if tokens_per_frame > 0 and k_attn.shape[-2] >= tokens_per_frame:
                num_key_frames = max(1, k_attn.shape[-2] // tokens_per_frame)
                key_frame_idx = max(0, min(num_key_frames - 1, record_frame_idx))
                key_idx = min(k_attn.shape[-2] - 1, key_frame_idx * tokens_per_frame + query_token)
            else:
                key_idx = min(k_attn.shape[-2] - 1, query_token)

            logits = ops.matmul(q_attn.astype(ms.float32), k_attn.astype(ms.float32).transpose(-2, -1))
            if self.attention_before_softmax:
                attn_map = logits[..., key_idx]
            else:
                attn_map = ops.softmax(logits, axis=-1)[..., key_idx]
            self.attention_sink[self.attention_key] = attn_map.asnumpy()

        if not self.mv_mode:
            x = self.attn(q, k, v)
        else:
            x = flash_attention(q, k, v, num_heads=self.num_heads,save_attention_map = True)

        if self.has_image_input:
            k_img = self.norm_k_img(self.k_img(img))
            v_img = self.v_img(img)
            y = flash_attention(q, k_img, v_img, num_heads=self.num_heads)
            x = x + y
        return self.o(x)




class GateModule(nn.Cell):
    def __init__(self,):
        super().__init__()

    def construct(self, x, gate, residual):
        return x + gate * residual

class DiTBlock(nn.Cell):
    def __init__(self, has_image_input: bool, dim: int, num_heads: int, ffn_dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.ffn_dim = ffn_dim
        head_dim = dim // num_heads
        self.freqs = precompute_freqs_cis_3d(head_dim)
        self.self_attn = SelfAttention(dim, num_heads, eps)
        self.cross_attn = CrossAttention(
            dim, num_heads, eps, has_image_input=has_image_input)
        self.norm1 = mint.nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm2 = mint.nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm3 = mint.nn.LayerNorm(dim, eps=eps)
        self.seperate_mode = False
        self.ffn = nn.SequentialCell(nn.Dense(dim, ffn_dim), mint.nn.GELU(
            approximate='tanh'), nn.Dense(ffn_dim, dim))
        self.modulation = ms.Parameter(mint.randn((1, 6, dim), dtype=ms.float32) / dim**0.5)
        self.gate = GateModule()

    def construct(self, x, context, t_mod, freqs, freqs_mvs = None,f = None,v = None,h = None,w = None,is_causal = False, use_prope = False,rel_cam = None,target_intrinsics = None,guidance = None):
        if guidance is not None:
            if self.seperate_mode:
                    has_seq = len(t_mod.shape) == 4
                    chunk_dim = 2 if has_seq else 1
                    x_ori = x
                    batch_views, _, channels = x.shape
                    x = x.reshape((batch_views, f - guidance.shape[2], h, w, channels)).transpose(0, 4, 1, 2, 3)
                    x = ops.cat((x, ops.tile(guidance, (x.shape[0], 1, 1, 1, 1))), axis=2)
                    x = x.transpose(0, 2, 3, 4, 1).reshape((batch_views, f * h * w, channels))
                    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                        self.modulation.astype(t_mod.dtype) + t_mod).chunk(6, axis=chunk_dim)
                    if has_seq:
                        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                            shift_msa.squeeze(2), scale_msa.squeeze(2), gate_msa.squeeze(2),
                            shift_mlp.squeeze(2), scale_mlp.squeeze(2), gate_mlp.squeeze(2),
                        )
                    input_x = modulate(self.norm1(x), shift_msa, scale_msa)
                    input_x_ori = modulate(self.norm1(x_ori), shift_msa, scale_msa)
                    x1 = self.gate(x, gate_msa, self.self_attn(input_x, freqs,use_prope = False,rel_cam = rel_cam,target_intrinsics = target_intrinsics))
                    batch = x1.shape[0] // v
                    channels = x1.shape[-1]
                    x1 = x1.reshape((batch, v, f, h, w, channels)).transpose(0, 2, 1, 3, 4, 5).reshape((batch, f, v * h * w, channels))
                    x1 = x1[:,:f - guidance.shape[2]]
                    visible_f = f - guidance.shape[2]
                    x1 = x1.reshape((batch, visible_f, v, h, w, channels)).transpose(0, 2, 1, 3, 4, 5).reshape((batch * v, visible_f * h * w, channels))
                    shift_cam, scale_cam, gate_cam = (
                        self.modulation_cam.astype(t_mod.dtype) + t_mod[:, :3, :]).chunk(3, axis=chunk_dim)
                    x2 = gate_cam * self.projector(self.self_attn(input_x_ori, freqs_mvs,use_prope = True,rel_cam = rel_cam,target_intrinsics = target_intrinsics,height = h*32,width = w*32))
                    x = x1 + x2
            else:
                if not use_prope  :
                    has_seq = len(t_mod.shape) == 4
                    chunk_dim = 2 if has_seq else 1
                    # msa: multi-head self-attention  mlp: multi-layer perceptron
                    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                        self.modulation.astype(t_mod.dtype) + t_mod).chunk(6, axis=chunk_dim)
                    if has_seq:
                        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                            shift_msa.squeeze(2), scale_msa.squeeze(2), gate_msa.squeeze(2),
                            shift_mlp.squeeze(2), scale_mlp.squeeze(2), gate_mlp.squeeze(2),
                        )
                    input_x = modulate(self.norm1(x), shift_msa, scale_msa)
                    x = self.gate(x, gate_msa, self.self_attn(input_x, freqs,use_prope,rel_cam = rel_cam,target_intrinsics = target_intrinsics))
                else:

                        has_seq = len(t_mod.shape) == 4
                        chunk_dim = 2 if has_seq else 1
                        # msa: multi-head self-attention  mlp: multi-layer perceptron
                        batch_views, _, channels = x.shape
                        x = x.reshape((batch_views, f // 2, h, w, channels)).transpose(0, 4, 1, 2, 3)
                        x = ops.cat((x, ops.tile(guidance, (x.shape[0], 1, 1, 1, 1))), axis=2)
                        x = x.transpose(0, 2, 3, 4, 1).reshape((batch_views, f * h * w, channels))
                        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                            self.modulation.astype(t_mod.dtype) + t_mod).chunk(6, axis=chunk_dim)
                        if has_seq:
                            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                                shift_msa.squeeze(2), scale_msa.squeeze(2), gate_msa.squeeze(2),
                                shift_mlp.squeeze(2), scale_mlp.squeeze(2), gate_mlp.squeeze(2),
                            )
                        input_x = modulate(self.norm1(x), shift_msa, scale_msa)
                        x = self.gate(x, gate_msa, self.self_attn(input_x, freqs,use_prope = False,rel_cam = rel_cam,target_intrinsics = target_intrinsics))
                        batch = x.shape[0] // v
                        channels = x.shape[-1]
                        x = x.reshape((batch, v, f, h, w, channels)).transpose(0, 2, 1, 3, 4, 5).reshape((batch, f, v * h * w, channels))
                        x = x[:,:f - guidance.shape[2]]
                        visible_f = f - guidance.shape[2]
                        x = x.reshape((batch, visible_f, v, h, w, channels)).transpose(0, 2, 1, 3, 4, 5).reshape((batch * v, visible_f * h * w, channels))
                        if self.prope_attn is not None:
                            shift_cam, scale_cam, gate_cam = (
                                self.modulation_cam.astype(t_mod.dtype) + t_mod[:, :3, :]).chunk(3, axis=chunk_dim)
                            input_x = modulate(self.norm_cam(x), shift_cam, scale_cam)
                            x = x + gate_cam * self.projector(self.prope_attn(input_x, freqs_mvs,use_prope = True,rel_cam = rel_cam,target_intrinsics = target_intrinsics,height = h*32,width = w*32))

            if self.mvs_projector is not None:
                print('enable mvs')
                chunk_dim = 2 if has_seq else 1
                if has_seq:
                    shift_mvs, scale_mvs, gate_mvs = (
                        self.modulation_mvs.astype(t_mod.dtype) + t_mod[:,:, :3, :]).chunk(3, axis=chunk_dim)
                    shift_mvs, scale_mvs, gate_mvs = (
                        shift_mvs.squeeze(2), scale_mvs.squeeze(2), gate_mvs.squeeze(2),
                    )   

                else:
                    shift_mvs, scale_mvs, gate_mvs = (
                        self.modulation_mvs.astype(t_mod.dtype) + t_mod[:,:3, :]).chunk(3, axis=chunk_dim)

                input_x = modulate(self.norm_mvs(x), shift_mvs, scale_mvs)
                visible_f = f - guidance.shape[2]
                batch = x.shape[0] // v
                channels = x.shape[-1]
                x = x.reshape((batch, v, visible_f, h, w, channels)).transpose(0, 2, 1, 3, 4, 5).reshape((batch, visible_f, v * h * w, channels))

                if not is_causal:
                    x = x.reshape((batch * visible_f, v * h * w, channels))

                else:
                    x = x.reshape((batch, visible_f * v * h * w, channels))

                input_x = input_x.reshape((batch, v, visible_f, h, w, channels)).transpose(0, 2, 1, 3, 4, 5).reshape((batch, visible_f, v * h * w, channels))

                if not is_causal:
                    input_x = input_x.reshape((batch * visible_f, v * h * w, channels))
                else:
                    input_x = input_x.reshape((batch, visible_f * v * h * w, channels))
                if not is_causal:
                    if rel_cam is not None:
                        rel_cam = rel_cam.reshape((batch, v, visible_f, 4, 4)).transpose(0, 2, 1, 3, 4).reshape((batch * visible_f, v, 4, 4))
                        target_intrinsics = target_intrinsics.reshape((batch, v, visible_f, 3, 3)).transpose(0, 2, 1, 3, 4).reshape((batch * visible_f, v, 3, 3))
                    x = x + gate_mvs * self.mvs_projector(self.mvs_attn(input_x, freqs_mvs,use_prope = True,rel_cam = rel_cam,target_intrinsics = target_intrinsics,height = h*32,width = w*32))
                else:    
                    x = x + gate_mvs * self.mvs_projector(self.mvs_attn(input_x, freqs_mvs,use_prope = True,rel_cam = rel_cam,target_intrinsics = target_intrinsics,height = h*32,width = w*32))
                if not is_causal:
                    x = x.reshape((batch, visible_f, v * h * w, channels))
                else:
                    x = x.reshape((batch, visible_f, v * h * w, channels))
                
                x = x.reshape((batch, visible_f, v, h, w, channels)).transpose(0, 2, 1, 3, 4, 5).reshape((batch * v, visible_f * h * w, channels))
                
            x = x + self.cross_attn(self.norm3(x), context)
            input_x = modulate(self.norm2(x), shift_mlp, scale_mlp)
            x = self.gate(x, gate_mlp, self.ffn(input_x))
            return x
        else:
            if self.seperate_mode:
                    has_seq = len(t_mod.shape) == 4
                    chunk_dim = 2 if has_seq else 1
                    batch_views, _, channels = x.shape
                    x_unpatch = x.reshape((batch_views, f, h, w, channels)).transpose(0, 4, 1, 2, 3)

                    x_ori = x_unpatch[:,:,:rel_cam.shape[1]]
                    guidance = x_unpatch[:,:,rel_cam.shape[1]:]
                    source_f = f - rel_cam.shape[1]
                    x_ori = x_ori.transpose(0, 2, 3, 4, 1).reshape((batch_views, source_f * h * w, channels))
                    
                    # x = rearrange(x,'(b v )(f h w) c -> (b v) c f h w', v= v, f = f - guidance.shape[2], w = w, h = h)
                    # x = ops.cat((x,guidance.repeat(x.shape[0],1,1,1,1)),axis=2)
                    # x = rearrange(x,'(b v) c f h w -> (b v )(f h w) c', v= v, f = f, w = w, h = h)
                    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                        self.modulation.astype(t_mod.dtype) + t_mod).chunk(6, axis=chunk_dim)
                    if has_seq:
                        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                            shift_msa.squeeze(2), scale_msa.squeeze(2), gate_msa.squeeze(2),
                            shift_mlp.squeeze(2), scale_mlp.squeeze(2), gate_mlp.squeeze(2),
                        )
                    input_x = modulate(self.norm1(x), shift_msa, scale_msa)
                    input_x_ori = modulate(self.norm1(x_ori), shift_msa, scale_msa)
                    x1 = self.gate(x, gate_msa, self.self_attn(input_x, freqs,use_prope = False,rel_cam = rel_cam,target_intrinsics = target_intrinsics))
                    # x1 = rearrange(x1, '(b v) (f h w) d -> b f (v h w) d', v=v, f=f, h=h, w=w)       
                    # # x1 = x1[:,:f - guidance.shape[2]]
                    # x1 = rearrange(x1, 'b f (v h w) d -> (b v) (f h w) d', v=v, f=f - guidance.shape[2], h=h, w=w)
                    shift_cam, scale_cam, gate_cam = (
                        self.modulation_cam.astype(t_mod.dtype) + t_mod[:, :3, :]).chunk(3, axis=chunk_dim)
                    x2 = gate_cam * self.projector(self.self_attn(input_x_ori, freqs_mvs,use_prope = True,rel_cam = rel_cam,target_intrinsics = target_intrinsics,height = h*32,width = w*32))
                    x2 = x2.reshape((batch_views, source_f, h, w, channels)).transpose(0, 4, 1, 2, 3)
                    x2 = ops.cat((x2,guidance),axis = 2)
                    x2 = x2.transpose(0, 2, 3, 4, 1).reshape((batch_views, f * h * w, channels))
                    x = x1 + x2
            else:
                if not use_prope  :
                    # has_seq = len(t_mod.shape) == 4 
                    has_seq = False
                    chunk_dim = 2 if has_seq else 1
                    # msa: multi-head self-attention  mlp: multi-layer perceptron
                    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                        self.modulation.astype(t_mod.dtype) + t_mod).chunk(6, axis=chunk_dim)
                    if has_seq:
                        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                            shift_msa.squeeze(2), scale_msa.squeeze(2), gate_msa.squeeze(2),
                            shift_mlp.squeeze(2), scale_mlp.squeeze(2), gate_mlp.squeeze(2),
                        )
                    input_x = modulate(self.norm1(x), shift_msa, scale_msa)
                    x = self.gate(x, gate_msa, self.self_attn(input_x, freqs,use_prope,rel_cam = rel_cam,target_intrinsics = target_intrinsics))
                else:
                        has_seq = len(t_mod.shape) == 4
                        chunk_dim = 2 if has_seq else 1
                        # msa: multi-head self-attention  mlp: multi-layer perceptron
                        # x = rearrange(x,'(b v )(f h w) c -> (b v) c f h w', v= v, f = f // 2, w = w, h = h)
                        # x = ops.cat((x,guidance.repeat(x.shape[0],1,1,1,1)),axis=2)
                        # x = rearrange(x,'(b v) c f h w -> (b v )(f h w) c', v= v, f = f, w = w, h = h)
                        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                            self.modulation.astype(t_mod.dtype) + t_mod).chunk(6, axis=chunk_dim)
                        if has_seq:
                            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                                shift_msa.squeeze(2), scale_msa.squeeze(2), gate_msa.squeeze(2),
                                shift_mlp.squeeze(2), scale_mlp.squeeze(2), gate_mlp.squeeze(2),
                            )
                        input_x = modulate(self.norm1(x), shift_msa, scale_msa)
                        x = self.gate(x, gate_msa, self.self_attn(input_x, freqs,use_prope = False,rel_cam = rel_cam,target_intrinsics = target_intrinsics))
                        
                        batch_views, _, channels = x.shape
                        x = x.reshape((batch_views, f, h, w, channels)).transpose(0, 4, 1, 2, 3)
                        x_ori = x      
                        x = x[:,:,:rel_cam.shape[1]]
                        guidance = x_ori[:,:,rel_cam.shape[1]:]
                        
                        camera_f = rel_cam.shape[1]
                        x = x.transpose(0, 2, 3, 4, 1).reshape((batch_views, camera_f * h * w, channels))
                        if self.prope_attn is not None:
                            # print('t mod',t_mod[:,0] == t_mod[:,1])
                            if not has_seq:
                                shift_cam, scale_cam, gate_cam = (
                                    self.modulation_cam.astype(t_mod.dtype) + t_mod[:, :3, :]).chunk(3, axis=chunk_dim)
                            else:
                                shift_cam, scale_cam, gate_cam = (
                                    self.modulation_cam.astype(t_mod.dtype) + t_mod[:, :t_mod.shape[1]//2, :3]).chunk(3, axis=chunk_dim)
                                shift_cam, scale_cam, gate_cam,  = (
                                    shift_cam.squeeze(2), scale_cam.squeeze(2), gate_cam.squeeze(2),
   
                                )
                            # print(scale_cam.shape)
                            input_x = modulate(self.norm_cam(x), shift_cam, scale_cam)
                            x_cam = gate_cam * self.projector(self.prope_attn(input_x, freqs_mvs,use_prope = True,rel_cam = rel_cam,target_intrinsics = target_intrinsics,height = h*32,width = w*32))
                            x = x + x_cam
                            x = x.reshape((batch_views, camera_f, h, w, channels)).transpose(0, 4, 1, 2, 3)
                            x = ops.cat((x,guidance),axis = 2)
                            x = x.transpose(0, 2, 3, 4, 1).reshape((batch_views, f * h * w, channels))
                            

            if self.mvs_projector is not None:
                # # print('enable mvs')
                
                # x = rearrange(x, '(b v) (f h w) d -> (b v) d f h w', v=v, f=f, h=h, w=w)  
                # x_ori = x      
                # x = x[:,:,:  rel_cam.shape[1]]
                # guidance = x_ori[:,:,rel_cam.shape[1]:]
                # x = rearrange(x, '(b v) d f h w -> (b v) (f h w) d', v=v, f=rel_cam.shape[1], h=h, w=w)
                # chunk_axis = 2 if has_seq else 1
                # if has_seq:
                #     shift_mvs, scale_mvs, gate_mvs = (
                #         self.modulation_mvs.astype(t_mod.dtype) + t_mod[:,:, :3, :]).chunk(3, axis=chunk_dim)
                #     shift_mvs, scale_mvs, gate_mvs = (
                #         shift_mvs.squeeze(2), scale_mvs.squeeze(2), gate_mvs.squeeze(2),
                #     )   

                # else:
                #     shift_mvs, scale_mvs, gate_mvs = (
                #         self.modulation_mvs.astype(t_mod.dtype) + t_mod[:,:3, :]).chunk(3, axis=chunk_dim)

                # input_x = modulate(self.norm_mvs(x), shift_mvs, scale_mvs)
                # x = rearrange(x, '(b v) (f h w) d -> b f (v h w) d', v=v, f=rel_cam.shape[1], h=h, w=w)

                # if not is_causal:
                #     x = rearrange(x, 'b f (v h w) d -> (b f) (v h w) d', v=v, f=rel_cam.shape[1], h=h, w=w)

                # else:
                #     x = rearrange(x, 'b f (v h w) d -> (b) (f v h w) d', v=v, f=rel_cam.shape[1], h=h, w=w)

                # input_x = rearrange(input_x, '(b v) (f h w) d -> b f (v h w) d', v=v, f=rel_cam.shape[1], h=h, w=w)

                # if not is_causal:
                #     input_x = rearrange(input_x, 'b f (v h w) d -> (b f) (v h w) d', v=v, f=rel_cam.shape[1], h=h, w=w)
                # else:
                #     input_x = rearrange(input_x, 'b f (v h w) d -> (b) (f v h w) d', v=v, f=rel_cam.shape[1], h=h, w=w)
                # if not is_causal:
                #     if rel_cam is not None:
                #         rel_cam_copy = rel_cam
                #         rel_cam = rearrange(rel_cam, '(b v) f x y -> (b f) v x y', v=v, f=rel_cam.shape[1], x=4, y=4)
                #         target_intrinsics = rearrange(target_intrinsics, '(b v) f x y -> (b f) v x y', v=v, f=rel_cam_copy.shape[1], x=3, y=3)
                #     x = x + gate_mvs * self.mvs_projector(self.mvs_attn(input_x, freqs_mvs,use_prope = True,rel_cam = rel_cam,target_intrinsics = target_intrinsics,height = h*32,width = w*32))
                # else:    
                #     x = x + gate_mvs * self.mvs_projector(self.mvs_attn(input_x, freqs_mvs,use_prope = True,rel_cam = rel_cam,target_intrinsics = target_intrinsics,height = h*32,width = w*32))
                # if not is_causal:
                #     x = rearrange(x, '(b f) (v h w) d -> b f (v h w) d', v=v, f=rel_cam_copy.shape[1], h=h, w=w)
                # else:
                #     x = rearrange(x, '(b) (f v h w) d -> b f (v h w) d', v=v, f=rel_cam_copy.shape[1], h=h, w=w)
                
                # print(v,x.shape)
                # x = rearrange(x, 'b f (v h w) d -> (b v) d f h w', v=v, f=rel_cam_copy.shape[1], h=h, w=w)
                # x = ops.cat((x,guidance),axis = 2)
                # x = rearrange(x, '(b v) d f h w -> (b v) (f h w) d', v=v, f=f, h=h, w=w)
                # print('enable mvs')
                batch_views, _, channels = x.shape
                batch = batch_views // v
                x = x.reshape((batch_views, f, h, w, channels)).transpose(0, 4, 1, 2, 3)
                x_ori = x      
                x = x[:,:,:  rel_cam.shape[1]]
                guidance = x_ori[:,:,rel_cam.shape[1]:]
                camera_f = rel_cam.shape[1]
                x = x.transpose(0, 2, 3, 4, 1).reshape((batch_views, camera_f * h * w, channels))
                chunk_dim = 2 if has_seq else 1
                if has_seq:
                    shift_mvs, scale_mvs, gate_mvs = (
                        self.modulation_mvs.astype(t_mod.dtype) + t_mod[:,:, :3, :]).chunk(3, axis=chunk_dim)
                    shift_mvs, scale_mvs, gate_mvs = (
                        shift_mvs.squeeze(2), scale_mvs.squeeze(2), gate_mvs.squeeze(2),
                    )   
                else:
                    shift_mvs, scale_mvs, gate_mvs = (
                        self.modulation_mvs.astype(t_mod.dtype) + t_mod[:,:3, :]).chunk(3, axis=chunk_dim)

                input_x = modulate(self.norm_mvs(x), shift_mvs, scale_mvs)
                # x = rearrange(x, '(b v) (f h w) d -> (b f) (v h w) d', v=v, f=rel_cam.shape[1], h=h, w=w)

                if not is_causal:
                    x = x.reshape((batch, v, camera_f, h, w, channels)).transpose(0, 2, 1, 3, 4, 5).reshape((batch * camera_f, v * h * w, channels))

                else:
                    x = x.reshape((batch, v, camera_f, h, w, channels)).transpose(0, 2, 1, 3, 4, 5).reshape((batch, camera_f * v * h * w, channels))

                # input_x = rearrange(input_x, '(b v) (f h w) d -> b f (v h w) d', v=v, f=rel_cam.shape[1], h=h, w=w)

                if not is_causal:
                    input_x = input_x.reshape((batch, v, camera_f, h, w, channels)).transpose(0, 2, 1, 3, 4, 5).reshape((batch * camera_f, v * h * w, channels))
                else:
                    input_x = input_x.reshape((batch, v, camera_f, h, w, channels)).transpose(0, 2, 1, 3, 4, 5).reshape((batch, camera_f * v * h * w, channels))
                if not is_causal:
                    if rel_cam is not None:
                        rel_cam_copy = rel_cam
                        rel_cam = rel_cam.reshape((batch, v, camera_f, 4, 4)).transpose(0, 2, 1, 3, 4).reshape((batch * camera_f, v, 4, 4))
                        target_intrinsics = target_intrinsics.reshape((batch, v, camera_f, 3, 3)).transpose(0, 2, 1, 3, 4).reshape((batch * camera_f, v, 3, 3))
                    x = x + gate_mvs * self.mvs_projector(self.mvs_attn(input_x, freqs_mvs,use_prope = True,rel_cam = rel_cam,target_intrinsics = target_intrinsics,height = h*32,width = w*32))
                else:    
                    x = x + gate_mvs * self.mvs_projector(self.mvs_attn(input_x, freqs_mvs,use_prope = True,rel_cam = rel_cam,target_intrinsics = target_intrinsics,height = h*32,width = w*32))
                if not is_causal:
                    x = x.reshape((batch, camera_f, v, h, w, channels)).transpose(0, 2, 5, 1, 3, 4).reshape((batch_views, channels, camera_f, h, w))
                else:
                    x = x.reshape((batch, camera_f, v, h, w, channels)).transpose(0, 2, 5, 1, 3, 4).reshape((batch_views, channels, camera_f, h, w))
                
                # x = rearrange(x, 'b f (v h w) d -> (b v) d f h w', v=v, f=rel_cam_copy.shape[1], h=h, w=w)
                x = ops.cat((x,guidance),axis = 2)
                x = x.transpose(0, 2, 3, 4, 1).reshape((batch_views, f * h * w, channels))
            if self.mvs_ca_projector is not None:
                # print('enable mvs')
                batch_views, _, channels = x.shape
                batch = batch_views // v
                x = x.reshape((batch_views, f, h, w, channels)).transpose(0, 4, 1, 2, 3)
                x_ori = x      
                x = x[:,:,:  rel_cam.shape[1]]
                guidance = x_ori[:,:,rel_cam.shape[1]:]
                camera_f = rel_cam.shape[1]
                x = x.transpose(0, 2, 3, 4, 1).reshape((batch_views, camera_f * h * w, channels))
                guidance_ca = ops.tile(guidance, (1, 1, camera_f // (f - camera_f), 1, 1))

                guidance_ca = guidance_ca.transpose(0, 2, 3, 4, 1).reshape((batch_views, camera_f * h * w, channels))
                
                chunk_dim = 2 if has_seq else 1
                if has_seq:
                    shift_mvs, scale_mvs, gate_mvs = (
                        self.modulation_ca_mvs.astype(t_mod.dtype) + t_mod[:,:, :3, :]).chunk(3, axis=chunk_dim)
                    shift_mvs, scale_mvs, gate_mvs = (
                        shift_mvs.squeeze(2), scale_mvs.squeeze(2), gate_mvs.squeeze(2),
                    )   
                else:
                    shift_mvs, scale_mvs, gate_mvs = (
                        self.modulation_ca_mvs.astype(t_mod.dtype) + t_mod[:,:3, :]).chunk(3, axis=chunk_dim)

                input_x = modulate(self.norm_ca_mvs(x), shift_mvs, scale_mvs)
                # x = rearrange(x, '(b v) (f h w) d -> (b f) (v h w) d', v=v, f=rel_cam.shape[1], h=h, w=w)

                if not is_causal:
                    x = x.reshape((batch, v, camera_f, h, w, channels)).transpose(0, 2, 1, 3, 4, 5).reshape((batch * camera_f, v * h * w, channels))

                    # guidance_ca = rearrange(guidance_ca, '(b v) (f h w) d -> (b f) (v h w) d', v=v, f=rel_cam.shape[1], h=h, w=w)
                    guidance_ca = guidance_ca[0:1] #节约
                    print(guidance_ca.shape)
                    guidance_ca = guidance_ca.reshape((camera_f, h * w, channels))
                    
                else:
                    x = x.reshape((batch, v, camera_f, h, w, channels)).transpose(0, 2, 1, 3, 4, 5).reshape((batch, camera_f * v * h * w, channels))
                    
                    # guidance_ca = rearrange(guidance_ca, '(b v) (f h w) d -> (b) (f v h w) d', v=v, f=f - rel_cam.shape[1], h=h, w=w)
                    guidance_ca = guidance_ca[0:1] #节约
                    guidance_ca = guidance_ca.reshape((1, (f - camera_f) * h * w, channels))
                # input_x = rearrange(input_x, '(b v) (f h w) d -> b f (v h w) d', v=v, f=rel_cam.shape[1], h=h, w=w)

                if not is_causal:
                    input_x = input_x.reshape((batch, v, camera_f, h, w, channels)).transpose(0, 2, 1, 3, 4, 5).reshape((batch * camera_f, v * h * w, channels))
                else:
                    input_x = input_x.reshape((batch, v, camera_f, h, w, channels)).transpose(0, 2, 1, 3, 4, 5).reshape((batch, camera_f * v * h * w, channels))
                print('ori',guidance_ca.shape,input_x.shape)
                if not is_causal:
                    x = x + gate_mvs * self.mvs_ca_projector(self.mvs_ca_attn((input_x), guidance_ca))
                else:    
                    x = x + gate_mvs * self.mvs_ca_projector(self.mvs_ca_attn((input_x),guidance_ca))
                if not is_causal:
                    x = x.reshape((batch, camera_f, v, h, w, channels)).transpose(0, 2, 5, 1, 3, 4).reshape((batch_views, channels, camera_f, h, w))
                else:
                    x = x.reshape((batch, camera_f, v, h, w, channels)).transpose(0, 2, 5, 1, 3, 4).reshape((batch_views, channels, camera_f, h, w))
                
                # x = rearrange(x, 'b f (v h w) d -> (b v) d f h w', v=v, f=rel_cam_copy.shape[1], h=h, w=w)
                x = ops.cat((x,guidance),axis = 2)
                x = x.transpose(0, 2, 3, 4, 1).reshape((batch_views, f * h * w, channels))

            x = x + self.cross_attn(self.norm3(x), context)
            input_x = modulate(self.norm2(x), shift_mlp, scale_mlp)
            x = self.gate(x, gate_mlp, self.ffn(input_x))
            return x            

class MLP(nn.Cell):
    def __init__(self, in_dim, out_dim, has_pos_emb=False):
        super().__init__()
        self.proj = nn.SequentialCell(
            mint.nn.LayerNorm(in_dim),
            nn.Dense(in_dim, in_dim),
            mint.nn.GELU(),
            nn.Dense(in_dim, out_dim),
            mint.nn.LayerNorm(out_dim)
        )
        self.has_pos_emb = has_pos_emb
        if has_pos_emb:
            self.emb_pos = ms.Parameter(mint.zeros((1, 514, 1280), dtype=ms.float32))

    def construct(self, x):
        if self.has_pos_emb:
            x = x + self.emb_pos.astype(x.dtype)
        return self.proj(x)


class Head(nn.Cell):
    def __init__(self, dim: int, out_dim: int, patch_size: Tuple[int, int, int], eps: float):
        super().__init__()
        self.dim = dim
        self.patch_size = patch_size
        self.norm = mint.nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.head = nn.Dense(dim, out_dim * math.prod(patch_size))
        self.modulation = ms.Parameter(mint.randn((1, 2, dim), dtype=ms.float32) / dim**0.5)
        self.out_dim = out_dim
        self.eps = eps
    def construct(self, x, t_mod):
        if len(t_mod.shape) == 3:
            shift, scale = (self.modulation.unsqueeze(0).astype(t_mod.dtype) + t_mod.unsqueeze(2)).chunk(2, axis=2)
            x = (self.head(self.norm(x) * (1 + scale.squeeze(2)) + shift.squeeze(2)))
        else:
            shift, scale = (self.modulation.astype(t_mod.dtype) + t_mod).chunk(2, axis=1)
            x = (self.head(self.norm(x) * (1 + scale) + shift))
        return x


class WanModel(nn.Cell):
    def __init__(
        self,
        dim: int,
        in_dim: int,
        ffn_dim: int,
        out_dim: int,
        text_dim: int,
        freq_dim: int,
        eps: float,
        patch_size: Tuple[int, int, int],
        num_heads: int,
        num_layers: int,
        has_image_input: bool,
        has_image_pos_emb: bool = False,
        has_ref_conv: bool = False,
        add_control_adapter: bool = False,
        in_dim_control_adapter: int = 24,
        seperated_timestep: bool = False,
        require_vae_embedding: bool = True,
        require_clip_embedding: bool = True,
        fuse_vae_embedding_in_latents: bool = False,
    ):
        super().__init__()
        patch_size = tuple(patch_size)
        self.dim = dim
        self.in_dim = in_dim
        self.freq_dim = freq_dim
        self.has_image_input = has_image_input
        self.patch_size = patch_size
        self.seperated_timestep = seperated_timestep
        self.require_vae_embedding = require_vae_embedding
        self.require_clip_embedding = require_clip_embedding
        self.fuse_vae_embedding_in_latents = fuse_vae_embedding_in_latents

        self.patch_embedding = nn.Conv3d(
            in_dim,
            dim,
            kernel_size=patch_size,
            stride=patch_size,
            pad_mode="valid",
            has_bias=True,
        )
        self.text_embedding = nn.SequentialCell(
            nn.Dense(text_dim, dim),
            mint.nn.GELU(approximate='tanh'),
            nn.Dense(dim, dim)
        )
        self.time_embedding = nn.SequentialCell(
            nn.Dense(freq_dim, dim),
            nn.SiLU(),
            nn.Dense(dim, dim)
        )
        self.time_projection = nn.SequentialCell(
            nn.SiLU(), nn.Dense(dim, dim * 6))
        self.blocks = nn.CellList([
            DiTBlock(has_image_input, dim, num_heads, ffn_dim, eps)
            for _ in range(num_layers)
        ])
        self.head = Head(dim, out_dim, patch_size, eps)
        head_dim = dim // num_heads
        self.freqs = precompute_freqs_cis_3d(head_dim)
        self.mvfreqs = precompute_freqs_cis_4d(head_dim)
        if has_image_input:
            self.img_emb = MLP(1280, dim, has_pos_emb=has_image_pos_emb)  # clip_feature_dim = 1280
        if has_ref_conv:
            self.ref_conv = nn.Conv2d(
                16,
                dim,
                kernel_size=(2, 2),
                stride=(2, 2),
                pad_mode="valid",
                has_bias=True,
            )
        self.has_image_pos_emb = has_image_pos_emb
        self.has_ref_conv = has_ref_conv
        if add_control_adapter:
            self.control_adapter = SimpleAdapter(in_dim_control_adapter, dim, kernel_size=patch_size[1:], stride=patch_size[1:])
        else:
            self.control_adapter = None

    def patchify(self, x: ms.Tensor, control_camera_latents_input: Optional[ms.Tensor] = None):
        x = self.patch_embedding(x)
        if self.control_adapter is not None and control_camera_latents_input is not None:
            y_camera = self.control_adapter(control_camera_latents_input)
            x = [u + v for u, v in zip(x, y_camera)]
            x = x[0].unsqueeze(0)
        return x
    def patchify2(self, x: ms.Tensor, control_camera_latents_input: Optional[ms.Tensor] = None):
        x = self.patch_embedding2(x)
        if self.control_adapter is not None and control_camera_latents_input is not None:
            y_camera = self.control_adapter(control_camera_latents_input)
            x = [u + v for u, v in zip(x, y_camera)]
            x = x[0].unsqueeze(0)
        return x

    def cam_patchify(self, x: ms.Tensor, control_camera_latents_input: Optional[ms.Tensor] = None):
        x = self.patch_cam_embedding(x)
        if self.control_adapter is not None and control_camera_latents_input is not None:
            y_camera = self.control_adapter(control_camera_latents_input)
            x = [u + v for u, v in zip(x, y_camera)]
            x = x[0].unsqueeze(0)
        return x
    def unpatchify(self, x: ms.Tensor, grid_size: ms.Tensor):
        f, h, w = grid_size
        patch_f, patch_h, patch_w = self.patch_size
        batch, _, channels = x.shape
        out_channels = channels // (patch_f * patch_h * patch_w)
        x = x.reshape((batch, f, h, w, patch_f, patch_h, patch_w, out_channels))
        x = x.transpose(0, 7, 1, 4, 2, 5, 3, 6)
        return x.reshape((batch, out_channels, f * patch_f, h * patch_h, w * patch_w))

    def construct(self,
                x: ms.Tensor,
                timestep: ms.Tensor,
                context: ms.Tensor,
                clip_feature: Optional[ms.Tensor] = None,
                y: Optional[ms.Tensor] = None,
                use_gradient_checkpointing: bool = False,
                use_gradient_checkpointing_offload: bool = False,
                **kwargs,
                ):
        t = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim, timestep).astype(x.dtype))
        t_mod = self.time_projection(t).reshape((t.shape[0], 6, self.dim))
        context = self.text_embedding(context)
        
        if self.has_image_input:
            x = ops.cat([x, y], axis=1)  # (b, c_x + c_y, f, h, w)
            clip_embdding = self.img_emb(clip_feature)
            context = ops.cat([clip_embdding, context], axis=1)
        
        x, (f, h, w) = self.patchify(x)
        
        f_dim = self.freqs[0].shape[-1]
        h_dim = self.freqs[1].shape[-1]
        w_dim = self.freqs[2].shape[-1]
        freqs = ops.cat((
            ops.broadcast_to(self.freqs[0][:f].reshape((f, 1, 1, f_dim)), (f, h, w, f_dim)),
            ops.broadcast_to(self.freqs[1][:h].reshape((1, h, 1, h_dim)), (f, h, w, h_dim)),
            ops.broadcast_to(self.freqs[2][:w].reshape((1, 1, w, w_dim)), (f, h, w, w_dim)),
        ), axis=-1).reshape((f * h * w, 1, -1))
        
        def create_custom_forward(module):
            def custom_forward(*inputs):
                return module(*inputs)
            return custom_forward

        for block in self.blocks:
            if self.training and use_gradient_checkpointing:
                if use_gradient_checkpointing_offload:
                    x = create_custom_forward(block)(x, context, t_mod, freqs)
                else:
                    x = create_custom_forward(block)(x, context, t_mod, freqs)
            else:
                x = block(x, context, t_mod, freqs)

        x = self.head(x, t)
        x = self.unpatchify(x, (f, h, w))
        return x
