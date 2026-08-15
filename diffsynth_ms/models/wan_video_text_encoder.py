import math
import numpy as np
import mindspore as ms
from mindspore import nn, ops
from mindspore.common.initializer import Normal, initializer
from transformers import AutoTokenizer
import ftfy
import html
import string
import regex as re

def fp16_clamp(x):
    if x.dtype == ms.float16 and ops.isinf(x).any():
        clamp = 65504.0 - 1000.0
        x = ops.clip_by_value(x, -clamp, clamp)
    return x


class GELU(nn.Cell):

    def construct(self, x):
        return 0.5 * x * (1.0 + ops.tanh(
            math.sqrt(2.0 / math.pi) * (x + 0.044715 * ops.pow(x, 3.0))))


class T5LayerNorm(nn.Cell):

    def __init__(self, dim, eps=1e-6):
        super(T5LayerNorm, self).__init__()
        self.dim = dim
        self.eps = eps
        self.weight = ms.Parameter(ops.ones((dim,), ms.float32))

    def construct(self, x):
        variance = ops.mean(ops.square(x.astype(ms.float32)), axis=-1, keep_dims=True)
        x = x * ops.rsqrt(variance + self.eps)
        if self.weight.dtype in [ms.float16, ms.bfloat16]:
            x = x.astype(self.weight.dtype)
        return self.weight * x


class T5Attention(nn.Cell):

    def __init__(self, dim, dim_attn, num_heads, dropout=0.1):
        assert dim_attn % num_heads == 0
        super(T5Attention, self).__init__()
        self.dim = dim
        self.dim_attn = dim_attn
        self.num_heads = num_heads
        self.head_dim = dim_attn // num_heads

        # layers
        self.q = nn.Dense(dim, dim_attn, has_bias=False)
        self.k = nn.Dense(dim, dim_attn, has_bias=False)
        self.v = nn.Dense(dim, dim_attn, has_bias=False)
        self.o = nn.Dense(dim_attn, dim, has_bias=False)
        self.dropout = nn.Dropout(keep_prob=1.0 - dropout)

    def construct(self, x, context=None, mask=None, pos_bias=None):
        """
        x:          [B, L1, C].
        context:    [B, L2, C] or None.
        mask:       [B, L2] or [B, L1, L2] or None.
        """
        # check inputs
        context = x if context is None else context
        b, n, c = x.shape[0], self.num_heads, self.head_dim

        # compute query, key, value
        q = self.q(x).reshape(b, -1, n, c)
        k = self.k(context).reshape(b, -1, n, c)
        v = self.v(context).reshape(b, -1, n, c)

        # attention bias
        attn_bias = ops.zeros((b, n, q.shape[1], k.shape[1]), x.dtype)
        if pos_bias is not None:
            attn_bias += pos_bias
        if mask is not None:
            assert mask.ndim in [2, 3]
            mask = mask.reshape(b, 1, 1, -1) if mask.ndim == 2 else mask.expand_dims(1)
            dtype_min = -65504.0 if x.dtype == ms.float16 else -3.3895313892515355e38
            attn_bias = ops.where(mask != 0, attn_bias, ops.full_like(attn_bias, dtype_min))

        # compute attention (T5 does not use scaling)
        # Ascend BF16 einsum is unsupported on the target runtime. These
        # transposes and batched matmuls preserve the two source equations.
        q_heads = ops.transpose(q, (0, 2, 1, 3))
        k_heads = ops.transpose(k, (0, 2, 1, 3))
        v_heads = ops.transpose(v, (0, 2, 1, 3))
        attn = ops.matmul(q_heads, k_heads.swapaxes(-1, -2)) + attn_bias
        attn = ops.softmax(attn.astype(ms.float32), axis=-1).astype(q.dtype)
        x = ops.transpose(ops.matmul(attn, v_heads), (0, 2, 1, 3))

        # output
        x = x.reshape(b, -1, n * c)
        x = self.o(x)
        x = self.dropout(x)
        return x


class T5FeedForward(nn.Cell):

    def __init__(self, dim, dim_ffn, dropout=0.1):
        super(T5FeedForward, self).__init__()
        self.dim = dim
        self.dim_ffn = dim_ffn

        # layers
        self.gate = nn.SequentialCell(nn.Dense(dim, dim_ffn, has_bias=False), GELU())
        self.fc1 = nn.Dense(dim, dim_ffn, has_bias=False)
        self.fc2 = nn.Dense(dim_ffn, dim, has_bias=False)
        self.dropout = nn.Dropout(keep_prob=1.0 - dropout)

    def construct(self, x):
        x = self.fc1(x) * self.gate(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


class T5SelfAttention(nn.Cell):

    def __init__(self,
                 dim,
                 dim_attn,
                 dim_ffn,
                 num_heads,
                 num_buckets,
                 shared_pos=True,
                 dropout=0.1):
        super(T5SelfAttention, self).__init__()
        self.dim = dim
        self.dim_attn = dim_attn
        self.dim_ffn = dim_ffn
        self.num_heads = num_heads
        self.num_buckets = num_buckets
        self.shared_pos = shared_pos

        # layers
        self.norm1 = T5LayerNorm(dim)
        self.attn = T5Attention(dim, dim_attn, num_heads, dropout)
        self.norm2 = T5LayerNorm(dim)
        self.ffn = T5FeedForward(dim, dim_ffn, dropout)
        self.pos_embedding = None if shared_pos else T5RelativeEmbedding(
            num_buckets, num_heads, bidirectional=True)

    def construct(self, x, mask=None, pos_bias=None):
        e = pos_bias if self.shared_pos else self.pos_embedding(
            x.shape[1], x.shape[1])
        x = fp16_clamp(x + self.attn(self.norm1(x), mask=mask, pos_bias=e))
        x = fp16_clamp(x + self.ffn(self.norm2(x)))
        return x


class T5RelativeEmbedding(nn.Cell):

    def __init__(self, num_buckets, num_heads, bidirectional, max_dist=128):
        super(T5RelativeEmbedding, self).__init__()
        self.num_buckets = num_buckets
        self.num_heads = num_heads
        self.bidirectional = bidirectional
        self.max_dist = max_dist

        # layers
        self.embedding = nn.Embedding(num_buckets, num_heads)

    def construct(self, lq, lk):
        rel_pos = ops.arange(lk).expand_dims(0) - \
            ops.arange(lq).expand_dims(1)
        rel_pos = self._relative_position_bucket(rel_pos)
        rel_pos_embeds = self.embedding(rel_pos)
        rel_pos_embeds = rel_pos_embeds.transpose(2, 0, 1).expand_dims(
            0)  # [1, N, Lq, Lk]
        return rel_pos_embeds

    def _relative_position_bucket(self, rel_pos):
        # preprocess
        if self.bidirectional:
            num_buckets = self.num_buckets // 2
            rel_buckets = (rel_pos > 0).astype(ms.int32) * num_buckets
            rel_pos = ops.abs(rel_pos)
        else:
            num_buckets = self.num_buckets
            rel_buckets = 0
            rel_pos = -ops.minimum(rel_pos, ops.zeros_like(rel_pos))

        # embeddings for small and large positions
        max_exact = num_buckets // 2
        rel_pos_large = max_exact + (ops.log(rel_pos.astype(ms.float32) / max_exact) /
                                     math.log(self.max_dist / max_exact) *
                                     (num_buckets - max_exact)).astype(ms.int32)
        rel_pos_large = ops.minimum(
            rel_pos_large, ops.full_like(rel_pos_large, num_buckets - 1))
        rel_buckets += ops.where(rel_pos < max_exact, rel_pos, rel_pos_large)
        return rel_buckets

def init_weights(m):
    if isinstance(m, T5LayerNorm):
        m.weight.set_data(ops.ones_like(m.weight))
    elif isinstance(m, T5FeedForward):
        m.gate[0].weight.set_data(initializer(Normal(sigma=m.dim**-0.5), m.gate[0].weight.shape, m.gate[0].weight.dtype))
        m.fc1.weight.set_data(initializer(Normal(sigma=m.dim**-0.5), m.fc1.weight.shape, m.fc1.weight.dtype))
        m.fc2.weight.set_data(initializer(Normal(sigma=m.dim_ffn**-0.5), m.fc2.weight.shape, m.fc2.weight.dtype))
    elif isinstance(m, T5Attention):
        m.q.weight.set_data(initializer(Normal(sigma=(m.dim * m.dim_attn)**-0.5), m.q.weight.shape, m.q.weight.dtype))
        m.k.weight.set_data(initializer(Normal(sigma=m.dim**-0.5), m.k.weight.shape, m.k.weight.dtype))
        m.v.weight.set_data(initializer(Normal(sigma=m.dim**-0.5), m.v.weight.shape, m.v.weight.dtype))
        m.o.weight.set_data(initializer(Normal(sigma=(m.num_heads * m.dim_attn)**-0.5), m.o.weight.shape, m.o.weight.dtype))
    elif isinstance(m, T5RelativeEmbedding):
        table = m.embedding.embedding_table
        table.set_data(initializer(Normal(sigma=(2 * m.num_buckets * m.num_heads)**-0.5), table.shape, table.dtype))


class WanTextEncoder(nn.Cell):

    def __init__(self,
                 vocab=256384,
                 dim=4096,
                 dim_attn=4096,
                 dim_ffn=10240,
                 num_heads=64,
                 num_layers=24,
                 num_buckets=32,
                 shared_pos=False,
                 dropout=0.1):
        super(WanTextEncoder, self).__init__()
        self.dim = dim
        self.dim_attn = dim_attn
        self.dim_ffn = dim_ffn
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.num_buckets = num_buckets
        self.shared_pos = shared_pos

        # layers
        self.token_embedding = vocab if isinstance(vocab, nn.Embedding) \
            else nn.Embedding(vocab, dim)
        self.pos_embedding = T5RelativeEmbedding(
            num_buckets, num_heads, bidirectional=True) if shared_pos else None
        self.dropout = nn.Dropout(keep_prob=1.0 - dropout)
        self.blocks = nn.CellList([
            T5SelfAttention(dim, dim_attn, dim_ffn, num_heads, num_buckets,
                            shared_pos, dropout) for _ in range(num_layers)
        ])
        self.norm = T5LayerNorm(dim)

        # initialize weights
        for _, cell in self.cells_and_names():
            init_weights(cell)

    def construct(self, ids, mask=None):
        x = self.token_embedding(ids)
        x = self.dropout(x)
        e = self.pos_embedding(x.shape[1],
                               x.shape[1]) if self.shared_pos else None
        for block in self.blocks:
            x = block(x, mask, pos_bias=e)
        x = self.norm(x)
        x = self.dropout(x)
        return x


def basic_clean(text):
    text = ftfy.fix_text(text)
    text = html.unescape(html.unescape(text))
    return text.strip()


def whitespace_clean(text):
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    return text


def canonicalize(text, keep_punctuation_exact_string=None):
    text = text.replace('_', ' ')
    if keep_punctuation_exact_string:
        text = keep_punctuation_exact_string.join(
            part.translate(str.maketrans('', '', string.punctuation))
            for part in text.split(keep_punctuation_exact_string))
    else:
        text = text.translate(str.maketrans('', '', string.punctuation))
    text = text.lower()
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


class HuggingfaceTokenizer:

    def __init__(self, name, seq_len=None, clean=None, **kwargs):
        assert clean in (None, 'whitespace', 'lower', 'canonicalize')
        self.name = name
        self.seq_len = seq_len
        self.clean = clean

        # init tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(name, **kwargs)
        self.vocab_size = self.tokenizer.vocab_size

    def __call__(self, sequence, **kwargs):
        return_mask = kwargs.pop('return_mask', False)

        # arguments
        _kwargs = {'return_tensors': 'np'}
        if self.seq_len is not None:
            _kwargs.update({
                'padding': 'max_length',
                'truncation': True,
                'max_length': self.seq_len
            })
        _kwargs.update(**kwargs)

        # tokenization
        if isinstance(sequence, str):
            sequence = [sequence]
        if self.clean:
            sequence = [self._clean(u) for u in sequence]
        ids = self.tokenizer(sequence, **_kwargs)
        input_ids = ms.Tensor(np.asarray(ids.input_ids), ms.int32)
        attention_mask = ms.Tensor(np.asarray(ids.attention_mask), ms.int32)

        # output
        if return_mask:
            return input_ids, attention_mask
        else:
            return input_ids

    def _clean(self, text):
        if self.clean == 'whitespace':
            text = whitespace_clean(basic_clean(text))
        elif self.clean == 'lower':
            text = whitespace_clean(basic_clean(text)).lower()
        elif self.clean == 'canonicalize':
            text = canonicalize(basic_clean(text))
        return text
