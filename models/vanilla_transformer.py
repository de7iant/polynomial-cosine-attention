import torch
import torch.nn as nn
from torch.nn import functional as F

def norm(x):
    return F.rms_norm(x, (x.size(-1),))

class RoPE(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @staticmethod
    def rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., ::2], x[..., 1::2]
        out = torch.empty_like(x)
        out[..., ::2], out[..., 1::2] = -x2, x1
        return out

    def apply_rope(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # x: [B, H, T, head_dim], cos/sin: [1, 1, T, head_dim]
        return x * cos.to(x.dtype) + self.rotate_half(x) * sin.to(x.dtype)

    def forward(self, q: torch.Tensor, k: torch.Tensor, cos_sin):
        cos, sin = cos_sin  # [max_seq_len, head_dim]
        T_q = q.size(-2)
        T_k = k.size(-2)

        k_cos = cos[:T_k][None, None, :, :]  # [1, 1, T_k, head_dim]
        k_sin = sin[:T_k][None, None, :, :]
        k = self.apply_rope(k, k_cos, k_sin)

        if T_q == T_k:
            q = self.apply_rope(q, k_cos, k_sin)
        else:
            # Single-token decoding at position (T_k - 1)
            q_cos = cos[T_k - 1 : T_k][None, None, :, :]  # [1, 1, 1, head_dim]
            q_sin = sin[T_k - 1 : T_k][None, None, :, :]
            q = self.apply_rope(q, q_cos, q_sin)

        return q, k

class Attention(nn.Module):
    def __init__(self, dim: int, n_head: int):
        super().__init__()
        self.n_head = n_head
        self.head_dim = dim // n_head
        self.rope = RoPE()
        self.q_gain = nn.Parameter(torch.full((n_head,), 1.5))

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cos_sin) -> torch.Tensor:
        B, T, C = v.size()
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        q, k = self.rope(q, k, cos_sin)
        q, k = norm(q), norm(k)
        q = q * self.q_gain[None, :, None, None]
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        o = o.transpose(1, 2).contiguous().view(B, T, C)
        return o

class Mechanism(nn.Module):
    def __init__(self, dim: int, n_head: int):
        super().__init__()
        self.Attention = Attention(dim, n_head)

        self.a_proj = nn.Linear(dim, dim, bias=False)
        self.b_proj = nn.Linear(dim, dim, bias=False)
        self.c_proj = nn.Linear(dim, dim, bias=False)
        self.g_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x, cos_sin):
        a = self.a_proj(x)
        b = self.b_proj(x)
        c = self.c_proj(x)

        a = self.Attention(a, b, c, cos_sin)

        g = self.g_proj(x)
        o = self.o_proj(a * torch.exp(g))

        return o

class MLP(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.c_fc = nn.Linear(dim, 4 * dim, bias=False)
        self.c_proj = nn.Linear(4 * dim, dim, bias=False)

    def forward(self, x):
        x = self.c_fc(x)
        x = F.relu(x).square()
        x = self.c_proj(x)
        return x

class Block(nn.Module):
    def __init__(self, dim: int, n_head: int):
        super().__init__()
        self.block = Mechanism(dim, n_head)
        self.mlp = MLP(dim)
        self.resid_mix = nn.Parameter(torch.zeros(dim))
        self.embed_mix = nn.Parameter(torch.zeros(dim))
        self.input_mix = nn.Parameter(torch.ones(dim))

    def forward(self, x, xR, x0, cos_sin):
        if xR is not None:
            x = x * self.input_mix + xR * self.resid_mix + x0 * self.embed_mix
        else:
            x = x * self.input_mix + x0 * self.embed_mix
        x = x + self.block(norm(x), cos_sin)
        x = x + self.mlp(norm(x))
        return x

class VanillaTransformerLM(nn.Module):
    def __init__(self, seq_len: int, vocab: int, dim: int, n_layer: int, n_head: int):
        super().__init__()
        head_dim = dim // n_head
        cos, sin = self._precompute_rotary_embeddings(seq_len, head_dim)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

        self.embeddings = nn.Embedding(vocab, dim)
        nn.init.xavier_uniform_(self.embeddings.weight)
        self.blocks = nn.ModuleList([Block(dim, n_head) for _ in range(n_layer)])
        self.num_enc = n_layer // 2
        self.num_dec = n_layer - self.num_enc
        self.head = nn.Linear(dim, vocab, bias=False)
        print("Total Parameters: ", sum(p.numel() for p in self.parameters()))

    @staticmethod
    def _precompute_rotary_embeddings(seq_len: int, head_dim: int, base: float = 100000.0, device=None):
        channel_range = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
        inv_freq = 1.0 / (base ** (channel_range / head_dim))
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        freqs = torch.outer(t, inv_freq)  # [seq_len, head_dim // 2]
        cos = freqs.cos().repeat_interleave(2, dim=-1)  # [seq_len, head_dim]
        sin = freqs.sin().repeat_interleave(2, dim=-1)  # [seq_len, head_dim]
        return cos, sin

    def forward(self, cdx):
        cos_sin = self.cos, self.sin
        x = self.embeddings(cdx)
        x = norm(x)
        x0 = x
        skips = []

        for i in range(self.num_enc):
            x = self.blocks[i](x, None, x0, cos_sin)
            skips.append(x)

        for i in range(self.num_dec):
            if skips:
                x = self.blocks[self.num_enc + i](x, skips.pop(), x0, cos_sin)
            else:
                x = self.blocks[self.num_enc + i](x, None, x0, cos_sin)

        x = norm(x)
        x = self.head(x)
        return x
