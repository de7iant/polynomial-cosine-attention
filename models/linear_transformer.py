import math
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.nn.attention.flex_attention import flex_attention, create_block_mask
from .poly_cuda_ext import get_poly_ext, get_polynomial_program

flex_attention = torch.compile(flex_attention)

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
            q_cos = cos[T_k - 1 : T_k][None, None, :, :]
            q_sin = sin[T_k - 1 : T_k][None, None, :, :]
            q = self.apply_rope(q, q_cos, q_sin)

        return q, k

    def run(self, q: torch.Tensor, k: torch.Tensor, cos_sin, pos: int):
        cos, sin = cos_sin
        c = cos[pos].reshape(1, 1, -1).to(q.dtype)
        s = sin[pos].reshape(1, 1, -1).to(q.dtype)
        q = q * c + self.rotate_half(q) * s
        k = k * c + self.rotate_half(k) * s
        return q, k


def causal_mask_mod(b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor):
    return q_idx >= kv_idx


class PolyCosineAttention(nn.Module):
    def __init__(
        self,
        n_head: int,
        qk_head_dim: int = 8,
        v_head_dim: int = 256,
        n_kv_head: int = 1,
        degree: int = 8,
        eps: float = 3e-3,
    ):
        super().__init__()
        self.n_head = n_head
        self.n_kv_head = n_kv_head
        self.qk_head_dim = qk_head_dim
        self.v_head_dim = v_head_dim
        self.degree = degree
        self.eps = eps
        self.rope = RoPE()

        self._cached_mask = None
        self._cached_mask_key = None

        p = float(degree)
        e = float(eps)

        def score_mod(score, b, h, q_idx, kv_idx):
            cos_sim = torch.clamp(score, min=-1.0)
            return torch.log(torch.pow(1.0 + cos_sim, p) + e)

        self.score_mod = score_mod

    def init_state(self, batch_size: int, device: torch.device):
        D = math.comb(self.qk_head_dim + self.degree, self.degree) + 1
        S = torch.zeros(
            (batch_size, self.n_kv_head, D, self.v_head_dim),
            dtype=torch.float32,
            device=device,
        )
        z = torch.zeros(
            (batch_size, self.n_kv_head, D),
            dtype=torch.float32,
            device=device,
        )
        return {"S": S, "z": z}

    def _get_block_mask(self, seq_len: int, device: torch.device):
        key = (seq_len, device)
        if self._cached_mask is None or self._cached_mask_key != key:
            self._cached_mask = create_block_mask(
                causal_mask_mod,
                B=None,
                H=None,
                Q_LEN=seq_len,
                KV_LEN=seq_len,
                device=device,
            )
            self._cached_mask_key = key
        return self._cached_mask

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cos_sin,
    ) -> torch.Tensor:
        B, T, _ = q.size()
        q = q.view(B, T, self.n_head, self.qk_head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_kv_head, self.qk_head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_kv_head, self.v_head_dim).transpose(1, 2)

        q, k = self.rope(q, k, cos_sin)
        q = F.normalize(q, p=2, dim=-1, eps=1e-6)
        k = F.normalize(k, p=2, dim=-1, eps=1e-6)
        if self.qk_head_dim < 16:
            q = F.pad(q, (0, 16 - self.qk_head_dim))
            k = F.pad(k, (0, 16 - self.qk_head_dim))

        block_mask = self._get_block_mask(T, q.device)
        o = flex_attention(
            q,
            k,
            v,
            score_mod=self.score_mod,
            block_mask=block_mask,
            scale=1.0,
            enable_gqa=(self.n_kv_head != self.n_head)
        )
        o = o.transpose(1, 2).contiguous().view(B, T, self.n_head * self.v_head_dim)
        return o

    def run(
            self,
            q_t: torch.Tensor,
            k_t: torch.Tensor,
            v_t: torch.Tensor,
            cos_sin,
            pos: int,
            layer_state: dict,
    ) -> torch.Tensor:
        """
        Single-step O(1)-memory recurrent inference:
          1. Applies RoPE at `pos` and L2-normalizes q, k.
          2. CUDA stack-machine expands unscaled key monomials psi_k and scaled query features phi_q.
          3. PyTorch/cuBLAS executes the outer-product state update and grouped matmul readout.
        """
        B, _ = q_t.shape
        q = q_t.view(B, self.n_head, self.qk_head_dim)
        k = k_t.view(B, self.n_kv_head, self.qk_head_dim)
        v = v_t.view(B, self.n_kv_head, self.v_head_dim)

        # 1. Apply RoPE at current token position and normalize (matching forward())
        q, k = self.rope.run(q, k, cos_sin, pos)
        q = F.normalize(q.float(), p=2, dim=-1, eps=1e-6).to(q_t.dtype).contiguous()
        k = F.normalize(k.float(), p=2, dim=-1, eps=1e-6).to(k_t.dtype).contiguous()

        ext = get_poly_ext()
        exps, coeffs, D_total = get_polynomial_program(self.qk_head_dim, self.degree, q_t.device)

        psi_k = ext.poly_expand_k(k, exps, D_total)  # [B, H_kv, D]
        phi_q = ext.poly_expand_q(q, exps, coeffs, self.eps, D_total)  # [B, H_q,  D]

        S = layer_state["S"]  # [B, H_kv, D, d_v]
        z = layer_state["z"]  # [B, H_kv, D]

        # Zero-allocation in-place outer product via cuBLAS baddbmm_
        BH_kv = B * self.n_kv_head
        S.view(BH_kv, D_total, self.v_head_dim).baddbmm_(
            psi_k.view(BH_kv, D_total, 1),
            v.float().view(BH_kv, 1, self.v_head_dim),
        )
        z.add_(psi_k)

        # 4. Grouped-query readout via batched matmul
        G = self.n_head // self.n_kv_head
        phi_q_g = phi_q.view(B, self.n_kv_head, G, -1)  # [B, H_kv, G, D]
        num = torch.matmul(phi_q_g, S)  # [B, H_kv, G, d_v]
        den = torch.matmul(phi_q_g, z.unsqueeze(-1)).clamp_min(1e-6)  # [B, H_kv, G, 1]

        out = (num / den).reshape(B, self.n_head * self.v_head_dim).to(q_t.dtype)
        return out


class Mechanism(nn.Module):
    def __init__(
        self,
        dim: int,
        n_head: int = 5,
        qk_head_dim: int = 8,
        n_kv_head: int = 1,
        degree: int = 8,
        eps: float = 3e-3,
    ):
        super().__init__()
        assert dim % n_head == 0, "dim must be divisible by n_head"
        assert n_head % n_kv_head == 0, "n_head must be divisible by n_kv_head"

        self.n_head = n_head
        self.n_kv_head = n_kv_head
        self.qk_head_dim = qk_head_dim
        self.v_head_dim = dim // n_head

        self.Attention = PolyCosineAttention(
            n_head=n_head,
            qk_head_dim=qk_head_dim,
            v_head_dim=self.v_head_dim,
            n_kv_head=n_kv_head,
            degree=degree,
            eps=eps,
        )

        self.a_proj = nn.Linear(dim, n_head * qk_head_dim, bias=False)
        self.b_proj = nn.Linear(dim, n_kv_head * qk_head_dim, bias=False)
        self.c_proj = nn.Linear(dim, n_kv_head * self.v_head_dim, bias=False)
        self.g_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)

    def init_state(self, batch_size: int, device: torch.device):
        return self.Attention.init_state(batch_size, device)

    def forward(self, x: torch.Tensor, cos_sin) -> torch.Tensor:
        a = self.a_proj(x)
        b = self.b_proj(x)
        c = self.c_proj(x)

        a = self.Attention(a, b, c, cos_sin)

        g = self.g_proj(x)
        o = self.o_proj(a * torch.exp(torch.clamp(g, max=10.0)))
        return o

    def run(self, x: torch.Tensor, cos_sin, pos: int, state: dict) -> torch.Tensor:
        """Single-token O(1) step. x: [B, dim] -> [B, dim]."""
        a = self.a_proj(x)
        b = self.b_proj(x)
        c = self.c_proj(x)

        a = self.Attention.run(a, b, c, cos_sin, pos, state)

        g = self.g_proj(x)
        o = self.o_proj(a * torch.exp(torch.clamp(g, max=10.0)))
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

    def run(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x)


class Block(nn.Module):
    def __init__(self, dim: int, n_head: int, qk_head_dim: int, n_kv_head: int, degree: int):
        super().__init__()
        self.block = Mechanism(dim, n_head, qk_head_dim, n_kv_head, degree)
        self.mlp = MLP(dim)
        self.resid_mix = nn.Parameter(torch.zeros(dim))
        self.embed_mix = nn.Parameter(torch.zeros(dim))
        self.input_mix = nn.Parameter(torch.ones(dim))

    def init_state(self, batch_size: int, device: torch.device):
        return self.block.init_state(batch_size, device)

    def forward(self, x, xR, x0, cos_sin):
        if xR is not None:
            x = x * self.input_mix + xR * self.resid_mix + x0 * self.embed_mix
        else:
            x = x * self.input_mix + x0 * self.embed_mix
        x = x + self.block(norm(x), cos_sin)
        x = x + self.mlp(norm(x))
        return x

    def run(self, x: torch.Tensor, xR, x0: torch.Tensor, cos_sin, pos: int, state: dict) -> torch.Tensor:
        if xR is not None:
            x = x * self.input_mix + xR * self.resid_mix + x0 * self.embed_mix
        else:
            x = x * self.input_mix + x0 * self.embed_mix
        x = x + self.block.run(norm(x), cos_sin, pos, state)
        x = x + self.mlp.run(norm(x))
        return x


class LinearTransformerLM(nn.Module):
    def __init__(self, seq_len: int, vocab: int, dim: int, n_layer: int, n_head: int, qk_head_dim: int, n_kv_head: int, degree: int):
        super().__init__()
        cos, sin = self._precompute_rotary_embeddings(seq_len, qk_head_dim)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

        self.embeddings = nn.Embedding(vocab, dim)
        nn.init.xavier_uniform_(self.embeddings.weight)
        self.blocks = nn.ModuleList([Block(dim, n_head, qk_head_dim, n_kv_head, degree) for _ in range(n_layer)])
        self.num_enc = n_layer // 2
        self.num_dec = n_layer - self.num_enc
        self.head = nn.Linear(dim, vocab, bias=False)
        print("Total Parameters: ", sum(p.numel() for p in self.parameters()))

    @staticmethod
    def _precompute_rotary_embeddings(seq_len: int, head_dim: int, base: float = 100000.0, device=None):
        channel_range = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
        inv_freq = 1.0 / (base ** (channel_range / head_dim))
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        freqs = torch.outer(t, inv_freq)
        cos = freqs.cos().repeat_interleave(2, dim=-1)
        sin = freqs.sin().repeat_interleave(2, dim=-1)
        return cos, sin

    def init_state(self, batch_size: int = 1, device: torch.device | None = None):
        if device is None:
            device = self.embeddings.weight.device
        return {
            "pos": 0,
            "layers": [blk.init_state(batch_size, device) for blk in self.blocks],
        }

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

    @torch.no_grad()
    def run(self, token_id: torch.Tensor, state: dict) -> torch.Tensor:
        """
        Streams a single token [B] (or [B, 1]) in O(1) memory, updating `state` in-place.
        Returns logits of shape [B, vocab].
        """
        if token_id.dim() == 2:
            assert token_id.size(1) == 1, "run() expects a single token step [B] or [B, 1]"
            token_id = token_id.squeeze(1)

        pos = state["pos"]
        cos_sin = (self.cos, self.sin)

        x = self.embeddings(token_id)  # [B, dim]
        x = norm(x)
        x0 = x
        skips = []

        for i in range(self.num_enc):
            x = self.blocks[i].run(x, None, x0, cos_sin, pos, state["layers"][i])
            skips.append(x)

        for i in range(self.num_dec):
            idx = self.num_enc + i
            xR = skips.pop() if skips else None
            x = self.blocks[idx].run(x, xR, x0, cos_sin, pos, state["layers"][idx])

        state["pos"] = pos + 1
        x = norm(x)
        return self.head(x)