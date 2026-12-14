# Polynomial Cosine Attention

**Polynomial Cosine Attention** replaces softmax over scaled dot products with a parameter-free, degree-p polynomial kernel over L2-normalized queries and keys:

$$w(\hat{q}_t, \hat{k}_s) = \left(1 + \langle \hat{q}_t, \hat{k}_s \rangle\right)^p + \epsilon, \qquad \hat{q}_t, \hat{k}_s \in \mathbb{S}^{d_{qk}-1}$$

Because $`(1 + \langle \hat{q}, \hat{k} \rangle)^p + \epsilon`$ expands analytically into $`D = \binom{d_{qk} + p}{p} + 1`$ multinomial features, the exact same formulation supports two execution modes without learned kernel parameters or approximation heuristics:

1. **Parallel Training ($`O(T^2)`$):** Evaluated via `torch.nn.attention.flex_attention` in log-space (`score_mod = log((1 + cos)^p + eps)`) without materializing the $`D`$-dimensional feature map—making high-degree kernels ($`p = 16`$) practical to train.
2. **Recurrent Inference ($`O(1)`$ Memory per Token):** Evaluated token-by-token via a coalesced CUDA monomial expansion kernel (`csrc/poly_attn.cu`) paired with zero-allocation cuBLAS `baddbmm_` state updates and grouped `matmul` readouts over fixed-size recurrent state tensors $`S \in \mathbb{R}^{B \times H_{kv} \times D \times d_v}`$ and $`z \in \mathbb{R}^{B \times H_{kv} \times D}`$.

---

## Architecture & Perplexity Results (Softmax vs. Polynomial Kernel)

All models share the same 6-layer Transformer backbone (`dim=320`, `vocab=4096`, `seq_len=512`) trained on the same dataset and token budget:

| Configuration | Checkpoint | Attention Mechanism | Head Layout ($`H_q / H_{kv}`$) | $`d_{qk}`$ | Degree ($`p`$) | Params | Val Loss | Val PPL |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Softmax Baseline** | `vanilla_fp16.pt` | Standard Softmax | 5 / 5 (MHA) | 64 | — | 10,614,430 (10.61M) | 1.6600 | **5.26** |
| **Phase 2 (High-Degree)** | `linear_5_16_fp16.pt` | Polynomial Cosine | 5 / 5 (MHA) | **16** | **16** | 9,692,800 (9.69M) | 1.6884 | **5.41** |
| **Phase 1a (Linearized MHA)** | `linear_5_8_fp16.pt` | Polynomial Cosine | 5 / 5 (MHA) | **8** | **8** | 9,539,200 (9.54M) | 1.7544 | **5.78** |
| **Phase 1b (Linearized GQA)** | `linear_2_8_fp16.pt` | Polynomial Cosine | 10 / 2 (GQA) | **8** | **8** | 9,078,400 (9.08M) | 1.7926 | **6.00** |

### Key Takeaways

* **Approaching Softmax at $`4\times`$ Smaller $`d_{qk}`$ (`Phase 2`):** At $`d_{qk} = p = 16`$, Polynomial Cosine Attention reaches **5.41 PPL** (`1.6884` val loss) vs. **5.26 PPL** (`1.6600` val loss) for full 64-dim softmax—closing the bulk of the perplexity gap with zero learned kernel parameters, $`4\times`$ narrower $`Q/K`$ projections, and `~922K` fewer parameters (`9.69M` vs. `10.61M`).
* **Graceful Degradation at $`O(1)`$-Tractable Dimensions (`Phase 1a & 1b`):** Dropping further to $`d_{qk} = p = 8`$ ($`8\times`$ narrower $`Q/K`$ than baseline) keeps the exact feature dimension compact ($`D = 12,871`$) for $`O(1)`$ recurrent state tracking while degrading smoothly to **5.78 PPL** (MHA, `9.54M` params) and **6.00 PPL** (5:1 GQA, `9.08M` params).

---

## Numerical Design: Unscaled State & Exact Multinomial Readout

Factorizing the polynomial inner product separates state accumulation from multinomial scaling:

$$\langle \phi(\hat{q}_t), \phi(\hat{k}_s) \rangle = \sum_{\alpha} \left(c_\alpha \, \hat{q}_t^\alpha\right) \cdot \hat{k}_s^\alpha, \qquad c_\alpha = \frac{p!}{\alpha_1! \cdots \alpha_{d_{qk}}!}$$

* **Bounded Recurrent State (`[-1, 1]`):** Keys expand into **unscaled raw monomials** $`\psi(\hat{k}_s)_\alpha = \hat{k}_s^\alpha \in [-1, 1]`$ before accumulating into FP32 `S` and `z`. Avoiding $`\sqrt{c_\alpha}`$ scaling in the state eliminates $`\sim 200\times`$ dynamic-range amplification on central cross-terms and prevents FP32 rounding floor drift.
* **Exact Integer Coefficients at Readout:** Exact integer multinomial coefficients $`c_\alpha`$ are applied only to query features $`\phi(\hat{q}_t)`$ on the fly during readout, avoiding `sqrt` approximation error and maintaining **99.80% Top-1 agreement** against parallel `FlexAttention`.
* **Synchronization-Free CUDA + cuBLAS Execution:** `csrc/poly_attn.cu` launches one coalesced thread per `(batch, head, feature)` output with zero `atomicAdd` or `__syncthreads()`, while state updates and grouped-query readouts dispatch directly to cuBLAS `baddbmm_` and batched `matmul`.

---

## Verified Parity & $`O(1)`$ Memory Benchmark (`Phase 1b GQA`)

Evaluated on `linear_2_8_fp16.pt` (`9,078,400` parameters, `dim=320`, `n_head=10`, `n_kv_head=2`, `qk_head_dim=8`, `degree=8`, `eps=3e-3`) running FP16 weights with FP32 recurrent state on a single GPU (`batch_size = 1`):

### 1. Parallel (`FlexAttention`) vs. Recurrent (`CUDA + cuBLAS .run()`) Parity

Tested across 8 fixed random seeds (`seeds = [0..7]`, `1,024` total teacher-forced positions and `8 x 128` autoregressive rollout steps after a 32-token prompt):

| Evaluation Mode | Metric | Result |
| :--- | :--- | :---: |
| **Teacher-Forced (`128` tok/seed)** | Max absolute logit diff | `0.02344` |
| **Teacher-Forced (`128` tok/seed)** | Mean absolute logit diff | `0.001955` |
| **Teacher-Forced (`128` tok/seed)** | Top-1 token agreement | **99.80%** |
| **Greedy Rollout (`128` gen tok)** | Mean exact prefix before tie-break | **125.5 / 128** tokens (`min=108`, `max=128`) |
| **Greedy Rollout (`128` gen tok)** | Overall token-by-token match | **98.05%** |

### 2. Constant-Memory Decode Scaling (Up to 16K Context) On 6GB RTX 3060

| Context Length | Recurrent State (`S` + `z`) | Peak Allocated VRAM | Decode Latency | Throughput |
| :---: | :---: | :---: | :---: | :---: |
| **512** | 19.44 MB | **65.02 MB** | 3.39 ms/tok | 295.3 tok/s |
| **2,048** | 19.44 MB | **65.02 MB** | 3.39 ms/tok | 294.9 tok/s |
| **8,192** | 19.44 MB | **65.02 MB** | 3.69 ms/tok | 270.9 tok/s |
| **16,384** | 19.44 MB | **65.02 MB** | 3.65 ms/tok | 274.2 tok/s |

---

## Repository Structure

```text
├── linear_transformer.py    # Model architecture: forward() (FlexAttention) + run() (O(1) recurrent step)
├── csrc/
│   └── poly_attn.cu         # Coalesced CUDA kernel for unscaled key & multinomial-scaled query expansion
├── poly_cuda_ext.py         # PyTorch JIT C++ extension loader & multinomial exponent/coefficient builder
├── verify_parity.py         # Layer-by-layer & end-to-end numerical parity checks
└── benchmark_inference.py   # Multi-seed rollout parity & O(1) VRAM / latency benchmark (512 to 16K ctx)
```

---

## Quickstart

### Requirements

* Python 3.10+
* PyTorch 2.5+ (with `torch.nn.attention.flex_attention` support)
* CUDA Toolkit (`nvcc`) and `ninja` for JIT extension compilation

### Run Numerical Parity Check

Verifies agreement between parallel `model.forward(tokens)` and token-by-token `model.run(token_t, state)`:

```bash
python verify_parity.py
```

### Run Multi-Seed Rollout & Memory Benchmark

Evaluates checkpoint parity across 8 fixed seeds and measures peak VRAM and decode throughput from `512` to `16,384` context length:

```bash
python benchmark_inference.py
```

### Minimal Streaming Inference Usage

Every layer exposes a standalone `.run()` method without modifying `forward()`:

```python
import torch
from models.linear_transformer import LinearTransformerLM

model = LinearTransformerLM(
    seq_len=8192, vocab=4096, dim=320, n_layer=6,
    n_head=10, qk_head_dim=8, n_kv_head=2, degree=8, eps=3e-3
).cuda().half().eval()

state = model.init_state(batch_size=1, device="cuda")
token = torch.tensor([1], device="cuda")

with torch.no_grad():
    for _ in range(100):
        logits = model.run(token, state)  # [1, vocab] in O(1) memory
        token = logits.argmax(dim=-1)
```

---

## Architectural Notes & Scaling Trade-offs

* **Single-step (`T = 1`) decode loop:** `model.run()` executes a single token step per call in eager Python; capturing a CUDA Graph over the decode step or adding chunked parallel-scan prefill would further reduce host launch overhead.
* **Combinatorial feature scaling:** The exact feature dimension $`D = \binom{d_{qk}+p}{p} + 1`$ grows combinatorially ($`D = 12,871`$ for $`d_{qk}=8, p=8`$, vs. $`\binom{32}{16}+1 \approx 6.01 \times 10^8`$ at $`d_{qk}=p=16`$), making $`d_{qk}=p=8`$ with Grouped-Query Attention (`n_kv_head < n_head`) the practical sweet spot for exact $`O(1)`$ recurrent execution.
