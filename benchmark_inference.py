import time
import torch
from models.linear_transformer import LinearTransformerLM


def load_poly_model(
    ckpt_path: str,
    eps: float = 3e-3,
    max_context: int = 16384,
    device: str = "cuda",
) -> LinearTransformerLM:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)

    model = LinearTransformerLM(
        seq_len=max(ckpt["seq_len"], max_context),
        vocab=ckpt["vocab_size"],
        dim=ckpt["dim"],
        n_layer=ckpt["n_layer"],
        n_head=ckpt["n_head"],
        qk_head_dim=ckpt["qk_head_dim"],
        n_kv_head=ckpt["n_kv_head"],
        degree=ckpt["degree"],
    ).to(device)

    for blk in model.blocks:
        blk.block.Attention.eps = eps

    sd = ckpt["model_state"]
    sd = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
    model.load_state_dict(sd)

    return model.half().eval()


@torch.no_grad()
def greedy_generate_parallel(model: LinearTransformerLM, prompt_ids: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
    """Reference O(T^2) greedy autoregressive rollout via model.forward()."""
    seq = prompt_ids.clone()
    for _ in range(max_new_tokens):
        logits = model(seq)  # [B, T, vocab]
        next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        seq = torch.cat([seq, next_tok], dim=1)
    return seq


@torch.no_grad()
def greedy_generate_recurrent(model: LinearTransformerLM, prompt_ids: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
    """O(1) constant-memory greedy autoregressive rollout via model.run()."""
    B, T_prompt = prompt_ids.shape
    state = model.init_state(batch_size=B, device=prompt_ids.device)

    # Stream prompt tokens
    logits = None
    for t in range(T_prompt):
        logits = model.run(prompt_ids[:, t], state)

    generated = [prompt_ids]
    next_tok = logits.argmax(dim=-1, keepdim=True)
    generated.append(next_tok)

    # Decode new tokens in O(1) memory
    for _ in range(max_new_tokens - 1):
        logits = model.run(next_tok, state)
        next_tok = logits.argmax(dim=-1, keepdim=True)
        generated.append(next_tok)

    return torch.cat(generated, dim=1)


@torch.no_grad()
def verify_greedy_rollout(
    name: str,
    model: LinearTransformerLM,
    prompt_len: int = 32,
    max_new_tokens: int = 128,
    tokenizer=None,
):
    device = next(model.parameters()).device
    vocab_size = model.head.out_features
    prompt = torch.randint(0, vocab_size, (1, prompt_len), device=device)

    out_par = greedy_generate_parallel(model, prompt, max_new_tokens)
    out_rec = greedy_generate_recurrent(model, prompt, max_new_tokens)

    gen_par = out_par[0, prompt_len:]
    gen_rec = out_rec[0, prompt_len:]
    matches = (gen_par == gen_rec)
    exact_rate = matches.float().mean().item() * 100.0

    # Find first divergence index if any
    mismatches = (~matches).nonzero(as_tuple=True)[0]
    first_div = mismatches[0].item() if len(mismatches) > 0 else -1

    print(f"\n=== [{name}] Greedy Rollout Comparison ({max_new_tokens} generated tokens) ===")
    print(f"Token-by-token match: {exact_rate:.2f}% ({matches.sum().item()}/{max_new_tokens})")
    print(f"First divergence step: {'None (exact match)' if first_div == -1 else first_div}")

    if tokenizer is not None:
        print("Parallel text :", tokenizer.decode(gen_par.tolist()))
        print("Recurrent text:", tokenizer.decode(gen_rec.tolist()))
    else:
        print("Parallel IDs  :", gen_par[:24].tolist())
        print("Recurrent IDs :", gen_rec[:24].tolist())


@torch.no_grad()
def benchmark_recurrent_decode(
    name: str,
    model: LinearTransformerLM,
    context_lengths=(512, 2048, 8192, 16384),
):
    device = next(model.parameters()).device
    state = model.init_state(batch_size=1, device=device)
    tok = torch.zeros((1,), dtype=torch.long, device=device)
    for _ in range(16):
        model.run(tok, state)
    torch.cuda.synchronize()

    print(f"\n--- [{name}] O(1) Recurrent Memory & Latency Benchmark ---")
    for target_len in context_lengths:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        state = model.init_state(batch_size=1, device=device)
        state_bytes = sum(
            layer["S"].numel() * layer["S"].element_size()
            + layer["z"].numel() * layer["z"].element_size()
            for layer in state["layers"]
        )

        for _ in range(target_len - 1):
            model.run(tok, state)
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(64):
            model.run(tok, state)
        torch.cuda.synchronize()
        ms_per_tok = (time.perf_counter() - t0) * 1000.0 / 64.0
        peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

        print(
            f"Ctx {target_len:5d} | State: {state_bytes / (1024**2):6.2f} MB | "
            f"Peak VRAM: {peak_mb:6.2f} MB | Decode: {ms_per_tok:5.2f} ms/tok ({1000.0/ms_per_tok:6.1f} tok/s)"
        )

@torch.no_grad()
def evaluate_parity_suite(
    name: str,
    model: LinearTransformerLM,
    seeds=(0, 1, 2, 3, 4, 5, 6, 7),
    prompt_len: int = 32,
    gen_len: int = 128,
):
    device = next(model.parameters()).device
    vocab_size = model.head.out_features

    max_diffs, mean_diffs, top1_rates = [], [], []
    rollout_match_rates, first_divs = [], []

    for s in seeds:
        torch.manual_seed(s)
        tokens = torch.randint(0, vocab_size, (1, gen_len), device=device)

        # 1. Teacher-forced parity across gen_len positions
        logits_par = model(tokens)
        state = model.init_state(batch_size=1, device=device)
        logits_str = torch.stack([model.run(tokens[:, t], state) for t in range(gen_len)], dim=1)

        diff = (logits_par.float() - logits_str.float()).abs()
        max_diffs.append(diff.max().item())
        mean_diffs.append(diff.mean().item())
        top1_rates.append((logits_par.argmax(-1) == logits_str.argmax(-1)).float().mean().item() * 100.0)

        # 2. Autoregressive greedy rollout parity
        prompt = tokens[:, :prompt_len]
        out_par = greedy_generate_parallel(model, prompt, gen_len)
        out_rec = greedy_generate_recurrent(model, prompt, gen_len)

        gen_par = out_par[0, prompt_len:]
        gen_rec = out_rec[0, prompt_len:]
        matches = (gen_par == gen_rec)
        rollout_match_rates.append(matches.float().mean().item() * 100.0)

        mismatches = (~matches).nonzero(as_tuple=True)[0]
        first_divs.append(mismatches[0].item() if len(mismatches) > 0 else gen_len)

    print(f"\n=== [{name}] Deterministic Parity Suite (seeds={list(seeds)}) ===")
    print(f"Teacher-Forced ({gen_len} tok) | Max diff: {max(max_diffs):.5f} | Mean diff: {sum(mean_diffs)/len(mean_diffs):.6f} | Top-1 match: {sum(top1_rates)/len(top1_rates):.2f}%")
    print(f"Greedy Rollout ({gen_len} tok) | Mean match: {sum(rollout_match_rates)/len(rollout_match_rates):.2f}% | Mean exact prefix: {sum(first_divs)/len(first_divs):.1f}/{gen_len} tokens (min={min(first_divs)}, max={max(first_divs)})")


if __name__ == "__main__":
    # Pass your SentencePiece tokenizer into verify_greedy_rollout(..., tokenizer=sp) to inspect decoded text
    gqa = load_poly_model("checkpoints/linear_2_8_fp16.pt", max_context=16384 + 64)
    verify_greedy_rollout("Phase 1b GQA (10/2)", gqa, prompt_len=32, max_new_tokens=128)
    benchmark_recurrent_decode("Phase 1b GQA (10/2)", gqa)
    evaluate_parity_suite("Phase 1b GQA (10/2)", gqa)