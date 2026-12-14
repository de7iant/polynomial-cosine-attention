import torch
import torch.nn.functional as F
from models.linear_transformer import LinearTransformerLM, PolyCosineAttention, norm

@torch.no_grad()
def verify_model_parity(model: LinearTransformerLM, seq_len: int = 32, batch_size: int = 2):
    model.eval()
    device = next(model.parameters()).device
    tokens = torch.randint(0, model.head.out_features, (batch_size, seq_len), device=device)

    # 1. Parallel FlexAttention forward pass
    logits_parallel = model(tokens)  # [B, T, vocab]

    # 2. Pure O(1) token-by-token streaming via .run()
    state = model.init_state(batch_size=batch_size, device=device)
    streamed_logits = []
    for t in range(seq_len):
        step_logits = model.run(tokens[:, t], state)  # [B, vocab]
        streamed_logits.append(step_logits)
    logits_streamed = torch.stack(streamed_logits, dim=1)  # [B, T, vocab]

    max_diff = (logits_parallel.float() - logits_streamed.float()).abs().max().item()
    mean_diff = (logits_parallel.float() - logits_streamed.float()).abs().mean().item()
    print(f"Max abs logit diff:  {max_diff:.6e}")
    print(f"Mean abs logit diff: {mean_diff:.6e}")
    assert max_diff < 5e-2, f"Parity mismatch! Max diff = {max_diff}"
    print("PASS: O(1) CUDA recurrence matches FlexAttention forward pass!")

if __name__ == "__main__":
    model = LinearTransformerLM(
        seq_len=512, vocab=4096, dim=320, n_layer=6,
        n_head=10, qk_head_dim=8, n_kv_head=2, degree=8
    ).cuda().half()
    verify_model_parity(model)