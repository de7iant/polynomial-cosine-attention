import argparse
import math
import os
import numpy as np
import sentencepiece as spm
import torch
import torch.nn.functional as F

from models import build_model

torch.set_float32_matmul_precision('high')


DEFAULT_PROMPTS = [
    "Once upon a time, there was a little robot who lived in a quiet forest.",
    "Lily found a shiny blue key under the old oak tree in her garden.",
    "Tom wanted to build a tall tower out of wooden blocks, so he",
]


@torch.no_grad()
def evaluate_full_val(model, val_path: str, batch_size: int, seq_len: int, max_batches: int, device: torch.device):
    model.eval()
    data = np.memmap(val_path, dtype=np.uint16, mode="r")
    stride = batch_size * seq_len
    n_batches = min(max_batches, (len(data) - 1) // stride)
    losses = []

    for b in range(n_batches):
        offset = b * stride
        x = torch.stack([
            torch.from_numpy(data[offset + i * seq_len : offset + (i + 1) * seq_len].astype(np.int64))
            for i in range(batch_size)
        ]).to(device)
        y = torch.stack([
            torch.from_numpy(data[offset + 1 + i * seq_len : offset + 1 + (i + 1) * seq_len].astype(np.int64))
            for i in range(batch_size)
        ]).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        losses.append(loss.item())

    mean_loss = float(np.mean(losses))
    return mean_loss, math.exp(mean_loss)


@torch.no_grad()
def generate_story(
    model,
    sp: spm.SentencePieceProcessor,
    prompt: str,
    max_new_tokens: int,
    max_seq_len: int,
    temperature: float,
    seed: int,
    device: torch.device,
) -> str:
    torch.manual_seed(seed)
    model.eval()
    ids = sp.encode(prompt, out_type=int)
    x = torch.tensor([ids], dtype=torch.long, device=device)

    for _ in range(max_new_tokens):
        x_cond = x[:, -max_seq_len:]
        logits = model(x_cond)[:, -1, :]
        if temperature <= 0.0:
            next_id = torch.argmax(logits, dim=-1, keepdim=True)
        else:
            probs = F.softmax(logits / temperature, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
        x = torch.cat([x, next_id], dim=1)
        if int(next_id.item()) == sp.eos_id():
            break

    return sp.decode(x[0].tolist())


def main():
    parser = argparse.ArgumentParser(description="Evaluate validation PPL, compression ratio, and story generation.")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to checkpoint (.pt)")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batches", type=int, default=200)
    parser.add_argument("--max-new-tokens", type=int, default=140)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=True)

    vocab_size = ckpt["vocab_size"]
    seq_len = ckpt["seq_len"]
    raw_model = build_model(
        ckpt["model_name"],
        vocab_size=vocab_size,
        max_seq_len=seq_len,
        dim=ckpt["dim"],
        n_layer=ckpt["n_layer"],
        n_head=ckpt["n_head"],
        qk_head_dim=ckpt["qk_head_dim"],
        n_kv_head=ckpt["n_kv_head"],
        degree=ckpt["degree"]
    ).to(device)

    raw_model.load_state_dict(ckpt["model_state"])
    model = torch.compile(raw_model) if (args.compile and device.type == "cuda") else raw_model

    val_path = os.path.join(args.data_dir, "val.bin")
    val_loss, val_ppl = evaluate_full_val(model, val_path, args.batch_size, seq_len, args.eval_batches, device)
    print(f"\n=== Evaluation: {args.ckpt} ===")
    print(f"Validation Loss: {val_loss:.4f} | Validation Perplexity: {val_ppl:.2f}\n")

    spm_path = os.path.join(args.data_dir, f"spm_{vocab_size}.model")
    sp = spm.SentencePieceProcessor(model_file=spm_path)

    print("=== Sample Generations ===")
    for i, prompt in enumerate(DEFAULT_PROMPTS, 1):
        story = generate_story(
            model=raw_model,
            sp=sp,
            prompt=prompt,
            max_new_tokens=args.max_new_tokens,
            max_seq_len=seq_len,
            temperature=args.temperature,
            seed=args.seed + i,
            device=device,
        )
        print(f"\n[Prompt {i}] {prompt}\n[Output]   {story}")


if __name__ == "__main__":
    main()