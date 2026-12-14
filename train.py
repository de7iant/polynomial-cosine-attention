import argparse
import math
import os
import time
import numpy as np
import torch
import torch.nn.functional as F

from models import build_model


_MEMMAP_CACHE: dict[str, np.memmap] = {}

def get_memmap(data_path: str) -> np.memmap:
    if data_path not in _MEMMAP_CACHE:
        _MEMMAP_CACHE[data_path] = np.memmap(data_path, dtype=np.uint16, mode="r")
    return _MEMMAP_CACHE[data_path]

def get_batch(data: np.memmap, batch_size: int, seq_len: int, device: torch.device):
    ix = torch.randint(len(data) - seq_len - 1, (batch_size,)).tolist()
    x = torch.stack([torch.from_numpy(data[i : i + seq_len].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + seq_len].astype(np.int64)) for i in ix])
    if device.type == "cuda":
        x = x.pin_memory()
        y = y.pin_memory()
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True)


@torch.no_grad()
def estimate_val_loss(model, val_data: np.memmap, batch_size: int, seq_len: int, eval_batches: int, device: torch.device):
    model.eval()
    stride = batch_size * seq_len
    n_batches = min(eval_batches, (len(val_data) - 1) // stride)
    losses = []
    for b in range(n_batches):
        offset = b * stride
        x = torch.stack([
            torch.from_numpy(val_data[offset + i * seq_len : offset + (i + 1) * seq_len].astype(np.int64))
            for i in range(batch_size)
        ]).to(device)
        y = torch.stack([
            torch.from_numpy(val_data[offset + 1 + i * seq_len : offset + 1 + (i + 1) * seq_len].astype(np.int64))
            for i in range(batch_size)
        ]).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        losses.append(loss.item())
    model.train()
    mean_loss = float(np.mean(losses))
    return mean_loss, math.exp(mean_loss)


def get_lr(step: int, warmup_steps: int, max_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(warmup_steps, 1)
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / max(max_steps - warmup_steps, 1)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def main():
    parser = argparse.ArgumentParser(description="Train FP16 baseline or Analytic Companding QAT on TinyStories.")
    parser.add_argument("--model", type=str, default="vanilla", choices=["vanilla", "linear"])
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--mode", type=str, default="fp16", choices=["fp16"])
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--dim", type=int, default=320)
    parser.add_argument("--n_layer", type=int, default=6)
    parser.add_argument("--n-head", type=int, default=5)
    parser.add_argument("--qk-head-dim", type=int, default=8)
    parser.add_argument("--n-kv-head", type=int, default=5)
    parser.add_argument("--degree", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=6000)
    parser.add_argument("--warmup-steps", type=int, default=300)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--eval-interval", type=int, default=500)
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints")
    parser.add_argument("--fp16-ckpt", type=str, default=None, help="Starting FP16 checkpoint for --mode qat")
    parser.add_argument("--target-val-loss", type=float, default=None, help="Stop QAT once val_loss <= target")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.ckpt_dir, exist_ok=True)
    train_path = os.path.join(args.data_dir, "train.bin")
    val_path = os.path.join(args.data_dir, "val.bin")

    raw_model = build_model(
        args.model,
        vocab_size=args.vocab_size,
        max_seq_len=args.seq_len,
        dim=args.dim,
        n_layer=args.n_layer,
        n_head=args.n_head,
        qk_head_dim=args.qk_head_dim,
        n_kv_head=args.n_kv_head,
        degree=args.degree
    ).to(device)
    out_name = f"{args.model}_{args.n_kv_head}_{args.degree}_fp16.pt"

    model = torch.compile(raw_model) if (args.compile and device.type == "cuda") else raw_model

    unique_params = len({p.data_ptr(): p for p in raw_model.parameters()})
    total_params = sum(p.numel() for p in {p.data_ptr(): p for p in raw_model.parameters()}.values())
    print(f"[{args.model} | {args.mode}] Unique parameters: {total_params:,} ({unique_params} tensors)")

    optimizer = torch.optim.AdamW(raw_model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    t0 = time.time()

    train_data = get_memmap(train_path)
    val_data = get_memmap(val_path)
    for step in range(1, args.max_steps + 1):
        lr = get_lr(step, args.warmup_steps, args.max_steps, args.lr, args.lr * 0.1)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            x, y = get_batch(train_data, args.batch_size, args.seq_len, device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                logits = model(x)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1)) / args.grad_accum
            scaler.scale(loss).backward()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        if step % args.eval_interval == 0 or step == args.max_steps:
            val_loss, val_ppl = estimate_val_loss(model, val_data, args.batch_size, args.seq_len, 200, device)
            elapsed = time.time() - t0
            if args.target_val_loss is not None and val_loss <= args.target_val_loss:
                print(f"Reached target val_loss <= {args.target_val_loss:.4f} at step {step} ({elapsed:.1f}s)")
                break
            print(f"Step {step:5d}/{args.max_steps} | lr={lr:.2e} | val_loss={val_loss:.4f} | val_ppl={val_ppl:.2f} | {elapsed:.1f}s")

    save_path = os.path.join(args.ckpt_dir, out_name)
    torch.save(
        {
            "model_name": args.model,
            "mode": args.mode,
            "vocab_size": args.vocab_size,
            "seq_len": args.seq_len,
            "dim": args.dim,
            "n_layer": args.n_layer,
            "n_head": args.n_head,
            "qk_head_dim": args.qk_head_dim,
            "n_kv_head": args.n_kv_head,
            "degree": args.degree,
            "model_state": raw_model.state_dict(),
        },
        save_path,
    )
    print(f"Saved checkpoint -> {save_path}")


if __name__ == "__main__":
    main()