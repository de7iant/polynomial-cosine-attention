import argparse
import os
import tempfile
import numpy as np
import sentencepiece as spm
from datasets import load_dataset


def encode_split(dataset_split, sp: spm.SentencePieceProcessor, out_path: str) -> int:
    eos_id = sp.eos_id()
    chunks = []
    for example in dataset_split:
        ids = sp.encode(example["text"], out_type=int)
        ids.append(eos_id)
        chunks.append(np.asarray(ids, dtype=np.uint16))
    arr = np.concatenate(chunks)
    arr.tofile(out_path)
    return int(arr.size)


def main():
    parser = argparse.ArgumentParser(description="Prepare TinyStories SentencePiece tokenizer & binary shards.")
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--out-dir", type=str, default="data")
    parser.add_argument("--spm-sample-stories", type=int, default=100_000)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    print("Loading roneneldan/TinyStories...")
    ds = load_dataset("roneneldan/TinyStories")

    spm_prefix = os.path.join(args.out_dir, f"spm_{args.vocab_size}")
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as tmp:
        tmp_path = tmp.name
        sample_count = min(args.spm_sample_stories, len(ds["train"]))
        for i in range(sample_count):
            tmp.write(ds["train"][i]["text"].replace("\n", " ") + "\n")

    try:
        print(f"Training SentencePiece BPE (vocab_size={args.vocab_size})...")
        spm.SentencePieceTrainer.train(
            input=tmp_path,
            model_prefix=spm_prefix,
            vocab_size=args.vocab_size,
            model_type="bpe",
            character_coverage=1.0,
            pad_id=0,
            unk_id=1,
            bos_id=2,
            eos_id=3,
        )
    finally:
        os.remove(tmp_path)

    sp = spm.SentencePieceProcessor(model_file=f"{spm_prefix}.model")
    train_tokens = encode_split(ds["train"], sp, os.path.join(args.out_dir, "train.bin"))
    val_tokens = encode_split(ds["validation"], sp, os.path.join(args.out_dir, "val.bin"))
    print(f"Saved {train_tokens:,} train tokens and {val_tokens:,} val tokens to {args.out_dir}/")


if __name__ == "__main__":
    main()