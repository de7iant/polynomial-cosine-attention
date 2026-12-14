from .vanilla_transformer import VanillaTransformerLM
from .linear_transformer import LinearTransformerLM


def build_model(
    model_name: str,
    vocab_size: int,
    max_seq_len: int = 512,
    dim: int = 320,
    n_layer: int = 6,
    n_head: int = 5,
    qk_head_dim: int = 8,
    n_kv_head: int = 5,
    degree: int = 8
):
    if model_name == "vanilla":
        return VanillaTransformerLM(
            seq_len=max_seq_len,
            vocab=vocab_size,
            dim=dim,
            n_layer=n_layer,
            n_head=n_head,
        )
    elif model_name == "linear":
        return LinearTransformerLM(
            seq_len=max_seq_len,
            vocab=vocab_size,
            dim=dim,
            n_layer=n_layer,
            n_head=n_head,
            qk_head_dim=qk_head_dim,
            n_kv_head=n_kv_head,
            degree=degree,
        )
    else:
        raise ValueError(f"Unknown model_name: {model_name!r}. Expected 'vanilla' or 'linear'.")