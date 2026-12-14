import itertools
import math
import os
import torch
from torch.utils.cpp_extension import load

_EXT = None
_CACHE = {}


def get_poly_ext():
    global _EXT
    if _EXT is None:
        src_path = os.path.join(os.path.dirname(__file__), "csrc", "poly_attn.cu")
        _EXT = load(
            name="poly_attn_parallel_ext",
            sources=[src_path],
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            verbose=True,
        )
    return _EXT


def get_polynomial_program(d_qk: int, degree: int, device: torch.device):
    key = (d_qk, degree, device)
    if key in _CACHE:
        return _CACHE[key]

    exps = []
    coeffs = []
    fact_p = math.factorial(degree)

    # Enumerate all exponent tuples (e_0, ..., e_{d_qk}) summing to degree, where e_0 is the 1.0 bias power
    for combo in itertools.combinations_with_replacement(range(d_qk + 1), degree):
        counts = [0] * (d_qk + 1)
        for idx in combo:
            counts[idx] += 1
        denom = 1
        for c in counts:
            if c > 1:
                denom *= math.factorial(c)
        coeffs.append(float(fact_p // denom))
        exps.append(counts[1:])  # drop e_0 since 1.0^e_0 == 1

    exps_t = torch.tensor(exps, dtype=torch.uint8, device=device).contiguous()
    coeffs_t = torch.tensor(coeffs, dtype=torch.float32, device=device).contiguous()
    D_total = len(coeffs) + 1

    _CACHE[key] = (exps_t, coeffs_t, D_total)
    return _CACHE[key]