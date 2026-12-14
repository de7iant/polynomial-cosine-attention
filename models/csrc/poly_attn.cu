#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

__global__ void poly_expand_parallel_kernel(
    const at::Half* __restrict__ x,          // [N, d_qk]
    const uint8_t* __restrict__ exps,        // [D_poly, d_qk]
    const float* __restrict__ coeffs,        // [D_poly] (nullptr for keys -> unscaled)
    float* __restrict__ out,                 // [N, D_total] where D_total = D_poly + 1
    int N,
    int d_qk,
    int D_poly,
    int D_total,
    float tail_val                           // 1.0f for keys, eps for queries
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total_work = N * D_total;
    if (tid >= total_work) return;

    int n = tid / D_total;
    int d = tid % D_total;

    if (d == D_poly) {
        out[tid] = tail_val;
        return;
    }

    const at::Half* x_row = x + static_cast<size_t>(n) * d_qk;
    const uint8_t* e_row = exps + static_cast<size_t>(d) * d_qk;

    float acc = 1.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        if (j < d_qk) {
            uint8_t e = e_row[j];
            if (e > 0) {
                float val = __half2float(x_row[j]);
                #pragma unroll
                for (int p = 0; p < 16; ++p) {
                    if (p < e) acc *= val;
                }
            }
        }
    }

    out[tid] = (coeffs != nullptr) ? (acc * coeffs[d]) : acc;
}

} // namespace

torch::Tensor poly_expand_k_cuda(
    torch::Tensor k,        // [..., d_qk] fp16 contiguous
    torch::Tensor exps,     // [D_poly, d_qk] uint8 contiguous
    int64_t D_total
) {
    int d_qk = k.size(-1);
    int N = k.numel() / d_qk;
    int D_poly = static_cast<int>(D_total) - 1;

    auto out_sizes = k.sizes().vec();
    out_sizes.back() = D_total;
    auto out = torch::empty(out_sizes, k.options().dtype(torch::kFloat32));

    int total_work = N * static_cast<int>(D_total);
    int threads = 256;
    int blocks = (total_work + threads - 1) / threads;

    poly_expand_parallel_kernel<<<blocks, threads>>>(
        k.data_ptr<at::Half>(),
        exps.data_ptr<uint8_t>(),
        nullptr,
        out.data_ptr<float>(),
        N, d_qk, D_poly, static_cast<int>(D_total), 1.0f
    );
    return out;
}

torch::Tensor poly_expand_q_cuda(
    torch::Tensor q,        // [..., d_qk] fp16 contiguous
    torch::Tensor exps,     // [D_poly, d_qk] uint8 contiguous
    torch::Tensor coeffs,   // [D_poly] float32 contiguous
    double eps,
    int64_t D_total
) {
    int d_qk = q.size(-1);
    int N = q.numel() / d_qk;
    int D_poly = static_cast<int>(D_total) - 1;

    auto out_sizes = q.sizes().vec();
    out_sizes.back() = D_total;
    auto out = torch::empty(out_sizes, q.options().dtype(torch::kFloat32));

    int total_work = N * static_cast<int>(D_total);
    int threads = 256;
    int blocks = (total_work + threads - 1) / threads;

    poly_expand_parallel_kernel<<<blocks, threads>>>(
        q.data_ptr<at::Half>(),
        exps.data_ptr<uint8_t>(),
        coeffs.data_ptr<float>(),
        out.data_ptr<float>(),
        N, d_qk, D_poly, static_cast<int>(D_total), static_cast<float>(eps)
    );
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("poly_expand_k", &poly_expand_k_cuda, "Parallel raw monomial expansion for keys");
    m.def("poly_expand_q", &poly_expand_q_cuda, "Parallel multinomial-scaled expansion for queries");
}