#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <vector>

#include "alien_math.cuh"

// External CUDA entry points implemented in sibling translation units.
std::vector<torch::Tensor> vec_recurrence_fwd_cuda(
    torch::Tensor u,
    torch::Tensor p1,
    torch::Tensor p2,
    torch::Tensor state_opt,
    int mode
);

std::vector<torch::Tensor> vec_recurrence_bwd_cuda(
    torch::Tensor u,
    torch::Tensor p1,
    torch::Tensor p2,
    torch::Tensor state_opt,
    torch::Tensor h_cache,
    torch::Tensor v_cache,
    torch::Tensor grad_y,
    torch::Tensor grad_final_state_opt,
    int mode
);

std::vector<torch::Tensor> matrix_memory_fwd_cuda(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor lam,
    torch::Tensor beta,
    torch::Tensor aux,
    torch::Tensor state_opt,
    int mode,
    bool save_ckpts,
    int chunk_size
);

std::vector<torch::Tensor> matrix_memory_bwd_cuda(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor lam,
    torch::Tensor beta,
    torch::Tensor aux,
    torch::Tensor ckpts,
    torch::Tensor grad_y,
    torch::Tensor grad_final_S_opt,
    int mode,
    int chunk_size
);

namespace {

template <typename scalar_t>
struct FusedAccType {
    using type = float;
};

template <>
struct FusedAccType<double> {
    using type = double;
};

__device__ __forceinline__ void alien_atomic_add(float* address, float val) {
    atomicAdd(address, val);
}

__device__ __forceinline__ void alien_atomic_add(double* address, double val) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 600
    atomicAdd(address, val);
#else
    unsigned long long int* address_as_ull = reinterpret_cast<unsigned long long int*>(address);
    unsigned long long int old = *address_as_ull;
    unsigned long long int assumed;
    do {
        assumed = old;
        old = atomicCAS(
            address_as_ull,
            assumed,
            __double_as_longlong(val + __longlong_as_double(assumed))
        );
    } while (assumed != old);
#endif
}

template <typename acc_t>
__device__ __forceinline__ acc_t block_reduce_sum(acc_t val, acc_t* s_red) {
    const int tid = static_cast<int>(threadIdx.x);
    s_red[tid] = val;
    __syncthreads();
    for (int offset = static_cast<int>(blockDim.x) / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            s_red[tid] += s_red[tid + offset];
        }
        __syncthreads();
    }
    const acc_t total = s_red[0];
    __syncthreads();
    return total;
}

template <typename scalar_t, typename acc_t>
__global__ void rms_norm_silu_fwd_kernel(
    const scalar_t* __restrict__ x_ptr,
    const scalar_t* __restrict__ weight_ptr,
    bool has_weight,
    scalar_t* __restrict__ y_ptr,
    int64_t N,
    int64_t D,
    acc_t eps
) {
    extern __shared__ double smem_raw[];
    acc_t* s_red = reinterpret_cast<acc_t*>(smem_raw);
    const int tid = static_cast<int>(threadIdx.x);
    const int nthreads = static_cast<int>(blockDim.x);

    for (int64_t row = static_cast<int64_t>(blockIdx.x); row < N; row += static_cast<int64_t>(gridDim.x)) {
        const scalar_t* x_row = x_ptr + row * D;
        scalar_t* y_row = y_ptr + row * D;

        acc_t sum_sq = acc_t(0);
        for (int64_t j = tid; j < D; j += nthreads) {
            const acc_t x_val = static_cast<acc_t>(x_row[j]);
            sum_sq += x_val * x_val;
        }
        const acc_t total_sq = block_reduce_sum(sum_sq, s_red);
        const acc_t inv_rms = alien_math::alien_rsqrt(total_sq / static_cast<acc_t>(D) + eps);

        for (int64_t j = tid; j < D; j += nthreads) {
            const acc_t u = static_cast<acc_t>(x_row[j]) * inv_rms;
            const acc_t z = has_weight ? (u * static_cast<acc_t>(weight_ptr[j])) : u;
            const acc_t s = alien_math::alien_sigmoid(z);
            y_row[j] = static_cast<scalar_t>(z * s);
        }
    }
}

template <typename scalar_t, typename acc_t>
__global__ void rms_norm_silu_bwd_kernel(
    const scalar_t* __restrict__ x_ptr,
    const scalar_t* __restrict__ weight_ptr,
    bool has_weight,
    const scalar_t* __restrict__ grad_y_ptr,
    scalar_t* __restrict__ grad_x_ptr,
    acc_t* __restrict__ grad_weight_acc_ptr,
    int64_t N,
    int64_t D,
    acc_t eps
) {
    extern __shared__ double smem_raw[];
    acc_t* s_red = reinterpret_cast<acc_t*>(smem_raw);
    const int tid = static_cast<int>(threadIdx.x);
    const int nthreads = static_cast<int>(blockDim.x);

    for (int64_t row = static_cast<int64_t>(blockIdx.x); row < N; row += static_cast<int64_t>(gridDim.x)) {
        const scalar_t* x_row = x_ptr + row * D;
        const scalar_t* gy_row = grad_y_ptr + row * D;
        scalar_t* gx_row = grad_x_ptr + row * D;

        acc_t sum_sq = acc_t(0);
        for (int64_t j = tid; j < D; j += nthreads) {
            const acc_t x_val = static_cast<acc_t>(x_row[j]);
            sum_sq += x_val * x_val;
        }
        const acc_t total_sq = block_reduce_sum(sum_sq, s_red);
        const acc_t inv_rms = alien_math::alien_rsqrt(total_sq / static_cast<acc_t>(D) + eps);

        acc_t dot_gu_u = acc_t(0);
        for (int64_t j = tid; j < D; j += nthreads) {
            const acc_t u = static_cast<acc_t>(x_row[j]) * inv_rms;
            const acc_t w = has_weight ? static_cast<acc_t>(weight_ptr[j]) : acc_t(1);
            const acc_t z = u * w;
            const acc_t s = alien_math::alien_sigmoid(z);
            const acc_t dsilu = s * (acc_t(1) + z * (acc_t(1) - s));
            const acc_t g_z = static_cast<acc_t>(gy_row[j]) * dsilu;
            if (has_weight && grad_weight_acc_ptr != nullptr) {
                alien_atomic_add(&grad_weight_acc_ptr[j], g_z * u);
            }
            const acc_t g_u = g_z * w;
            dot_gu_u += g_u * u;
        }
        const acc_t total_dot = block_reduce_sum(dot_gu_u, s_red);
        const acc_t mean_dot = total_dot / static_cast<acc_t>(D);

        for (int64_t j = tid; j < D; j += nthreads) {
            const acc_t u = static_cast<acc_t>(x_row[j]) * inv_rms;
            const acc_t w = has_weight ? static_cast<acc_t>(weight_ptr[j]) : acc_t(1);
            const acc_t z = u * w;
            const acc_t s = alien_math::alien_sigmoid(z);
            const acc_t dsilu = s * (acc_t(1) + z * (acc_t(1) - s));
            const acc_t g_u = static_cast<acc_t>(gy_row[j]) * dsilu * w;
            gx_row[j] = static_cast<scalar_t>(inv_rms * (g_u - u * mean_dot));
        }
    }
}

int select_pow2_threads(int64_t D) {
    if (D <= 32) return 32;
    if (D <= 64) return 64;
    if (D <= 128) return 128;
    return 256;
}

}  // namespace

torch::Tensor rms_norm_silu_fwd_cuda(
    torch::Tensor x,
    torch::Tensor weight_opt,
    double eps
) {
    TORCH_CHECK(x.is_cuda(), "rms_norm_silu_fwd_cuda requires a CUDA tensor");
    TORCH_CHECK(x.dim() >= 1, "x must have at least 1 dimension");

    const c10::cuda::CUDAGuard device_guard(x.device());
    x = x.contiguous();

    const int64_t D = x.size(-1);
    const int64_t N = (D > 0) ? (x.numel() / D) : 0;

    const bool has_weight = weight_opt.defined() && weight_opt.numel() > 0;
    torch::Tensor weight_c;
    if (has_weight) {
        TORCH_CHECK(weight_opt.is_cuda(), "weight must be a CUDA tensor");
        TORCH_CHECK(weight_opt.dim() == 1 && weight_opt.size(0) == D, "weight must have shape [D]");
        weight_c = weight_opt.to(x.scalar_type()).contiguous();
    }

    auto y = torch::empty_like(x);
    if (N == 0 || D == 0) {
        return y;
    }

    const int threads = select_pow2_threads(D);
    const int blocks = static_cast<int>(std::min<int64_t>(N, 65535));
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half,
        at::ScalarType::BFloat16,
        x.scalar_type(),
        "rms_norm_silu_fwd_cuda",
        [&] {
            using acc_t = typename FusedAccType<scalar_t>::type;
            const size_t smem_bytes = static_cast<size_t>(threads) * sizeof(acc_t);
            rms_norm_silu_fwd_kernel<scalar_t, acc_t><<<blocks, threads, smem_bytes, stream>>>(
                x.data_ptr<scalar_t>(),
                has_weight ? weight_c.data_ptr<scalar_t>() : nullptr,
                has_weight,
                y.data_ptr<scalar_t>(),
                N, D, static_cast<acc_t>(eps)
            );
        }
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return y;
}

std::vector<torch::Tensor> rms_norm_silu_bwd_cuda(
    torch::Tensor x,
    torch::Tensor weight_opt,
    torch::Tensor grad_y,
    double eps
) {
    TORCH_CHECK(x.is_cuda() && grad_y.is_cuda(), "rms_norm_silu_bwd_cuda requires CUDA tensors");
    TORCH_CHECK(x.dim() >= 1, "x must have at least 1 dimension");
    TORCH_CHECK(x.sizes() == grad_y.sizes(), "x and grad_y must have matching shapes");

    const c10::cuda::CUDAGuard device_guard(x.device());
    x = x.contiguous();
    grad_y = grad_y.to(x.scalar_type()).contiguous();

    const int64_t D = x.size(-1);
    const int64_t N = (D > 0) ? (x.numel() / D) : 0;

    const auto acc_dtype = (x.scalar_type() == torch::kFloat64) ? torch::kFloat64 : torch::kFloat32;
    const auto acc_opts = x.options().dtype(acc_dtype);

    const bool has_weight = weight_opt.defined() && weight_opt.numel() > 0;
    torch::Tensor weight_c;
    torch::Tensor grad_weight_acc;
    if (has_weight) {
        TORCH_CHECK(weight_opt.is_cuda(), "weight must be a CUDA tensor");
        TORCH_CHECK(weight_opt.dim() == 1 && weight_opt.size(0) == D, "weight must have shape [D]");
        weight_c = weight_opt.to(x.scalar_type()).contiguous();
        grad_weight_acc = torch::zeros({D}, acc_opts);
    } else {
        grad_weight_acc = torch::empty({0}, acc_opts);
    }

    auto grad_x = torch::empty_like(x);
    if (N == 0 || D == 0) {
        auto grad_w = has_weight ? grad_weight_acc.to(weight_opt.scalar_type()) : grad_weight_acc;
        return {grad_x, grad_w};
    }

    const int threads = select_pow2_threads(D);
    const int blocks = static_cast<int>(std::min<int64_t>(N, 65535));
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half,
        at::ScalarType::BFloat16,
        x.scalar_type(),
        "rms_norm_silu_bwd_cuda",
        [&] {
            using acc_t = typename FusedAccType<scalar_t>::type;
            const size_t smem_bytes = static_cast<size_t>(threads) * sizeof(acc_t);
            rms_norm_silu_bwd_kernel<scalar_t, acc_t><<<blocks, threads, smem_bytes, stream>>>(
                x.data_ptr<scalar_t>(),
                has_weight ? weight_c.data_ptr<scalar_t>() : nullptr,
                has_weight,
                grad_y.data_ptr<scalar_t>(),
                grad_x.data_ptr<scalar_t>(),
                has_weight ? grad_weight_acc.data_ptr<acc_t>() : nullptr,
                N, D, static_cast<acc_t>(eps)
            );
        }
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    auto grad_w = has_weight ? grad_weight_acc.to(weight_opt.scalar_type()) : grad_weight_acc;
    return {grad_x, grad_w};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("vec_recurrence_fwd", &vec_recurrence_fwd_cuda, "Alien vector recurrence forward (CUDA)");
    m.def("vec_recurrence_bwd", &vec_recurrence_bwd_cuda, "Alien vector recurrence backward (CUDA)");
    m.def("matrix_memory_fwd", &matrix_memory_fwd_cuda, "Alien matrix memory forward (CUDA)");
    m.def("matrix_memory_bwd", &matrix_memory_bwd_cuda, "Alien matrix memory backward (CUDA)");
    m.def("rms_norm_silu_fwd", &rms_norm_silu_fwd_cuda, "Fused RMSNorm + SiLU forward (CUDA)");
    m.def("rms_norm_silu_bwd", &rms_norm_silu_bwd_cuda, "Fused RMSNorm + SiLU backward (CUDA)");
}
