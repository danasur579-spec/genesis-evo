#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

#include "alien_math.cuh"

namespace {

template <typename scalar_t>
struct VecAccType {
    using type = float;
};

template <>
struct VecAccType<double> {
    using type = double;
};

// Scalar-channel vector recurrence forward kernel (modes 0, 2, 3, 4).
template <typename scalar_t, typename acc_t>
__global__ void alien_vec_recurrence_scalar_fwd_kernel(
    const scalar_t* __restrict__ u_ptr,
    const scalar_t* __restrict__ p1_ptr,
    const scalar_t* __restrict__ p2_ptr,
    const acc_t* __restrict__ state_ptr,
    bool has_state,
    scalar_t* __restrict__ y_ptr,
    acc_t* __restrict__ final_state_ptr,
    acc_t* __restrict__ h_cache_ptr,
    acc_t* __restrict__ v_cache_ptr,
    int64_t B,
    int64_t T,
    int64_t D,
    int mode
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = B * D;
    if (idx >= total) {
        return;
    }

    const int64_t b = idx / D;
    const int64_t d = idx % D;
    const int64_t state_h_off = (b * 2 + 0) * D + d;
    const int64_t state_v_off = (b * 2 + 1) * D + d;

    acc_t h = has_state ? state_ptr[state_h_off] : acc_t(0);
    acc_t v = has_state ? state_ptr[state_v_off] : acc_t(0);

    const int64_t b_stride = T * D;
    int64_t off = b * b_stride + d;

    for (int64_t t = 0; t < T; ++t) {
        const acc_t u_val = static_cast<acc_t>(u_ptr[off]);
        const acc_t p1_val = static_cast<acc_t>(p1_ptr[off]);
        const acc_t p2_val = static_cast<acc_t>(p2_ptr[off]);

        acc_t h_next = acc_t(0);
        if (mode == alien_math::VEC_SIGNED_MINGRU) {
            alien_math::signed_mingru_fwd_step(h, u_val, p1_val, h_next);
        } else if (mode == alien_math::VEC_NONLINEAR_COUPLED) {
            alien_math::nonlinear_coupled_fwd_step(h, u_val, p1_val, p2_val, h_next);
        } else if (mode == alien_math::VEC_SECOND_ORDER_OSCILLATOR) {
            acc_t v_next = acc_t(0);
            alien_math::second_order_oscillator_fwd_step(h, v, u_val, p1_val, p2_val, h_next, v_next);
            v = v_next;
            v_cache_ptr[off] = v;
        } else {  // VEC_BOUNDED_RATIONAL
            alien_math::bounded_rational_fwd_step(h, u_val, p1_val, p2_val, h_next);
        }

        h = h_next;
        h_cache_ptr[off] = h;
        y_ptr[off] = static_cast<scalar_t>(h);
        off += D;
    }

    final_state_ptr[state_h_off] = h;
    final_state_ptr[state_v_off] = v;
}

// Pair-channel complex oscillator forward kernel (mode 1).
// Uses pair-thread indexing (1 thread per (2i, 2i+1) pair) so any even D
// executes cleanly with zero warp-shuffle partial-mask hazards.
template <typename scalar_t, typename acc_t>
__global__ void alien_vec_recurrence_complex_fwd_kernel(
    const scalar_t* __restrict__ u_ptr,
    const scalar_t* __restrict__ p1_ptr,
    const scalar_t* __restrict__ p2_ptr,
    const acc_t* __restrict__ state_ptr,
    bool has_state,
    scalar_t* __restrict__ y_ptr,
    acc_t* __restrict__ final_state_ptr,
    acc_t* __restrict__ h_cache_ptr,
    int64_t B,
    int64_t T,
    int64_t D
) {
    const int64_t P = D / 2;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = B * P;
    if (idx >= total) {
        return;
    }

    const int64_t b = idx / P;
    const int64_t pair = idx % P;
    const int64_t d0 = 2 * pair;
    const int64_t d1 = d0 + 1;

    const int64_t state_h0_off = (b * 2 + 0) * D + d0;
    const int64_t state_h1_off = (b * 2 + 0) * D + d1;
    const int64_t state_v0_off = (b * 2 + 1) * D + d0;
    const int64_t state_v1_off = (b * 2 + 1) * D + d1;

    acc_t hr = has_state ? state_ptr[state_h0_off] : acc_t(0);
    acc_t hi = has_state ? state_ptr[state_h1_off] : acc_t(0);
    const acc_t vr = has_state ? state_ptr[state_v0_off] : acc_t(0);
    const acc_t vi = has_state ? state_ptr[state_v1_off] : acc_t(0);

    const int64_t b_stride = T * D;
    int64_t off0 = b * b_stride + d0;

    for (int64_t t = 0; t < T; ++t) {
        const int64_t off1 = off0 + 1;
        const acc_t ur = static_cast<acc_t>(u_ptr[off0]);
        const acc_t ui = static_cast<acc_t>(u_ptr[off1]);
        const acc_t p1_e = static_cast<acc_t>(p1_ptr[off0]);
        const acc_t p2_e = static_cast<acc_t>(p2_ptr[off0]);

        acc_t hr_next = acc_t(0);
        acc_t hi_next = acc_t(0);
        alien_math::complex_oscillator_fwd_step(hr, hi, ur, ui, p1_e, p2_e, hr_next, hi_next);

        hr = hr_next;
        hi = hi_next;
        h_cache_ptr[off0] = hr;
        h_cache_ptr[off1] = hi;
        y_ptr[off0] = static_cast<scalar_t>(hr);
        y_ptr[off1] = static_cast<scalar_t>(hi);
        off0 += D;
    }

    final_state_ptr[state_h0_off] = hr;
    final_state_ptr[state_h1_off] = hi;
    final_state_ptr[state_v0_off] = vr;
    final_state_ptr[state_v1_off] = vi;
}

// Scalar-channel vector recurrence exact analytical backward kernel (modes 0, 2, 3, 4).
template <typename scalar_t, typename acc_t>
__global__ void alien_vec_recurrence_scalar_bwd_kernel(
    const scalar_t* __restrict__ u_ptr,
    const scalar_t* __restrict__ p1_ptr,
    const scalar_t* __restrict__ p2_ptr,
    const acc_t* __restrict__ state_ptr,
    bool has_state,
    const acc_t* __restrict__ h_cache_ptr,
    const acc_t* __restrict__ v_cache_ptr,
    const scalar_t* __restrict__ grad_y_ptr,
    const acc_t* __restrict__ grad_final_state_ptr,
    bool has_grad_final_state,
    scalar_t* __restrict__ grad_u_ptr,
    scalar_t* __restrict__ grad_p1_ptr,
    scalar_t* __restrict__ grad_p2_ptr,
    acc_t* __restrict__ grad_state_ptr,
    int64_t B,
    int64_t T,
    int64_t D,
    int mode
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = B * D;
    if (idx >= total) {
        return;
    }

    const int64_t b = idx / D;
    const int64_t d = idx % D;
    const int64_t state_h_off = (b * 2 + 0) * D + d;
    const int64_t state_v_off = (b * 2 + 1) * D + d;

    const acc_t h_init = has_state ? state_ptr[state_h_off] : acc_t(0);
    const acc_t v_init = has_state ? state_ptr[state_v_off] : acc_t(0);

    acc_t g_h_next = has_grad_final_state ? grad_final_state_ptr[state_h_off] : acc_t(0);
    acc_t g_v_next = has_grad_final_state ? grad_final_state_ptr[state_v_off] : acc_t(0);

    const int64_t b_stride = T * D;
    int64_t off = b * b_stride + (T - 1) * D + d;

    for (int64_t t = T - 1; t >= 0; --t) {
        const acc_t u_val = static_cast<acc_t>(u_ptr[off]);
        const acc_t p1_val = static_cast<acc_t>(p1_ptr[off]);
        const acc_t p2_val = static_cast<acc_t>(p2_ptr[off]);
        const acc_t h_prev = (t > 0) ? h_cache_ptr[off - D] : h_init;
        const acc_t g_h = static_cast<acc_t>(grad_y_ptr[off]) + g_h_next;

        acc_t g_h_prev = acc_t(0);
        acc_t g_u = acc_t(0);
        acc_t g_p1 = acc_t(0);
        acc_t g_p2 = acc_t(0);

        if (mode == alien_math::VEC_SIGNED_MINGRU) {
            alien_math::signed_mingru_bwd_step(h_prev, u_val, p1_val, g_h, g_h_prev, g_u, g_p1);
            g_p2 = acc_t(0);
        } else if (mode == alien_math::VEC_NONLINEAR_COUPLED) {
            const acc_t h_curr = h_cache_ptr[off];
            alien_math::nonlinear_coupled_bwd_step(
                h_prev, u_val, p1_val, p2_val, h_curr, g_h, g_h_prev, g_u, g_p1, g_p2
            );
        } else if (mode == alien_math::VEC_SECOND_ORDER_OSCILLATOR) {
            const acc_t v_prev = (t > 0) ? v_cache_ptr[off - D] : v_init;
            const acc_t v_curr = v_cache_ptr[off];
            acc_t g_v_prev = acc_t(0);
            alien_math::second_order_oscillator_bwd_step(
                h_prev, v_prev, u_val, p1_val, p2_val, v_curr,
                g_h, g_v_next, g_h_prev, g_v_prev, g_u, g_p1, g_p2
            );
            g_v_next = g_v_prev;
        } else {  // VEC_BOUNDED_RATIONAL
            alien_math::bounded_rational_bwd_step(
                h_prev, u_val, p1_val, p2_val, g_h, g_h_prev, g_u, g_p1, g_p2
            );
        }

        grad_u_ptr[off] = static_cast<scalar_t>(g_u);
        grad_p1_ptr[off] = static_cast<scalar_t>(g_p1);
        grad_p2_ptr[off] = static_cast<scalar_t>(g_p2);
        g_h_next = g_h_prev;
        off -= D;
    }

    grad_state_ptr[state_h_off] = g_h_next;
    grad_state_ptr[state_v_off] = g_v_next;
}

// Pair-channel complex oscillator exact analytical backward kernel (mode 1).
template <typename scalar_t, typename acc_t>
__global__ void alien_vec_recurrence_complex_bwd_kernel(
    const scalar_t* __restrict__ u_ptr,
    const scalar_t* __restrict__ p1_ptr,
    const scalar_t* __restrict__ p2_ptr,
    const acc_t* __restrict__ state_ptr,
    bool has_state,
    const acc_t* __restrict__ h_cache_ptr,
    const scalar_t* __restrict__ grad_y_ptr,
    const acc_t* __restrict__ grad_final_state_ptr,
    bool has_grad_final_state,
    scalar_t* __restrict__ grad_u_ptr,
    scalar_t* __restrict__ grad_p1_ptr,
    scalar_t* __restrict__ grad_p2_ptr,
    acc_t* __restrict__ grad_state_ptr,
    int64_t B,
    int64_t T,
    int64_t D
) {
    const int64_t P = D / 2;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = B * P;
    if (idx >= total) {
        return;
    }

    const int64_t b = idx / P;
    const int64_t pair = idx % P;
    const int64_t d0 = 2 * pair;
    const int64_t d1 = d0 + 1;

    const int64_t state_h0_off = (b * 2 + 0) * D + d0;
    const int64_t state_h1_off = (b * 2 + 0) * D + d1;
    const int64_t state_v0_off = (b * 2 + 1) * D + d0;
    const int64_t state_v1_off = (b * 2 + 1) * D + d1;

    const acc_t hr_init = has_state ? state_ptr[state_h0_off] : acc_t(0);
    const acc_t hi_init = has_state ? state_ptr[state_h1_off] : acc_t(0);

    acc_t g_hr_next = has_grad_final_state ? grad_final_state_ptr[state_h0_off] : acc_t(0);
    acc_t g_hi_next = has_grad_final_state ? grad_final_state_ptr[state_h1_off] : acc_t(0);
    const acc_t g_vr_next = has_grad_final_state ? grad_final_state_ptr[state_v0_off] : acc_t(0);
    const acc_t g_vi_next = has_grad_final_state ? grad_final_state_ptr[state_v1_off] : acc_t(0);

    const int64_t b_stride = T * D;
    int64_t off0 = b * b_stride + (T - 1) * D + d0;

    for (int64_t t = T - 1; t >= 0; --t) {
        const int64_t off1 = off0 + 1;
        const acc_t ur = static_cast<acc_t>(u_ptr[off0]);
        const acc_t ui = static_cast<acc_t>(u_ptr[off1]);
        const acc_t p1_e = static_cast<acc_t>(p1_ptr[off0]);
        const acc_t p2_e = static_cast<acc_t>(p2_ptr[off0]);
        const acc_t hr_prev = (t > 0) ? h_cache_ptr[off0 - D] : hr_init;
        const acc_t hi_prev = (t > 0) ? h_cache_ptr[off1 - D] : hi_init;

        const acc_t g_hr = static_cast<acc_t>(grad_y_ptr[off0]) + g_hr_next;
        const acc_t g_hi = static_cast<acc_t>(grad_y_ptr[off1]) + g_hi_next;

        acc_t g_hr_prev = acc_t(0);
        acc_t g_hi_prev = acc_t(0);
        acc_t g_ur = acc_t(0);
        acc_t g_ui = acc_t(0);
        acc_t g_p1_e = acc_t(0);
        acc_t g_p2_e = acc_t(0);

        alien_math::complex_oscillator_bwd_step(
            hr_prev, hi_prev, ur, ui, p1_e, p2_e,
            g_hr, g_hi,
            g_hr_prev, g_hi_prev, g_ur, g_ui, g_p1_e, g_p2_e
        );

        grad_u_ptr[off0] = static_cast<scalar_t>(g_ur);
        grad_u_ptr[off1] = static_cast<scalar_t>(g_ui);
        grad_p1_ptr[off0] = static_cast<scalar_t>(g_p1_e);
        grad_p1_ptr[off1] = static_cast<scalar_t>(0);
        grad_p2_ptr[off0] = static_cast<scalar_t>(g_p2_e);
        grad_p2_ptr[off1] = static_cast<scalar_t>(0);

        g_hr_next = g_hr_prev;
        g_hi_next = g_hi_prev;
        off0 -= D;
    }

    grad_state_ptr[state_h0_off] = g_hr_next;
    grad_state_ptr[state_h1_off] = g_hi_next;
    grad_state_ptr[state_v0_off] = g_vr_next;
    grad_state_ptr[state_v1_off] = g_vi_next;
}

}  // namespace

std::vector<torch::Tensor> vec_recurrence_fwd_cuda(
    torch::Tensor u,
    torch::Tensor p1,
    torch::Tensor p2,
    torch::Tensor state_opt,
    int mode
) {
    TORCH_CHECK(u.is_cuda() && p1.is_cuda() && p2.is_cuda(), "vec_recurrence_fwd_cuda requires CUDA tensors");
    TORCH_CHECK(u.dim() == 3 && p1.dim() == 3 && p2.dim() == 3, "u, p1, p2 must have shape [B, T, D]");
    TORCH_CHECK(u.sizes() == p1.sizes() && u.sizes() == p2.sizes(), "u, p1, p2 must have matching shapes");
    TORCH_CHECK(u.scalar_type() == p1.scalar_type() && u.scalar_type() == p2.scalar_type(),
                "u, p1, p2 must have matching dtypes");
    TORCH_CHECK(mode >= 0 && mode <= 4, "Invalid vec_recurrence mode: ", mode);

    const c10::cuda::CUDAGuard device_guard(u.device());

    u = u.contiguous();
    p1 = p1.contiguous();
    p2 = p2.contiguous();

    const int64_t B = u.size(0);
    const int64_t T = u.size(1);
    const int64_t D = u.size(2);
    if (mode == alien_math::VEC_COMPLEX_OSCILLATOR) {
        TORCH_CHECK(D % 2 == 0, "complex_oscillator requires even D, got ", D);
    }

    const auto acc_dtype = (u.scalar_type() == torch::kFloat64) ? torch::kFloat64 : torch::kFloat32;
    const auto acc_opts = u.options().dtype(acc_dtype);

    const bool has_state = state_opt.defined() && state_opt.numel() > 0;
    torch::Tensor state_acc;
    if (has_state) {
        TORCH_CHECK(state_opt.is_cuda(), "state must be a CUDA tensor");
        TORCH_CHECK(state_opt.dim() == 3 && state_opt.size(0) == B &&
                        state_opt.size(1) == 2 && state_opt.size(2) == D,
                    "state must have shape [B, 2, D]");
        state_acc = state_opt.to(acc_dtype).contiguous();
    }

    auto y = torch::empty_like(u);
    auto final_state = torch::zeros({B, 2, D}, acc_opts);
    auto h_cache = torch::empty({B, T, D}, acc_opts);
    auto v_cache = (mode == alien_math::VEC_SECOND_ORDER_OSCILLATOR)
                       ? torch::empty({B, T, D}, acc_opts)
                       : torch::empty({0}, acc_opts);

    if (B == 0 || D == 0) {
        return {y, final_state, h_cache, v_cache};
    }
    if (T == 0) {
        if (has_state) {
            final_state.copy_(state_acc);
        }
        return {y, final_state, h_cache, v_cache};
    }

    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    constexpr int kThreads = 128;

    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half,
        at::ScalarType::BFloat16,
        u.scalar_type(),
        "vec_recurrence_fwd_cuda",
        [&] {
            using acc_t = typename VecAccType<scalar_t>::type;
            const acc_t* state_ptr = has_state ? state_acc.data_ptr<acc_t>() : nullptr;
            if (mode == alien_math::VEC_COMPLEX_OSCILLATOR) {
                const int64_t total = B * (D / 2);
                const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
                alien_vec_recurrence_complex_fwd_kernel<scalar_t, acc_t><<<blocks, kThreads, 0, stream>>>(
                    u.data_ptr<scalar_t>(),
                    p1.data_ptr<scalar_t>(),
                    p2.data_ptr<scalar_t>(),
                    state_ptr,
                    has_state,
                    y.data_ptr<scalar_t>(),
                    final_state.data_ptr<acc_t>(),
                    h_cache.data_ptr<acc_t>(),
                    B, T, D
                );
            } else {
                const int64_t total = B * D;
                const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
                alien_vec_recurrence_scalar_fwd_kernel<scalar_t, acc_t><<<blocks, kThreads, 0, stream>>>(
                    u.data_ptr<scalar_t>(),
                    p1.data_ptr<scalar_t>(),
                    p2.data_ptr<scalar_t>(),
                    state_ptr,
                    has_state,
                    y.data_ptr<scalar_t>(),
                    final_state.data_ptr<acc_t>(),
                    h_cache.data_ptr<acc_t>(),
                    (mode == alien_math::VEC_SECOND_ORDER_OSCILLATOR) ? v_cache.data_ptr<acc_t>() : nullptr,
                    B, T, D, mode
                );
            }
        }
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return {y, final_state, h_cache, v_cache};
}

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
) {
    TORCH_CHECK(u.is_cuda() && p1.is_cuda() && p2.is_cuda() && grad_y.is_cuda(),
                "vec_recurrence_bwd_cuda requires CUDA tensors");
    TORCH_CHECK(mode >= 0 && mode <= 4, "Invalid vec_recurrence mode: ", mode);

    const c10::cuda::CUDAGuard device_guard(u.device());

    u = u.contiguous();
    p1 = p1.contiguous();
    p2 = p2.contiguous();
    grad_y = grad_y.to(u.scalar_type()).contiguous();

    const int64_t B = u.size(0);
    const int64_t T = u.size(1);
    const int64_t D = u.size(2);
    if (mode == alien_math::VEC_COMPLEX_OSCILLATOR) {
        TORCH_CHECK(D % 2 == 0, "complex_oscillator requires even D, got ", D);
    }

    const auto acc_dtype = (u.scalar_type() == torch::kFloat64) ? torch::kFloat64 : torch::kFloat32;
    const auto acc_opts = u.options().dtype(acc_dtype);

    h_cache = h_cache.to(acc_dtype).contiguous();
    if (mode == alien_math::VEC_SECOND_ORDER_OSCILLATOR) {
        v_cache = v_cache.to(acc_dtype).contiguous();
    }

    const bool has_state = state_opt.defined() && state_opt.numel() > 0;
    torch::Tensor state_acc;
    if (has_state) {
        state_acc = state_opt.to(acc_dtype).contiguous();
    }

    const bool has_grad_final = grad_final_state_opt.defined() && grad_final_state_opt.numel() > 0;
    torch::Tensor grad_final_acc;
    if (has_grad_final) {
        grad_final_acc = grad_final_state_opt.to(acc_dtype).contiguous();
    }

    auto grad_u = torch::empty_like(u);
    auto grad_p1 = torch::empty_like(p1);
    auto grad_p2 = torch::empty_like(p2);
    auto grad_state = torch::zeros({B, 2, D}, acc_opts);

    if (B == 0 || D == 0) {
        return {grad_u, grad_p1, grad_p2, grad_state};
    }
    if (T == 0) {
        if (has_grad_final) {
            grad_state.copy_(grad_final_acc);
        }
        return {grad_u, grad_p1, grad_p2, grad_state};
    }

    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    constexpr int kThreads = 128;

    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half,
        at::ScalarType::BFloat16,
        u.scalar_type(),
        "vec_recurrence_bwd_cuda",
        [&] {
            using acc_t = typename VecAccType<scalar_t>::type;
            const acc_t* state_ptr = has_state ? state_acc.data_ptr<acc_t>() : nullptr;
            const acc_t* grad_final_ptr = has_grad_final ? grad_final_acc.data_ptr<acc_t>() : nullptr;
            if (mode == alien_math::VEC_COMPLEX_OSCILLATOR) {
                const int64_t total = B * (D / 2);
                const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
                alien_vec_recurrence_complex_bwd_kernel<scalar_t, acc_t><<<blocks, kThreads, 0, stream>>>(
                    u.data_ptr<scalar_t>(),
                    p1.data_ptr<scalar_t>(),
                    p2.data_ptr<scalar_t>(),
                    state_ptr,
                    has_state,
                    h_cache.data_ptr<acc_t>(),
                    grad_y.data_ptr<scalar_t>(),
                    grad_final_ptr,
                    has_grad_final,
                    grad_u.data_ptr<scalar_t>(),
                    grad_p1.data_ptr<scalar_t>(),
                    grad_p2.data_ptr<scalar_t>(),
                    grad_state.data_ptr<acc_t>(),
                    B, T, D
                );
            } else {
                const int64_t total = B * D;
                const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
                alien_vec_recurrence_scalar_bwd_kernel<scalar_t, acc_t><<<blocks, kThreads, 0, stream>>>(
                    u.data_ptr<scalar_t>(),
                    p1.data_ptr<scalar_t>(),
                    p2.data_ptr<scalar_t>(),
                    state_ptr,
                    has_state,
                    h_cache.data_ptr<acc_t>(),
                    (mode == alien_math::VEC_SECOND_ORDER_OSCILLATOR) ? v_cache.data_ptr<acc_t>() : nullptr,
                    grad_y.data_ptr<scalar_t>(),
                    grad_final_ptr,
                    has_grad_final,
                    grad_u.data_ptr<scalar_t>(),
                    grad_p1.data_ptr<scalar_t>(),
                    grad_p2.data_ptr<scalar_t>(),
                    grad_state.data_ptr<acc_t>(),
                    B, T, D, mode
                );
            }
        }
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return {grad_u, grad_p1, grad_p2, grad_state};
}

#ifdef ALIEN_STANDALONE_VEC_EXT
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("vec_recurrence_fwd", &vec_recurrence_fwd_cuda, "Alien vector recurrence forward (CUDA)");
    m.def("vec_recurrence_bwd", &vec_recurrence_bwd_cuda, "Alien vector recurrence backward (CUDA)");
}
#endif
