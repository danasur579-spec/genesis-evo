#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <vector>

#include "alien_math.cuh"

namespace {

template <typename scalar_t>
struct MatAccType {
    using type = float;
};

template <>
struct MatAccType<double> {
    using type = double;
};

constexpr int kDefaultChunkSize = 16;

// Forward kernel: 1 block per (b, h). State S lives in __shared__ memory with
// padded row stride (d_h + 1) to eliminate 32-bank conflicts on T4 (sm_75).
// Expects unit-normalized q, k and defensively bounded lam, beta.
template <typename scalar_t, typename acc_t>
__global__ void alien_matrix_memory_fwd_kernel(
    const scalar_t* __restrict__ q_ptr,
    const scalar_t* __restrict__ k_ptr,
    const scalar_t* __restrict__ v_ptr,
    const scalar_t* __restrict__ lam_ptr,
    const scalar_t* __restrict__ beta_ptr,
    const scalar_t* __restrict__ aux_ptr,
    const acc_t* __restrict__ state_ptr,
    bool has_state,
    scalar_t* __restrict__ y_ptr,
    acc_t* __restrict__ final_S_ptr,
    acc_t* __restrict__ ckpt_ptr,
    bool save_ckpts,
    int chunk_size,
    int num_chunks,
    int64_t B,
    int64_t T,
    int64_t H,
    int d_h,
    int mode
) {
    (void)B;
    const int64_t h = static_cast<int64_t>(blockIdx.x);
    const int64_t b = static_cast<int64_t>(blockIdx.y);
    const int64_t bh = b * H + h;
    const int tid = static_cast<int>(threadIdx.x);
    const int nthreads = static_cast<int>(blockDim.x);
    const int stride = d_h + 1;
    const int dd = d_h * d_h;

    extern __shared__ double smem_raw[];
    acc_t* smem = reinterpret_cast<acc_t*>(smem_raw);
    acc_t* S = smem;
    acc_t* q_buf = S + d_h * stride;
    acc_t* k_buf = q_buf + d_h;
    acc_t* v_buf = k_buf + d_h;
    acc_t* aux_buf = v_buf + d_h;
    acc_t* vec_delta = aux_buf + d_h;
    acc_t* vec_decay = vec_delta + d_h;

    // Load initial state S into shared memory.
    for (int idx = tid; idx < dd; idx += nthreads) {
        const int i = idx / d_h;
        const int j = idx % d_h;
        S[i * stride + j] = has_state ? state_ptr[bh * dd + idx] : acc_t(0);
    }
    __syncthreads();

    for (int64_t t = 0; t < T; ++t) {
        if (save_ckpts && (t % chunk_size == 0)) {
            const int64_t c_idx = t / chunk_size;
            acc_t* ckpt_dst = ckpt_ptr + ((bh * num_chunks + c_idx) * dd);
            for (int idx = tid; idx < dd; idx += nthreads) {
                const int i = idx / d_h;
                const int j = idx % d_h;
                ckpt_dst[idx] = S[i * stride + j];
            }
        }

        const int64_t base_sc = (b * T + t) * H + h;
        const int64_t base_vec = base_sc * d_h;
        const acc_t lam = static_cast<acc_t>(lam_ptr[base_sc]);
        const acc_t beta = static_cast<acc_t>(beta_ptr[base_sc]);

        for (int i = tid; i < d_h; i += nthreads) {
            q_buf[i] = static_cast<acc_t>(q_ptr[base_vec + i]);
            k_buf[i] = static_cast<acc_t>(k_ptr[base_vec + i]);
            v_buf[i] = static_cast<acc_t>(v_ptr[base_vec + i]);
            aux_buf[i] = static_cast<acc_t>(aux_ptr[base_vec + i]);
        }
        __syncthreads();

        if (mode == alien_math::MAT_ROTATIONAL_DELTA) {
            for (int m = tid; m < d_h / 2; m += nthreads) {
                const int i0 = 2 * m;
                const int i1 = i0 + 1;
                acc_t kr0, kr1, qr0, qr1;
                alien_math::rot2d_apply_pair(k_buf[i0], k_buf[i1], aux_buf[i0], kr0, kr1);
                alien_math::rot2d_apply_pair(q_buf[i0], q_buf[i1], aux_buf[i0], qr0, qr1);
                k_buf[i0] = kr0;
                k_buf[i1] = kr1;
                q_buf[i0] = qr0;
                q_buf[i1] = qr1;
            }
            __syncthreads();
        }

        for (int i = tid; i < d_h; i += nthreads) {
            if (mode == alien_math::MAT_GATED_OUTER_FORGET) {
                const acc_t s_a = alien_math::alien_sigmoid(aux_buf[i]);
                const acc_t g_row = acc_t(0.05) + acc_t(0.945) * s_a;
                vec_decay[i] = lam * g_row;
                vec_delta[i] = beta * v_buf[i];
            } else {
                acc_t sk = acc_t(0);
                const acc_t* row = S + i * stride;
                for (int j = 0; j < d_h; ++j) {
                    sk += row[j] * k_buf[j];
                }
                vec_decay[i] = lam;
                if (mode == alien_math::MAT_HOUSEHOLDER_DELTA ||
                    mode == alien_math::MAT_ROTATIONAL_DELTA) {
                    vec_delta[i] = beta * (v_buf[i] - lam * sk);
                } else if (mode == alien_math::MAT_NONLINEAR_DELTA_TANH) {
                    vec_delta[i] = beta * (v_buf[i] - alien_math::alien_tanh(sk));
                } else {  // MAT_OJA_HEBBIAN
                    const acc_t tk = alien_math::alien_tanh(sk);
                    const acc_t alpha = acc_t(0.5) * alien_math::alien_sigmoid(aux_buf[i]);
                    vec_delta[i] = beta * (v_buf[i] - alpha * (tk * v_buf[i]));
                }
            }
        }
        __syncthreads();

        // Update state S in-place in shared memory.
        for (int idx = tid; idx < dd; idx += nthreads) {
            const int i = idx / d_h;
            const int j = idx % d_h;
            S[i * stride + j] = vec_decay[i] * S[i * stride + j] + vec_delta[i] * k_buf[j];
        }
        __syncthreads();

        // Read output y = S_new @ q_eff.
        for (int i = tid; i < d_h; i += nthreads) {
            acc_t acc = acc_t(0);
            const acc_t* row = S + i * stride;
            for (int j = 0; j < d_h; ++j) {
                acc += row[j] * q_buf[j];
            }
            y_ptr[base_vec + i] = static_cast<scalar_t>(acc);
        }
        __syncthreads();
    }

    // Write final state S back to global memory.
    for (int idx = tid; idx < dd; idx += nthreads) {
        const int i = idx / d_h;
        const int j = idx % d_h;
        final_S_ptr[bh * dd + idx] = S[i * stride + j];
    }
}

// Analytical backward kernel with chunk checkpointing (C=16).
// 1 block per (b, h). Holds S and G in __shared__ with padded stride (d_h + 1).
template <typename scalar_t, typename acc_t>
__global__ void alien_matrix_memory_bwd_kernel(
    const scalar_t* __restrict__ q_ptr,
    const scalar_t* __restrict__ k_ptr,
    const scalar_t* __restrict__ v_ptr,
    const scalar_t* __restrict__ lam_ptr,
    const scalar_t* __restrict__ beta_ptr,
    const scalar_t* __restrict__ aux_ptr,
    const acc_t* __restrict__ ckpt_ptr,
    acc_t* __restrict__ ws_ptr,
    const scalar_t* __restrict__ grad_y_ptr,
    const acc_t* __restrict__ grad_final_S_ptr,
    bool has_grad_final_S,
    scalar_t* __restrict__ grad_q_ptr,
    scalar_t* __restrict__ grad_k_ptr,
    scalar_t* __restrict__ grad_v_ptr,
    scalar_t* __restrict__ grad_lam_ptr,
    scalar_t* __restrict__ grad_beta_ptr,
    scalar_t* __restrict__ grad_aux_ptr,
    acc_t* __restrict__ grad_state_ptr,
    int chunk_size,
    int ws_stride,
    int num_chunks,
    int64_t B,
    int64_t T,
    int64_t H,
    int d_h,
    int mode
) {
    (void)B;
    const int64_t h = static_cast<int64_t>(blockIdx.x);
    const int64_t b = static_cast<int64_t>(blockIdx.y);
    const int64_t bh = b * H + h;
    const int tid = static_cast<int>(threadIdx.x);
    const int nthreads = static_cast<int>(blockDim.x);
    const int stride = d_h + 1;
    const int dd = d_h * d_h;

    extern __shared__ double smem_raw[];
    acc_t* smem = reinterpret_cast<acc_t*>(smem_raw);
    acc_t* S = smem;
    acc_t* G = S + d_h * stride;
    acc_t* q_buf = G + d_h * stride;
    acc_t* k_buf = q_buf + d_h;
    acc_t* v_buf = k_buf + d_h;
    acc_t* aux_buf = v_buf + d_h;
    acc_t* gy_buf = aux_buf + d_h;
    acc_t* vec_delta = gy_buf + d_h;
    acc_t* vec_decay = vec_delta + d_h;
    acc_t* vec_gz = vec_decay + d_h;
    acc_t* vec_rowdot = vec_gz + d_h;
    acc_t* vec_beta_part = vec_rowdot + d_h;
    acc_t* vec_gq = vec_beta_part + d_h;
    acc_t* vec_gk = vec_gq + d_h;

    // Initialize upstream state gradient G from grad_final_S.
    for (int idx = tid; idx < dd; idx += nthreads) {
        const int i = idx / d_h;
        const int j = idx % d_h;
        G[i * stride + j] = has_grad_final_S ? grad_final_S_ptr[bh * dd + idx] : acc_t(0);
    }
    __syncthreads();

    for (int chunk = num_chunks - 1; chunk >= 0; --chunk) {
        const int64_t t_start = static_cast<int64_t>(chunk) * chunk_size;
        const int64_t t_end = (t_start + chunk_size < T) ? (t_start + chunk_size) : T;

        // Load chunk checkpoint S_{t_start - 1} into shared memory.
        const acc_t* ckpt_src = ckpt_ptr + ((bh * num_chunks + chunk) * dd);
        for (int idx = tid; idx < dd; idx += nthreads) {
            const int i = idx / d_h;
            const int j = idx % d_h;
            S[i * stride + j] = ckpt_src[idx];
        }
        __syncthreads();

        // Phase 1: Mini-forward replay through [t_start, t_end), saving S_prev
        // at each step into per-block chunk workspace ws_ptr.
        for (int64_t t = t_start; t < t_end; ++t) {
            acc_t* ws_dst = ws_ptr + ((bh * ws_stride + (t - t_start)) * dd);
            for (int idx = tid; idx < dd; idx += nthreads) {
                const int i = idx / d_h;
                const int j = idx % d_h;
                ws_dst[idx] = S[i * stride + j];
            }

            const int64_t base_sc = (b * T + t) * H + h;
            const int64_t base_vec = base_sc * d_h;
            const acc_t lam = static_cast<acc_t>(lam_ptr[base_sc]);
            const acc_t beta = static_cast<acc_t>(beta_ptr[base_sc]);

            for (int i = tid; i < d_h; i += nthreads) {
                k_buf[i] = static_cast<acc_t>(k_ptr[base_vec + i]);
                v_buf[i] = static_cast<acc_t>(v_ptr[base_vec + i]);
                aux_buf[i] = static_cast<acc_t>(aux_ptr[base_vec + i]);
            }
            __syncthreads();

            if (mode == alien_math::MAT_ROTATIONAL_DELTA) {
                for (int m = tid; m < d_h / 2; m += nthreads) {
                    const int i0 = 2 * m;
                    const int i1 = i0 + 1;
                    acc_t kr0, kr1;
                    alien_math::rot2d_apply_pair(k_buf[i0], k_buf[i1], aux_buf[i0], kr0, kr1);
                    k_buf[i0] = kr0;
                    k_buf[i1] = kr1;
                }
                __syncthreads();
            }

            for (int i = tid; i < d_h; i += nthreads) {
                if (mode == alien_math::MAT_GATED_OUTER_FORGET) {
                    const acc_t s_a = alien_math::alien_sigmoid(aux_buf[i]);
                    const acc_t g_row = acc_t(0.05) + acc_t(0.945) * s_a;
                    vec_decay[i] = lam * g_row;
                    vec_delta[i] = beta * v_buf[i];
                } else {
                    acc_t sk = acc_t(0);
                    const acc_t* row = S + i * stride;
                    for (int j = 0; j < d_h; ++j) {
                        sk += row[j] * k_buf[j];
                    }
                    vec_decay[i] = lam;
                    if (mode == alien_math::MAT_HOUSEHOLDER_DELTA ||
                        mode == alien_math::MAT_ROTATIONAL_DELTA) {
                        vec_delta[i] = beta * (v_buf[i] - lam * sk);
                    } else if (mode == alien_math::MAT_NONLINEAR_DELTA_TANH) {
                        vec_delta[i] = beta * (v_buf[i] - alien_math::alien_tanh(sk));
                    } else {  // MAT_OJA_HEBBIAN
                        const acc_t tk = alien_math::alien_tanh(sk);
                        const acc_t alpha = acc_t(0.5) * alien_math::alien_sigmoid(aux_buf[i]);
                        vec_delta[i] = beta * (v_buf[i] - alpha * (tk * v_buf[i]));
                    }
                }
            }
            __syncthreads();

            for (int idx = tid; idx < dd; idx += nthreads) {
                const int i = idx / d_h;
                const int j = idx % d_h;
                S[i * stride + j] = vec_decay[i] * S[i * stride + j] + vec_delta[i] * k_buf[j];
            }
            __syncthreads();
        }

        // Phase 2: Mini-backward sweep from t_end - 1 down to t_start.
        // At loop entry for step t, S holds S_t (= S_new for step t).
        for (int64_t t = t_end - 1; t >= t_start; --t) {
            const int64_t base_sc = (b * T + t) * H + h;
            const int64_t base_vec = base_sc * d_h;
            const acc_t lam = static_cast<acc_t>(lam_ptr[base_sc]);
            const acc_t beta = static_cast<acc_t>(beta_ptr[base_sc]);

            for (int i = tid; i < d_h; i += nthreads) {
                q_buf[i] = static_cast<acc_t>(q_ptr[base_vec + i]);
                k_buf[i] = static_cast<acc_t>(k_ptr[base_vec + i]);
                v_buf[i] = static_cast<acc_t>(v_ptr[base_vec + i]);
                aux_buf[i] = static_cast<acc_t>(aux_ptr[base_vec + i]);
                gy_buf[i] = static_cast<acc_t>(grad_y_ptr[base_vec + i]);
            }
            __syncthreads();

            if (mode == alien_math::MAT_ROTATIONAL_DELTA) {
                for (int m = tid; m < d_h / 2; m += nthreads) {
                    const int i0 = 2 * m;
                    const int i1 = i0 + 1;
                    acc_t kr0, kr1, qr0, qr1;
                    alien_math::rot2d_apply_pair(k_buf[i0], k_buf[i1], aux_buf[i0], kr0, kr1);
                    alien_math::rot2d_apply_pair(q_buf[i0], q_buf[i1], aux_buf[i0], qr0, qr1);
                    k_buf[i0] = kr0;
                    k_buf[i1] = kr1;
                    q_buf[i0] = qr0;
                    q_buf[i1] = qr1;
                }
                __syncthreads();
            }

            // Step A (using S = S_new): g_q_eff = S_new^T @ gy, G += gy @ q_eff^T.
            for (int j = tid; j < d_h; j += nthreads) {
                acc_t acc_q = acc_t(0);
                for (int i = 0; i < d_h; ++i) {
                    acc_q += S[i * stride + j] * gy_buf[i];
                }
                vec_gq[j] = acc_q;
            }
            for (int idx = tid; idx < dd; idx += nthreads) {
                const int i = idx / d_h;
                const int j = idx % d_h;
                G[i * stride + j] += gy_buf[i] * q_buf[j];
            }
            __syncthreads();

            // Load S_prev into S (this will also serve as S_new for step t - 1).
            const acc_t* ws_src = ws_ptr + ((bh * ws_stride + (t - t_start)) * dd);
            for (int idx = tid; idx < dd; idx += nthreads) {
                const int i = idx / d_h;
                const int j = idx % d_h;
                S[i * stride + j] = ws_src[idx];
            }
            __syncthreads();

            // Step B (using S = S_prev and updated G): per-row derivatives.
            for (int i = tid; i < d_h; i += nthreads) {
                const acc_t* s_row = S + i * stride;
                const acc_t* g_row_ptr = G + i * stride;
                acc_t g_delta_i = acc_t(0);
                acc_t row_dot_i = acc_t(0);
                for (int j = 0; j < d_h; ++j) {
                    g_delta_i += g_row_ptr[j] * k_buf[j];
                    row_dot_i += g_row_ptr[j] * s_row[j];
                }

                if (mode == alien_math::MAT_GATED_OUTER_FORGET) {
                    const acc_t s_a = alien_math::alien_sigmoid(aux_buf[i]);
                    const acc_t g_row_val = acc_t(0.05) + acc_t(0.945) * s_a;
                    vec_decay[i] = lam * g_row_val;
                    vec_delta[i] = beta * v_buf[i];
                    vec_gz[i] = acc_t(0);
                    grad_v_ptr[base_vec + i] = static_cast<scalar_t>(beta * g_delta_i);
                    grad_aux_ptr[base_vec + i] = static_cast<scalar_t>(
                        lam * row_dot_i * acc_t(0.945) * s_a * (acc_t(1) - s_a)
                    );
                    vec_beta_part[i] = g_delta_i * v_buf[i];
                    vec_rowdot[i] = g_row_val * row_dot_i;
                } else {
                    acc_t sk = acc_t(0);
                    for (int j = 0; j < d_h; ++j) {
                        sk += s_row[j] * k_buf[j];
                    }
                    vec_decay[i] = lam;
                    if (mode == alien_math::MAT_HOUSEHOLDER_DELTA ||
                        mode == alien_math::MAT_ROTATIONAL_DELTA) {
                        const acc_t diff = v_buf[i] - lam * sk;
                        vec_delta[i] = beta * diff;
                        vec_gz[i] = -beta * lam * g_delta_i;
                        grad_v_ptr[base_vec + i] = static_cast<scalar_t>(beta * g_delta_i);
                        vec_beta_part[i] = g_delta_i * diff;
                        vec_rowdot[i] = row_dot_i - beta * g_delta_i * sk;
                        if (mode == alien_math::MAT_HOUSEHOLDER_DELTA) {
                            grad_aux_ptr[base_vec + i] = static_cast<scalar_t>(0);
                        }
                    } else if (mode == alien_math::MAT_NONLINEAR_DELTA_TANH) {
                        const acc_t vp = alien_math::alien_tanh(sk);
                        const acc_t diff = v_buf[i] - vp;
                        vec_delta[i] = beta * diff;
                        vec_gz[i] = -beta * g_delta_i * (acc_t(1) - vp * vp);
                        grad_v_ptr[base_vec + i] = static_cast<scalar_t>(beta * g_delta_i);
                        grad_aux_ptr[base_vec + i] = static_cast<scalar_t>(0);
                        vec_beta_part[i] = g_delta_i * diff;
                        vec_rowdot[i] = row_dot_i;
                    } else {  // MAT_OJA_HEBBIAN
                        const acc_t tk = alien_math::alien_tanh(sk);
                        const acc_t s_a = alien_math::alien_sigmoid(aux_buf[i]);
                        const acc_t alpha = acc_t(0.5) * s_a;
                        const acc_t w = v_buf[i] * (acc_t(1) - alpha * tk);
                        vec_delta[i] = beta * w;
                        vec_gz[i] = -beta * alpha * v_buf[i] * (acc_t(1) - tk * tk) * g_delta_i;
                        grad_v_ptr[base_vec + i] = static_cast<scalar_t>(
                            beta * g_delta_i * (acc_t(1) - alpha * tk)
                        );
                        grad_aux_ptr[base_vec + i] = static_cast<scalar_t>(
                            -beta * g_delta_i * tk * v_buf[i] * acc_t(0.5) * s_a * (acc_t(1) - s_a)
                        );
                        vec_beta_part[i] = g_delta_i * w;
                        vec_rowdot[i] = row_dot_i;
                    }
                }
            }
            __syncthreads();

            // Compute g_k_eff before overwriting G -> G_prev, and reduce g_lam, g_beta.
            for (int j = tid; j < d_h; j += nthreads) {
                acc_t acc_k = acc_t(0);
                for (int i = 0; i < d_h; ++i) {
                    acc_k += G[i * stride + j] * vec_delta[i] + S[i * stride + j] * vec_gz[i];
                }
                vec_gk[j] = acc_k;
            }
            if (tid == 0) {
                acc_t lam_sum = acc_t(0);
                acc_t beta_sum = acc_t(0);
                for (int i = 0; i < d_h; ++i) {
                    lam_sum += vec_rowdot[i];
                    beta_sum += vec_beta_part[i];
                }
                grad_lam_ptr[base_sc] = static_cast<scalar_t>(lam_sum);
                grad_beta_ptr[base_sc] = static_cast<scalar_t>(beta_sum);
            }
            __syncthreads();

            // Write grad_q, grad_k (and grad_aux for rotational_delta), and update G -> G_prev.
            if (mode == alien_math::MAT_ROTATIONAL_DELTA) {
                for (int m = tid; m < d_h / 2; m += nthreads) {
                    const int i0 = 2 * m;
                    const int i1 = i0 + 1;
                    acc_t gq0, gq1, gk0, gk1, gth_q, gth_k;
                    alien_math::rot2d_bwd_pair(
                        q_buf[i0], q_buf[i1], aux_buf[i0], vec_gq[i0], vec_gq[i1], gq0, gq1, gth_q
                    );
                    alien_math::rot2d_bwd_pair(
                        k_buf[i0], k_buf[i1], aux_buf[i0], vec_gk[i0], vec_gk[i1], gk0, gk1, gth_k
                    );
                    grad_q_ptr[base_vec + i0] = static_cast<scalar_t>(gq0);
                    grad_q_ptr[base_vec + i1] = static_cast<scalar_t>(gq1);
                    grad_k_ptr[base_vec + i0] = static_cast<scalar_t>(gk0);
                    grad_k_ptr[base_vec + i1] = static_cast<scalar_t>(gk1);
                    const acc_t tm = alien_math::alien_tanh(aux_buf[i0]);
                    grad_aux_ptr[base_vec + i0] = static_cast<scalar_t>(
                        (gth_q + gth_k) * alien_math::alien_pi<acc_t>() * (acc_t(1) - tm * tm)
                    );
                    grad_aux_ptr[base_vec + i1] = static_cast<scalar_t>(0);
                }
            } else {
                for (int j = tid; j < d_h; j += nthreads) {
                    grad_q_ptr[base_vec + j] = static_cast<scalar_t>(vec_gq[j]);
                    grad_k_ptr[base_vec + j] = static_cast<scalar_t>(vec_gk[j]);
                }
            }

            for (int idx = tid; idx < dd; idx += nthreads) {
                const int i = idx / d_h;
                const int j = idx % d_h;
                G[i * stride + j] = vec_decay[i] * G[i * stride + j] + vec_gz[i] * k_buf[j];
            }
            __syncthreads();
        }
    }

    // Write backpropagated gradient w.r.t. initial state S_0.
    for (int idx = tid; idx < dd; idx += nthreads) {
        const int i = idx / d_h;
        const int j = idx % d_h;
        grad_state_ptr[bh * dd + idx] = G[i * stride + j];
    }
}

int select_block_threads(int d_h) {
    const int raw = ((d_h * d_h + 31) / 32) * 32;
    return std::max(32, std::min(256, raw));
}

void configure_dynamic_smem(const void* kernel, size_t smem_bytes, int device_idx) {
    if (smem_bytes <= 49152) {
        return;
    }
    int max_optin = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device_idx));
    TORCH_CHECK(
        static_cast<int>(smem_bytes) <= max_optin,
        "alien_matrix_memory requested ", smem_bytes,
        " bytes of shared memory, exceeding device max opt-in ", max_optin
    );
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)
    ));
}

}  // namespace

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
) {
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda() &&
                    lam.is_cuda() && beta.is_cuda() && aux.is_cuda(),
                "matrix_memory_fwd_cuda requires CUDA tensors");
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4 && aux.dim() == 4,
                "q, k, v, aux must have shape [B, T, H, d_h]");
    TORCH_CHECK(lam.dim() == 3 && beta.dim() == 3, "lam, beta must have shape [B, T, H]");
    TORCH_CHECK(q.sizes() == k.sizes() && q.sizes() == v.sizes() && q.sizes() == aux.sizes(),
                "q, k, v, aux must have matching shapes");
    TORCH_CHECK(mode >= 0 && mode <= 4, "Invalid matrix_memory mode: ", mode);

    const c10::cuda::CUDAGuard device_guard(q.device());

    q = q.contiguous();
    k = k.contiguous();
    v = v.contiguous();
    aux = aux.contiguous();
    lam = lam.to(q.scalar_type()).contiguous();
    beta = beta.to(q.scalar_type()).contiguous();

    const int64_t B = q.size(0);
    const int64_t T = q.size(1);
    const int64_t H = q.size(2);
    const int d_h = static_cast<int>(q.size(3));
    TORCH_CHECK(lam.size(0) == B && lam.size(1) == T && lam.size(2) == H, "lam shape mismatch");
    TORCH_CHECK(beta.size(0) == B && beta.size(1) == T && beta.size(2) == H, "beta shape mismatch");
    if (mode == alien_math::MAT_ROTATIONAL_DELTA) {
        TORCH_CHECK(d_h % 2 == 0, "rotational_delta requires even d_h, got ", d_h);
    }

    if (chunk_size <= 0) {
        chunk_size = kDefaultChunkSize;
    }

    const auto acc_dtype = (q.scalar_type() == torch::kFloat64) ? torch::kFloat64 : torch::kFloat32;
    const auto acc_opts = q.options().dtype(acc_dtype);

    const bool has_state = state_opt.defined() && state_opt.numel() > 0;
    torch::Tensor state_acc;
    if (has_state) {
        TORCH_CHECK(state_opt.is_cuda(), "state must be a CUDA tensor");
        TORCH_CHECK(state_opt.dim() == 4 && state_opt.size(0) == B &&
                        state_opt.size(1) == H && state_opt.size(2) == d_h &&
                        state_opt.size(3) == d_h,
                    "state must have shape [B, H, d_h, d_h]");
        state_acc = state_opt.to(acc_dtype).contiguous();
    }

    auto y = torch::empty_like(q);
    auto final_S = torch::zeros({B, H, d_h, d_h}, acc_opts);
    const int num_chunks = (T > 0) ? static_cast<int>((T + chunk_size - 1) / chunk_size) : 0;
    auto ckpts = (save_ckpts && T > 0)
                     ? torch::empty({B, H, num_chunks, d_h, d_h}, acc_opts)
                     : torch::empty({0}, acc_opts);

    if (B == 0 || H == 0 || d_h == 0) {
        return {y, final_S, ckpts};
    }
    if (T == 0) {
        if (has_state) {
            final_S.copy_(state_acc);
        }
        return {y, final_S, ckpts};
    }

    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const dim3 grid(static_cast<unsigned int>(H), static_cast<unsigned int>(B));
    const int threads = select_block_threads(d_h);
    const int stride = d_h + 1;
    const int device_idx = q.device().index();

    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half,
        at::ScalarType::BFloat16,
        q.scalar_type(),
        "matrix_memory_fwd_cuda",
        [&] {
            using acc_t = typename MatAccType<scalar_t>::type;
            const size_t smem_bytes =
                static_cast<size_t>(d_h * stride + 6 * d_h) * sizeof(acc_t);
            configure_dynamic_smem(
                reinterpret_cast<const void*>(alien_matrix_memory_fwd_kernel<scalar_t, acc_t>),
                smem_bytes,
                device_idx
            );
            alien_matrix_memory_fwd_kernel<scalar_t, acc_t><<<grid, threads, smem_bytes, stream>>>(
                q.data_ptr<scalar_t>(),
                k.data_ptr<scalar_t>(),
                v.data_ptr<scalar_t>(),
                lam.data_ptr<scalar_t>(),
                beta.data_ptr<scalar_t>(),
                aux.data_ptr<scalar_t>(),
                has_state ? state_acc.data_ptr<acc_t>() : nullptr,
                has_state,
                y.data_ptr<scalar_t>(),
                final_S.data_ptr<acc_t>(),
                save_ckpts ? ckpts.data_ptr<acc_t>() : nullptr,
                save_ckpts,
                chunk_size,
                num_chunks,
                B, T, H, d_h, mode
            );
        }
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return {y, final_S, ckpts};
}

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
) {
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda() &&
                    lam.is_cuda() && beta.is_cuda() && aux.is_cuda() && grad_y.is_cuda(),
                "matrix_memory_bwd_cuda requires CUDA tensors");
    TORCH_CHECK(mode >= 0 && mode <= 4, "Invalid matrix_memory mode: ", mode);

    const c10::cuda::CUDAGuard device_guard(q.device());

    q = q.contiguous();
    k = k.contiguous();
    v = v.contiguous();
    aux = aux.contiguous();
    lam = lam.to(q.scalar_type()).contiguous();
    beta = beta.to(q.scalar_type()).contiguous();
    grad_y = grad_y.to(q.scalar_type()).contiguous();

    const int64_t B = q.size(0);
    const int64_t T = q.size(1);
    const int64_t H = q.size(2);
    const int d_h = static_cast<int>(q.size(3));
    if (mode == alien_math::MAT_ROTATIONAL_DELTA) {
        TORCH_CHECK(d_h % 2 == 0, "rotational_delta requires even d_h, got ", d_h);
    }

    if (chunk_size <= 0) {
        chunk_size = kDefaultChunkSize;
    }

    const auto acc_dtype = (q.scalar_type() == torch::kFloat64) ? torch::kFloat64 : torch::kFloat32;
    const auto acc_opts = q.options().dtype(acc_dtype);

    const bool has_grad_final = grad_final_S_opt.defined() && grad_final_S_opt.numel() > 0;
    torch::Tensor grad_final_acc;
    if (has_grad_final) {
        grad_final_acc = grad_final_S_opt.to(acc_dtype).contiguous();
    }

    auto grad_q = torch::empty_like(q);
    auto grad_k = torch::empty_like(k);
    auto grad_v = torch::empty_like(v);
    auto grad_lam = torch::empty_like(lam);
    auto grad_beta = torch::empty_like(beta);
    auto grad_aux = torch::empty_like(aux);
    auto grad_state = torch::zeros({B, H, d_h, d_h}, acc_opts);

    if (B == 0 || H == 0 || d_h == 0) {
        return {grad_q, grad_k, grad_v, grad_lam, grad_beta, grad_aux, grad_state};
    }
    if (T == 0) {
        if (has_grad_final) {
            grad_state.copy_(grad_final_acc);
        }
        return {grad_q, grad_k, grad_v, grad_lam, grad_beta, grad_aux, grad_state};
    }

    ckpts = ckpts.to(acc_dtype).contiguous();
    const int num_chunks = static_cast<int>((T + chunk_size - 1) / chunk_size);
    TORCH_CHECK(
        ckpts.is_cuda() && ckpts.numel() == B * H * num_chunks * d_h * d_h,
        "matrix_memory_bwd_cuda received invalid ckpts tensor"
    );
    const int eff_chunk = static_cast<int>(std::min<int64_t>(chunk_size, T));
    auto ws = torch::empty({B, H, eff_chunk, d_h, d_h}, acc_opts);

    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const dim3 grid(static_cast<unsigned int>(H), static_cast<unsigned int>(B));
    const int threads = select_block_threads(d_h);
    const int stride = d_h + 1;
    const int device_idx = q.device().index();

    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half,
        at::ScalarType::BFloat16,
        q.scalar_type(),
        "matrix_memory_bwd_cuda",
        [&] {
            using acc_t = typename MatAccType<scalar_t>::type;
            const size_t smem_bytes =
                static_cast<size_t>(2 * d_h * stride + 12 * d_h) * sizeof(acc_t);
            configure_dynamic_smem(
                reinterpret_cast<const void*>(alien_matrix_memory_bwd_kernel<scalar_t, acc_t>),
                smem_bytes,
                device_idx
            );
            alien_matrix_memory_bwd_kernel<scalar_t, acc_t><<<grid, threads, smem_bytes, stream>>>(
                q.data_ptr<scalar_t>(),
                k.data_ptr<scalar_t>(),
                v.data_ptr<scalar_t>(),
                lam.data_ptr<scalar_t>(),
                beta.data_ptr<scalar_t>(),
                aux.data_ptr<scalar_t>(),
                ckpts.data_ptr<acc_t>(),
                ws.data_ptr<acc_t>(),
                grad_y.data_ptr<scalar_t>(),
                has_grad_final ? grad_final_acc.data_ptr<acc_t>() : nullptr,
                has_grad_final,
                grad_q.data_ptr<scalar_t>(),
                grad_k.data_ptr<scalar_t>(),
                grad_v.data_ptr<scalar_t>(),
                grad_lam.data_ptr<scalar_t>(),
                grad_beta.data_ptr<scalar_t>(),
                grad_aux.data_ptr<scalar_t>(),
                grad_state.data_ptr<acc_t>(),
                chunk_size,
                eff_chunk,
                num_chunks,
                B, T, H, d_h, mode
            );
        }
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return {grad_q, grad_k, grad_v, grad_lam, grad_beta, grad_aux, grad_state};
}

#ifdef ALIEN_STANDALONE_MAT_EXT
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("matrix_memory_fwd", &matrix_memory_fwd_cuda, "Alien matrix memory forward (CUDA)");
    m.def("matrix_memory_bwd", &matrix_memory_bwd_cuda, "Alien matrix memory backward (CUDA)");
}
#endif
