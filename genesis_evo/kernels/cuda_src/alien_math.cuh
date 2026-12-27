#pragma once

#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define ALIEN_HD __host__ __device__ __forceinline__
#else
#define ALIEN_HD inline
#endif

namespace alien_math {

// ---------------------------------------------------------------------------
// Mode enumerations (shared between C++/CUDA kernels and Python wrappers)
// ---------------------------------------------------------------------------

enum VecRecurrenceMode : int {
    VEC_SIGNED_MINGRU = 0,
    VEC_COMPLEX_OSCILLATOR = 1,
    VEC_NONLINEAR_COUPLED = 2,
    VEC_SECOND_ORDER_OSCILLATOR = 3,
    VEC_BOUNDED_RATIONAL = 4,
};

enum MatrixMemoryMode : int {
    MAT_HOUSEHOLDER_DELTA = 0,
    MAT_NONLINEAR_DELTA_TANH = 1,
    MAT_OJA_HEBBIAN = 2,
    MAT_ROTATIONAL_DELTA = 3,
    MAT_GATED_OUTER_FORGET = 4,
};

constexpr int kMaxHeadDim = 128;

// ---------------------------------------------------------------------------
// Scalar elementary math helpers (host + device, float + double)
// ---------------------------------------------------------------------------

template <typename T>
ALIEN_HD T alien_pi() {
    return static_cast<T>(3.141592653589793238462643383279502884);
}

ALIEN_HD float alien_exp(float x) {
#ifdef __CUDA_ARCH__
    return ::expf(x);
#else
    return std::exp(x);
#endif
}

ALIEN_HD double alien_exp(double x) {
#ifdef __CUDA_ARCH__
    return ::exp(x);
#else
    return std::exp(x);
#endif
}

ALIEN_HD float alien_log1p(float x) {
#ifdef __CUDA_ARCH__
    return ::log1pf(x);
#else
    return std::log1p(x);
#endif
}

ALIEN_HD double alien_log1p(double x) {
#ifdef __CUDA_ARCH__
    return ::log1p(x);
#else
    return std::log1p(x);
#endif
}

ALIEN_HD float alien_tanh(float x) {
#ifdef __CUDA_ARCH__
    return ::tanhf(x);
#else
    return std::tanh(x);
#endif
}

ALIEN_HD double alien_tanh(double x) {
#ifdef __CUDA_ARCH__
    return ::tanh(x);
#else
    return std::tanh(x);
#endif
}

ALIEN_HD float alien_sqrt(float x) {
#ifdef __CUDA_ARCH__
    return ::sqrtf(x);
#else
    return std::sqrt(x);
#endif
}

ALIEN_HD double alien_sqrt(double x) {
#ifdef __CUDA_ARCH__
    return ::sqrt(x);
#else
    return std::sqrt(x);
#endif
}

ALIEN_HD float alien_rsqrt(float x) {
#ifdef __CUDA_ARCH__
    return ::rsqrtf(x);
#else
    return 1.0f / std::sqrt(x);
#endif
}

ALIEN_HD double alien_rsqrt(double x) {
#ifdef __CUDA_ARCH__
    return ::rsqrt(x);
#else
    return 1.0 / std::sqrt(x);
#endif
}

ALIEN_HD float alien_sin(float x) {
#ifdef __CUDA_ARCH__
    return ::sinf(x);
#else
    return std::sin(x);
#endif
}

ALIEN_HD double alien_sin(double x) {
#ifdef __CUDA_ARCH__
    return ::sin(x);
#else
    return std::sin(x);
#endif
}

ALIEN_HD float alien_cos(float x) {
#ifdef __CUDA_ARCH__
    return ::cosf(x);
#else
    return std::cos(x);
#endif
}

ALIEN_HD double alien_cos(double x) {
#ifdef __CUDA_ARCH__
    return ::cos(x);
#else
    return std::cos(x);
#endif
}

template <typename T>
ALIEN_HD T alien_sigmoid(T x) {
    if (x >= T(0)) {
        const T z = alien_exp(-x);
        return T(1) / (T(1) + z);
    } else {
        const T z = alien_exp(x);
        return z / (T(1) + z);
    }
}

// Smooth, overflow-free log(1 + exp(x)) matching torch.logaddexp(0, x).
template <typename T>
ALIEN_HD T alien_softplus(T x) {
    if (x > T(0)) {
        return x + alien_log1p(alien_exp(-x));
    } else {
        return alien_log1p(alien_exp(x));
    }
}

// ---------------------------------------------------------------------------
// 1. Vector Recurrence Modes: Forward & Exact Analytical Backward Steps
// ---------------------------------------------------------------------------

// Mode 0: signed_mingru
//   a = tanh(p1), abs_a = sqrt(a^2 + 1e-8)
//   h = a * h_prev + (1 - abs_a) * u
template <typename T>
ALIEN_HD void signed_mingru_fwd_step(T h_prev, T u, T p1, T& h_out) {
    const T a = alien_tanh(p1);
    const T abs_a = alien_sqrt(a * a + T(1e-8));
    h_out = a * h_prev + (T(1) - abs_a) * u;
}

template <typename T>
ALIEN_HD void signed_mingru_bwd_step(
    T h_prev,
    T u,
    T p1,
    T g_h,
    T& g_h_prev,
    T& g_u,
    T& g_p1
) {
    const T a = alien_tanh(p1);
    const T abs_a = alien_sqrt(a * a + T(1e-8));
    g_h_prev = g_h * a;
    g_u = g_h * (T(1) - abs_a);
    const T dh_da = h_prev - u * (a / abs_a);
    g_p1 = g_h * dh_da * (T(1) - a * a);
}

// Mode 1: complex_oscillator (paired channels 2i, 2i+1; uses p1[2i], p2[2i])
//   lam = 0.05 + 0.9495 * sigmoid(p1_e)
//   theta = pi * tanh(p2_e)
//   (r_r, r_i) = R(theta) * (hr_prev, hi_prev)
//   (hr, hi) = lam * (r_r, r_i) + (1 - lam) * (ur, ui)
template <typename T>
ALIEN_HD void complex_oscillator_fwd_step(
    T hr_prev,
    T hi_prev,
    T ur,
    T ui,
    T p1_e,
    T p2_e,
    T& hr_out,
    T& hi_out
) {
    const T s1 = alien_sigmoid(p1_e);
    const T lam = T(0.05) + T(0.9495) * s1;
    const T t2 = alien_tanh(p2_e);
    const T theta = alien_pi<T>() * t2;
    const T c = alien_cos(theta);
    const T s = alien_sin(theta);
    const T rr = c * hr_prev - s * hi_prev;
    const T ri = s * hr_prev + c * hi_prev;
    const T one_m_lam = T(1) - lam;
    hr_out = lam * rr + one_m_lam * ur;
    hi_out = lam * ri + one_m_lam * ui;
}

template <typename T>
ALIEN_HD void complex_oscillator_bwd_step(
    T hr_prev,
    T hi_prev,
    T ur,
    T ui,
    T p1_e,
    T p2_e,
    T g_hr,
    T g_hi,
    T& g_hr_prev,
    T& g_hi_prev,
    T& g_ur,
    T& g_ui,
    T& g_p1_e,
    T& g_p2_e
) {
    const T s1 = alien_sigmoid(p1_e);
    const T lam = T(0.05) + T(0.9495) * s1;
    const T t2 = alien_tanh(p2_e);
    const T theta = alien_pi<T>() * t2;
    const T c = alien_cos(theta);
    const T s = alien_sin(theta);
    const T rr = c * hr_prev - s * hi_prev;
    const T ri = s * hr_prev + c * hi_prev;

    const T one_m_lam = T(1) - lam;
    g_ur = one_m_lam * g_hr;
    g_ui = one_m_lam * g_hi;

    const T g_rr = lam * g_hr;
    const T g_ri = lam * g_hi;
    g_hr_prev = c * g_rr + s * g_ri;
    g_hi_prev = -s * g_rr + c * g_ri;

    const T g_lam = g_hr * (rr - ur) + g_hi * (ri - ui);
    g_p1_e = g_lam * T(0.9495) * s1 * (T(1) - s1);

    const T g_theta = -g_rr * ri + g_ri * rr;
    g_p2_e = g_theta * alien_pi<T>() * (T(1) - t2 * t2);
}

// Mode 2: nonlinear_coupled
//   alpha = 0.99 * tanh(p1), beta = 0.99 * tanh(p2)
//   h = tanh(alpha * h_prev + beta * (h_prev * u) + u)
template <typename T>
ALIEN_HD void nonlinear_coupled_fwd_step(
    T h_prev,
    T u,
    T p1,
    T p2,
    T& h_out
) {
    const T alpha = T(0.99) * alien_tanh(p1);
    const T beta = T(0.99) * alien_tanh(p2);
    const T z = alpha * h_prev + beta * (h_prev * u) + u;
    h_out = alien_tanh(z);
}

template <typename T>
ALIEN_HD void nonlinear_coupled_bwd_step(
    T h_prev,
    T u,
    T p1,
    T p2,
    T h_curr,
    T g_h,
    T& g_h_prev,
    T& g_u,
    T& g_p1,
    T& g_p2
) {
    const T t1 = alien_tanh(p1);
    const T t2 = alien_tanh(p2);
    const T alpha = T(0.99) * t1;
    const T beta = T(0.99) * t2;
    const T g_z = g_h * (T(1) - h_curr * h_curr);
    g_h_prev = g_z * (alpha + beta * u);
    g_u = g_z * (T(1) + beta * h_prev);
    g_p1 = g_z * h_prev * T(0.99) * (T(1) - t1 * t1);
    g_p2 = g_z * (h_prev * u) * T(0.99) * (T(1) - t2 * t2);
}

// Mode 3: second_order_oscillator
//   mu = 0.95 * sigmoid(p1), omega = 0.8 * sigmoid(p2)
//   v = tanh(mu * v_prev - omega^2 * h_prev + 0.5 * u)
//   h = 0.96 * h_prev + 0.5 * v
template <typename T>
ALIEN_HD void second_order_oscillator_fwd_step(
    T h_prev,
    T v_prev,
    T u,
    T p1,
    T p2,
    T& h_out,
    T& v_out
) {
    const T mu = T(0.95) * alien_sigmoid(p1);
    const T omega = T(0.8) * alien_sigmoid(p2);
    const T z_v = mu * v_prev - (omega * omega) * h_prev + T(0.5) * u;
    v_out = alien_tanh(z_v);
    h_out = T(0.96) * h_prev + T(0.5) * v_out;
}

template <typename T>
ALIEN_HD void second_order_oscillator_bwd_step(
    T h_prev,
    T v_prev,
    T u,
    T p1,
    T p2,
    T v_curr,
    T g_h,
    T g_v,
    T& g_h_prev,
    T& g_v_prev,
    T& g_u,
    T& g_p1,
    T& g_p2
) {
    (void)u;
    const T s1 = alien_sigmoid(p1);
    const T s2 = alien_sigmoid(p2);
    const T mu = T(0.95) * s1;
    const T omega = T(0.8) * s2;

    const T g_v_tot = g_v + T(0.5) * g_h;
    const T g_zv = g_v_tot * (T(1) - v_curr * v_curr);

    g_v_prev = g_zv * mu;
    g_h_prev = T(0.96) * g_h - g_zv * (omega * omega);
    g_u = T(0.5) * g_zv;
    g_p1 = g_zv * v_prev * T(0.95) * s1 * (T(1) - s1);
    g_p2 = -g_zv * h_prev * (T(2) * omega) * T(0.8) * s2 * (T(1) - s2);
}

// Mode 4: bounded_rational
//   a = 0.99 * tanh(p1), b = softplus(p2) + 0.1
//   r = sqrt(h_prev^2 + 1e-6)
//   h = (a * h_prev + u) / (1 + b * r)
template <typename T>
ALIEN_HD void bounded_rational_fwd_step(
    T h_prev,
    T u,
    T p1,
    T p2,
    T& h_out
) {
    const T a = T(0.99) * alien_tanh(p1);
    const T b = alien_softplus(p2) + T(0.1);
    const T r = alien_sqrt(h_prev * h_prev + T(1e-6));
    const T num = a * h_prev + u;
    const T den = T(1) + b * r;
    h_out = num / den;
}

template <typename T>
ALIEN_HD void bounded_rational_bwd_step(
    T h_prev,
    T u,
    T p1,
    T p2,
    T g_h,
    T& g_h_prev,
    T& g_u,
    T& g_p1,
    T& g_p2
) {
    const T t1 = alien_tanh(p1);
    const T a = T(0.99) * t1;
    const T b = alien_softplus(p2) + T(0.1);
    const T r = alien_sqrt(h_prev * h_prev + T(1e-6));
    const T num = a * h_prev + u;
    const T den = T(1) + b * r;
    const T h = num / den;

    const T g_num = g_h / den;
    const T g_den = -g_num * h;

    g_u = g_num;
    g_p1 = g_num * h_prev * T(0.99) * (T(1) - t1 * t1);
    g_p2 = g_den * r * alien_sigmoid(p2);
    g_h_prev = g_num * a + g_den * b * (h_prev / r);
}

// ---------------------------------------------------------------------------
// 2. 2D Paired Givens Rotation Helper (used by rotational_delta)
// ---------------------------------------------------------------------------

template <typename T>
ALIEN_HD void rot2d_apply_pair(T x0, T x1, T aux0, T& y0, T& y1) {
    const T theta = alien_pi<T>() * alien_tanh(aux0);
    const T c = alien_cos(theta);
    const T s = alien_sin(theta);
    y0 = c * x0 - s * x1;
    y1 = s * x0 + c * x1;
}

template <typename T>
ALIEN_HD void rot2d_bwd_pair(
    T y0,
    T y1,
    T aux0,
    T g_y0,
    T g_y1,
    T& g_x0,
    T& g_x1,
    T& g_theta
) {
    const T theta = alien_pi<T>() * alien_tanh(aux0);
    const T c = alien_cos(theta);
    const T s = alien_sin(theta);
    g_x0 = c * g_y0 + s * g_y1;
    g_x1 = -s * g_y0 + c * g_y1;
    g_theta = -g_y0 * y1 + g_y1 * y0;
}

// ---------------------------------------------------------------------------
// 3. Matrix Memory Modes: Exact Single-Step Forward & Analytical Backward
//    (Self-contained host/device implementation for CPU verification & reuse;
//     expects unit-normalized q, k and bounded lam, beta)
// ---------------------------------------------------------------------------

template <typename T>
ALIEN_HD void matrix_memory_step_fwd(
    int mode,
    int d,
    const T* S_prev,
    const T* q,
    const T* k,
    const T* v,
    T lam,
    T beta,
    const T* aux,
    T* S_new,
    T* y_out
) {
    T q_eff[kMaxHeadDim];
    T k_eff[kMaxHeadDim];
    T delta[kMaxHeadDim];
    T decay[kMaxHeadDim];

    for (int i = 0; i < d; ++i) {
        q_eff[i] = q[i];
        k_eff[i] = k[i];
    }

    if (mode == MAT_ROTATIONAL_DELTA) {
        for (int m = 0; m < d / 2; ++m) {
            const int i0 = 2 * m;
            const int i1 = i0 + 1;
            rot2d_apply_pair(k[i0], k[i1], aux[i0], k_eff[i0], k_eff[i1]);
            rot2d_apply_pair(q[i0], q[i1], aux[i0], q_eff[i0], q_eff[i1]);
        }
    }

    for (int i = 0; i < d; ++i) {
        if (mode == MAT_GATED_OUTER_FORGET) {
            const T s_a = alien_sigmoid(aux[i]);
            const T g_row = T(0.05) + T(0.945) * s_a;
            decay[i] = lam * g_row;
            delta[i] = beta * v[i];
        } else {
            T sk = T(0);
            const T* row = S_prev + i * d;
            for (int j = 0; j < d; ++j) {
                sk += row[j] * k_eff[j];
            }
            decay[i] = lam;
            if (mode == MAT_HOUSEHOLDER_DELTA || mode == MAT_ROTATIONAL_DELTA) {
                delta[i] = beta * (v[i] - lam * sk);
            } else if (mode == MAT_NONLINEAR_DELTA_TANH) {
                delta[i] = beta * (v[i] - alien_tanh(sk));
            } else {  // MAT_OJA_HEBBIAN
                const T tk = alien_tanh(sk);
                const T alpha = T(0.5) * alien_sigmoid(aux[i]);
                delta[i] = beta * (v[i] - alpha * (tk * v[i]));
            }
        }
    }

    for (int i = 0; i < d; ++i) {
        T y_acc = T(0);
        const T* src_row = S_prev + i * d;
        T* dst_row = S_new + i * d;
        const T dec_i = decay[i];
        const T del_i = delta[i];
        for (int j = 0; j < d; ++j) {
            const T s_val = dec_i * src_row[j] + del_i * k_eff[j];
            dst_row[j] = s_val;
            y_acc += s_val * q_eff[j];
        }
        y_out[i] = y_acc;
    }
}

template <typename T>
ALIEN_HD void matrix_memory_step_bwd(
    int mode,
    int d,
    const T* S_prev,
    const T* S_new,
    const T* q,
    const T* k,
    const T* v,
    T lam,
    T beta,
    const T* aux,
    const T* g_y,
    const T* G_next,
    T* G_prev,
    T* g_q,
    T* g_k,
    T* g_v,
    T& g_lam,
    T& g_beta,
    T* g_aux
) {
    T q_eff[kMaxHeadDim];
    T k_eff[kMaxHeadDim];
    T delta[kMaxHeadDim];
    T decay[kMaxHeadDim];
    T g_z[kMaxHeadDim];
    T g_q_eff[kMaxHeadDim];
    T g_k_eff[kMaxHeadDim];

    for (int i = 0; i < d; ++i) {
        q_eff[i] = q[i];
        k_eff[i] = k[i];
        g_q_eff[i] = T(0);
        g_k_eff[i] = T(0);
    }

    if (mode == MAT_ROTATIONAL_DELTA) {
        for (int m = 0; m < d / 2; ++m) {
            const int i0 = 2 * m;
            const int i1 = i0 + 1;
            rot2d_apply_pair(k[i0], k[i1], aux[i0], k_eff[i0], k_eff[i1]);
            rot2d_apply_pair(q[i0], q[i1], aux[i0], q_eff[i0], q_eff[i1]);
        }
    }

    // Step A: accumulate read y = S_new @ q_eff into G_tot (stored in G_prev) and g_q_eff.
    for (int i = 0; i < d; ++i) {
        const T gy_i = g_y[i];
        const T* snew_row = S_new + i * d;
        const T* gnext_row = G_next + i * d;
        T* gtot_row = G_prev + i * d;
        for (int j = 0; j < d; ++j) {
            g_q_eff[j] += snew_row[j] * gy_i;
            gtot_row[j] = gnext_row[j] + gy_i * q_eff[j];
        }
    }

    // Step B: differentiate update S_new = F(S_prev, k_eff, v, lam, beta, aux).
    T lam_acc = T(0);
    T beta_acc = T(0);
    for (int i = 0; i < d; ++i) {
        const T* s_row = S_prev + i * d;
        const T* g_row_ptr = G_prev + i * d;
        T g_delta_i = T(0);
        T row_dot_i = T(0);
        for (int j = 0; j < d; ++j) {
            g_delta_i += g_row_ptr[j] * k_eff[j];
            row_dot_i += g_row_ptr[j] * s_row[j];
        }

        if (mode == MAT_GATED_OUTER_FORGET) {
            const T s_a = alien_sigmoid(aux[i]);
            const T g_row_val = T(0.05) + T(0.945) * s_a;
            decay[i] = lam * g_row_val;
            delta[i] = beta * v[i];
            g_z[i] = T(0);
            g_v[i] = beta * g_delta_i;
            g_aux[i] = lam * row_dot_i * T(0.945) * s_a * (T(1) - s_a);
            beta_acc += g_delta_i * v[i];
            lam_acc += g_row_val * row_dot_i;
        } else {
            T sk = T(0);
            for (int j = 0; j < d; ++j) {
                sk += s_row[j] * k_eff[j];
            }
            decay[i] = lam;
            if (mode == MAT_HOUSEHOLDER_DELTA || mode == MAT_ROTATIONAL_DELTA) {
                const T diff = v[i] - lam * sk;
                delta[i] = beta * diff;
                g_z[i] = -beta * lam * g_delta_i;
                g_v[i] = beta * g_delta_i;
                beta_acc += g_delta_i * diff;
                lam_acc += row_dot_i - beta * g_delta_i * sk;
                if (mode == MAT_HOUSEHOLDER_DELTA) {
                    g_aux[i] = T(0);
                }
            } else if (mode == MAT_NONLINEAR_DELTA_TANH) {
                const T vp = alien_tanh(sk);
                const T diff = v[i] - vp;
                delta[i] = beta * diff;
                g_z[i] = -beta * g_delta_i * (T(1) - vp * vp);
                g_v[i] = beta * g_delta_i;
                beta_acc += g_delta_i * diff;
                lam_acc += row_dot_i;
                g_aux[i] = T(0);
            } else {  // MAT_OJA_HEBBIAN
                const T tk = alien_tanh(sk);
                const T s_a = alien_sigmoid(aux[i]);
                const T alpha = T(0.5) * s_a;
                const T w = v[i] * (T(1) - alpha * tk);
                delta[i] = beta * w;
                g_z[i] = -beta * alpha * v[i] * (T(1) - tk * tk) * g_delta_i;
                g_v[i] = beta * g_delta_i * (T(1) - alpha * tk);
                g_aux[i] = -beta * g_delta_i * tk * v[i] * T(0.5) * s_a * (T(1) - s_a);
                beta_acc += g_delta_i * w;
                lam_acc += row_dot_i;
            }
        }
    }

    g_lam = lam_acc;
    g_beta = beta_acc;

    // Gradient wrt k_eff before modifying G_prev in-place.
    for (int i = 0; i < d; ++i) {
        const T* s_row = S_prev + i * d;
        const T* g_row_ptr = G_prev + i * d;
        const T del_i = delta[i];
        const T gz_i = g_z[i];
        for (int j = 0; j < d; ++j) {
            g_k_eff[j] += g_row_ptr[j] * del_i + s_row[j] * gz_i;
        }
    }

    // Propagate G_tot -> G_prev in-place.
    for (int i = 0; i < d; ++i) {
        T* g_row_ptr = G_prev + i * d;
        const T dec_i = decay[i];
        const T gz_i = g_z[i];
        for (int j = 0; j < d; ++j) {
            g_row_ptr[j] = dec_i * g_row_ptr[j] + gz_i * k_eff[j];
        }
    }

    // Finalize g_q, g_k, and (for rotational_delta) g_aux.
    if (mode == MAT_ROTATIONAL_DELTA) {
        for (int m = 0; m < d / 2; ++m) {
            const int i0 = 2 * m;
            const int i1 = i0 + 1;
            T gq0, gq1, gk0, gk1, gth_q, gth_k;
            rot2d_bwd_pair(q_eff[i0], q_eff[i1], aux[i0], g_q_eff[i0], g_q_eff[i1], gq0, gq1, gth_q);
            rot2d_bwd_pair(k_eff[i0], k_eff[i1], aux[i0], g_k_eff[i0], g_k_eff[i1], gk0, gk1, gth_k);
            g_q[i0] = gq0;
            g_q[i1] = gq1;
            g_k[i0] = gk0;
            g_k[i1] = gk1;
            const T tm = alien_tanh(aux[i0]);
            g_aux[i0] = (gth_q + gth_k) * alien_pi<T>() * (T(1) - tm * tm);
            g_aux[i1] = T(0);
        }
    } else {
        for (int j = 0; j < d; ++j) {
            g_q[j] = g_q_eff[j];
            g_k[j] = g_k_eff[j];
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Fused RMSNorm + SiLU Row Forward & Analytical Backward
// ---------------------------------------------------------------------------

template <typename T>
ALIEN_HD void rms_norm_silu_row_fwd(
    int d,
    const T* x,
    const T* weight,
    T eps,
    T* y
) {
    T sum_sq = T(0);
    for (int j = 0; j < d; ++j) {
        sum_sq += x[j] * x[j];
    }
    const T inv_rms = alien_rsqrt(sum_sq / static_cast<T>(d) + eps);
    for (int j = 0; j < d; ++j) {
        const T u = x[j] * inv_rms;
        const T z = (weight != nullptr) ? (u * weight[j]) : u;
        const T s = alien_sigmoid(z);
        y[j] = z * s;
    }
}

template <typename T>
ALIEN_HD void rms_norm_silu_row_bwd(
    int d,
    const T* x,
    const T* weight,
    const T* g_y,
    T eps,
    T* g_x,
    T* g_weight_accum
) {
    T sum_sq = T(0);
    for (int j = 0; j < d; ++j) {
        sum_sq += x[j] * x[j];
    }
    const T inv_rms = alien_rsqrt(sum_sq / static_cast<T>(d) + eps);

    T dot_gu_u = T(0);
    for (int j = 0; j < d; ++j) {
        const T u = x[j] * inv_rms;
        const T w = (weight != nullptr) ? weight[j] : T(1);
        const T z = u * w;
        const T s = alien_sigmoid(z);
        const T dsilu = s * (T(1) + z * (T(1) - s));
        const T g_z = g_y[j] * dsilu;
        if (g_weight_accum != nullptr && weight != nullptr) {
            g_weight_accum[j] += g_z * u;
        }
        const T g_u = g_z * w;
        dot_gu_u += g_u * u;
        g_x[j] = g_u;  // temporarily hold g_u
    }

    const T mean_dot = dot_gu_u / static_cast<T>(d);
    for (int j = 0; j < d; ++j) {
        const T u = x[j] * inv_rms;
        g_x[j] = inv_rms * (g_x[j] - u * mean_dot);
    }
}

}  // namespace alien_math
