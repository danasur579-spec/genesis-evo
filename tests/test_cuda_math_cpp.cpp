// Strict C++17 host-side numerical verification of every forward and exact
// analytical backward step in genesis_evo/kernels/cuda_src/alien_math.cuh.
//
// Compile & run:
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -I tests -I genesis_evo/kernels/cuda_src tests/test_cuda_math_cpp.cpp -o tests/test_cuda_math_cpp && ./tests/test_cuda_math_cpp

#include "cuda_cpu_harness.h"
#include "alien_math.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <vector>

namespace {

int g_failures = 0;
int g_checks = 0;

void expect_close(
    const char* name,
    double actual,
    double expected,
    double atol = 1e-5,
    double rtol = 1e-5) {
    ++g_checks;
    if (!genesis_test::check_close(name, actual, expected, atol, rtol)) {
        ++g_failures;
    }
}

template <typename F>
double central_diff(F&& fn, double x, double eps = 1e-6) {
    return (fn(x + eps) - fn(x - eps)) / (2.0 * eps);
}

// Deterministic pseudo-random values in [-0.9, 0.9] without external deps.
double det_val(int idx) {
    const double s = std::sin(static_cast<double>(idx) * 1.61803398875 + 0.37);
    const double c = std::cos(static_cast<double>(idx) * 2.71828182846 - 0.91);
    return 0.65 * s + 0.25 * c;
}

void test_signed_mingru() {
    // Test multiple points including p1 = 0 (smoothness of sqrt(a^2 + 1e-8)).
    const double p1_cases[] = {-1.3, 0.0, 0.75, 2.1};
    for (int c = 0; c < 4; ++c) {
        const double h0 = 0.42 - 0.15 * c;
        const double u = -0.31 + 0.22 * c;
        const double p1 = p1_cases[c];
        const double g_h = 0.87;

        double gh_prev = 0.0, gu = 0.0, gp1 = 0.0;
        alien_math::signed_mingru_bwd_step(h0, u, p1, g_h, gh_prev, gu, gp1);

        auto loss = [&](double hh, double uu, double pp1) {
            double hout = 0.0;
            alien_math::signed_mingru_fwd_step(hh, uu, pp1, hout);
            return g_h * hout;
        };

        expect_close("signed_mingru/g_h_prev", gh_prev, central_diff([&](double x) { return loss(x, u, p1); }, h0));
        expect_close("signed_mingru/g_u", gu, central_diff([&](double x) { return loss(h0, x, p1); }, u));
        expect_close("signed_mingru/g_p1", gp1, central_diff([&](double x) { return loss(h0, u, x); }, p1));

        // Float32 parity check (< 1e-4 vs double).
        float f_gh = 0.0f, f_gu = 0.0f, f_gp1 = 0.0f;
        alien_math::signed_mingru_bwd_step(
            static_cast<float>(h0), static_cast<float>(u), static_cast<float>(p1),
            static_cast<float>(g_h), f_gh, f_gu, f_gp1);
        expect_close("signed_mingru_f32/g_h_prev", f_gh, gh_prev, 1e-4, 1e-4);
        expect_close("signed_mingru_f32/g_u", f_gu, gu, 1e-4, 1e-4);
        expect_close("signed_mingru_f32/g_p1", f_gp1, gp1, 1e-4, 1e-4);
    }
}

void test_complex_oscillator() {
    const double hr0 = 0.55, hi0 = -0.37, ur = 0.24, ui = -0.61;
    const double p1_e = 0.45, p2_e = -0.82;
    const double g_hr = 0.73, g_hi = -0.41;

    double g_hr0 = 0.0, g_hi0 = 0.0, g_ur = 0.0, g_ui = 0.0, g_p1 = 0.0, g_p2 = 0.0;
    alien_math::complex_oscillator_bwd_step(
        hr0, hi0, ur, ui, p1_e, p2_e, g_hr, g_hi,
        g_hr0, g_hi0, g_ur, g_ui, g_p1, g_p2);

    auto loss = [&](double hr, double hi, double u_r, double u_i, double p1, double p2) {
        double hro = 0.0, hio = 0.0;
        alien_math::complex_oscillator_fwd_step(hr, hi, u_r, u_i, p1, p2, hro, hio);
        return g_hr * hro + g_hi * hio;
    };

    expect_close("complex_osc/g_hr_prev", g_hr0, central_diff([&](double x) { return loss(x, hi0, ur, ui, p1_e, p2_e); }, hr0));
    expect_close("complex_osc/g_hi_prev", g_hi0, central_diff([&](double x) { return loss(hr0, x, ur, ui, p1_e, p2_e); }, hi0));
    expect_close("complex_osc/g_ur", g_ur, central_diff([&](double x) { return loss(hr0, hi0, x, ui, p1_e, p2_e); }, ur));
    expect_close("complex_osc/g_ui", g_ui, central_diff([&](double x) { return loss(hr0, hi0, ur, x, p1_e, p2_e); }, ui));
    expect_close("complex_osc/g_p1_e", g_p1, central_diff([&](double x) { return loss(hr0, hi0, ur, ui, x, p2_e); }, p1_e));
    expect_close("complex_osc/g_p2_e", g_p2, central_diff([&](double x) { return loss(hr0, hi0, ur, ui, p1_e, x); }, p2_e));

    // Verify pure rotation preserves norm when u=0 and lam approaches 0.9995.
    double hro = 0.0, hio = 0.0;
    alien_math::complex_oscillator_fwd_step(hr0, hi0, 0.0, 0.0, 50.0, p2_e, hro, hio);
    const double n_in = std::sqrt(hr0 * hr0 + hi0 * hi0);
    const double n_out = std::sqrt(hro * hro + hio * hio);
    expect_close("complex_osc/norm_scaling", n_out, 0.9995 * n_in, 1e-6, 1e-6);
}

void test_nonlinear_coupled() {
    const double h0 = -0.48, u = 0.63, p1 = 0.51, p2 = -0.77, g_h = 0.92;
    double h1 = 0.0;
    alien_math::nonlinear_coupled_fwd_step(h0, u, p1, p2, h1);

    double gh0 = 0.0, gu = 0.0, gp1 = 0.0, gp2 = 0.0;
    alien_math::nonlinear_coupled_bwd_step(h0, u, p1, p2, h1, g_h, gh0, gu, gp1, gp2);

    auto loss = [&](double hh, double uu, double pp1, double pp2) {
        double hout = 0.0;
        alien_math::nonlinear_coupled_fwd_step(hh, uu, pp1, pp2, hout);
        return g_h * hout;
    };

    expect_close("nonlinear_coupled/g_h_prev", gh0, central_diff([&](double x) { return loss(x, u, p1, p2); }, h0));
    expect_close("nonlinear_coupled/g_u", gu, central_diff([&](double x) { return loss(h0, x, p1, p2); }, u));
    expect_close("nonlinear_coupled/g_p1", gp1, central_diff([&](double x) { return loss(h0, u, x, p2); }, p1));
    expect_close("nonlinear_coupled/g_p2", gp2, central_diff([&](double x) { return loss(h0, u, p1, x); }, p2));
}

void test_second_order_oscillator() {
    const double h0 = 0.35, v0 = -0.52, u = 0.71, p1 = -0.44, p2 = 0.68;
    const double g_h = 0.81, g_v = -0.39;

    double h1 = 0.0, v1 = 0.0;
    alien_math::second_order_oscillator_fwd_step(h0, v0, u, p1, p2, h1, v1);

    double gh0 = 0.0, gv0 = 0.0, gu = 0.0, gp1 = 0.0, gp2 = 0.0;
    alien_math::second_order_oscillator_bwd_step(
        h0, v0, u, p1, p2, v1, g_h, g_v, gh0, gv0, gu, gp1, gp2);

    auto loss = [&](double hh, double vv, double uu, double pp1, double pp2) {
        double ho = 0.0, vo = 0.0;
        alien_math::second_order_oscillator_fwd_step(hh, vv, uu, pp1, pp2, ho, vo);
        return g_h * ho + g_v * vo;
    };

    expect_close("second_order/g_h_prev", gh0, central_diff([&](double x) { return loss(x, v0, u, p1, p2); }, h0));
    expect_close("second_order/g_v_prev", gv0, central_diff([&](double x) { return loss(h0, x, u, p1, p2); }, v0));
    expect_close("second_order/g_u", gu, central_diff([&](double x) { return loss(h0, v0, x, p1, p2); }, u));
    expect_close("second_order/g_p1", gp1, central_diff([&](double x) { return loss(h0, v0, u, x, p2); }, p1));
    expect_close("second_order/g_p2", gp2, central_diff([&](double x) { return loss(h0, v0, u, p1, x); }, p2));
}

void test_bounded_rational() {
    const double h_cases[] = {0.0, -0.73, 1.25};
    const double p2_cases[] = {-15.0, 0.3, 15.0};
    for (int c = 0; c < 3; ++c) {
        const double h0 = h_cases[c];
        const double u = 0.54 - 0.3 * c;
        const double p1 = -0.62 + 0.5 * c;
        const double p2 = p2_cases[c];
        const double g_h = 0.67;

        double gh0 = 0.0, gu = 0.0, gp1 = 0.0, gp2 = 0.0;
        alien_math::bounded_rational_bwd_step(h0, u, p1, p2, g_h, gh0, gu, gp1, gp2);

        auto loss = [&](double hh, double uu, double pp1, double pp2) {
            double ho = 0.0;
            alien_math::bounded_rational_fwd_step(hh, uu, pp1, pp2, ho);
            return g_h * ho;
        };

        expect_close("bounded_rational/g_h_prev", gh0, central_diff([&](double x) { return loss(x, u, p1, p2); }, h0));
        expect_close("bounded_rational/g_u", gu, central_diff([&](double x) { return loss(h0, x, p1, p2); }, u));
        expect_close("bounded_rational/g_p1", gp1, central_diff([&](double x) { return loss(h0, u, x, p2); }, p1));
        expect_close("bounded_rational/g_p2", gp2, central_diff([&](double x) { return loss(h0, u, p1, x); }, p2));
    }
}

void test_vec_multistep_bptt() {
    // Unroll T=10 steps for second_order_oscillator and verify BPTT matches finite diff.
    constexpr int T = 10;
    std::vector<double> u(T), p1(T), p2(T), gy(T), h_cache(T), v_cache(T);
    for (int t = 0; t < T; ++t) {
        u[t] = det_val(10 + t);
        p1[t] = det_val(30 + t);
        p2[t] = det_val(50 + t);
        gy[t] = det_val(70 + t);
    }
    double h_init = 0.27, v_init = -0.19;
    const double g_hf = 0.44, g_vf = -0.33;

    auto eval_loss = [&](double h0, double v0, const std::vector<double>& uu,
                         const std::vector<double>& pp1, const std::vector<double>& pp2) {
        double h = h0, v = v0;
        double acc = 0.0;
        for (int t = 0; t < T; ++t) {
            double hn = 0.0, vn = 0.0;
            alien_math::second_order_oscillator_fwd_step(h, v, uu[t], pp1[t], pp2[t], hn, vn);
            h = hn;
            v = vn;
            acc += gy[t] * h;
        }
        return acc + g_hf * h + g_vf * v;
    };

    // Forward caching
    double h = h_init, v = v_init;
    for (int t = 0; t < T; ++t) {
        double hn = 0.0, vn = 0.0;
        alien_math::second_order_oscillator_fwd_step(h, v, u[t], p1[t], p2[t], hn, vn);
        h = hn;
        v = vn;
        h_cache[t] = h;
        v_cache[t] = v;
    }

    // Backward BPTT
    double g_h_next = g_hf, g_v_next = g_vf;
    std::vector<double> gu(T), gp1(T), gp2(T);
    for (int t = T - 1; t >= 0; --t) {
        const double hp = (t > 0) ? h_cache[t - 1] : h_init;
        const double vp = (t > 0) ? v_cache[t - 1] : v_init;
        double ghp = 0.0, gvp = 0.0;
        alien_math::second_order_oscillator_bwd_step(
            hp, vp, u[t], p1[t], p2[t], v_cache[t],
            gy[t] + g_h_next, g_v_next, ghp, gvp, gu[t], gp1[t], gp2[t]);
        g_h_next = ghp;
        g_v_next = gvp;
    }

    expect_close("bptt_2nd/g_h_init", g_h_next, central_diff([&](double x) { return eval_loss(x, v_init, u, p1, p2); }, h_init));
    expect_close("bptt_2nd/g_v_init", g_v_next, central_diff([&](double x) { return eval_loss(h_init, x, u, p1, p2); }, v_init));
    for (int t = 0; t < T; ++t) {
        auto u_copy = u;
        expect_close("bptt_2nd/g_u", gu[t], central_diff([&](double x) { u_copy[t] = x; return eval_loss(h_init, v_init, u_copy, p1, p2); }, u[t]));
        auto p1_copy = p1;
        expect_close("bptt_2nd/g_p1", gp1[t], central_diff([&](double x) { p1_copy[t] = x; return eval_loss(h_init, v_init, u, p1_copy, p2); }, p1[t]));
        auto p2_copy = p2;
        expect_close("bptt_2nd/g_p2", gp2[t], central_diff([&](double x) { p2_copy[t] = x; return eval_loss(h_init, v_init, u, p1, p2_copy); }, p2[t]));
    }
}

void test_rot2d_pair() {
    const double x0 = 0.72, x1 = -0.45, aux0 = 0.63;
    const double gy0 = -0.31, gy1 = 0.88;
    double y0 = 0.0, y1 = 0.0;
    alien_math::rot2d_apply_pair(x0, x1, aux0, y0, y1);

    double gx0 = 0.0, gx1 = 0.0, gtheta = 0.0;
    alien_math::rot2d_bwd_pair(y0, y1, aux0, gy0, gy1, gx0, gx1, gtheta);
    const double t = std::tanh(aux0);
    const double gaux0 = gtheta * alien_math::alien_pi<double>() * (1.0 - t * t);

    auto loss = [&](double a, double b, double c) {
        double o0 = 0.0, o1 = 0.0;
        alien_math::rot2d_apply_pair(a, b, c, o0, o1);
        return gy0 * o0 + gy1 * o1;
    };

    expect_close("rot2d/g_x0", gx0, central_diff([&](double z) { return loss(z, x1, aux0); }, x0));
    expect_close("rot2d/g_x1", gx1, central_diff([&](double z) { return loss(x0, z, aux0); }, x1));
    expect_close("rot2d/g_aux0", gaux0, central_diff([&](double z) { return loss(x0, x1, z); }, aux0));
}

void normalize_vec(std::vector<double>& v) {
    double s = 0.0;
    for (double x : v) s += x * x;
    const double inv = 1.0 / std::sqrt(s + 1e-6);
    for (double& x : v) x *= inv;
}

void test_matrix_memory_all_modes() {
    constexpr int d = 8;
    constexpr int dd = d * d;
    const char* mode_names[5] = {
        "householder_delta",
        "nonlinear_delta_tanh",
        "oja_hebbian",
        "rotational_delta",
        "gated_outer_forget",
    };

    for (int mode = 0; mode < 5; ++mode) {
        std::vector<double> S_prev(dd), q(d), k(d), v(d), aux(d), g_y(d), G_next(dd);
        for (int i = 0; i < dd; ++i) {
            S_prev[i] = 0.35 * det_val(100 * mode + i);
            G_next[i] = 0.45 * det_val(200 * mode + i + 7);
        }
        for (int i = 0; i < d; ++i) {
            q[i] = det_val(300 * mode + i + 1);
            k[i] = det_val(400 * mode + i + 3);
            v[i] = det_val(500 * mode + i + 5);
            aux[i] = det_val(600 * mode + i + 9);
            g_y[i] = det_val(700 * mode + i + 11);
        }
        normalize_vec(q);
        normalize_vec(k);
        const double lam = 0.87;
        const double beta = 1.43;

        std::vector<double> S_new(dd), y(d);
        alien_math::matrix_memory_step_fwd(
            mode, d, S_prev.data(), q.data(), k.data(), v.data(),
            lam, beta, aux.data(), S_new.data(), y.data());

        std::vector<double> G_prev(dd), g_q(d), g_k(d), g_v(d), g_aux(d);
        double g_lam = 0.0, g_beta = 0.0;
        alien_math::matrix_memory_step_bwd(
            mode, d, S_prev.data(), S_new.data(), q.data(), k.data(), v.data(),
            lam, beta, aux.data(), g_y.data(), G_next.data(),
            G_prev.data(), g_q.data(), g_k.data(), g_v.data(),
            g_lam, g_beta, g_aux.data());

        auto eval_loss = [&](const std::vector<double>& Sp, const std::vector<double>& qq,
                             const std::vector<double>& kk, const std::vector<double>& vv,
                             double ll, double bb, const std::vector<double>& aa) {
            std::vector<double> Sn(dd), yy(d);
            alien_math::matrix_memory_step_fwd(
                mode, d, Sp.data(), qq.data(), kk.data(), vv.data(),
                ll, bb, aa.data(), Sn.data(), yy.data());
            double acc = 0.0;
            for (int i = 0; i < d; ++i) acc += g_y[i] * yy[i];
            for (int i = 0; i < dd; ++i) acc += G_next[i] * Sn[i];
            return acc;
        };

        char label[128];
        std::snprintf(label, sizeof(label), "mat/%s/g_lam", mode_names[mode]);
        expect_close(label, g_lam, central_diff([&](double x) { return eval_loss(S_prev, q, k, v, x, beta, aux); }, lam));

        std::snprintf(label, sizeof(label), "mat/%s/g_beta", mode_names[mode]);
        expect_close(label, g_beta, central_diff([&](double x) { return eval_loss(S_prev, q, k, v, lam, x, aux); }, beta));

        for (int i = 0; i < d; ++i) {
            auto qc = q;
            std::snprintf(label, sizeof(label), "mat/%s/g_q[%d]", mode_names[mode], i);
            expect_close(label, g_q[i], central_diff([&](double x) { qc[i] = x; return eval_loss(S_prev, qc, k, v, lam, beta, aux); }, q[i]));

            auto kc = k;
            std::snprintf(label, sizeof(label), "mat/%s/g_k[%d]", mode_names[mode], i);
            expect_close(label, g_k[i], central_diff([&](double x) { kc[i] = x; return eval_loss(S_prev, q, kc, v, lam, beta, aux); }, k[i]));

            auto vc = v;
            std::snprintf(label, sizeof(label), "mat/%s/g_v[%d]", mode_names[mode], i);
            expect_close(label, g_v[i], central_diff([&](double x) { vc[i] = x; return eval_loss(S_prev, q, k, vc, lam, beta, aux); }, v[i]));

            auto ac = aux;
            std::snprintf(label, sizeof(label), "mat/%s/g_aux[%d]", mode_names[mode], i);
            expect_close(label, g_aux[i], central_diff([&](double x) { ac[i] = x; return eval_loss(S_prev, q, k, v, lam, beta, ac); }, aux[i]));
        }

        // Check representative entries of G_prev (every entry for full coverage).
        for (int idx = 0; idx < dd; ++idx) {
            auto Sc = S_prev;
            std::snprintf(label, sizeof(label), "mat/%s/G_prev[%d]", mode_names[mode], idx);
            expect_close(label, G_prev[idx], central_diff([&](double x) { Sc[idx] = x; return eval_loss(Sc, q, k, v, lam, beta, aux); }, S_prev[idx]));
        }

        // Verify float32 step_fwd and step_bwd agree with double within 1e-4.
        std::vector<float> fSp(S_prev.begin(), S_prev.end()), fq(q.begin(), q.end()),
            fk(k.begin(), k.end()), fv(v.begin(), v.end()), faux(aux.begin(), aux.end()),
            fgy(g_y.begin(), g_y.end()), fGn(G_next.begin(), G_next.end());
        std::vector<float> fSn(dd), fy(d), fGp(dd), fgq(d), fgk(d), fgv(d), fgaux(d);
        float fglam = 0.0f, fgbeta = 0.0f;
        alien_math::matrix_memory_step_fwd(
            mode, d, fSp.data(), fq.data(), fk.data(), fv.data(),
            static_cast<float>(lam), static_cast<float>(beta), faux.data(), fSn.data(), fy.data());
        alien_math::matrix_memory_step_bwd(
            mode, d, fSp.data(), fSn.data(), fq.data(), fk.data(), fv.data(),
            static_cast<float>(lam), static_cast<float>(beta), faux.data(), fgy.data(), fGn.data(),
            fGp.data(), fgq.data(), fgk.data(), fgv.data(), fglam, fgbeta, fgaux.data());

        std::snprintf(label, sizeof(label), "mat_f32/%s/g_lam", mode_names[mode]);
        expect_close(label, fglam, g_lam, 1e-4, 1e-4);
        std::snprintf(label, sizeof(label), "mat_f32/%s/g_beta", mode_names[mode]);
        expect_close(label, fgbeta, g_beta, 1e-4, 1e-4);
        for (int i = 0; i < d; ++i) {
            std::snprintf(label, sizeof(label), "mat_f32/%s/y[%d]", mode_names[mode], i);
            expect_close(label, fy[i], y[i], 1e-4, 1e-4);
            std::snprintf(label, sizeof(label), "mat_f32/%s/g_k[%d]", mode_names[mode], i);
            expect_close(label, fgk[i], g_k[i], 1e-4, 1e-4);
        }
    }
}

void test_rms_norm_silu() {
    constexpr int d = 12;
    const double eps = 1e-6;
    std::vector<double> x(d), w(d), gy(d);
    for (int i = 0; i < d; ++i) {
        x[i] = det_val(900 + i);
        w[i] = 0.8 + 0.3 * det_val(950 + i);
        gy[i] = det_val(990 + i);
    }

    // With weight
    std::vector<double> gx(d, 0.0), gw(d, 0.0);
    alien_math::rms_norm_silu_row_bwd(d, x.data(), w.data(), gy.data(), eps, gx.data(), gw.data());

    auto loss_w = [&](const std::vector<double>& xx, const std::vector<double>& ww) {
        std::vector<double> yy(d);
        alien_math::rms_norm_silu_row_fwd(d, xx.data(), ww.data(), eps, yy.data());
        double acc = 0.0;
        for (int i = 0; i < d; ++i) acc += gy[i] * yy[i];
        return acc;
    };

    for (int i = 0; i < d; ++i) {
        auto xc = x;
        expect_close("rms_norm_silu/g_x", gx[i], central_diff([&](double z) { xc[i] = z; return loss_w(xc, w); }, x[i]));
        auto wc = w;
        expect_close("rms_norm_silu/g_w", gw[i], central_diff([&](double z) { wc[i] = z; return loss_w(x, wc); }, w[i]));
    }

    // Without weight (nullptr)
    std::vector<double> gx_nw(d, 0.0);
    alien_math::rms_norm_silu_row_bwd(d, x.data(), static_cast<const double*>(nullptr), gy.data(), eps, gx_nw.data(), static_cast<double*>(nullptr));
    auto loss_nw = [&](const std::vector<double>& xx) {
        std::vector<double> yy(d);
        alien_math::rms_norm_silu_row_fwd(d, xx.data(), static_cast<const double*>(nullptr), eps, yy.data());
        double acc = 0.0;
        for (int i = 0; i < d; ++i) acc += gy[i] * yy[i];
        return acc;
    };
    for (int i = 0; i < d; ++i) {
        auto xc = x;
        expect_close("rms_norm_silu_noweight/g_x", gx_nw[i], central_diff([&](double z) { xc[i] = z; return loss_nw(xc); }, x[i]));
    }
}

}  // namespace

int main() {
    test_signed_mingru();
    test_complex_oscillator();
    test_nonlinear_coupled();
    test_second_order_oscillator();
    test_bounded_rational();
    test_vec_multistep_bptt();
    test_rot2d_pair();
    test_matrix_memory_all_modes();
    test_rms_norm_silu();

    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED: %d / %d C++ alien_math checks failed.\n", g_failures, g_checks);
        return EXIT_FAILURE;
    }
    std::printf("PASS: all %d C++17 alien_math.cuh forward/backward finite-difference checks succeeded (< 1e-4).\n", g_checks);
    return EXIT_SUCCESS;
}
