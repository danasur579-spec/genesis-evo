// Host-side C++17 compatibility shim for compiling CUDA math headers (alien_math.cuh)
// strictly under `g++ -std=c++17 -O2 -Wall -Wextra -Werror` without nvcc.
#ifndef GENESIS_EVO_TESTS_CUDA_CPU_HARNESS_H_
#define GENESIS_EVO_TESTS_CUDA_CPU_HARNESS_H_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

#ifndef __CUDACC__

#ifndef __host__
#define __host__
#endif

#ifndef __device__
#define __device__
#endif

#ifndef __forceinline__
#define __forceinline__ inline
#endif

#ifndef __global__
#define __global__
#endif

#ifndef __shared__
#define __shared__
#endif

#ifndef __restrict__
#define __restrict__
#endif

// Common CUDA math intrinsics mapped to standard C++17 math on CPU.
inline float rsqrtf(float x) {
    return 1.0f / std::sqrt(x);
}

inline double rsqrt(double x) {
    return 1.0 / std::sqrt(x);
}

inline float __expf(float x) {
    return std::exp(x);
}

inline float __fmaf_rn(float a, float b, float c) {
    return std::fma(a, b, c);
}

inline void __sincosf(float x, float* sptr, float* cptr) {
    *sptr = std::sin(x);
    *cptr = std::cos(x);
}

inline float __saturatef(float x) {
    return x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x);
}

#endif  // __CUDACC__

namespace genesis_test {

inline bool check_close(
    const char* label,
    double actual,
    double expected,
    double atol = 1e-4,
    double rtol = 1e-4) {
    const double diff = std::fabs(actual - expected);
    const double tol = atol + rtol * std::fabs(expected);
    if (!std::isfinite(actual) || !std::isfinite(expected) || diff > tol) {
        std::fprintf(
            stderr,
            "[FAIL] %s: actual=%.8e expected=%.8e diff=%.8e tol=%.8e\n",
            label,
            actual,
            expected,
            diff,
            tol);
        return false;
    }
    return true;
}

}  // namespace genesis_test

#endif  // GENESIS_EVO_TESTS_CUDA_CPU_HARNESS_H_
