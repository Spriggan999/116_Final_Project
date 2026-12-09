#include <wasm_simd128.h>
extern "C" __attribute__((export_name("f"))) void f(const double* h, const double* D, double di, float* l, int n) {
    const v128_t Di = wasm_f64x2_splat(di);
    for (int k = 0; k + 4 <= n; k += 4) {
        v128_t a = wasm_f32x4_demote_f64x2_zero(wasm_f64x2_mul(wasm_f64x2_mul(wasm_v128_load(h + k), Di), wasm_v128_load(D + k)));
        v128_t b = wasm_f32x4_demote_f64x2_zero(wasm_f64x2_mul(wasm_f64x2_mul(wasm_v128_load(h + k + 2), Di), wasm_v128_load(D + k + 2)));
        wasm_v128_store(l + k, wasm_i32x4_shuffle(a, b, 0, 1, 4, 5));
    }
}
