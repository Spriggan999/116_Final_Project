// probe: does the official sandbox accept relaxed SIMD? what does one instruction cost?
#include "viobench_abi.h"
#include <stdlib.h>
#include <wasm_simd128.h>
static int16_t A[4096], W[4096]; static int8_t A8[4096], W8[4096]; static int32_t O[64];
extern "C" {
int32_t abi_version(void) { return VIOBENCH_ABI_VERSION; }
void* alloc(uint32_t n) { return malloc(n); }
int32_t init(const char*, uint32_t) { for (int i = 0; i < 4096; i++) { A[i] = (i * 37) % 251; W[i] = (i * 91) % 127 - 63; A8[i] = (i * 37) % 127; W8[i] = (i * 91) % 127 - 63; } return 0; }
int32_t step(double t, const uint8_t* frame, const double* imu, int32_t n, double* out) {
    int op = (int)imu[1], reps = (int)imu[2]; if (reps < 0 || reps > 100000) reps = 0;
    v128_t acc = wasm_i32x4_splat(0);
    if (op == 1) for (int r = 0; r < reps; r++) for (int i = 0; i < 4096; i += 8) acc = wasm_i32x4_add(acc, wasm_i32x4_dot_i16x8(wasm_v128_load(A + i), wasm_v128_load(W + i)));
#ifdef __wasm_relaxed_simd__
    if (op == 2) for (int r = 0; r < reps; r++) for (int i = 0; i < 4096; i += 16) acc = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(wasm_v128_load(W8 + i), wasm_v128_load(A8 + i), acc);
#endif
    wasm_v128_store(O, acc);
    for (int i = 0; i < 13; i++) out[i] = 0; out[6] = 1; out[0] = O[0] + O[1] + O[2] + O[3];
    return 0;
}
}
