// bench_solution.cpp: minimal viobench solution that runs one kernel case per step (fuel measurement + exactness checks).
// The harness selects the case through the IMU buffer: imu[3] == 12345 (magic), imu[1] = case id, imu[2] = rows. Any other
// input (e.g. `viobench check`) runs nothing and returns the identity pose.
#include "viobench_abi.h"
#include <stdlib.h>
#include "enc_kernel.h"
alignas(16) static uint8_t INB[1 << 21];
alignas(16) static uint8_t OUTB[1 << 21];
#include "bench_cases.h"
extern "C" {
int32_t abi_version(void) { return VIOBENCH_ABI_VERSION; }
void* alloc(uint32_t n) { return malloc(n + 64); }
__attribute__((export_name("dbg_in"))) uint8_t* dbg_in(void) { return INB; }
__attribute__((export_name("dbg_out"))) uint8_t* dbg_out(void) { return OUTB; }
int32_t init(const char*, uint32_t) { return VIOBENCH_STATUS_OK; }
int32_t step(double t, const uint8_t* frame, const double* imu, int32_t n, double* out) {
    if (n >= 1 && imu[3] == 12345.0) { const int id = (int)imu[1], rows = (int)imu[2]; if (rows > 0 && rows <= 240) run_case(id, rows, frame); }
    for (int i = 0; i < VIOBENCH_STATE_VALUES; i++) out[i] = 0; out[6] = 1;
    return VIOBENCH_STATUS_OK;
}
}
