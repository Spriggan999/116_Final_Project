// net_solution.cpp: minimal viobench solution running one generated student network (enc_net.h from quant/netgen.py).
// Harness control through the IMU buffer (imu[3] == 12345): work items [imu[1], imu[2]) run this step.
// Without the magic value (e.g. `viobench check`, real episodes) the whole network runs once per step (NET_EVERY_STEP, default 1).
#include "viobench_abi.h"
#include <stdlib.h>
#include "enc_net.h"
#ifndef NET_EVERY_STEP
#define NET_EVERY_STEP 1
#endif
extern "C" {
int32_t abi_version(void) { return VIOBENCH_ABI_VERSION; }
void* alloc(uint32_t n) { return malloc(n + 64); }
__attribute__((export_name("dbg_tensor"))) void* dbg_tensor(int k) { return enc_tensor(k); }
__attribute__((export_name("dbg_tail"))) const float* dbg_tail(void) { return enc_tail(); }
int32_t init(const char*, uint32_t) { return VIOBENCH_STATUS_OK; }
int32_t step(double t, const uint8_t* frame, const double* imu, int32_t n, double* out) {
    if (n >= 1 && imu[3] == 12345.0) { const int i0 = (int)imu[1], i1 = (int)imu[2]; if (i0 >= 0 && i1 <= ENC_ITEMS && i0 < i1) enc_run(frame, i0, i1); }
    else if (NET_EVERY_STEP) enc_run(frame, 0, ENC_ITEMS);
    for (int i = 0; i < VIOBENCH_STATE_VALUES; i++) out[i] = 0;
    out[6] = 1; out[0] = 1e-4 * enc_out(ENC_OUT_H / 2, ENC_OUT_W / 2)[0];   // keep the network observable
    return VIOBENCH_STATUS_OK;
}
}
