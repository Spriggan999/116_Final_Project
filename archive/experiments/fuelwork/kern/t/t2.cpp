#include <cstdint>
#include <cstring>
static const int NX = 107, LQ = 116;
static inline uint64_t skf_bits(double v) { uint64_t b; std::memcpy(&b, &v, 8); return b; }
template <int LA, bool CK> static inline bool skf_tr(double* d, const double* q, int lb) {
    uint64_t acc = 0;
#pragma clang loop vectorize(disable) unroll(disable)
    for (int u = 0; u < lb; u++, q += NX, d++) {
#pragma clang loop unroll(full)
        for (int t = 0; t < LA; t++) { const double v = q[t]; d[t * LQ] = v; if (CK) acc |= skf_bits(v); }
    }
    return acc != 0;
}
template <int LB, bool CK> static inline bool skf_cp(double* d, const double* q, int la) {
    uint64_t acc = 0;
#pragma clang loop vectorize(disable) unroll(disable)
    for (int t = 0; t < la; t++, q += NX, d += LQ) {
#pragma clang loop unroll(full)
        for (int u = 0; u < LB; u++) { const double v = q[u]; d[u] = v; if (CK) acc |= skf_bits(v); }
    }
    return acc != 0;
}
extern "C" __attribute__((noinline)) bool tr6(double* d, const double* q, int lb) { return skf_tr<6,false>(d,q,lb); }
extern "C" __attribute__((noinline)) bool cp6(double* d, const double* q, int la) { return skf_cp<6,false>(d,q,la); }
