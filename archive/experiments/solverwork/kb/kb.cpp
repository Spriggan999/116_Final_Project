#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstddef>
#include <wasm_simd128.h>
#ifndef NX
#define NX 107
#endif
#define CHOL8 1
#define CHOL_MP 1
#define SOLVE_FAST 1
#define PIPE_SCHED 2
#define MP_RL 1
#include "kern.inc"
alignas(16) static double H[NX * NX], H0[NX * NX], b[NX];
extern "C" {
__attribute__((export_name("hptr"))) double* hptr() { return H0; }
__attribute__((export_name("bptr"))) double* bptr() { return b; }
__attribute__((export_name("reset"))) void reset(int n) { for (int i = 0; i < n * NX; i++) H[i] = H0[i]; }
__attribute__((export_name("chol64"))) int chol64(int n) { for (int j = 0; j < n; j++) if (!chol4r<NX>(H, n, j, j + 1)) return 0; return 1; }
__attribute__((export_name("solve64"))) void solve64(int n) { chol_solve(H, n, NX, b); }
__attribute__((export_name("solvef"))) void solvef(int n) { chol_solve_fast<NX>(H, n, b); }
__attribute__((export_name("mpsetup"))) void mpsetup(int n) { mp_setup(H, n); }
__attribute__((export_name("mpchol"))) void mpchol(int n) { for (int j = 0; j < n; j++) mp_col(n, j); }
__attribute__((export_name("rlsetup"))) void rlsetup(int n) { mp_setup_rl(H, n); }
__attribute__((export_name("rlpanel"))) int rlpanel(int n, int j) { return mp_panel(n, j); }
__attribute__((export_name("rlchol"))) void rlchol(int n) { for (int j = 0; j < n;) j += mp_panel(n, j); }
__attribute__((export_name("mpprec"))) void mpprec(int n) { mp_prec(n, b, mp_z); }
__attribute__((export_name("mpmatvec"))) void mpmatvec(int n) { mp_matvec(H, n, b, mp_q); }
__attribute__((export_name("mpsolve"))) int mpsolve(int n) { return mp_solve(H, n, b); }
}
