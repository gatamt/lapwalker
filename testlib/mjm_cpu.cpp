// CPU build of the engine core, for tests: the same source text the GPU runs, as a shared library.
// Built twice: double (to check the logic against MuJoCo to many digits) and float (the GPU's arithmetic).
#include "mjm_core.h"

extern "C" {

int mjm_real_size(void) { return (int)sizeof(real); }

// stage: how far to run a tick: 1 kinematics, 2 mass matrix, 3 collision, 4 smooth forces, 5 constraint rows,
// 6 solver, 7 integration (a full tick). Earlier stages leave their results in the working memory.
void mjm_run(const real *mf, const int *mi, real *wp, real *st, real *ws, int *wi, int nworld, int nticks, int stage) {
  for (int w = 0; w < nworld; w++) {
    MjmCtx c;
    c.mf = mf; c.mi = mi;
    c.wp = wp + (long)w * MJM_NP; c.st = st + (long)w * MJM_NST;
    c.ws = ws + (long)w * MJM_NWS; c.wi = wi + (long)w * MJM_NWI;
    for (int t = 0; t < nticks; t++) mjm_step_until(c, stage);
  }
}

// Cost and its gradient at a given acceleration, for worlds whose constraint rows are built (stage >= 5):
// the test of "is this acceleration a solution of the engine's problem".
void mjm_eval(const real *mf, const int *mi, real *wp, real *st, real *ws, int *wi, int nworld, const real *qacc,
              real *cost, real *grad) {
  for (int w = 0; w < nworld; w++) {
    MjmCtx c;
    c.mf = mf; c.mi = mi;
    c.wp = wp + (long)w * MJM_NP; c.st = st + (long)w * MJM_NST;
    c.ws = ws + (long)w * MJM_NWS; c.wi = wi + (long)w * MJM_NWI;
    for (int i = 0; i < MJM_NV; i++) c.ws[MJM_W_QACC + i] = qacc[(long)w * MJM_NV + i];
    cost[w] = mjm_cost(c);
    for (int i = 0; i < MJM_NV; i++)
      grad[(long)w * MJM_NV + i] = c.ws[MJM_W_MA + i] - c.ws[MJM_W_QFRC_SMOOTH + i] - c.ws[MJM_W_QFRC_CON + i];
  }
}

}
