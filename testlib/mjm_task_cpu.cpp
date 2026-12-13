// The task framework (task/mjt_framework.h) with the physics under it, built for the CPU as a shared library:
// the same source text the GPU runs. tools/try_task.py uses it to run a task on the CPU, where printf works.
#include <cstdio>

#include "mjt_framework.h"

extern "C" {

struct MjtArrays {  // per-robot arrays are (robots x size). mf, mi and bank are shared
  const real *mf;
  const int *mi;
  real *wp, *st, *ws;
  int *wi;
  real *ts;
  int *ti;
  real *out;
  const real *robot;  // (robots x MJT_NROBOT)
  const real *bank;   // (nbank x NQ)
  int nbank, evaluation;
};

static MjtCtx mjt_ctx(const MjtArrays *a, long k) {
  MjtCtx t;
  t.c.mf = a->mf;
  t.c.mi = a->mi;
  t.c.wp = a->wp + k * MJM_NP;
  t.c.st = a->st + k * MJM_NST;
  t.c.ws = a->ws + k * MJM_NWS;
  t.c.wi = a->wi + k * MJM_NWI;
  t.ts = a->ts + k * MJT_NTS;
  t.ti = a->ti + k * MJT_NTI;
  t.out = a->out + k * MJT_NOUT;
  t.robot = a->robot + k * MJT_NROBOT;
  t.bank = a->bank;
  t.nbank = a->nbank;
  t.evaluation = a->evaluation;
  return t;
}

int mjt_real_size(void) { return (int)sizeof(real); }

void mjt_cpu_start(const MjtArrays *a, int robots, real *obs, unsigned seed, int random_age) {
  for (int k = 0; k < robots; k++) mjt_start(mjt_ctx(a, k), obs + (long)k * MJT_NCRITIC, seed, (mjt_u32)k, random_age);
  fflush(stdout);
}

// one policy step of every robot: action is (robots x MJT_NACT), obs gets the next observations
void mjt_cpu_step(const MjtArrays *a, int robots, real *action, real *obs) {
  for (int k = 0; k < robots; k++) mjt_step(mjt_ctx(a, k), action + (long)k * MJT_NACT, obs + (long)k * MJT_NCRITIC);
  fflush(stdout);
}

}
