// The engine on the GPU: one thread per world, each running whole physics ticks of engine/mjm_core.h.
// The task kernel (mjm_task_kernel.metal) is what training runs. This one runs the bare physics, for the
// tests and for timing.
//
// A world's data stays in the device buffers by default. The build switch MJM_WORLD_IN_THREAD_MEMORY copies
// it into the thread's own memory for the duration of the kernel instead. That makes kinematics and the mass
// matrix several times faster but the solver and the shape tests slower, and it lost overall on the models
// it was tried with. It is kept for experiments with other models.
#include "mjm_core.h"

// cfg[0] = number of worlds, cfg[1] = ticks to run, cfg[2] = stage to stop each tick after (7 = whole tick),
// cfg[3] = thread-memory build only: 1 copies the working memory out to ws and wi when done (tests)
kernel void mjm_step_kernel(constant real *mf [[buffer(0)]], constant int *mi [[buffer(1)]],
                            device real *wp [[buffer(2)]], device real *st [[buffer(3)]],
                            device real *ws [[buffer(4)]], device int *wi [[buffer(5)]],
                            constant uint *cfg [[buffer(6)]], uint gid [[thread_position_in_grid]]) {
  if (gid >= cfg[0]) return;
  uint ticks = cfg[1];
  int stage = (int)cfg[2];
  MjmCtx c;
  c.mf = mf;
  c.mi = mi;
#ifndef MJM_WORLD_IN_THREAD_MEMORY
  c.wp = wp + gid * MJM_NP;
  c.st = st + gid * MJM_NST;
  c.ws = ws + gid * MJM_NWS;
  c.wi = wi + gid * MJM_NWI;
  for (uint t = 0; t < ticks; t++) mjm_step_until(c, stage);
#else
  real params[MJM_NP], state[MJM_NST], work[MJM_NWS];
  int iwork[MJM_NWI];
  device real *world_params = wp + gid * MJM_NP;
  device real *world_state = st + gid * MJM_NST;
  for (int i = 0; i < MJM_NP; i++) params[i] = world_params[i];
  for (int i = 0; i < MJM_NST; i++) state[i] = world_state[i];
  c.wp = params;
  c.st = state;
  c.ws = work;
  c.wi = iwork;
  for (uint t = 0; t < ticks; t++) mjm_step_until(c, stage);
  for (int i = 0; i < MJM_NST; i++) world_state[i] = state[i];
  if (cfg[3] != 0) {
    device real *out = ws + gid * MJM_NWS;
    device int *iout = wi + gid * MJM_NWI;
    for (int i = 0; i < MJM_NWS; i++) out[i] = work[i];
    for (int i = 0; i < MJM_NWI; i++) iout[i] = iwork[i];
  }
#endif
}
