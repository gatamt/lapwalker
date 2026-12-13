// The task on the GPU: one thread per robot, each running a whole policy step of task/mjt_framework.h
// (the physics ticks with the task's control, the record, a new episode when one ended, the next observation).
//
// cfg: [0] robots, [1] 1 = evaluation, [2] start states in the bank, [3] the run's seed (start only),
//      [4] 1 = the first episodes start at a random age (start only)
#include "mjt_framework.h"

static MjtCtx mjt_world(constant real *mf, constant int *mi, device real *wp, device real *st, device real *ws, device int *wi,
                        device real *ts, device int *ti, device real *out, constant real *bank, constant real *robot,
                        constant uint *cfg, uint gid) {
  MjtCtx t;
  t.c.mf = mf;
  t.c.mi = mi;
  t.c.wp = wp + gid * MJM_NP;
  t.c.st = st + gid * MJM_NST;
  t.c.ws = ws + gid * MJM_NWS;
  t.c.wi = wi + gid * MJM_NWI;
  t.ts = ts + gid * MJT_NTS;
  t.ti = ti + gid * MJT_NTI;
  t.out = out + gid * MJT_NOUT;
  t.robot = robot + gid * MJT_NROBOT;
  t.bank = bank;
  t.nbank = (int)cfg[2];
  t.evaluation = (int)cfg[1];
  return t;
}

kernel void mjt_start_kernel(constant real *mf [[buffer(0)]], constant int *mi [[buffer(1)]], device real *wp [[buffer(2)]],
                             device real *st [[buffer(3)]], device real *ws [[buffer(4)]], device int *wi [[buffer(5)]],
                             device real *ts [[buffer(6)]], device int *ti [[buffer(7)]], device real *out [[buffer(8)]],
                             device real *obs [[buffer(9)]], constant real *bank [[buffer(10)]], constant real *robot [[buffer(11)]],
                             constant uint *cfg [[buffer(12)]], uint gid [[thread_position_in_grid]]) {
  if (gid >= cfg[0]) return;
  MjtCtx t = mjt_world(mf, mi, wp, st, ws, wi, ts, ti, out, bank, robot, cfg, gid);
  mjt_start(t, obs + gid * MJT_NCRITIC, cfg[3], gid, (int)cfg[4]);
}

// out and obs point at this step's row of the rollout: the record goes to out, the next observation to obs.
// action: the policy's outputs per robot (MJT_NACT numbers, not clamped).
kernel void mjt_step_kernel(constant real *mf [[buffer(0)]], constant int *mi [[buffer(1)]], device real *wp [[buffer(2)]],
                            device real *st [[buffer(3)]], device real *ws [[buffer(4)]], device int *wi [[buffer(5)]],
                            device real *ts [[buffer(6)]], device int *ti [[buffer(7)]], device real *out [[buffer(8)]],
                            device real *obs [[buffer(9)]], constant real *bank [[buffer(10)]], constant real *robot [[buffer(11)]],
                            device real *action [[buffer(12)]], constant uint *cfg [[buffer(13)]],
                            uint gid [[thread_position_in_grid]]) {
  if (gid >= cfg[0]) return;
  MjtCtx t = mjt_world(mf, mi, wp, st, ws, wi, ts, ti, out, bank, robot, cfg, gid);
  mjt_step(t, action + gid * MJT_NACT, obs + gid * MJT_NCRITIC);
}
