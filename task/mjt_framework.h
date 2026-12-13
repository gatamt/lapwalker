// The task framework: one policy step of one robot, built around the task's own functions (the hooks).
//
// A task is a task.json (its observations, actions, rewards, metrics, parameters and memory) and a C file
// with the hooks below. tools/compile_task.py turns task.json into mjt_task_model.h. This file includes
// that header, then the task's C file, then builds the policy step from the hooks. Metal compiles it for
// training (one GPU thread per robot) and clang compiles it for the tests on the CPU.
//
// The hooks, in the order a policy step calls them:
//   void task_action(MjtCtx t, MJM_DEV real *action)   the policy's MJT_NACT outputs for this step, not clamped
//   void task_control(MjtCtx t, int tick)               before each physics tick: set the joint torques
//   void task_after_tick(MjtCtx t, int tick)            after each physics tick: that tick's contacts are readable
//   int  task_evaluate(MjtCtx t, MJM_DEV real *terms, MJM_DEV real *metrics)
//                                                       after the last tick: the reward terms (unweighted) and the
//                                                       step metrics. Return nonzero when the robot has failed.
//   void task_episode_end(MjtCtx t, MJM_DEV real *metrics, int failed)
//                                                       when the episode ends: the episode metrics
//   void task_observe(MjtCtx t, MJM_DEV real *obs)      the next observation: MJT_NOBS values for the actor,
//                                                       then MJT_NPRIV values only the critic sees
// and when a robot starts:
//   void task_init(MjtCtx t)                            once per robot at the start of a run
//   void task_reset(MjtCtx t)                           at the start of each episode, with the robot already in
//                                                       its home pose and at rest
//
// Body frames (mjt_body_pos and friends) are current in task_evaluate, task_episode_end and task_observe.
// In task_after_tick they and the contacts are those the tick computed, from the state before it moved on.
// Right after a reset there are no contacts.

#ifndef MJT_FRAMEWORK_H
#define MJT_FRAMEWORK_H

#include "mjm_core.h"
#include "mjt_task_model.h"

#ifdef __METAL_VERSION__
typedef uint mjt_u32;
#else
using std::acos;
using std::atan2;
using std::exp;
using std::isfinite;
using std::log;
typedef unsigned int mjt_u32;
#endif

struct MjtCtx {
  MjmCtx c;               // the physics of this robot's world
  MJM_DEV real *ts;       // the task's floats (MJT_NTS), kept from step to step
  MJM_DEV int *ti;        // the task's ints (MJT_NTI), kept from step to step
  MJM_DEV real *out;      // the record of this step (MJT_NOUT)
  MJM_CONST real *robot;  // this robot's randomized values (MJT_NROBOT), named in task.json under "randomize"
  MJM_CONST real *bank;   // start states: nbank rows of MJM_NQ numbers (qpos)
  int nbank;
  int evaluation;         // 1 while a policy is evaluated: draw no noise then
};

// ---------------------------------------------------------------- small math

static inline real mjt_clamp(real x, real lo, real hi) { return rmin(rmax(x, lo), hi); }
static inline real mjt_square(real x) { return x * x; }
static inline real mjt_finite_or_zero(real x) { return isfinite(x) ? x : MJM_R(0); }

// v seen from a frame with orientation q (v rotated by the conjugate of q)
static inline V3 q_rotate_inverse(Q4 q, V3 v) {
  V3 u = mk3(q.x, q.y, q.z);
  V3 w = v_cross(u, v) * 2;
  return v - w * q.w + v_cross(u, w);
}

// rotation about the world's vertical axis
static inline Q4 mjt_quat_yaw(real yaw) {
  Q4 q;
  q.w = cos(MJM_R(0.5) * yaw); q.x = 0; q.y = 0; q.z = sin(MJM_R(0.5) * yaw);
  return q;
}

// Rz(yaw) Ry(pitch) Rx(roll)
static inline Q4 mjt_quat_rpy(real roll, real pitch, real yaw) {
  real cr = cos(MJM_R(0.5) * roll), sr = sin(MJM_R(0.5) * roll), cp = cos(MJM_R(0.5) * pitch), sp = sin(MJM_R(0.5) * pitch);
  real cy = cos(MJM_R(0.5) * yaw), sy = sin(MJM_R(0.5) * yaw);
  Q4 q;
  q.w = cr * cp * cy + sr * sp * sy;
  q.x = sr * cp * cy - cr * sp * sy;
  q.y = cr * sp * cy + sr * cp * sy;
  q.z = cr * cp * sy - sr * sp * cy;
  return q;
}

// ---------------------------------------------------------------- random numbers
// A counter per robot, hashed: each robot has its own sequence, whatever order the GPU runs them in.

static inline mjt_u32 mjt_hash(mjt_u32 x) {  // lowbias32 (Chris Wellons)
  x ^= x >> 16; x *= 0x7feb352dU;
  x ^= x >> 15; x *= 0x846ca68bU;
  x ^= x >> 16;
  return x;
}
static inline mjt_u32 mjt_bits(MjtCtx t) {
  mjt_u32 n = (mjt_u32)t.ti[MJT_TI_RNG_COUNTER];
  t.ti[MJT_TI_RNG_COUNTER] = (int)(n + 1);
  mjt_u32 key = (mjt_u32)t.ti[MJT_TI_RNG_KEY];
  return mjt_hash(mjt_hash(n * 0x9E3779B9U + key) ^ key);
}
static inline real mjt_uniform(MjtCtx t) { return (real)(mjt_bits(t) >> 8) * MJM_R(5.9604644775390625e-8); }  // [0, 1)
static inline real mjt_between(MjtCtx t, real lo, real hi) { return lo + (hi - lo) * mjt_uniform(t); }
static inline real mjt_normal(MjtCtx t) {  // Box-Muller
  real u1 = 1 - mjt_uniform(t), u2 = mjt_uniform(t);
  return sqrt(-2 * log(u1)) * cos(MJM_R(6.283185307179586) * u2);
}
static inline void mjt_seed(MjtCtx t, mjt_u32 seed, mjt_u32 robot) {
  t.ti[MJT_TI_RNG_KEY] = (int)mjt_hash(seed * 0x85EBCA6BU + mjt_hash(robot + 1));
  t.ti[MJT_TI_RNG_COUNTER] = 0;
}

// ---------------------------------------------------------------- the robot's joints
// Hinge j (0 .. MJM_NJ - 1) is qpos[7 + j] and qvel[6 + j]. mjm_model.h names them MJM_JOINT_<NAME>.

static inline real mjt_q(MjtCtx t, int j) { return t.c.st[MJM_S_QPOS + 7 + j]; }
static inline real mjt_qd(MjtCtx t, int j) { return t.c.st[MJM_S_QVEL + 6 + j]; }
static inline real mjt_home_q(MjtCtx t, int j) { return t.c.mf[MJM_F_HOME + 7 + j]; }
static inline void mjt_set_q(MjtCtx t, int j, real q) { t.c.st[MJM_S_QPOS + 7 + j] = q; }
static inline void mjt_set_qd(MjtCtx t, int j, real qd) { t.c.st[MJM_S_QVEL + 6 + j] = qd; }
// the torque on hinge j for the coming tick; torques are cleared before every tick
static inline void mjt_set_torque(MjtCtx t, int j, real torque) { t.c.st[MJM_S_QFRC + 6 + j] = torque; }
static inline real mjt_pd(MjtCtx t, int j, real target, real kp, real kd) { return kp * (target - mjt_q(t, j)) - kd * mjt_qd(t, j); }

// ---------------------------------------------------------------- the root body (the robot's free joint)
// MuJoCo keeps the root's linear velocity in world coordinates and its angular velocity in the root's own frame.

static inline V3 mjt_root_pos(MjtCtx t) { return ld3(t.c.st + MJM_S_QPOS); }
static inline Q4 mjt_root_quat(MjtCtx t) { return ldq(t.c.st + MJM_S_QPOS + 3); }
static inline V3 mjt_root_vel_world(MjtCtx t) { return ld3(t.c.st + MJM_S_QVEL); }
static inline V3 mjt_root_vel_local(MjtCtx t) { return q_rotate_inverse(mjt_root_quat(t), mjt_root_vel_world(t)); }
static inline V3 mjt_root_angvel_local(MjtCtx t) { return ld3(t.c.st + MJM_S_QVEL + 3); }
// the direction of gravity seen from the root body: (0, 0, -1) when it is level
static inline V3 mjt_gravity_local(MjtCtx t) { return q_rotate_inverse(mjt_root_quat(t), mk3(0, 0, -1)); }
// the angle between the root's z axis and the vertical
static inline real mjt_tilt(MjtCtx t) { return acos(mjt_clamp(-mjt_gravity_local(t).z, MJM_R(-1), MJM_R(1))); }
// the direction the root's x axis points to, seen from above
static inline real mjt_heading(MjtCtx t) {
  M3 r = q_mat(mjt_root_quat(t));
  return atan2(r.m[3], r.m[0]);
}
static inline void mjt_set_root(MjtCtx t, V3 pos, Q4 quat) {
  st3(t.c.st + MJM_S_QPOS, pos);
  stq(t.c.st + MJM_S_QPOS + 3, q_normalize(quat));
}
static inline void mjt_set_root_vel(MjtCtx t, V3 world, V3 angular_local) {
  st3(t.c.st + MJM_S_QVEL, world);
  st3(t.c.st + MJM_S_QVEL + 3, angular_local);
}

// ---------------------------------------------------------------- bodies and contacts
// Body b as in mjm_model.h (MJM_BODY_<NAME>); body 0 is the world, body 1 the root.

static inline V3 mjt_body_pos(MjtCtx t, int b) { return ld3(t.c.ws + MJM_W_XPOS + 3 * b); }
static inline Q4 mjt_body_quat(MjtCtx t, int b) { return ldq(t.c.ws + MJM_W_XQUAT + 4 * b); }
static inline M3 mjt_body_mat(MjtCtx t, int b) { return ldm(t.c.ws + MJM_W_XMAT + 9 * b); }

// the floor's force on body b in the last physics tick, in world coordinates [N]
static V3 mjt_floor_force(MjtCtx t, int b) {
  V3 sum = mk3(0, 0, 0);
  MJM_DEV real *force = t.c.ws + MJM_W_EFC_FORCE;
  int ncon = t.c.wi[MJM_WI_NCON];
  for (int k = 0; k < ncon; k++) {
    MJM_DEV int *ci = t.c.wi + MJM_WI_CON + MJM_CON_ISIZE * k;  // pair, body 1, body 2, dimension, first row
    if (ci[0] >= MJM_NPLANEPAIR || ci[2] != b) continue;          // floor pairs have the floor first
    MJM_DEV real *con = t.c.ws + MJM_W_CON + MJM_CON_SIZE * k;    // depth, point, frame (normal first), ...
    int r = ci[4];
    sum = sum + ld3(con + 4) * force[r] + ld3(con + 7) * force[r + 1] + ld3(con + 10) * force[r + 2];
  }
  return sum;
}
static inline int mjt_touches_floor(MjtCtx t, int b) {
  int ncon = t.c.wi[MJM_WI_NCON];
  for (int k = 0; k < ncon; k++) {
    MJM_DEV int *ci = t.c.wi + MJM_WI_CON + MJM_CON_ISIZE * k;
    if (ci[0] < MJM_NPLANEPAIR && ci[2] == b) return 1;
  }
  return 0;
}

// ---------------------------------------------------------------- start states and the app

// puts the robot in start state k of the bank (positions only; it stays at rest)
static inline void mjt_use_start_state(MjtCtx t, int k) {
  for (int i = 0; i < MJM_NQ; i++) t.c.st[MJM_S_QPOS + i] = t.bank[(long)k * MJM_NQ + i];
}
static inline int mjt_random_start_state(MjtCtx t) { return (int)(mjt_bits(t) % (mjt_u32)t.nbank); }

// two arrows the app can draw at the robot, for example a commanded and an actual velocity (world coordinates)
static inline void mjt_show(MjtCtx t, V3 target, V3 actual) {
  st3(t.out + MJT_OUT_TARGET, target);
  st3(t.out + MJT_OUT_ACTUAL, actual);
}
// marks this step as a good one: the app colours the robot and counts it
static inline void mjt_mark_good(MjtCtx t) { t.out[MJT_OUT_GOOD] = 1; }

// ---------------------------------------------------------------- the task's own file

#include MJT_TASK_SOURCE

// ---------------------------------------------------------------- what the trainer runs

// A new episode: the robot at rest in its home pose, then the task places it.
static void mjt_reset(MjtCtx t) {
  for (int i = 0; i < MJM_NST; i++) t.c.st[i] = 0;  // no speed, no warm start, no torque
  for (int i = 0; i < MJM_NQ; i++) t.c.st[MJM_S_QPOS + i] = t.c.mf[MJM_F_HOME + i];
  t.ti[MJT_TI_EPISODE_LEN] = 0;
  t.ts[MJT_TS_EP_RETURN] = 0;
  task_reset(t);
  mjm_kinematics(t.c);
  t.c.wi[MJM_WI_NCON] = 0;
}

// One policy step of one robot: the action, the physics ticks, the record, a new episode if this one ended,
// and the next observation.
static void mjt_step(MjtCtx t, MJM_DEV real *action, MJM_DEV real *obs) {
  MJM_DEV real *out = t.out;
  MJM_DEV real *qpos = t.c.st + MJM_S_QPOS;
  MJM_DEV real *qvel = t.c.st + MJM_S_QVEL;
  for (int i = 0; i < MJT_NOUT; i++) out[i] = 0;
  task_action(t, action);
  int flags = 0, iterations = 0, most_contacts = 0;
  for (int tick = 0; tick < MJT_POLICY_TICKS; tick++) {
    for (int i = 0; i < MJM_NV; i++) t.c.st[MJM_S_QFRC + i] = 0;
    task_control(t, tick);
    mjm_step(t.c);
    flags |= t.c.wi[MJM_WI_FLAGS];
    iterations += t.c.wi[MJM_WI_NITER];
    if (t.c.wi[MJM_WI_NCON] > most_contacts) most_contacts = t.c.wi[MJM_WI_NCON];
    task_after_tick(t, tick);
  }
  mjm_kinematics(t.c);  // the body frames of the state the step ends in

  int length = t.ti[MJT_TI_EPISODE_LEN] + 1;
  t.ti[MJT_TI_EPISODE_LEN] = length;
  int failed = task_evaluate(t, out + MJT_OUT_TERMS, out + MJT_OUT_METRICS) != 0;
  int finite = 1;
  for (int i = 0; i < MJM_NQ; i++) finite &= (int)isfinite(qpos[i]);
  for (int i = 0; i < MJM_NV; i++) finite &= (int)isfinite(qvel[i]);
  // a world whose numbers are lost (not finite, or flying off) ends its episode like a failure
  int broken = !finite || v_norm(ld3(qvel)) > MJT_BROKEN_SPEED;
  int timeout = !failed && !broken && length >= MJT_MAX_EPISODE;
  int done = failed || broken || timeout;

  real reward = 0;
  for (int i = 0; i < MJT_NR; i++) {
    real part = mjt_finite_or_zero(out[MJT_OUT_TERMS + i] * mjt_reward_weight[i]);
    out[MJT_OUT_TERMS + i] = part;
    reward += part;
  }
  t.ts[MJT_TS_EP_RETURN] += reward;
  out[MJT_OUT_REWARD] = reward;
  out[MJT_OUT_DONE] = (real)done;
  out[MJT_OUT_TIMEOUT] = (real)timeout;
  out[MJT_OUT_FAILED] = (real)failed;
  out[MJT_OUT_BROKEN] = (real)broken;
  for (int i = 0; i < MJM_NQ; i++) out[MJT_OUT_POSE + i] = qpos[i];  // for the app: the pose the step ended in
  out[MJT_OUT_SOLVER_ITERATIONS] = (real)iterations / MJT_POLICY_TICKS;
  out[MJT_OUT_MOST_CONTACTS] = (real)most_contacts;
  out[MJT_OUT_SOLVER_FLAGS] = (real)flags;
  if (done) {
    task_episode_end(t, out + MJT_OUT_METRICS, failed);
    out[MJT_OUT_EP_END] = 1;
    out[MJT_OUT_EP_LENGTH] = (real)length;
    out[MJT_OUT_EP_RETURN] = t.ts[MJT_TS_EP_RETURN];
  }
  for (int i = 0; i < MJT_NOUT; i++) out[i] = mjt_finite_or_zero(out[i]);  // a broken robot stays out of the means

  if (done) mjt_reset(t);
  task_observe(t, obs);
  for (int i = 0; i < MJT_NCRITIC; i++) obs[i] = mjt_finite_or_zero(obs[i]);
}

// The start of a run: the robot's first episode and its first observation. With random_age the first
// episode counts as partly gone, so that the robots do not all start a new episode at the same step.
static void mjt_start(MjtCtx t, MJM_DEV real *obs, mjt_u32 seed, mjt_u32 robot, int random_age) {
  for (int i = 0; i < MJT_NTS; i++) t.ts[i] = 0;
  for (int i = 0; i < MJT_NTI; i++) t.ti[i] = 0;
  mjt_seed(t, seed, robot);
  task_init(t);
  mjt_reset(t);
  if (random_age) t.ti[MJT_TI_EPISODE_LEN] = (int)(mjt_bits(t) % (mjt_u32)MJT_MAX_EPISODE);
  for (int i = 0; i < MJT_NOUT; i++) t.out[i] = 0;
  task_observe(t, obs);
  for (int i = 0; i < MJT_NCRITIC; i++) obs[i] = mjt_finite_or_zero(obs[i]);
}

#endif
