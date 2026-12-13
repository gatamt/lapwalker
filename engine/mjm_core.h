// MuJoCo's forward dynamics for one world, written once for two compilers.
//
// The same text is compiled by the Metal shader compiler (one GPU thread per world, float) and
// by clang (CPU, float or double) so every stage can be checked against MuJoCo on the CPU before
// it runs on the GPU. It therefore keeps to what both accept: no recursion, no heap, plain structs.
//
// Model class: one free-floating tree of hinge joints; shapes are a floor plane, cylinders and
// convex meshes. Physics: MuJoCo 3.12 with integrator implicitfast, elliptic friction cones and
// the Newton solver. Parts taken from MuJoCo (Apache-2.0, DeepMind) are named where they appear:
// the functions follow engine_core_smooth.c, engine_core_constraint.c, engine_solver.c and
// engine_collision_primitive.c, the plane-mesh rule follows MuJoCo Warp's plane_convex, and shape
// against shape (mjm_ccd.h) follows engine_collision_gjk.c and engine_collision_convex.c.
//
// Memory of one world (offsets come from the generated mjm_model.h):
//   mf, mi  shared model tables          wp  the world's own parameters
//   st      state: qpos, qvel, warm start, applied joint forces
//   ws, wi  working memory, also where tests read intermediate results
// The working memory is scratch: nothing in it is carried from one tick to the next. On the GPU all of
// these are the world's pieces of device buffers. The build switch MJM_WORLD_IN_THREAD_MEMORY keeps them
// in the thread's own memory instead (see kernels/mjm_kernel.metal).

#ifndef MJM_CORE_H
#define MJM_CORE_H

#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
typedef float real;
#define MJM_CONST constant
#ifdef MJM_WORLD_IN_THREAD_MEMORY  // build switch: the kernel works on its own copy of the world
#define MJM_DEV thread
#else
#define MJM_DEV device  // a world's own data: its pieces of the device buffers
#endif
#define MJM_THR thread
#define MJM_TABLE constant
#else
#include <cmath>
using std::cos;
using std::fabs;
using std::pow;
using std::sin;
using std::sqrt;
#ifdef MJM_DOUBLE
typedef double real;
#else
typedef float real;
#endif
#define MJM_CONST const
#define MJM_DEV
#define MJM_THR
#define MJM_TABLE static const
#endif
#define MJM_R(x) ((real)(x))

#include "mjm_model.h"

#ifdef MJM_TOLERANCE_OVERRIDE  // tests: solve far below the model's tolerance
#undef MJM_TOLERANCE
#define MJM_TOLERANCE MJM_R(MJM_TOLERANCE_OVERRIDE)
#endif

#define MJM_MINVAL MJM_R(1e-15)  // mjMINVAL
// A contact's tangential length T below 1e-15 counts as none. MuJoCo tests T <= 0; this keeps 1/T out of the ends of the
// float range and changes nothing that can be measured.
#define MJM_TSQR_MIN MJM_R(1e-30)
#define MJM_MINMU MJM_R(1e-5)    // mjMINMU
#ifndef MJM_LS_RELTOL
#ifdef MJM_DOUBLE
#define MJM_LS_RELTOL MJM_R(1e-12)
#else
#define MJM_LS_RELTOL MJM_R(1e-5)  // float: the slope cannot be resolved below this fraction of its start
#endif
#endif
#define MJM_LS_TOLERANCE MJM_R(0.01)  // mjOption.ls_tolerance
#ifdef MJM_DOUBLE
#define MJM_LS_STEPTOL MJM_R(1e-13)  // the line search stops when its bracket is this narrow, relative to the step
#else
#define MJM_LS_STEPTOL MJM_R(1e-6)
#endif
#define MJM_FLAG_CONTACT_OVERFLOW 1
#define MJM_FLAG_ROW_OVERFLOW 2
#define MJM_FLAG_CCD_OVERFLOW 4  // a scratch array of the shape-against-shape test was too small
// notes on the numbers (the tick is still valid):
#define MJM_FLAG_PIVOT 8    // rounding left a pivot of Newton's matrix below what the inertia alone gives; the inertia's stood in
#define MJM_FLAG_SEARCH 16  // a line search used all its evaluations and still knew its step to no better than a thousandth
#define MJM_FLAG_CAPPED 32  // the solver used all its iterations

struct MjmCtx {
  MJM_CONST real *mf;
  MJM_CONST int *mi;
  MJM_DEV real *wp;
  MJM_DEV real *st;
  MJM_DEV real *ws;
  MJM_DEV int *wi;
};

// ---------------------------------------------------------------- small math

struct V3 { real x, y, z; };
struct Q4 { real w, x, y, z; };
struct M3 { real m[9]; };  // row-major, columns are the frame's axes (as MuJoCo's xmat)
struct S6 { real v[6]; };  // spatial vector: rotation 3, translation 3

static inline real rmin(real a, real b) { return a < b ? a : b; }
static inline real rmax(real a, real b) { return a > b ? a : b; }
static inline V3 mk3(real x, real y, real z) { V3 r; r.x = x; r.y = y; r.z = z; return r; }
static inline V3 operator+(V3 a, V3 b) { return mk3(a.x + b.x, a.y + b.y, a.z + b.z); }
static inline V3 operator-(V3 a, V3 b) { return mk3(a.x - b.x, a.y - b.y, a.z - b.z); }
static inline V3 operator*(V3 a, real s) { return mk3(a.x * s, a.y * s, a.z * s); }
static inline real v_dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline V3 v_cross(V3 a, V3 b) { return mk3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
static inline real v_norm(V3 a) { return sqrt(v_dot(a, a)); }

static inline V3 ld3(MJM_DEV real *p) { return mk3(p[0], p[1], p[2]); }
static inline V3 ldc3(MJM_CONST real *p) { return mk3(p[0], p[1], p[2]); }
static inline void st3(MJM_DEV real *p, V3 v) { p[0] = v.x; p[1] = v.y; p[2] = v.z; }
static inline Q4 ldq(MJM_DEV real *p) { Q4 q; q.w = p[0]; q.x = p[1]; q.y = p[2]; q.z = p[3]; return q; }
static inline Q4 ldcq(MJM_CONST real *p) { Q4 q; q.w = p[0]; q.x = p[1]; q.y = p[2]; q.z = p[3]; return q; }
static inline void stq(MJM_DEV real *p, Q4 q) { p[0] = q.w; p[1] = q.x; p[2] = q.y; p[3] = q.z; }
static inline M3 ldm(MJM_DEV real *p) { M3 r; for (int i = 0; i < 9; i++) r.m[i] = p[i]; return r; }
static inline M3 ldcm(MJM_CONST real *p) { M3 r; for (int i = 0; i < 9; i++) r.m[i] = p[i]; return r; }
static inline void stm(MJM_DEV real *p, M3 a) { for (int i = 0; i < 9; i++) p[i] = a.m[i]; }
static inline S6 ld6(MJM_DEV real *p) { S6 r; for (int i = 0; i < 6; i++) r.v[i] = p[i]; return r; }
static inline void st6(MJM_DEV real *p, S6 a) { for (int i = 0; i < 6; i++) p[i] = a.v[i]; }

static inline V3 m_mulv(M3 a, V3 v) {
  return mk3(a.m[0] * v.x + a.m[1] * v.y + a.m[2] * v.z, a.m[3] * v.x + a.m[4] * v.y + a.m[5] * v.z,
             a.m[6] * v.x + a.m[7] * v.y + a.m[8] * v.z);
}
static inline V3 m_tmulv(M3 a, V3 v) {  // transpose(a) * v
  return mk3(a.m[0] * v.x + a.m[3] * v.y + a.m[6] * v.z, a.m[1] * v.x + a.m[4] * v.y + a.m[7] * v.z,
             a.m[2] * v.x + a.m[5] * v.y + a.m[8] * v.z);
}
static inline M3 m_mul(M3 a, M3 b) {
  M3 r;
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) r.m[3 * i + j] = a.m[3 * i] * b.m[j] + a.m[3 * i + 1] * b.m[3 + j] + a.m[3 * i + 2] * b.m[6 + j];
  return r;
}
static inline V3 m_col(M3 a, int j) { return mk3(a.m[j], a.m[3 + j], a.m[6 + j]); }

static inline Q4 q_mul(Q4 a, Q4 b) {  // mju_mulQuat
  Q4 r;
  r.w = a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z;
  r.x = a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y;
  r.y = a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x;
  r.z = a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w;
  return r;
}
static inline Q4 q_normalize(Q4 q) {  // mju_normalize4
  real n = sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
  if (n < MJM_MINVAL) { q.w = 1; q.x = 0; q.y = 0; q.z = 0; return q; }
  real s = 1 / n;
  q.w *= s; q.x *= s; q.y *= s; q.z *= s;
  return q;
}
static inline Q4 q_axisangle(V3 axis, real angle) {  // mju_axisAngle2Quat
  Q4 q;
  if (angle == 0) { q.w = 1; q.x = 0; q.y = 0; q.z = 0; return q; }
  real s = sin(angle * MJM_R(0.5));
  q.w = cos(angle * MJM_R(0.5)); q.x = axis.x * s; q.y = axis.y * s; q.z = axis.z * s;
  return q;
}
static inline M3 q_mat(Q4 q) {  // mju_quat2Mat
  real q00 = q.w * q.w, q01 = q.w * q.x, q02 = q.w * q.y, q03 = q.w * q.z;
  real q11 = q.x * q.x, q12 = q.x * q.y, q13 = q.x * q.z, q22 = q.y * q.y, q23 = q.y * q.z, q33 = q.z * q.z;
  M3 r;
  r.m[0] = q00 + q11 - q22 - q33; r.m[1] = 2 * (q12 - q03); r.m[2] = 2 * (q13 + q02);
  r.m[3] = 2 * (q12 + q03); r.m[4] = q00 - q11 + q22 - q33; r.m[5] = 2 * (q23 - q01);
  r.m[6] = 2 * (q13 - q02); r.m[7] = 2 * (q23 + q01); r.m[8] = q00 - q11 - q22 + q33;
  return r;
}

static inline S6 s_add(S6 a, S6 b) { S6 r; for (int i = 0; i < 6; i++) r.v[i] = a.v[i] + b.v[i]; return r; }
static inline S6 s_axpy(S6 a, S6 b, real s) { S6 r; for (int i = 0; i < 6; i++) r.v[i] = a.v[i] + b.v[i] * s; return r; }
static inline real s_dot(S6 a, S6 b) { real s = 0; for (int i = 0; i < 6; i++) s += a.v[i] * b.v[i]; return s; }
static inline S6 s_cross_motion(S6 vel, S6 v) {  // mju_crossMotion
  S6 r;
  r.v[0] = -vel.v[2] * v.v[1] + vel.v[1] * v.v[2];
  r.v[1] = vel.v[2] * v.v[0] - vel.v[0] * v.v[2];
  r.v[2] = -vel.v[1] * v.v[0] + vel.v[0] * v.v[1];
  r.v[3] = -vel.v[2] * v.v[4] + vel.v[1] * v.v[5] - vel.v[5] * v.v[1] + vel.v[4] * v.v[2];
  r.v[4] = vel.v[2] * v.v[3] - vel.v[0] * v.v[5] + vel.v[5] * v.v[0] - vel.v[3] * v.v[2];
  r.v[5] = -vel.v[1] * v.v[3] + vel.v[0] * v.v[4] - vel.v[4] * v.v[0] + vel.v[3] * v.v[1];
  return r;
}
static inline S6 s_cross_force(S6 vel, S6 f) {  // mju_crossForce
  S6 r;
  r.v[0] = -vel.v[2] * f.v[1] + vel.v[1] * f.v[2] - vel.v[5] * f.v[4] + vel.v[4] * f.v[5];
  r.v[1] = vel.v[2] * f.v[0] - vel.v[0] * f.v[2] + vel.v[5] * f.v[3] - vel.v[3] * f.v[5];
  r.v[2] = -vel.v[1] * f.v[0] + vel.v[0] * f.v[1] - vel.v[4] * f.v[3] + vel.v[3] * f.v[4];
  r.v[3] = -vel.v[2] * f.v[4] + vel.v[1] * f.v[5];
  r.v[4] = vel.v[2] * f.v[3] - vel.v[0] * f.v[5];
  r.v[5] = -vel.v[1] * f.v[3] + vel.v[0] * f.v[4];
  return r;
}
// inertia (10 numbers about the common centre: 6 rotational, 3 mass*offset, mass) times a motion: mju_mulInertVec
static inline S6 s_inert_mul(MJM_DEV real *i, S6 v) {
  S6 r;
  r.v[0] = i[0] * v.v[0] + i[3] * v.v[1] + i[4] * v.v[2] - i[8] * v.v[4] + i[7] * v.v[5];
  r.v[1] = i[3] * v.v[0] + i[1] * v.v[1] + i[5] * v.v[2] + i[8] * v.v[3] - i[6] * v.v[5];
  r.v[2] = i[4] * v.v[0] + i[5] * v.v[1] + i[2] * v.v[2] - i[7] * v.v[3] + i[6] * v.v[4];
  r.v[3] = i[8] * v.v[1] - i[7] * v.v[2] + i[9] * v.v[3];
  r.v[4] = i[6] * v.v[2] - i[8] * v.v[0] + i[9] * v.v[4];
  r.v[5] = i[7] * v.v[0] - i[6] * v.v[1] + i[9] * v.v[5];
  return r;
}

// ---------------------------------------------------------------- position stage

// mj_kinematics + mj_comPos: body frames, the robot's centre of mass, and each body's inertia and
// each joint's motion axis expressed about that centre (MuJoCo's "c-frame", kept for float accuracy)
static void mjm_kinematics(MjmCtx c) {
  MJM_DEV real *xpos = c.ws + MJM_W_XPOS;
  MJM_DEV real *xquat = c.ws + MJM_W_XQUAT;
  MJM_DEV real *xmat = c.ws + MJM_W_XMAT;
  MJM_DEV real *xipos = c.ws + MJM_W_XIPOS;
  MJM_DEV real *xanchor = c.ws + MJM_W_XANCHOR;
  MJM_DEV real *xaxis = c.ws + MJM_W_XAXIS;
  MJM_DEV real *qpos = c.st + MJM_S_QPOS;
  V3 com = mk3(0, 0, 0);
  real mass_total = 0;
  for (int b = 1; b < MJM_NBODY; b++) {
    V3 pos, anchor, axis = mk3(0, 0, 1);
    Q4 quat;
    int qa = mjm_body_qposadr[b];
    if (mjm_body_jnttype[b] == MJM_JNT_FREE) {
      pos = ld3(qpos + qa);
      quat = q_normalize(ldq(qpos + qa + 3));
      anchor = pos;
    } else {
      int p = mjm_body_parent[b];
      pos = ld3(xpos + 3 * p) + m_mulv(ldm(xmat + 9 * p), ldc3(c.mf + MJM_F_BODY_POS + 3 * b));
      quat = q_mul(ldq(xquat + 4 * p), ldcq(c.mf + MJM_F_BODY_QUAT + 4 * b));
      V3 jpos = ldc3(c.mf + MJM_F_JNT_POS + 3 * b);
      V3 jaxis = ldc3(c.mf + MJM_F_JNT_AXIS + 3 * b);
      M3 before = q_mat(quat);
      anchor = pos + m_mulv(before, jpos);
      axis = m_mulv(before, jaxis);
      quat = q_mul(quat, q_axisangle(jaxis, qpos[qa] - c.mf[MJM_F_QPOS0 + b]));
      pos = anchor - m_mulv(q_mat(quat), jpos);  // a joint away from the body origin keeps its anchor
      quat = q_normalize(quat);
    }
    M3 mat = q_mat(quat);
    st3(xpos + 3 * b, pos);
    stq(xquat + 4 * b, quat);
    stm(xmat + 9 * b, mat);
    st3(xanchor + 3 * b, anchor);
    st3(xaxis + 3 * b, axis);
    V3 ipos = pos + m_mulv(mat, ld3(c.wp + MJM_P_IPOS + 3 * b));
    st3(xipos + 3 * b, ipos);
    real mass = c.wp[MJM_P_MASS + b];
    com = com + ipos * mass;
    mass_total += mass;
  }
  com = com * (1 / mass_total);
  st3(c.ws + MJM_W_COM, com);

  MJM_DEV real *cinert = c.ws + MJM_W_CINERT;
  MJM_DEV real *cdof = c.ws + MJM_W_CDOF;
  for (int b = 1; b < MJM_NBODY; b++) {
    // mju_inertCom: principal inertia rotated to the world and moved to the common centre
    M3 mat = ldm(xmat + 9 * b);
    M3 im = m_mul(mat, ldcm(c.mf + MJM_F_BODY_IMAT + 9 * b));
    V3 pin = ld3(c.wp + MJM_P_INERTIA + 3 * b);
    V3 dif = ld3(xipos + 3 * b) - com;
    real mass = c.wp[MJM_P_MASS + b];
    MJM_DEV real *ci = cinert + 10 * b;
    real t0 = im.m[0] * pin.x, t1 = im.m[3] * pin.x, t2 = im.m[6] * pin.x;
    real t3 = im.m[1] * pin.y, t4 = im.m[4] * pin.y, t5 = im.m[7] * pin.y;
    real t6 = im.m[2] * pin.z, t7 = im.m[5] * pin.z, t8 = im.m[8] * pin.z;
    ci[0] = im.m[0] * t0 + im.m[1] * t3 + im.m[2] * t6 + mass * (dif.y * dif.y + dif.z * dif.z);
    ci[1] = im.m[3] * t1 + im.m[4] * t4 + im.m[5] * t7 + mass * (dif.x * dif.x + dif.z * dif.z);
    ci[2] = im.m[6] * t2 + im.m[7] * t5 + im.m[8] * t8 + mass * (dif.x * dif.x + dif.y * dif.y);
    ci[3] = im.m[0] * t1 + im.m[1] * t4 + im.m[2] * t7 - mass * dif.x * dif.y;
    ci[4] = im.m[0] * t2 + im.m[1] * t5 + im.m[2] * t8 - mass * dif.x * dif.z;
    ci[5] = im.m[3] * t2 + im.m[4] * t5 + im.m[5] * t8 - mass * dif.y * dif.z;
    ci[6] = mass * dif.x; ci[7] = mass * dif.y; ci[8] = mass * dif.z;
    ci[9] = mass;

    // motion axes (mju_dofCom): rotation axis and the velocity it gives the common centre
    int da = mjm_body_dofadr[b];
    V3 offset = com - ld3(xanchor + 3 * b);
    if (mjm_body_jnttype[b] == MJM_JNT_FREE) {
      for (int i = 0; i < 3; i++) {
        MJM_DEV real *d = cdof + 6 * (da + i);
        for (int k = 0; k < 6; k++) d[k] = (k == 3 + i) ? MJM_R(1) : MJM_R(0);
        V3 ax = m_col(mat, i);
        st3(cdof + 6 * (da + 3 + i), ax);
        st3(cdof + 6 * (da + 3 + i) + 3, v_cross(ax, offset));
      }
    } else {
      V3 ax = ld3(xaxis + 3 * b);
      st3(cdof + 6 * da, ax);
      st3(cdof + 6 * da + 3, v_cross(ax, offset));
    }
  }
}

// in-place lower Cholesky factor of the symmetric matrix a (lower triangle read), n = MJM_NV. Returns how many pivots
// were not positive and were replaced (mju_cholFactor does the same with mjMINVAL).
static int mjm_chol(MJM_DEV real *l, MJM_DEV real *a) {
  int replaced = 0;
  for (int i = 0; i < MJM_NV; i++) {
    for (int j = 0; j <= i; j++) {
      real s = a[MJM_NV * i + j];
      for (int k = 0; k < j; k++) s -= l[MJM_NV * i + k] * l[MJM_NV * j + k];
      if (j < i) l[MJM_NV * i + j] = s / l[MJM_NV * j + j];
      else {
        if (!(s > MJM_MINVAL)) { s = MJM_MINVAL; replaced++; }
        l[MJM_NV * i + i] = sqrt(s);
      }
    }
  }
  return replaced;
}
// The same for Newton's matrix H = M + (the constraints' curvature, which is never negative): every pivot of H is at
// least the pivot of M at the same place. Where rounding leaves clearly less, M's pivot stands in, which keeps the
// Newton direction a sane one in float (a pivot of 1e-15 would blow it up by 1e7). lm: the factor of M.
static int mjm_chol_above(MJM_DEV real *l, MJM_DEV real *a, MJM_DEV real *lm) {
  int replaced = 0;
  for (int i = 0; i < MJM_NV; i++) {
    for (int j = 0; j <= i; j++) {
      real s = a[MJM_NV * i + j];
      for (int k = 0; k < j; k++) s -= l[MJM_NV * i + k] * l[MJM_NV * j + k];
      if (j < i) l[MJM_NV * i + j] = s / l[MJM_NV * j + j];
      else {
        real least = lm[MJM_NV * i + i] * lm[MJM_NV * i + i];
        if (!(s >= MJM_R(0.999) * least)) { s = least; replaced++; }
        l[MJM_NV * i + i] = sqrt(s);
      }
    }
  }
  return replaced;
}
static void mjm_chol_solve(MJM_DEV real *l, MJM_DEV real *x) {
  for (int i = 0; i < MJM_NV; i++) {
    real s = x[i];
    for (int k = 0; k < i; k++) s -= l[MJM_NV * i + k] * x[k];
    x[i] = s / l[MJM_NV * i + i];
  }
  for (int i = MJM_NV - 1; i >= 0; i--) {
    real s = x[i];
    for (int k = i + 1; k < MJM_NV; k++) s -= l[MJM_NV * k + i] * x[k];
    x[i] = s / l[MJM_NV * i + i];
  }
}
static void mjm_mul_sym(MJM_DEV real *out, MJM_DEV real *a, MJM_DEV real *x) {  // out = a x, a full symmetric
  for (int i = 0; i < MJM_NV; i++) {
    real s = 0;
    for (int j = 0; j < MJM_NV; j++) s += a[MJM_NV * i + j] * x[j];
    out[i] = s;
  }
}

// mj_crb + mj_makeM: joint-space inertia by the composite rigid body method, and its factor
static void mjm_mass_matrix(MjmCtx c) {
  MJM_DEV real *cinert = c.ws + MJM_W_CINERT;
  MJM_DEV real *crb = c.ws + MJM_W_CRB;
  MJM_DEV real *cdof = c.ws + MJM_W_CDOF;
  MJM_DEV real *M = c.ws + MJM_W_M;
  for (int i = 10; i < 10 * MJM_NBODY; i++) crb[i] = cinert[i];
  for (int b = MJM_NBODY - 1; b > 0; b--) {
    int p = mjm_body_parent[b];
    if (p > 0)
      for (int k = 0; k < 10; k++) crb[10 * p + k] += crb[10 * b + k];
  }
  for (int i = 0; i < MJM_NV * MJM_NV; i++) M[i] = 0;
  for (int i = 0; i < MJM_NV; i++) {
    S6 buf = s_inert_mul(crb + 10 * mjm_dof_body[i], ld6(cdof + 6 * i));
    M[MJM_NV * i + i] = c.mf[MJM_F_ARMATURE + i] + s_dot(ld6(cdof + 6 * i), buf);
    for (int j = mjm_dof_parent[i]; j >= 0; j = mjm_dof_parent[j]) {
      real v = s_dot(ld6(cdof + 6 * j), buf);
      M[MJM_NV * i + j] = v;
      M[MJM_NV * j + i] = v;
    }
  }
  if (mjm_chol(c.ws + MJM_W_LM, M)) c.wi[MJM_WI_FLAGS] |= MJM_FLAG_PIVOT;
}

// ---------------------------------------------------------------- velocity stage

// mj_comVel + mj_rne: Coriolis, centrifugal and gravity forces in joint space (qfrc_bias), then
// the forces and acceleration the robot would have without constraints
static void mjm_smooth(MjmCtx c) {
  MJM_DEV real *cdof = c.ws + MJM_W_CDOF;
  MJM_DEV real *cdofdot = c.ws + MJM_W_CDOFDOT;
  MJM_DEV real *cvel = c.ws + MJM_W_CVEL;
  MJM_DEV real *cacc = c.ws + MJM_W_CACC;
  MJM_DEV real *cfrc = c.ws + MJM_W_CFRC;
  MJM_DEV real *cinert = c.ws + MJM_W_CINERT;
  MJM_DEV real *qvel = c.st + MJM_S_QVEL;
  S6 zero;
  for (int k = 0; k < 6; k++) zero.v[k] = 0;
  S6 world_acc = zero;  // gravity enters as an upward acceleration of the world
  world_acc.v[3] = -MJM_GRAVITY_X; world_acc.v[4] = -MJM_GRAVITY_Y; world_acc.v[5] = -MJM_GRAVITY_Z;
  for (int b = 1; b < MJM_NBODY; b++) {
    int p = mjm_body_parent[b];
    int da = mjm_body_dofadr[b];
    S6 vel = p > 0 ? ld6(cvel + 6 * p) : zero;
    S6 acc = p > 0 ? ld6(cacc + 6 * p) : world_acc;
    if (mjm_body_jnttype[b] == MJM_JNT_FREE) {
      for (int i = 0; i < 3; i++) {
        st6(cdofdot + 6 * (da + i), zero);
        vel = s_axpy(vel, ld6(cdof + 6 * (da + i)), qvel[da + i]);
      }
      S6 dd[3];
      for (int i = 0; i < 3; i++) dd[i] = s_cross_motion(vel, ld6(cdof + 6 * (da + 3 + i)));
      for (int i = 0; i < 3; i++) {
        st6(cdofdot + 6 * (da + 3 + i), dd[i]);
        vel = s_axpy(vel, ld6(cdof + 6 * (da + 3 + i)), qvel[da + 3 + i]);
        acc = s_axpy(acc, dd[i], qvel[da + 3 + i]);
      }
    } else {
      S6 dd = s_cross_motion(vel, ld6(cdof + 6 * da));
      st6(cdofdot + 6 * da, dd);
      vel = s_axpy(vel, ld6(cdof + 6 * da), qvel[da]);
      acc = s_axpy(acc, dd, qvel[da]);
    }
    st6(cvel + 6 * b, vel);
    st6(cacc + 6 * b, acc);
    // force on the body: inertia * acceleration + velocity x (inertia * velocity)
    S6 f = s_add(s_inert_mul(cinert + 10 * b, acc), s_cross_force(vel, s_inert_mul(cinert + 10 * b, vel)));
    st6(cfrc + 6 * b, f);
  }
  for (int b = MJM_NBODY - 1; b > 0; b--) {
    int p = mjm_body_parent[b];
    if (p > 0)
      for (int k = 0; k < 6; k++) cfrc[6 * p + k] += cfrc[6 * b + k];
  }
  MJM_DEV real *qbias = c.ws + MJM_W_BIAS;
  MJM_DEV real *fsmooth = c.ws + MJM_W_QFRC_SMOOTH;
  MJM_DEV real *acc0 = c.ws + MJM_W_QACC_SMOOTH;
  for (int i = 0; i < MJM_NV; i++) {
    qbias[i] = s_dot(ld6(cdof + 6 * i), ld6(cfrc + 6 * mjm_dof_body[i]));
    fsmooth[i] = c.st[MJM_S_QFRC + i] - qbias[i];
    acc0[i] = fsmooth[i];
  }
  mjm_chol_solve(c.ws + MJM_W_LM, acc0);
}

// ---------------------------------------------------------------- collision

// mju_makeFrame: normal first, then two tangents
static void mjm_make_frame(MJM_DEV real *f, V3 n) {
  V3 t = (n.y < MJM_R(0.5) && n.y > MJM_R(-0.5)) ? mk3(0, 1, 0) : mk3(0, 0, 1);
  t = t - n * v_dot(n, t);
  t = t * (1 / v_norm(t));
  st3(f, n);
  st3(f + 3, t);
  st3(f + 6, v_cross(n, t));
}

static int mjm_add_contact(MjmCtx c, int n, int pair, real dist, V3 pos, V3 normal) {
  if (n >= MJM_MAXCON) {
    c.wi[MJM_WI_FLAGS] |= MJM_FLAG_CONTACT_OVERFLOW;
    return n;
  }
  MJM_DEV real *o = c.ws + MJM_W_CON + MJM_CON_SIZE * n;
  o[0] = dist;
  st3(o + 1, pos);
  mjm_make_frame(o + 4, normal);
  c.wi[MJM_WI_CON + MJM_CON_ISIZE * n] = pair;
  return n + 1;
}

// mjc_PlaneCylinder: the lowest rim point, the same point on the other cap, and two more rim points
// 120 degrees away on the near cap (a triangle, so a cylinder standing on its cap rests stably)
static int mjm_plane_cylinder(MjmCtx c, int n, int pair, V3 pn, V3 pp, V3 pos, M3 mat, real radius, real halflen) {
  V3 axis = m_col(mat, 2);
  real prjaxis = v_dot(pn, axis);
  if (prjaxis > 0) { axis = axis * MJM_R(-1); prjaxis = -prjaxis; }
  real dist0 = v_dot(pos - pp, pn);
  V3 vec = axis * prjaxis - pn;
  real len = v_norm(vec);
  if (len >= MJM_MINVAL) vec = vec * (radius / len);
  else vec = m_col(mat, 0) * radius;  // cap parallel to the plane: any rim point
  real prjvec = v_dot(vec, pn);
  axis = axis * halflen;
  prjaxis *= halflen;
  real d1 = dist0 + prjaxis + prjvec;
  if (d1 >= 0) return n;  // the lowest point is above the floor
  n = mjm_add_contact(c, n, pair, d1, pos + vec + axis - pn * (d1 * MJM_R(0.5)), pn);
  real d2 = dist0 - prjaxis + prjvec;
  if (d2 < 0) n = mjm_add_contact(c, n, pair, d2, pos + vec - axis - pn * (d2 * MJM_R(0.5)), pn);
  real d3 = dist0 + prjaxis - prjvec * MJM_R(0.5);
  if (d3 < 0) {
    V3 side = v_cross(vec, axis);
    side = side * (radius * MJM_R(0.8660254037844386) / v_norm(side));
    V3 base = pos + axis - vec * MJM_R(0.5) - pn * (d3 * MJM_R(0.5));
    n = mjm_add_contact(c, n, pair, d3, base + side, pn);
    n = mjm_add_contact(c, n, pair, d3, base - side, pn);
  }
  return n;
}

// "is this candidate better than the best so far" for the masked searches below. MuJoCo Warp adds
// -1e6 to vertices outside the 1 mm slab and compares the sums; that is: a vertex inside the slab
// beats any vertex outside it, and otherwise the larger value wins.
struct MjmBest { int inside; real value; };
static inline bool mjm_better(MjmBest best, int inside, real value) {
  if (inside != best.inside) return inside > best.inside;
  return value > best.value;
}

// Floor against a convex mesh. This follows MuJoCo Warp 3.12's plane_convex (Apache-2.0) without its fourth
// point, not MuJoCo C's mjc_PlaneConvex: among the hull's vertices within 1 mm of the deepest one take the
// deepest (a), the one furthest from a (b) and the one furthest from the line a-b (c). Each becomes a
// contact at its own depth. MuJoCo C picks its points differently, so this is the engine's one deliberate
// difference in contact generation.
static int mjm_plane_mesh(MjmCtx c, int n, int pair, V3 pn, V3 pp, V3 pos, M3 mat, int mesh) {
  V3 pl = m_tmulv(mat, pp - pos);  // plane point and normal in the mesh's own frame
  V3 nl = m_tmulv(mat, pn);
  int vnum = c.mi[MJM_I_MESH + MJM_MESH_ISIZE * mesh + 1];
  int gadr = c.mi[MJM_I_MESH + MJM_MESH_ISIZE * mesh + 2];
  MJM_CONST real *V = c.mf + MJM_F_VERT + 3 * c.mi[MJM_I_MESH + MJM_MESH_ISIZE * mesh];
#define MJM_SUP(i) v_dot(pl - ldc3(V + 3 * (i)), nl)  // depth of vertex i below the plane
  int idx[4];
  idx[0] = -1; idx[1] = -1; idx[2] = -1; idx[3] = -1;
  if (gadr < 0 || vnum < 10) {
    real best = MJM_R(-1e6);
    for (int i = 0; i < vnum; i++) {
      real s = MJM_SUP(i);
      if (s > best) { best = s; idx[0] = i; }
    }
    if (best <= 0) return n;
    real thr = best - MJM_R(1e-3);
    V3 a = ldc3(V + 3 * idx[0]);
    MjmBest bb; bb.inside = 0; bb.value = 0;
    for (int i = 0; i < vnum; i++) {
      V3 e = a - ldc3(V + 3 * i);
      int ins = MJM_SUP(i) > thr;
      real v = v_dot(e, e);
      if (mjm_better(bb, ins, v)) { bb.inside = ins; bb.value = v; idx[1] = i; }
    }
    V3 b = idx[1] >= 0 ? ldc3(V + 3 * idx[1]) : mk3(0, 0, 0);
    V3 ab = v_cross(nl, a - b);
    bb.inside = 0; bb.value = 0;
    for (int i = 0; i < vnum; i++) {
      int ins = MJM_SUP(i) > thr;
      real v = fabs(v_dot(a - ldc3(V + 3 * i), ab));
      if (mjm_better(bb, ins, v)) { bb.inside = ins; bb.value = v; idx[2] = i; }
    }
    // MuJoCo Warp's fourth point (d) is always dropped when a, b and c are distinct and equals one of
    // them otherwise only by coincidence. It is searched for the cases where one of b, c repeats a
    V3 cc = idx[2] >= 0 ? ldc3(V + 3 * idx[2]) : mk3(0, 0, 0);
    V3 ac = v_cross(nl, a - cc), bc = v_cross(nl, b - cc);
    real dbest = MJM_R(-1);
    for (int i = 0; i < vnum; i++) {
      if (!(MJM_SUP(i) > thr)) continue;
      V3 p = ldc3(V + 3 * i);
      real v = fabs(v_dot(a - p, ac)) + fabs(v_dot(b - p, bc));
      if (v > dbest) { dbest = v; idx[3] = i; }
    }
  } else {
    MJM_CONST int *G = c.mi + MJM_I_GRAPH + gadr;
    int numvert = G[0];
    MJM_CONST int *edgeadr = G + 2;
    MJM_CONST int *globalid = G + 2 + numvert;
    MJM_CONST int *localid = G + 2 + 2 * numvert;
    int imax = 0, prev;
    real best = MJM_R(-1e6);
    do {  // climb along the hull's edges to the deepest vertex
      prev = imax;
      for (int i = edgeadr[prev]; localid[i] >= 0; i++) {
        int sub = localid[i];
        real s = MJM_SUP(globalid[sub]);
        if (s > best) { best = s; imax = sub; }
      }
    } while (imax != prev);
    if (best <= 0) return n;
    real thr = rmax(best - MJM_R(1e-3), 0);
    real ad = MJM_R(-1e6);
    do {
      prev = imax;
      for (int i = edgeadr[prev]; localid[i] >= 0; i++) {
        int sub = localid[i];
        real s = MJM_SUP(globalid[sub]);
        if (s > thr && s > ad) { ad = s; imax = sub; }
      }
    } while (imax != prev);
    idx[0] = globalid[imax];
    V3 a = ldc3(V + 3 * idx[0]);
    MjmBest bb; bb.inside = 0; bb.value = 0;
    do {
      prev = imax;
      for (int i = edgeadr[prev]; localid[i] >= 0; i++) {
        int sub = localid[i], gi = globalid[sub];
        V3 e = a - ldc3(V + 3 * gi);
        int ins = MJM_SUP(gi) > thr;
        real v = v_dot(e, e);
        if (mjm_better(bb, ins, v)) { bb.inside = ins; bb.value = v; imax = sub; }
      }
    } while (imax != prev);
    idx[1] = globalid[imax];
    V3 b = ldc3(V + 3 * idx[1]);
    V3 ab = v_cross(nl, a - b);
    bb.inside = 0; bb.value = 0;
    do {
      prev = imax;
      for (int i = edgeadr[prev]; localid[i] >= 0; i++) {
        int sub = localid[i], gi = globalid[sub];
        int ins = MJM_SUP(gi) > thr;
        real v = fabs(v_dot(a - ldc3(V + 3 * gi), ab));
        if (mjm_better(bb, ins, v)) { bb.inside = ins; bb.value = v; imax = sub; }
      }
    } while (imax != prev);
    idx[2] = globalid[imax];
    V3 cc = ldc3(V + 3 * idx[2]);
    V3 ac = v_cross(nl, a - cc), bc = v_cross(nl, b - cc);
    real dbest = MJM_R(-1);
    do {
      prev = imax;
      for (int i = edgeadr[prev]; localid[i] >= 0; i++) {
        int sub = localid[i], gi = globalid[sub];
        if (!(MJM_SUP(gi) > thr)) continue;
        V3 p = ldc3(V + 3 * gi);
        real v = fabs(v_dot(a - p, ac)) + fabs(v_dot(b - p, bc));
        if (v > dbest) { dbest = v; imax = sub; }
      }
    } while (imax != prev);
    idx[3] = globalid[imax];
  }
  // distinct vertices in the order d, c, b, a; at most three, dropping d first
  int keep[4];
  int nkeep = 0;
  for (int i = 3; i >= 0; i--) {
    int id = idx[i], count = 0;
    if (id < 0) continue;
    for (int j = 0; j <= i; j++) count += (idx[j] == id);
    if (count == 1) keep[nkeep++] = id;
  }
  for (int q = nkeep > 3 ? nkeep - 3 : 0; q < nkeep; q++) {
    real dist = -MJM_SUP(keep[q]);
    if (dist >= 0) continue;  // only penetrating points act (margin 0)
    V3 w = m_mulv(mat, ldc3(V + 3 * keep[q]));
    n = mjm_add_contact(c, n, pair, dist, pos + w - pn * (dist * MJM_R(0.5)), pn);
  }
#undef MJM_SUP
  return n;
}

#include "mjm_ccd.h"

#ifndef MJM_ON_EXACT_TEST
#define MJM_ON_EXACT_TEST(pair, count)  // test hook (CPU builds): called after every exact shape-against-shape test
#endif

static MjmShape mjm_shape(MjmCtx c, int g, V3 pos, M3 bmat) {
  MjmShape s;
  s.pos = pos;
  s.rot = m_mul(bmat, ldcm(c.mf + MJM_F_GEOM_MAT + 9 * g));
  s.radius = c.mf[MJM_F_GEOM_SIZE + 3 * g];
  s.halflen = c.mf[MJM_F_GEOM_SIZE + 3 * g + 1];
  int mesh = c.mi[MJM_I_GEOM_MESH + g];
  s.cylinder = mesh < 0;
  s.vertadr = 0; s.vertnum = 0; s.graphadr = -1; s.polyadr = 0; s.polynum = 0; s.extadr = 0;
  if (mesh >= 0) {
    MJM_CONST int *mi = c.mi + MJM_I_MESH + MJM_MESH_ISIZE * mesh;
    s.vertadr = mi[0]; s.vertnum = mi[1]; s.graphadr = mi[2]; s.polyadr = mi[3]; s.polynum = mi[4];
    s.extadr = 27 * mesh;
  }
  s.vertindex = -1;
  s.meshindex = -1;
  return s;
}

// the shape's bounding box in the world: centre, and the half sizes along the shape's own axes
static inline V3 mjm_box_centre(MjmCtx c, int g, MjmShape s) { return s.pos + m_mulv(s.rot, ldc3(c.mf + MJM_F_GEOM_AABB + 6 * g)); }

// mj_collision: the floor against every shape, then the robot's shapes against each other. Shape pairs
// are grouped by pair of bodies and sieved before the exact test: spheres around the two bodies, the
// shape's sphere against the other body's, the two shapes' spheres, then their bounding boxes. Each
// sieve only removes pairs that cannot touch, so the contacts are those of testing every pair.
static void mjm_collide(MjmCtx c) {
  MJM_DEV real *xpos = c.ws + MJM_W_XPOS;
  MJM_DEV real *xmat = c.ws + MJM_W_XMAT;
  MJM_DEV real *gpos = c.ws + MJM_W_GPOS;
  MJM_DEV real *bcen = c.ws + MJM_W_BCEN;
  V3 pn = ldc3(c.mf + MJM_F_PLANE), pp = ldc3(c.mf + MJM_F_PLANE + 3);
  int body = -1;
  V3 bpos = mk3(0, 0, 0);
  M3 bmat;
  for (int i = 0; i < 9; i++) bmat.m[i] = 0;
  for (int g = 0; g < MJM_NGEOM; g++) {  // where every shape is, and the sphere around each body's shapes
    int b = c.mi[MJM_I_GEOM_BODY + g];
    if (b == 0) continue;
    if (b != body) {
      body = b;
      bpos = ld3(xpos + 3 * b);
      bmat = ldm(xmat + 9 * b);
      st3(bcen + 3 * b, bpos + m_mulv(bmat, ldc3(c.mf + MJM_F_BODY_BOUND + 4 * b)));
    }
    st3(gpos + 3 * g, bpos + m_mulv(bmat, ldc3(c.mf + MJM_F_GEOM_POS + 3 * g)));
  }

  int n = 0, nccd = 0;
  body = -1;
  for (int k = 0; k < MJM_NPLANEPAIR; k++) {
    int g = c.mi[MJM_I_PAIR + MJM_PAIR_ISIZE * k + 1];
    V3 p = ld3(gpos + 3 * g);
    if (v_dot(p - pp, pn) > c.mf[MJM_F_GEOM_RBOUND + g]) continue;  // its bounding sphere is above the floor
    int b = c.mi[MJM_I_GEOM_BODY + g];
    if (b != body) { body = b; bmat = ldm(xmat + 9 * b); }
    M3 gmat = m_mul(bmat, ldcm(c.mf + MJM_F_GEOM_MAT + 9 * g));
    if (c.mi[MJM_I_PAIR + MJM_PAIR_ISIZE * k + 3] == MJM_KIND_PLANE_CYLINDER)
      n = mjm_plane_cylinder(c, n, k, pn, pp, p, gmat, c.mf[MJM_F_GEOM_SIZE + 3 * g], c.mf[MJM_F_GEOM_SIZE + 3 * g + 1]);
    else
      n = mjm_plane_mesh(c, n, k, pn, pp, p, gmat, c.mi[MJM_I_GEOM_MESH + g]);
  }

#ifndef MJM_PROBE_NO_SELF  // profiling switch: defined, only the floor is tested
  const real slack = MJM_R(1e-5);  // the sieves are this generous, so rounding never drops a touching pair
  for (int q = 0; q < MJM_NBODYPAIR; q++) {
    MJM_CONST int *bp = c.mi + MJM_I_BODYPAIR + MJM_BODYPAIR_ISIZE * q;
    int ba = bp[0], bb = bp[1];
    V3 ca = ld3(bcen + 3 * ba), cb = ld3(bcen + 3 * bb);
    real ra = c.mf[MJM_F_BODY_BOUND + 4 * ba + 3], rb = c.mf[MJM_F_BODY_BOUND + 4 * bb + 3];
    V3 d = ca - cb;
    real reach = ra + rb + slack;
    if (v_dot(d, d) > reach * reach) continue;
    int na = bp[2], nb = bp[3];
    MJM_CONST int *ga = c.mi + MJM_I_BPGEOM + bp[4];
    MJM_CONST int *gb = c.mi + MJM_I_BPGEOM + bp[5];
    MJM_CONST int *block = c.mi + MJM_I_BPBLOCK + bp[6];
    M3 mata = ldm(xmat + 9 * ba), matb = ldm(xmat + 9 * bb);
    for (int ia = 0; ia < na; ia++) {
      int g1 = ga[ia];
      V3 p1 = ld3(gpos + 3 * g1);
      real r1 = c.mf[MJM_F_GEOM_RBOUND + g1];
      d = p1 - cb;
      reach = r1 + rb + slack;
      if (v_dot(d, d) > reach * reach) continue;
      int loaded = 0;
      MjmShape s1;
      V3 c1 = mk3(0, 0, 0), h1 = mk3(0, 0, 0);
      for (int ib = 0; ib < nb; ib++) {
        int pair = block[ia * nb + ib];
        if (pair < 0) continue;
        int g2 = gb[ib];
        V3 p2 = ld3(gpos + 3 * g2);
        d = p1 - p2;
        reach = r1 + c.mf[MJM_F_GEOM_RBOUND + g2] + slack;
        if (v_dot(d, d) > reach * reach) continue;
        if (!loaded) {
          s1 = mjm_shape(c, g1, p1, mata);
          c1 = mjm_box_centre(c, g1, s1);
          h1 = ldc3(c.mf + MJM_F_GEOM_AABB + 6 * g1 + 3);
          loaded = 1;
        }
        MjmShape s2 = mjm_shape(c, g2, p2, matb);
        if (!mjm_boxes_overlap(c1, s1.rot, h1, mjm_box_centre(c, g2, s2), s2.rot, ldc3(c.mf + MJM_F_GEOM_AABB + 6 * g2 + 3))) continue;
        nccd++;
#ifdef MJM_PROBE_NO_CCD  // profiling switch: the sieves run, the exact test does not
        continue;
#endif
        real dist[4];
        V3 normal[4], pos[4];
        // the pair's first shape is the one MuJoCo puts first (lower type, then lower number)
        int first = c.mi[MJM_I_PAIR + MJM_PAIR_ISIZE * pair] == g1;
        int count = first ? mjm_convex_pair(c, s1, s2, dist, pos, normal) : mjm_convex_pair(c, s2, s1, dist, pos, normal);
        MJM_ON_EXACT_TEST(pair, count);
        for (int k = 0; k < count; k++)
          if (dist[k] < 0) n = mjm_add_contact(c, n, pair, dist[k], pos[k], normal[k]);  // a point at depth zero does not act
      }
    }
  }
#endif
  c.wi[MJM_WI_NCON] = n;
  c.wi[MJM_WI_NCCD] = nccd;
}

// ---------------------------------------------------------------- constraints

// getimpedance with margin 0: how hard a constraint is, as a function of its violation
static inline real mjm_impedance(MJM_CONST real *solimp, real pos) {
  real dmin = solimp[0], dmax = solimp[1], width = solimp[2], mid = solimp[3], power = solimp[4];
  if (dmin == dmax || width <= MJM_MINVAL) return MJM_R(0.5) * (dmin + dmax);
  real x = fabs(pos / width);
  if (x >= 1) return dmax;
  if (x <= 0) return dmin;
  real y;
  if (power == 1) y = x;
  else if (x <= mid) y = (power == 2 ? x * x : pow(x, power)) / (power == 2 ? mid : pow(mid, power - 1));
  else {
    real u = 1 - x, m1 = 1 - mid;
    y = 1 - (power == 2 ? u * u : pow(u, power)) / (power == 2 ? m1 : pow(m1, power - 1));
  }
  return dmin + y * (dmax - dmin);
}

// mj_makeConstraint + mj_makeImpedance + mj_referenceConstraint. Rows: joint dry friction (always, no
// stored Jacobian: one joint each), joint limits that are passed, then 3 or 4 rows per contact.
// Stored Jacobian row r belongs to constraint row MJM_NFLOSS + r.
static void mjm_constraints(MjmCtx c) {
  MJM_DEV real *J = c.ws + MJM_W_EFC_J;
  MJM_DEV real *aref = c.ws + MJM_W_EFC_AREF;
  MJM_DEV real *D = c.ws + MJM_W_EFC_D;
  MJM_DEV real *qpos = c.st + MJM_S_QPOS;
  MJM_DEV real *qvel = c.st + MJM_S_QVEL;
  MJM_DEV real *cdof = c.ws + MJM_W_CDOF;
  int row = 0;
  for (int k = 0; k < MJM_NFLOSS; k++, row++) {
    int dof = c.mi[MJM_I_FLOSS_DOF + k];
    real imp = c.mf[MJM_F_FLOSS + 3 * k + 1];
    real R = rmax(MJM_MINVAL, (1 - imp) * c.wp[MJM_P_DOFINVW + dof] / imp);
    D[row] = 1 / R;
    aref[row] = -c.mf[MJM_F_FLOSS + 3 * k + 2] * qvel[dof];
  }
  int nlimit = 0;
  for (int k = 0; k < MJM_NLIMIT; k++) {
    int dof = c.mi[MJM_I_LIMIT + 2 * k];
    real q = qpos[c.mi[MJM_I_LIMIT + 2 * k + 1]];
    MJM_CONST real *lim = c.mf + MJM_F_LIMIT + 9 * k;
    for (int side = -1; side <= 1; side += 2) {
      real dist = side < 0 ? q - lim[0] : lim[1] - q;
      if (dist >= 0) continue;
      MJM_DEV real *Jr = J + MJM_NV * (row - MJM_NFLOSS);
      for (int d = 0; d < MJM_NV; d++) Jr[d] = 0;
      Jr[dof] = MJM_R(-1) * side;
      real imp = mjm_impedance(lim + 4, dist);
      real R = rmax(MJM_MINVAL, (1 - imp) * c.wp[MJM_P_DOFINVW + dof] / imp);
      D[row] = 1 / R;
      aref[row] = -lim[3] * (-side * qvel[dof]) - lim[2] * imp * dist;
      row++;
      nlimit++;
    }
  }
  c.wi[MJM_WI_NLIMIT] = nlimit;

  V3 com = ld3(c.ws + MJM_W_COM);
  int ncon = c.wi[MJM_WI_NCON];
  int kept = 0;
  for (int k = 0; k < ncon; k++) {
    MJM_DEV real *con = c.ws + MJM_W_CON + MJM_CON_SIZE * k;
    MJM_DEV int *ci = c.wi + MJM_WI_CON + MJM_CON_ISIZE * k;
    int pair = ci[0];
    MJM_CONST int *pi = c.mi + MJM_I_PAIR + MJM_PAIR_ISIZE * pair;
    MJM_CONST real *pf = c.mf + MJM_F_PAIR + MJM_PAIR_FSIZE * pair;
    int g1 = pi[0], g2 = pi[1], dim = pi[2];
    if (row + dim > MJM_MAXEFC) {  // out of rows: this and the remaining contacts are left out
      c.wi[MJM_WI_FLAGS] |= MJM_FLAG_ROW_OVERFLOW;
      break;
    }
    int b1 = c.mi[MJM_I_GEOM_BODY + g1], b2 = c.mi[MJM_I_GEOM_BODY + g2];
    real dist = con[0];
    // friction of the pair: the larger of the two shapes' values (mj_contactParam), never below mjMINMU
    real slide = rmax(MJM_MINMU, rmax(c.wp[MJM_P_FRICTION + 3 * g1], c.wp[MJM_P_FRICTION + 3 * g2]));
    real spin = rmax(MJM_MINMU, rmax(c.wp[MJM_P_FRICTION + 3 * g1 + 1], c.wp[MJM_P_FRICTION + 3 * g2 + 1]));
    // regularization: R = (1 - d)/d * (inverse mass seen by the contact), softer by impratio along the floor
    real imp = mjm_impedance(pf + 2, dist);
    real tran = c.wp[MJM_P_INVW + 2 * b1] + c.wp[MJM_P_INVW + 2 * b2];
    real R0 = rmax(MJM_MINVAL, (1 - imp) * tran / imp);
    real R1 = R0 / rmax(MJM_MINVAL, MJM_IMPRATIO);
    con[13] = slide * sqrt(R1 / R0);  // mu of the regularized cone
    con[14] = slide; con[15] = slide; con[16] = spin;
    ci[1] = b1; ci[2] = b2; ci[3] = dim; ci[4] = row;
    D[row] = 1 / R0;
    D[row + 1] = 1 / R1;
    D[row + 2] = 1 / R1;
    if (dim > 3) D[row + 3] = 1 / (R1 * slide * slide / (spin * spin));

    // Jacobian: velocity of body 2 minus body 1 at the contact point, in the contact frame
    V3 off = ld3(con + 1) - com;
    V3 f0 = ld3(con + 4), f1 = ld3(con + 7), f2 = ld3(con + 10);
    int m1 = mjm_body_dofmask[b1], m2 = mjm_body_dofmask[b2];
    MJM_DEV real *Jr = J + MJM_NV * (row - MJM_NFLOSS);
    real vel[4];
    vel[0] = 0; vel[1] = 0; vel[2] = 0; vel[3] = 0;
    for (int d = 0; d < MJM_NV; d++) {
      int s = ((m2 >> d) & 1) - ((m1 >> d) & 1);
      real j0 = 0, j1 = 0, j2 = 0, j3 = 0;
      if (s != 0) {
        V3 ang = ld3(cdof + 6 * d);
        V3 lin = (ld3(cdof + 6 * d + 3) + v_cross(ang, off)) * MJM_R(s);
        j0 = v_dot(f0, lin); j1 = v_dot(f1, lin); j2 = v_dot(f2, lin);
        j3 = v_dot(f0, ang) * s;
      }
      Jr[d] = j0; Jr[MJM_NV + d] = j1; Jr[2 * MJM_NV + d] = j2;
      vel[0] += j0 * qvel[d]; vel[1] += j1 * qvel[d]; vel[2] += j2 * qvel[d];
      if (dim > 3) { Jr[3 * MJM_NV + d] = j3; vel[3] += j3 * qvel[d]; }
    }
    // reference acceleration: a spring-damper pulls the penetration to zero; along the floor only the damper
    aref[row] = -pf[1] * vel[0] - pf[0] * imp * dist;
    for (int j = 1; j < dim; j++) aref[row + j] = -pf[1] * vel[j];
    row += dim;
    kept++;
  }
  c.wi[MJM_WI_NCON] = kept;
  c.wi[MJM_WI_NEFC] = row;
}

// ---------------------------------------------------------------- solver

// J v - (optionally) aref for every row
static void mjm_mul_jac(MjmCtx c, MJM_DEV real *out, MJM_DEV real *v, int subtract_aref) {
  MJM_DEV real *J = c.ws + MJM_W_EFC_J;
  MJM_DEV real *aref = c.ws + MJM_W_EFC_AREF;
  int nefc = c.wi[MJM_WI_NEFC];
  for (int k = 0; k < MJM_NFLOSS; k++) out[k] = v[c.mi[MJM_I_FLOSS_DOF + k]];
  for (int r = MJM_NFLOSS; r < nefc; r++) {
    MJM_DEV real *Jr = J + MJM_NV * (r - MJM_NFLOSS);
    real s = 0;
    for (int d = 0; d < MJM_NV; d++) s += Jr[d] * v[d];
    out[r] = s;
  }
  if (subtract_aref)
    for (int r = 0; r < nefc; r++) out[r] -= aref[r];
}

// mj_constraintUpdate: constraint forces for the current J qacc - aref, each row's state
// (0 inactive, 1 quadratic, 2 on the friction cone; a contact's state sits on its first row),
// the joint forces they give, and the constraint part of the cost
static real mjm_update(MjmCtx c) {
  MJM_DEV real *D = c.ws + MJM_W_EFC_D;
  MJM_DEV real *jar = c.ws + MJM_W_EFC_JAREF;
  MJM_DEV real *force = c.ws + MJM_W_EFC_FORCE;
  MJM_DEV real *J = c.ws + MJM_W_EFC_J;
  MJM_DEV real *qfrc = c.ws + MJM_W_QFRC_CON;
  MJM_DEV int *state = c.wi + MJM_WI_STATE;
  int nlimit = c.wi[MJM_WI_NLIMIT], ncon = c.wi[MJM_WI_NCON];
  real cost = 0;
  for (int d = 0; d < MJM_NV; d++) qfrc[d] = 0;
  for (int k = 0; k < MJM_NFLOSS; k++) {  // dry friction: quadratic near zero, linear beyond (a Huber cost)
    real x = jar[k], f = c.mf[MJM_F_FLOSS + 3 * k], rf = f / D[k];
    if (x <= -rf) { force[k] = f; state[k] = 0; cost += MJM_R(-0.5) * rf * f - f * x; }
    else if (x >= rf) { force[k] = -f; state[k] = 0; cost += MJM_R(-0.5) * rf * f + f * x; }
    else { force[k] = -D[k] * x; state[k] = 1; cost += MJM_R(0.5) * D[k] * x * x; }
    qfrc[c.mi[MJM_I_FLOSS_DOF + k]] += force[k];
  }
  for (int r = MJM_NFLOSS; r < MJM_NFLOSS + nlimit; r++) {  // limits push one way only
    if (jar[r] >= 0) { force[r] = 0; state[r] = 0; continue; }
    force[r] = -D[r] * jar[r];
    state[r] = 1;
    cost += MJM_R(0.5) * D[r] * jar[r] * jar[r];
    MJM_DEV real *Jr = J + MJM_NV * (r - MJM_NFLOSS);
    for (int d = 0; d < MJM_NV; d++) qfrc[d] += Jr[d] * force[r];
  }
  for (int k = 0; k < ncon; k++) {  // contacts: elliptic friction cone
    MJM_DEV real *con = c.ws + MJM_W_CON + MJM_CON_SIZE * k;
    MJM_DEV int *ci = c.wi + MJM_WI_CON + MJM_CON_ISIZE * k;
    int dim = ci[3], r = ci[4];
    real mu = con[13];
    real N = jar[r] * mu, T2 = 0;
    for (int j = 1; j < dim; j++) { real u = jar[r + j] * con[13 + j]; T2 += u * u; }
    real T = T2 <= MJM_TSQR_MIN ? MJM_R(0) : sqrt(T2);
    if (N >= mu * T || (T <= 0 && N >= 0)) {  // separating: no force
      for (int j = 0; j < dim; j++) force[r + j] = 0;
      state[r] = 0;
      continue;
    }
    if (mu * N + T <= 0 || (T <= 0 && N < 0)) {  // inside the cone: plain quadratic
      for (int j = 0; j < dim; j++) {
        force[r + j] = -D[r + j] * jar[r + j];
        cost += MJM_R(0.5) * D[r + j] * jar[r + j] * jar[r + j];
      }
      state[r] = 1;
    } else {  // on the cone surface: sliding
      real Dm = D[r] / (mu * mu * (1 + mu * mu));
      real NmT = N - mu * T;
      cost += MJM_R(0.5) * Dm * NmT * NmT;
      force[r] = -Dm * NmT * mu;
      for (int j = 1; j < dim; j++) force[r + j] = -force[r] / T * (jar[r + j] * con[13 + j]) * con[13 + j];
      state[r] = 2;
    }
    MJM_DEV real *Jr = J + MJM_NV * (r - MJM_NFLOSS);
    int mask = mjm_body_dofmask[ci[1]] ^ mjm_body_dofmask[ci[2]];
    for (int d = 0; d < MJM_NV; d++) {
      if (!((mask >> d) & 1)) continue;
      real s = 0;
      for (int j = 0; j < dim; j++) s += Jr[MJM_NV * j + d] * force[r + j];
      qfrc[d] += s;
    }
  }
  return cost;
}

// Newton's matrix: M + J' W J over the active rows (lower triangle), factorized in place
static void mjm_hessian(MjmCtx c) {
  MJM_DEV real *H = c.ws + MJM_W_H;
  MJM_DEV real *M = c.ws + MJM_W_M;
  MJM_DEV real *D = c.ws + MJM_W_EFC_D;
  MJM_DEV real *jar = c.ws + MJM_W_EFC_JAREF;
  MJM_DEV real *J = c.ws + MJM_W_EFC_J;
  MJM_DEV int *state = c.wi + MJM_WI_STATE;
  int nlimit = c.wi[MJM_WI_NLIMIT], ncon = c.wi[MJM_WI_NCON];
  for (int i = 0; i < MJM_NV * MJM_NV; i++) H[i] = M[i];
  for (int k = 0; k < MJM_NFLOSS; k++) {
    int dof = c.mi[MJM_I_FLOSS_DOF + k];
    if (state[k]) H[MJM_NV * dof + dof] += D[k];
  }
  for (int r = MJM_NFLOSS; r < MJM_NFLOSS + nlimit; r++) {
    if (!state[r]) continue;
    MJM_DEV real *Jr = J + MJM_NV * (r - MJM_NFLOSS);
    for (int p = 0; p < MJM_NV; p++) {
      if (Jr[p] == 0) continue;
      real t = D[r] * Jr[p];
      for (int q = p; q < MJM_NV; q++) H[MJM_NV * q + p] += Jr[q] * t;
    }
  }
  for (int k = 0; k < ncon; k++) {
    MJM_DEV real *con = c.ws + MJM_W_CON + MJM_CON_SIZE * k;
    MJM_DEV int *ci = c.wi + MJM_WI_CON + MJM_CON_ISIZE * k;
    int dim = ci[3], r = ci[4];
    if (!state[r]) continue;
    real Hc[16];  // the contact's own dim x dim curvature
    for (int i = 0; i < 16; i++) Hc[i] = 0;
    if (state[r] == 1) {
      for (int j = 0; j < dim; j++) Hc[4 * j + j] = D[r + j];
    } else {  // cone Hessian (mj_constraintUpdate_impl)
      real mu = con[13];
      real U[4], S[4];
      S[0] = mu;
      U[0] = jar[r] * mu;
      real T2 = 0;
      for (int j = 1; j < dim; j++) { S[j] = con[13 + j]; U[j] = jar[r + j] * S[j]; T2 += U[j] * U[j]; }
      real T = sqrt(T2), N = U[0];  // T > 1e-15: mjm_update gave this contact state 2
      real Dm = D[r] / (mu * mu * (1 + mu * mu));
      // Written with the direction of sliding U / T and with N / T. MuJoCo's U[a] U[b] N / T^3 is the same number, but
      // T^3 leaves the float range long before the result does.
      real ratio = mu * N / T, inv = 1 / T;
      for (int j = 1; j < dim; j++) U[j] *= inv;
      Hc[0] = 1;
      for (int j = 1; j < dim; j++) { Hc[j] = -mu * U[j]; Hc[4 * j] = Hc[j]; }
      for (int a = 1; a < dim; a++)
        for (int b = 1; b < dim; b++) Hc[4 * a + b] = ratio * U[a] * U[b];
      for (int j = 1; j < dim; j++) Hc[4 * j + j] += mu * mu - ratio;
      for (int a = 0; a < dim; a++)
        for (int b = 0; b < dim; b++) Hc[4 * a + b] *= Dm * S[a] * S[b];
    }
    MJM_DEV real *Jr = J + MJM_NV * (r - MJM_NFLOSS);
    int mask = mjm_body_dofmask[ci[1]] ^ mjm_body_dofmask[ci[2]];
    for (int p = 0; p < MJM_NV; p++) {
      if (!((mask >> p) & 1)) continue;
      real t[4];
      for (int a = 0; a < dim; a++) {
        real s = 0;
        for (int b = 0; b < dim; b++) s += Hc[4 * a + b] * Jr[MJM_NV * b + p];
        t[a] = s;
      }
      for (int q = p; q < MJM_NV; q++) {
        if (!((mask >> q) & 1)) continue;
        real s = 0;
        for (int a = 0; a < dim; a++) s += Jr[MJM_NV * a + q] * t[a];
        H[MJM_NV * q + p] += s;
      }
    }
  }
  if (mjm_chol_above(H, H, c.ws + MJM_W_LM)) c.wi[MJM_WI_FLAGS] |= MJM_FLAG_PIVOT;
}

// slope and curvature of the cost along the search direction at step alpha (PrimalEval)
struct MjmSlope { real d1, d2; };
static MjmSlope mjm_slope(MjmCtx c, real alpha, real g1, real g2) {
  MJM_DEV real *D = c.ws + MJM_W_EFC_D;
  MJM_DEV real *jar = c.ws + MJM_W_EFC_JAREF;
  MJM_DEV real *jv = c.ws + MJM_W_EFC_JV;
  int nlimit = c.wi[MJM_WI_NLIMIT], ncon = c.wi[MJM_WI_NCON];
  MjmSlope s;
  s.d1 = 2 * alpha * g2 + g1;  // the Gauss term (inertia)
  s.d2 = 2 * g2;
  for (int k = 0; k < MJM_NFLOSS; k++) {
    real x = jar[k] + alpha * jv[k], f = c.mf[MJM_F_FLOSS + 3 * k], rf = f / D[k];
    if (x <= -rf) s.d1 -= f * jv[k];
    else if (x >= rf) s.d1 += f * jv[k];
    else { s.d1 += D[k] * x * jv[k]; s.d2 += D[k] * jv[k] * jv[k]; }
  }
  for (int r = MJM_NFLOSS; r < MJM_NFLOSS + nlimit; r++) {
    real x = jar[r] + alpha * jv[r];
    if (x < 0) { s.d1 += D[r] * x * jv[r]; s.d2 += D[r] * jv[r] * jv[r]; }
  }
  for (int k = 0; k < ncon; k++) {
    MJM_DEV real *con = c.ws + MJM_W_CON + MJM_CON_SIZE * k;
    MJM_DEV int *ci = c.wi + MJM_WI_CON + MJM_CON_ISIZE * k;
    int dim = ci[3], r = ci[4];
    real mu = con[13];
    // The tangential part at this step, component by component. MuJoCo expands its square into
    // UU + alpha (2 UV + alpha VV). Where a contact goes from sliding to sticking that sum is a millionth of its terms,
    // and in float nothing of it is left: the length T no longer fits its own slope T1, the curvature comes out
    // negative and the line search runs off. From the components, T and
    // T1 always fit each other: |T1| <= sqrt(VV), so T2 >= 0.
    real N = (jar[r] + alpha * jv[r]) * mu, V0 = jv[r] * mu, Tsqr = 0, WV = 0, VV = 0;
    for (int j = 1; j < dim; j++) {
      real f = con[13 + j];
      real v = jv[r + j] * f, w = (jar[r + j] + alpha * jv[r + j]) * f;
      Tsqr += w * w;
      WV += w * v;
      VV += v * v;
    }
    int zone;  // 0 separating, 1 inside the cone, 2 on its surface
    real T = 0;
    if (Tsqr <= MJM_TSQR_MIN) zone = N < 0 ? 1 : 0;
    else {
      T = sqrt(Tsqr);
      zone = N >= mu * T ? 0 : (mu * N + T <= 0 ? 1 : 2);
    }
    if (zone == 1) {
      for (int j = 0; j < dim; j++) {
        s.d1 += D[r + j] * (jar[r + j] + alpha * jv[r + j]) * jv[r + j];
        s.d2 += D[r + j] * jv[r + j] * jv[r + j];
      }
    } else if (zone == 2) {
      real Dm = D[r] / (mu * mu * (1 + mu * mu));
      real T1 = WV / T;                              // dT / d alpha
      real T2 = rmax(VV - T1 * T1, MJM_R(0)) / T;    // its second derivative
      s.d1 += Dm * (N - mu * T) * (V0 - mu * T1);
      s.d2 += Dm * ((V0 - mu * T1) * (V0 - mu * T1) + (N - mu * T) * (-mu * T2));
    }
  }
  if (!(s.d2 > 0)) s.d2 = MJM_MINVAL;
  return s;
}

// Debugging only (trace, a constant at every call): the line search's evaluations are kept in the scratch of the
// shape-against-shape test, which is not in use while the solver runs: [0] how many, then step, slope and curvature of each
#define MJM_LS_TRACE_MAX 52
static void mjm_ls_note(MjmCtx c, int at, real alpha, MjmSlope p) {
  if (at >= MJM_LS_TRACE_MAX) return;
  MJM_DEV real *t = c.ws + MJM_W_EPA_VERT;
  t[0] = (real)(at + 1);
  t[1 + 3 * at] = alpha;
  t[2 + 3 * at] = p.d1;
  t[3 + 3 * at] = p.d2;
}

// Exact line search: the step where the slope along the search direction is zero. The cost is convex, so the slope only
// rises, and the search keeps a bracket around its zero.
//  - The inertia alone gives the cost the curvature 2 g2 along the direction, so the slope is zero no later than at
//    -slope(0) / (2 g2). The search is bracketed from the start: whatever rounding does to a curvature, the step can
//    never run off, and a slope that is not a number counts as "too far".
//  - Newton steps on the slope, each taken only if it stays inside the bracket and is less than half the step before
//    the last one; otherwise the middle of the bracket. Where a contact stops sliding the slope rises steeply over a
//    very short stretch, and plain Newton steps hop from one side of that stretch to the other for ever.
static real mjm_linesearch(MjmCtx c, real g1, real g2, real gtol, int trace) {
  MjmSlope p = mjm_slope(c, 0, g1, g2);
  if (trace) mjm_ls_note(c, 0, 0, p);
  if (!(p.d1 < 0) || !(g2 > 0)) return 0;
  gtol = rmax(gtol, MJM_LS_RELTOL * -p.d1);
  real lo = 0, hi = -p.d1 / (2 * g2), alpha = -p.d1 / p.d2;
  if (!(hi < MJM_R(1e30))) return 0;
  if (!(alpha > 0 && alpha < hi)) alpha = hi;
  real before = hi, last = alpha;  // the lengths of the step before the last one and of the last one
  for (int it = 0; it < MJM_LS_ITERATIONS; it++) {
    p = mjm_slope(c, alpha, g1, g2);
    if (trace) mjm_ls_note(c, it + 1, alpha, p);
    if (fabs(p.d1) < gtol) return alpha;
    if (p.d1 < 0) lo = alpha;
    else hi = alpha;
    if (hi - lo <= MJM_LS_STEPTOL * hi) return alpha;  // the zero is bracketed to the last digits
    real step = -p.d1 / p.d2;
    real next = alpha + step;
    if (!(next > lo && next < hi) || !(2 * fabs(step) < fabs(before))) {
      next = MJM_R(0.5) * (lo + hi);
      step = next - alpha;
    }
    if (next == alpha) return alpha;
    before = last;
    last = step;
    alpha = next;
  }
  // out of evaluations: worth a note only if the step is still known to no better than a thousandth
  if (hi - lo > MJM_R(1e-3) * alpha) c.wi[MJM_WI_FLAGS] |= MJM_FLAG_SEARCH;
  return alpha;
}

// total cost at the acceleration in W_QACC (constraint part + Gauss part), also leaves J qacc - aref,
// M qacc and the constraint forces for that acceleration
static real mjm_cost(MjmCtx c) {
  MJM_DEV real *qacc = c.ws + MJM_W_QACC;
  MJM_DEV real *Ma = c.ws + MJM_W_MA;
  mjm_mul_sym(Ma, c.ws + MJM_W_M, qacc);
  mjm_mul_jac(c, c.ws + MJM_W_EFC_JAREF, qacc, 1);
  real cost = mjm_update(c);
  for (int i = 0; i < MJM_NV; i++)
    cost += MJM_R(0.5) * (Ma[i] - c.ws[MJM_W_QFRC_SMOOTH + i]) * (qacc[i] - c.ws[MJM_W_QACC_SMOOTH + i]);
  return cost;
}

// mj_fwdConstraint: the acceleration that minimizes  1/2 (a - a0)' M (a - a0) + constraint cost.
// The problem is convex with a single minimum, so this is MuJoCo's solution whatever path leads to it.
// The solver's start: last tick's acceleration (the warm start), unless the unconstrained one costs less.
static void mjm_solve_start(MjmCtx c) {
  MJM_DEV real *qacc = c.ws + MJM_W_QACC;
  for (int i = 0; i < MJM_NV; i++) qacc[i] = c.ws[MJM_W_QACC_SMOOTH + i];
  real cost_smooth = mjm_cost(c);
  for (int i = 0; i < MJM_NV; i++) qacc[i] = c.st[MJM_S_QACC_WS + i];
  real cost_warm = mjm_cost(c);
  if (!(cost_warm <= cost_smooth)) {
    for (int i = 0; i < MJM_NV; i++) qacc[i] = c.ws[MJM_W_QACC_SMOOTH + i];
    mjm_cost(c);
  }
}

// The first half of a Newton iteration: the gradient, the Newton direction and what the line search needs of it.
struct MjmDirection { int go; real g1, g2, snorm, decrement; };  // go = 0: nothing left to do
static MjmDirection mjm_solve_direction(MjmCtx c) {
  MJM_DEV real *Ma = c.ws + MJM_W_MA;
  MJM_DEV real *grad = c.ws + MJM_W_GRAD;
  MJM_DEV real *search = c.ws + MJM_W_SEARCH;
  MJM_DEV real *Mv = c.ws + MJM_W_MV;
  MJM_DEV real *jv = c.ws + MJM_W_EFC_JV;
  MJM_DEV real *fsmooth = c.ws + MJM_W_QFRC_SMOOTH;
  MJM_DEV real *qfrc = c.ws + MJM_W_QFRC_CON;
  real scale = c.wp[MJM_P_SCALE];
  MjmDirection d;
  d.go = 0; d.g1 = 0; d.g2 = 0; d.snorm = 0; d.decrement = 0;
  real gnorm = 0;
  for (int i = 0; i < MJM_NV; i++) {
    grad[i] = Ma[i] - fsmooth[i] - qfrc[i];
    gnorm += grad[i] * grad[i];
  }
  if (scale * sqrt(gnorm) < MJM_TOLERANCE) return d;
  mjm_hessian(c);
  real snorm = 0;
  for (int i = 0; i < MJM_NV; i++) search[i] = -grad[i];
  mjm_chol_solve(c.ws + MJM_W_H, search);
  for (int i = 0; i < MJM_NV; i++) d.decrement -= MJM_R(0.5) * grad[i] * search[i];
  mjm_mul_sym(Mv, c.ws + MJM_W_M, search);
  mjm_mul_jac(c, jv, search, 0);
  for (int i = 0; i < MJM_NV; i++) {
    snorm += search[i] * search[i];
    d.g1 += search[i] * (Ma[i] - fsmooth[i]);
    d.g2 += MJM_R(0.5) * search[i] * Mv[i];
  }
  d.snorm = sqrt(snorm);
  d.go = d.snorm < MJM_MINVAL ? 0 : 1;
  return d;
}

// The second half: the line search along the direction, and the move. Returns 0 when there was nothing to gain (not an
// iteration), 1 after a move that leaves more to do, 2 after the move that converged. trace: debugging, see mjm_ls_note.
static int mjm_solve_move(MjmCtx c, MjmDirection d, int trace) {
  MJM_DEV real *qacc = c.ws + MJM_W_QACC;
  MJM_DEV real *Ma = c.ws + MJM_W_MA;
  MJM_DEV real *search = c.ws + MJM_W_SEARCH;
  MJM_DEV real *Mv = c.ws + MJM_W_MV;
  MJM_DEV real *jar = c.ws + MJM_W_EFC_JAREF;
  MJM_DEV real *jv = c.ws + MJM_W_EFC_JV;
  int nefc = c.wi[MJM_WI_NEFC];
  real scale = c.wp[MJM_P_SCALE];
  real alpha = mjm_linesearch(c, d.g1, d.g2, MJM_TOLERANCE * MJM_LS_TOLERANCE * d.snorm / scale, trace);
  if (alpha == 0) return 0;
  for (int i = 0; i < MJM_NV; i++) { qacc[i] += alpha * search[i]; Ma[i] += alpha * Mv[i]; }
  for (int r = 0; r < nefc; r++) jar[r] += alpha * jv[r];
  mjm_update(c);
  // the step Newton predicted was worth less than the tolerance: converged (also where float noise ends)
  return scale * d.decrement < MJM_TOLERANCE ? 2 : 1;
}

// One Newton iteration: 0 nothing left to do (not an iteration), 1 more to do, 2 converged.
static int mjm_solve_iterate(MjmCtx c) {
  MjmDirection d = mjm_solve_direction(c);
  if (d.go == 0) return 0;
  return mjm_solve_move(c, d, 0);
}

static void mjm_solve(MjmCtx c) {
  mjm_solve_start(c);
  int iter = 0;
  while (iter < MJM_ITERATIONS) {
    int did = mjm_solve_iterate(c);
    if (did == 0) break;
    iter++;
    if (did == 2) break;
  }
  if (iter >= MJM_ITERATIONS) c.wi[MJM_WI_FLAGS] |= MJM_FLAG_CAPPED;
  c.wi[MJM_WI_NITER] = iter;
}

// ---------------------------------------------------------------- integration

// implicitfast without velocity-dependent forces is semi-implicit Euler: new velocity from the
// acceleration that balances the constraint forces, then positions from the new velocity
static void mjm_integrate(MjmCtx c) {
  MJM_DEV real *acc = c.ws + MJM_W_GRAD;
  MJM_DEV real *qpos = c.st + MJM_S_QPOS;
  MJM_DEV real *qvel = c.st + MJM_S_QVEL;
  for (int i = 0; i < MJM_NV; i++) acc[i] = c.ws[MJM_W_QFRC_SMOOTH + i] + c.ws[MJM_W_QFRC_CON + i];
  mjm_chol_solve(c.ws + MJM_W_LM, acc);
  for (int i = 0; i < MJM_NV; i++) {
    qvel[i] += MJM_TIMESTEP * acc[i];
    c.st[MJM_S_QACC_WS + i] = c.ws[MJM_W_QACC + i];
  }
  for (int b = 1; b < MJM_NBODY; b++) {
    int qa = mjm_body_qposadr[b], da = mjm_body_dofadr[b];
    if (mjm_body_jnttype[b] == MJM_JNT_FREE) {
      for (int i = 0; i < 3; i++) qpos[qa + i] += MJM_TIMESTEP * qvel[da + i];
      // mju_quatIntegrate: rotate by the body-frame angular velocity
      V3 w = ld3(qvel + da + 3);
      real n = v_norm(w);
      V3 axis = n < MJM_MINVAL ? mk3(1, 0, 0) : w * (1 / n);
      stq(qpos + qa + 3, q_mul(q_normalize(ldq(qpos + qa + 3)), q_axisangle(axis, MJM_TIMESTEP * n)));
    } else {
      qpos[qa] += MJM_TIMESTEP * qvel[da];
    }
  }
}

// one tick of mj_step
static void mjm_step(MjmCtx c) {
  c.wi[MJM_WI_FLAGS] = 0;
  mjm_kinematics(c);
  mjm_mass_matrix(c);
  mjm_collide(c);
  mjm_smooth(c);
  mjm_constraints(c);
  mjm_solve(c);
  mjm_integrate(c);
}

// a tick cut short after a stage, for tests and profiling: 1 kinematics, 2 mass matrix, 3 collision,
// 4 smooth forces, 5 constraint rows, 6 solver; 7 or more is the whole tick
static void mjm_step_until(MjmCtx c, int stage) {
  if (stage >= 7) { mjm_step(c); return; }
  c.wi[MJM_WI_FLAGS] = 0;
  mjm_kinematics(c);
  if (stage >= 2) mjm_mass_matrix(c);
  if (stage >= 3) mjm_collide(c);
  if (stage >= 4) mjm_smooth(c);
  if (stage >= 5) mjm_constraints(c);
  if (stage >= 6) mjm_solve(c);
}

#endif
