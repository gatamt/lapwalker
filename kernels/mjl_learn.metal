// The learner's element-wise pieces on the GPU, computing PPO as rsl_rl 5.5 does.
// The matrix products between them are Apple's (MPSMatrixMultiplication). trainer/mjm_train.mm strings them together.
//
// Matrices are row-major floats: one row per robot (rollout) or per sample (minibatch).
// MJL_NACT, the number of actions, is set by the build (tools/build.py).
#include <metal_stdlib>
using namespace metal;

#ifndef MJL_NACT
#error "build with -DMJL_NACT=<number of actions>"
#endif
#define MJL_NSTAT (MJL_NACT + 4)  // per sample: d loss / d log std per action, KL, surrogate, value loss, clipped

// x = (obs - mean) * scale per column; scale = 1 / (std + eps).   p: [0] rows, [1] columns
kernel void mjl_normalize(const device float *obs [[buffer(0)]], constant float *mean [[buffer(1)]], constant float *scale [[buffer(2)]],
                          device float *x [[buffer(3)]], constant uint *p [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
  if (gid >= p[0] * p[1]) return;
  uint col = gid % p[1];
  x[gid] = (obs[gid] - mean[col]) * scale[col];
}

// A hidden layer after its matrix product: add the bias, then ELU.   p: [0] rows, [1] columns
kernel void mjl_bias_elu(device float *z [[buffer(0)]], constant float *bias [[buffer(1)]], constant uint *p [[buffer(2)]],
                         uint gid [[thread_position_in_grid]]) {
  if (gid >= p[0] * p[1]) return;
  float v = z[gid] + bias[gid % p[1]];
  z[gid] = v > 0.0f ? v : exp(v) - 1.0f;
}

// The value head after its matrix product: add the bias.   p: [0] rows, [1] columns
kernel void mjl_bias(device float *z [[buffer(0)]], constant float *bias [[buffer(1)]], constant uint *p [[buffer(2)]],
                     uint gid [[thread_position_in_grid]]) {
  if (gid >= p[0] * p[1]) return;
  z[gid] += bias[gid % p[1]];
}

static inline uint mjl_hash(uint x) {  // lowbias32 (Chris Wellons)
  x ^= x >> 16; x *= 0x7feb352dU;
  x ^= x >> 15; x *= 0x846ca68bU;
  x ^= x >> 16;
  return x;
}
static inline float mjl_uniform(uint key, uint n) {  // [0, 1)
  return (float)(mjl_hash(mjl_hash(n * 0x9E3779B9U + key) ^ key) >> 8) * 5.9604644775390625e-8f;
}

// The policy's action per robot: mean (the last layer's product plus its bias, written back) plus exploration
// noise, and the log of its probability density.
// p: [0] robots, [1] actions per robot, [2] a seed for this step, [3] 1 = no noise (the action is the mean)
kernel void mjl_sample(device float *mu [[buffer(0)]], constant float *bias [[buffer(1)]], constant float *logstd [[buffer(2)]],
                       device float *action [[buffer(3)]], device float *logp [[buffer(4)]], constant uint *p [[buffer(5)]],
                       uint gid [[thread_position_in_grid]]) {
  if (gid >= p[0]) return;
  uint na = p[1];
  uint key = mjl_hash(p[2] * 0x85EBCA6BU + mjl_hash(gid + 1u));
  float sum = 0.0f;
  for (uint j = 0; j < na; j++) {
    float m = mu[gid * na + j] + bias[j];
    mu[gid * na + j] = m;
    float e = 0.0f;
    if (p[3] == 0u) {  // Box-Muller
      float u1 = 1.0f - mjl_uniform(key, 2u * j), u2 = mjl_uniform(key, 2u * j + 1u);
      e = sqrt(-2.0f * log(u1)) * cos(6.283185307179586f * u2);
    }
    action[gid * na + j] = m + exp(logstd[j]) * e;
    sum += -0.5f * e * e - logstd[j] - 0.9189385332046727f;  // 0.5 log(2 pi)
  }
  logp[gid] = sum;
}

// Returns and advantages of a rollout (generalised advantage estimation), one thread per robot.
// out: the task's record per step and robot; values: steps + 1 rows of robots (the last is the value after the rollout).
// p: [0] robots, [1] steps, [2] floats per record, and where in a record: [3] the reward, [4] episode ended, [5] ... by time alone
// f: [0] gamma, [1] lambda
kernel void mjl_gae(const device float *out [[buffer(0)]], const device float *values [[buffer(1)]], device float *adv [[buffer(2)]],
                    device float *ret [[buffer(3)]], constant uint *p [[buffer(4)]], constant float *f [[buffer(5)]],
                    uint gid [[thread_position_in_grid]]) {
  if (gid >= p[0]) return;
  uint n = p[0], stride = p[2];
  float gamma = f[0], lam = f[1], advantage = 0.0f;
  for (int t = (int)p[1] - 1; t >= 0; t--) {
    uint at = (uint)t * n + gid;
    const device float *rec = out + at * stride;
    float value = values[at], next = values[at + n];
    float reward = rec[p[3]] + gamma * value * rec[p[5]];  // an episode that only ran out of time goes on, in the value's eyes
    float alive = 1.0f - rec[p[4]];
    float delta = reward + alive * gamma * next - value;
    advantage = delta + alive * gamma * lam * advantage;
    adv[at] = advantage;
    ret[at] = advantage + value;
  }
}

// A minibatch: the picked samples' rows, the observation normalised, the advantage standardised.
// s per sample: log-probability at the rollout, advantage, return, value at the rollout.
// p: [0] samples, [1] observation columns, [2] actions;   f: [0] mean of all advantages, [1] 1 / (their std + 1e-8)
kernel void mjl_gather(constant uint *pick [[buffer(0)]], const device float *obs [[buffer(1)]], const device float *action [[buffer(2)]],
                       const device float *mu [[buffer(3)]], const device float *logp [[buffer(4)]], const device float *values [[buffer(5)]],
                       const device float *adv [[buffer(6)]], const device float *ret [[buffer(7)]], constant float *mean [[buffer(8)]],
                       constant float *scale [[buffer(9)]], device float *x [[buffer(10)]], device float *a [[buffer(11)]],
                       device float *m [[buffer(12)]], device float *s [[buffer(13)]], constant uint *p [[buffer(14)]],
                       constant float *f [[buffer(15)]], uint gid [[thread_position_in_grid]]) {
  if (gid >= p[0]) return;
  uint row = pick[gid], no = p[1], na = p[2];
  for (uint i = 0; i < no; i++) x[gid * no + i] = (obs[row * no + i] - mean[i]) * scale[i];
  for (uint j = 0; j < na; j++) {
    a[gid * na + j] = action[row * na + j];
    m[gid * na + j] = mu[row * na + j];
  }
  s[gid * 4] = logp[row];
  s[gid * 4 + 1] = (adv[row] - f[0]) * f[1];
  s[gid * 4 + 2] = ret[row];
  s[gid * 4 + 3] = values[row];
}

// PPO's loss per sample and its slope at the two networks' outputs.
//   in:  mu, v   the last layers' products (their biases are added here)
//   out: mu  = d loss / d mean,  v = d loss / d value,  and per sample MJL_NSTAT numbers `stats`:
//        d loss / d log std of each action, then KL(old, new), surrogate loss, value loss, ratio outside the clip range
//        (everything already divided by the number of samples, so sums over the minibatch are means)
// p: [0] samples;   f: [0] clip, [1] value loss coefficient, [2] 1 / samples
kernel void mjl_ppo_grad(device float *mu [[buffer(0)]], constant float *bias [[buffer(1)]], constant float *logstd [[buffer(2)]],
                         constant float *logstd_old [[buffer(3)]], const device float *a [[buffer(4)]],
                         const device float *mu_old [[buffer(5)]], const device float *s [[buffer(6)]], device float *v [[buffer(7)]],
                         constant float *vbias [[buffer(8)]], device float *stats [[buffer(9)]], constant uint *p [[buffer(10)]],
                         constant float *f [[buffer(11)]], uint gid [[thread_position_in_grid]]) {
  if (gid >= p[0]) return;
  const uint na = MJL_NACT;
  float clip = f[0], share = f[2];
  float logp = 0.0f, kl = 0.0f;
  float z[MJL_NACT], inv[MJL_NACT];
  for (uint j = 0; j < na; j++) {
    float sigma = exp(logstd[j]), old = exp(logstd_old[j]);
    float m = mu[gid * na + j] + bias[j];
    inv[j] = 1.0f / sigma;
    z[j] = (a[gid * na + j] - m) * inv[j];
    logp += -0.5f * z[j] * z[j] - logstd[j] - 0.9189385332046727f;
    float d = mu_old[gid * na + j] - m;
    kl += logstd[j] - logstd_old[j] + (old * old + d * d) * 0.5f * inv[j] * inv[j] - 0.5f;
  }
  float advantage = s[gid * 4 + 1];
  float ratio = exp(logp - s[gid * 4]);
  float surrogate = -advantage * ratio, clipped = -advantage * clamp(ratio, 1.0f - clip, 1.0f + clip);
  // the loss is the larger of the two; the clipped one is flat where it is the larger one
  float g = surrogate >= clipped ? surrogate * share : 0.0f;  // d loss / d logp   (d ratio / d logp = ratio)
  device float *row = stats + gid * MJL_NSTAT;
  for (uint j = 0; j < na; j++) {
    mu[gid * na + j] = g * z[j] * inv[j];  // d logp / d mean = (action - mean) / std^2
    row[j] = g * (z[j] * z[j] - 1.0f);     // d logp / d log std
  }
  float value = v[gid] + vbias[0], target = s[gid * 4 + 2], before = s[gid * 4 + 3];
  float e1 = (value - target) * (value - target);
  float held = before + clamp(value - before, -clip, clip);
  float e2 = (held - target) * (held - target);
  // the larger of the two errors counts. Where the value moved less than `clip` the two are the same number up to
  // rounding, and either has the same slope; the clipped one is flat only where the clip holds the value.
  float slope = 0.0f;
  if (e1 >= e2) slope = 2.0f * (value - target);
  else if (fabs(value - before) <= clip) slope = 2.0f * (held - target);
  v[gid] = slope * f[1] * share;
  row[na] = kl * share;
  row[na + 1] = max(surrogate, clipped) * share;
  row[na + 2] = max(e1, e2) * share;
  row[na + 3] = fabs(ratio - 1.0f) > clip ? share : 0.0f;
}

// Back through an ELU: d holds the slope at the layer's output h and gets the slope at its input.
// p: [0] rows, [1] columns
kernel void mjl_elu_back(device float *d [[buffer(0)]], const device float *h [[buffer(1)]], constant uint *p [[buffer(2)]],
                         uint gid [[thread_position_in_grid]]) {
  if (gid >= p[0] * p[1]) return;
  float y = h[gid];
  if (y <= 0.0f) d[gid] *= y + 1.0f;  // for a negative input the ELU's slope is exp(input) = output + 1
}
