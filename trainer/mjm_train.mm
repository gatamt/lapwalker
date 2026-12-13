// mjm_train: trains a policy for one task on the Mac's GPU, start to end, in one process.
//
// Everything that runs during training is here or in the Metal kernels:
//   the robots     kernels/mjm_task_kernel.metal: one GPU thread per robot runs a whole policy step of
//                  task/mjt_framework.h (the task's control, the physics ticks of engine/mjm_core.h, reward, reset,
//                  observation)
//   the policy     actor and critic are small networks of ELU layers. Their matrix products are Apple's
//                  MPSMatrixMultiplication on the GPU, the element-wise pieces are kernels/mjl_learn.metal
//   the learning   PPO as rsl_rl 5.5 computes it: clipped surrogate, clipped value loss, entropy bonus, GAE,
//                  observation normalisation, learning rate adapted to the KL divergence, gradient clipping, Adam.
//                  The gradients are written out by hand. Adam runs on the CPU over the shared memory.
//
// All arrays live in memory the CPU and the GPU share, so nothing is copied between them.
//
//   mjm_train --data BUILD --out RUN [settings]                    train (settings: see `usage` below)
//   mjm_train --data BUILD --selftest                              check the GPU against CPU references
//   mjm_train --data BUILD --checkpoint FILE --eval-steps N        evaluate: unchanged model, no exploration noise
//   mjm_train ... --checkpoint FILE                                go on from a checkpoint
//   mjm_train ... --checkpoint FILE --freeze                       rollouts as in training, but nothing is learned
//   mjm_train ... --seconds S                                      stop after the iteration in which S seconds have passed
//   mjm_train ... --out RUN [--feed-robots 4096] [--no-feed]       RUN/live: what the training app shows (mjm_feed.h)
//
// BUILD is what tools/build.py made for one task: the generated headers this binary was compiled against, the
// model's tables, the randomized worlds, the start states, task.json and the robot's geometry for the app.
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace sim {  // physics and task compiled for the CPU as well: the self-test's reference, and the names
#include "mjt_framework.h"
static const double POLICY_SECONDS = MJT_POLICY_TICKS * (double)MJM_TIMESTEP;  // the time of one policy step
}

enum { NACT = MJT_NACT, NOBS = MJT_NOBS, NCRITIC = MJT_NCRITIC, NOUT = MJT_NOUT, NSTAT = MJT_NACT + 4 };
enum { MAX_LAYERS = 8 };  // linear layers per network: the hidden layers and the output layer

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

[[noreturn]] static void die(const char *format, ...) {
  va_list args;
  va_start(args, format);
  fprintf(stderr, "mjm_train: ");
  vfprintf(stderr, format, args);
  fprintf(stderr, "\n");
  va_end(args);
  exit(1);
}

// text as a JSON string
static std::string quoted(const std::string &text) {
  std::string out = "\"";
  for (char c : text) {
    if (c == '"' || c == '\\') out += '\\';
    out += c;
  }
  return out + "\"";
}

template <class T> static std::vector<T> readFile(const std::string &path) {
  FILE *file = fopen(path.c_str(), "rb");
  if (!file) die("cannot read %s", path.c_str());
  fseek(file, 0, SEEK_END);
  long bytes = ftell(file);
  fseek(file, 0, SEEK_SET);
  std::vector<T> data((size_t)bytes / sizeof(T));
  if (fread(data.data(), sizeof(T), data.size(), file) != data.size()) die("short read of %s", path.c_str());
  fclose(file);
  return data;
}

struct Rng {  // splitmix64: the CPU side's random numbers (initial weights, shuffles, test data)
  uint64_t state;
  explicit Rng(uint64_t seed) : state(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
  uint64_t bits() {
    uint64_t z = (state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  double uniform() { return (double)(bits() >> 11) * (1.0 / 9007199254740992.0); }
  double normal() { return sqrt(-2.0 * log(1.0 - uniform())) * cos(6.283185307179586 * uniform()); }
};

// ------------------------------------------------------------------ the GPU

struct Gpu {
  id<MTLDevice> device;
  id<MTLCommandQueue> queue;
  id<MTLLibrary> library;
  NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *pipelines;
  NSMutableDictionary<NSString *, MPSMatrixMultiplication *> *products;
};
static Gpu gpu;

static id<MTLBuffer> buffer(size_t bytes) {  // zero-filled, shared between CPU and GPU
  id<MTLBuffer> made = [gpu.device newBufferWithLength:std::max<size_t>(bytes, 64) options:MTLResourceStorageModeShared];
  if (!made) die("the GPU could not give %.1f MB", bytes / 1e6);
  return made;
}
static float *floats(id<MTLBuffer> b) { return (float *)b.contents; }

static id<MTLBuffer> bufferOf(const void *data, size_t bytes) {
  id<MTLBuffer> made = buffer(bytes);
  memcpy(made.contents, data, bytes);
  return made;
}

struct Mat {  // a matrix inside a buffer: row-major floats, `stride` floats from one row to the next
  id<MTLBuffer> buf;
  size_t offset;  // bytes
  int rows, cols, stride;
};

static MPSMatrix *mps(const Mat &m) {
  MPSMatrixDescriptor *d = [MPSMatrixDescriptor matrixDescriptorWithRows:m.rows columns:m.cols rowBytes:4 * (NSUInteger)m.stride
                                                                dataType:MPSDataTypeFloat32];
  return [[MPSMatrix alloc] initWithBuffer:m.buf offset:m.offset descriptor:d];
}

// c = op(a) * op(b), op = transpose where asked
static void product(id<MTLCommandBuffer> cb, const Mat &a, const Mat &b, const Mat &c, bool ta = false, bool tb = false) {
  int interior = ta ? a.rows : a.cols;
  NSString *key = [NSString stringWithFormat:@"%d %d %d %d %d", ta, tb, c.rows, c.cols, interior];
  MPSMatrixMultiplication *kernel = gpu.products[key];
  if (!kernel) {
    kernel = [[MPSMatrixMultiplication alloc] initWithDevice:gpu.device transposeLeft:ta transposeRight:tb resultRows:c.rows
                                               resultColumns:c.cols interiorColumns:interior alpha:1.0 beta:0.0];
    gpu.products[key] = kernel;
  }
  [kernel encodeToCommandBuffer:cb leftMatrix:mps(a) rightMatrix:mps(b) resultMatrix:mps(c)];
}

struct Arg {
  id<MTLBuffer> buf;
  size_t offset = 0;
};

// One of our kernels over `threads` threads: the buffers in the kernel's order, then its integer and float parameters.
static void run(id<MTLCommandBuffer> cb, NSString *name, std::initializer_list<Arg> buffers, std::initializer_list<uint32_t> ints,
                std::initializer_list<float> reals, size_t threads) {
  id<MTLComputePipelineState> pipeline = gpu.pipelines[name];
  if (!pipeline) {
    id<MTLFunction> function = [gpu.library newFunctionWithName:name];
    if (!function) die("the Metal library has no kernel %s", name.UTF8String);
    NSError *error = nil;
    pipeline = [gpu.device newComputePipelineStateWithFunction:function error:&error];
    if (!pipeline) die("kernel %s: %s", name.UTF8String, error.localizedDescription.UTF8String);
    gpu.pipelines[name] = pipeline;
  }
  id<MTLComputeCommandEncoder> encoder = [cb computeCommandEncoder];
  [encoder setComputePipelineState:pipeline];
  int at = 0;
  for (const Arg &arg : buffers) [encoder setBuffer:arg.buf offset:arg.offset atIndex:at++];
  [encoder setBytes:ints.begin() length:4 * ints.size() atIndex:at++];
  if (reals.size()) [encoder setBytes:reals.begin() length:4 * reals.size() atIndex:at++];
  [encoder dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(pipeline.threadExecutionWidth, 1, 1)];
  [encoder endEncoding];
}

// Runs what was encoded and waits; returns the seconds it took on the GPU.
static double finish(id<MTLCommandBuffer> cb) {
  [cb commit];
  [cb waitUntilCompleted];
  if (cb.error) die("the GPU reported: %s", cb.error.localizedDescription.UTF8String);
  return cb.GPUEndTime - cb.GPUStartTime;
}

// ------------------------------------------------------------------ the networks

struct Net {
  int layers = 0;                    // linear layers: the hidden ones, then the output layer
  int size[MAX_LAYERS + 1] = {};     // inputs, the hidden layers' widths, outputs
  id<MTLBuffer> w[MAX_LAYERS], b[MAX_LAYERS], gw[MAX_LAYERS], gb[MAX_LAYERS];  // weights are (inputs x outputs): rows * W + b
  std::vector<float> mw[MAX_LAYERS], vw[MAX_LAYERS], mb[MAX_LAYERS], vb[MAX_LAYERS];  // Adam's two moments
  int count(int l) const { return size[l] * size[l + 1]; }
  Mat weights(int l) const { return {w[l], 0, size[l], size[l + 1], size[l + 1]}; }
  Mat weightSlopes(int l) const { return {gw[l], 0, size[l], size[l + 1], size[l + 1]}; }
  Mat biasSlopes(int l) const { return {gb[l], 0, 1, size[l + 1], size[l + 1]}; }
  id<MTLBuffer> outputBias() const { return b[layers - 1]; }
};

// sizes: inputs, the hidden widths, outputs
static void makeNet(Net &net, const std::vector<int> &sizes, Rng &rng) {
  net.layers = (int)sizes.size() - 1;
  std::copy(sizes.begin(), sizes.end(), net.size);
  for (int l = 0; l < net.layers; l++) {
    int in = net.size[l], out = net.size[l + 1];
    net.w[l] = buffer(4 * (size_t)in * out);
    net.b[l] = buffer(4 * (size_t)out);
    net.gw[l] = buffer(4 * (size_t)in * out);
    net.gb[l] = buffer(4 * (size_t)out);
    double bound = 1.0 / sqrt((double)in);  // PyTorch's default for a linear layer, which rsl_rl keeps
    for (int i = 0; i < in * out; i++) floats(net.w[l])[i] = (float)(bound * (2.0 * rng.uniform() - 1.0));
    for (int i = 0; i < out; i++) floats(net.b[l])[i] = (float)(bound * (2.0 * rng.uniform() - 1.0));
    net.mw[l].assign((size_t)in * out, 0.0f);
    net.vw[l].assign((size_t)in * out, 0.0f);
    net.mb[l].assign((size_t)out, 0.0f);
    net.vb[l].assign((size_t)out, 0.0f);
  }
}

// x: the inputs (it may be the first columns of a wider matrix); h: a buffer per hidden layer for its outputs;
// y gets the last layer's product without its bias (the kernel that reads y adds it).
static void forward(id<MTLCommandBuffer> cb, const Net &net, Mat x, id<MTLBuffer> const *h, Mat y) {
  Mat in = x;
  for (int l = 0; l + 1 < net.layers; l++) {
    Mat out = {h[l], 0, x.rows, net.size[l + 1], net.size[l + 1]};
    product(cb, in, net.weights(l), out);
    run(cb, @"mjl_bias_elu", {{h[l]}, {net.b[l]}}, {(uint32_t)x.rows, (uint32_t)net.size[l + 1]}, {}, (size_t)x.rows * net.size[l + 1]);
    in = out;
  }
  product(cb, in, net.weights(net.layers - 1), y);
}

// dy: the loss' slope at the outputs. Fills the slopes of every weight and bias (gw, gb); d is scratch for the
// slopes at the hidden layers; ones is a row of ones as long as the batch (a column sum is a product with it).
static void backward(id<MTLCommandBuffer> cb, const Net &net, Mat x, id<MTLBuffer> const *h, Mat dy, id<MTLBuffer> const *d, Mat ones) {
  Mat slope = dy;
  for (int l = net.layers - 1; l >= 0; l--) {
    Mat in = l == 0 ? x : Mat{h[l - 1], 0, x.rows, net.size[l], net.size[l]};
    product(cb, in, slope, net.weightSlopes(l), true, false);  // inputs^T * slope
    product(cb, ones, slope, net.biasSlopes(l));
    if (l == 0) break;
    Mat below = {d[l - 1], 0, x.rows, net.size[l], net.size[l]};
    product(cb, slope, net.weights(l), below, false, true);    // slope * W^T: the slope at the layer's inputs
    run(cb, @"mjl_elu_back", {{d[l - 1]}, {h[l - 1]}}, {(uint32_t)x.rows, (uint32_t)net.size[l]}, {}, (size_t)x.rows * net.size[l]);
    slope = below;
  }
}

// ------------------------------------------------------------------ the trainer's state

// The training settings: task.json's "training" section, then the command line. Names as in task.json.
struct Settings {
  int robots = 4096, steps = 24, iterations = 500, minibatches = 4, epochs = 5, saveInterval = 50, seed = 1;
  std::vector<int> hidden = {256, 128, 64};
  double gamma = 0.99, lambda = 0.95, clip = 0.2, valueCoef = 1.0, entropyCoef = 0.005, learningRate = 1e-3, desiredKl = 0.01,
         maxGradNorm = 1.0, initialStd = 1.0, stdMin = 0.05, stdMax = 2.0, normEps = 1e-2;
  bool evaluation = false;
};

struct Trainer {
  Settings set;
  int n, steps, batch, nbank;
  id<MTLBuffer> mf, mi, bank, wp, st, ws, wi, ts, ti, robot;                 // the robots
  id<MTLBuffer> obs, out, action, mu, logp, values, adv, ret;               // a rollout: steps (+ 1) x robots rows
  id<MTLBuffer> x, h[MAX_LAYERS];                                           // inference: normalised observations, hidden layers
  id<MTLBuffer> pick, bx, baction, bmuOld, bs, bmu, bv, bstats, bstatSum, ones;  // a minibatch
  id<MTLBuffer> ha[MAX_LAYERS], hc[MAX_LAYERS], d[MAX_LAYERS];
  Net actor, critic;
  id<MTLBuffer> logstd, logstdOld, mean, scale;                             // what the kernels read of std and normalisation
  float logstdParam[NACT], logstdM[NACT], logstdV[NACT];
  double normMean[NCRITIC], normVar[NCRITIC], normCount = 0;
  double lr;
  long adamSteps = 0;
  int iteration = 0;
  uint32_t noiseSeed = 1;
};

static void publishStd(Trainer &T) {  // puts the parameter back into its range, and the policy uses it as it is
  for (int j = 0; j < NACT; j++) {
    T.logstdParam[j] = std::min(std::max(T.logstdParam[j], (float)log(T.set.stdMin)), (float)log(T.set.stdMax));
    floats(T.logstd)[j] = T.logstdParam[j];
  }
}
static void publishNormalisation(Trainer &T) {
  for (int i = 0; i < NCRITIC; i++) {
    floats(T.mean)[i] = (float)T.normMean[i];
    floats(T.scale)[i] = (float)(1.0 / (sqrt(T.normVar[i]) + T.set.normEps));
  }
}

// batchRows: the minibatch's rows (0: robots * steps / minibatches)
static void makeTrainer(Trainer &T, const Settings &set, const std::string &data, int batchRows) {
  T.set = set;
  T.n = set.robots;
  T.steps = set.steps;
  int n = T.n, steps = T.steps;
  T.batch = batchRows > 0 ? batchRows : n * steps / set.minibatches;
  if (T.batch < 1) die("the minibatch is empty: robots * steps must be at least the number of minibatches");
  auto mf = readFile<float>(data + "/mf.bin");
  auto mi = readFile<int32_t>(data + "/mi.bin");
  auto bank = readFile<float>(data + "/bank.bin");
  auto worlds = readFile<float>(data + (set.evaluation ? "/world_nominal.bin" : "/worlds.bin"));
  auto robots = readFile<float>(data + (set.evaluation ? "/robot_nominal.bin" : "/robots.bin"));
  if (mf.size() != MJM_NMF || mi.size() != MJM_NMI) die("mf.bin and mi.bin are not of the model this binary was compiled for");
  size_t have = worlds.size() / MJM_NP;
  if (worlds.size() % MJM_NP || robots.size() != MJT_NROBOT * have || have == 0) die("worlds.bin and robots.bin do not fit the model");
  T.nbank = (int)(bank.size() / MJM_NQ);
  if (bank.size() % MJM_NQ || T.nbank == 0) die("bank.bin does not hold rows of qpos");
  T.mf = bufferOf(mf.data(), 4 * mf.size());
  T.mi = bufferOf(mi.data(), 4 * mi.size());
  T.bank = bufferOf(bank.data(), 4 * bank.size());
  T.wp = buffer(4 * (size_t)n * MJM_NP);
  T.robot = buffer(4 * (size_t)n * MJT_NROBOT);
  for (int k = 0; k < n; k++) {  // robot k lives in world k, the worlds repeating when there are fewer than robots
    size_t from = (size_t)k % have;
    memcpy(floats(T.wp) + (size_t)k * MJM_NP, worlds.data() + from * MJM_NP, 4 * MJM_NP);
    memcpy(floats(T.robot) + (size_t)k * MJT_NROBOT, robots.data() + from * MJT_NROBOT, 4 * MJT_NROBOT);
  }
  T.st = buffer(4 * (size_t)n * MJM_NST);
  T.ws = buffer(4 * (size_t)n * MJM_NWS);
  T.wi = buffer(4 * (size_t)n * MJM_NWI);
  T.ts = buffer(4 * (size_t)n * MJT_NTS);
  T.ti = buffer(4 * (size_t)n * MJT_NTI);
  T.obs = buffer(4 * (size_t)(steps + 1) * n * NCRITIC);
  T.out = buffer(4 * (size_t)steps * n * NOUT);
  T.action = buffer(4 * (size_t)steps * n * NACT);
  T.mu = buffer(4 * (size_t)steps * n * NACT);
  T.logp = buffer(4 * (size_t)steps * n);
  T.values = buffer(4 * (size_t)(steps + 1) * n);
  T.adv = buffer(4 * (size_t)steps * n);
  T.ret = buffer(4 * (size_t)steps * n);
  T.x = buffer(4 * (size_t)n * NCRITIC);
  if (set.hidden.empty() || set.hidden.size() + 1 > MAX_LAYERS) die("hidden: between 1 and %d hidden layers", MAX_LAYERS - 1);
  size_t b = (size_t)T.batch;
  for (size_t l = 0; l < set.hidden.size(); l++) {
    size_t width = (size_t)set.hidden[l];
    if (width < 1) die("hidden: every layer needs at least one unit");
    T.h[l] = buffer(4 * (size_t)n * width);
    T.ha[l] = buffer(4 * b * width);
    T.hc[l] = buffer(4 * b * width);
    T.d[l] = buffer(4 * b * width);
  }
  T.pick = buffer(4 * (size_t)steps * n);
  T.bx = buffer(4 * b * NCRITIC);
  T.baction = buffer(4 * b * NACT);
  T.bmuOld = buffer(4 * b * NACT);
  T.bs = buffer(4 * b * 4);
  T.bmu = buffer(4 * b * NACT);
  T.bv = buffer(4 * b);
  T.bstats = buffer(4 * b * NSTAT);
  T.bstatSum = buffer(4 * NSTAT);
  T.ones = buffer(4 * b);
  for (size_t i = 0; i < b; i++) floats(T.ones)[i] = 1.0f;
  Rng rng((uint64_t)set.seed);
  std::vector<int> actor = {NOBS}, critic = {NCRITIC};
  for (int width : set.hidden) actor.push_back(width), critic.push_back(width);
  actor.push_back(NACT);
  critic.push_back(1);
  makeNet(T.actor, actor, rng);
  makeNet(T.critic, critic, rng);
  T.logstd = buffer(4 * NACT);
  T.logstdOld = buffer(4 * NACT);
  T.mean = buffer(4 * NCRITIC);
  T.scale = buffer(4 * NCRITIC);
  for (int j = 0; j < NACT; j++) {
    T.logstdParam[j] = (float)log(set.initialStd);
    T.logstdM[j] = T.logstdV[j] = 0.0f;
  }
  for (int i = 0; i < NCRITIC; i++) {
    T.normMean[i] = 0.0;
    T.normVar[i] = 1.0;
  }
  T.lr = set.learningRate;
  T.noiseSeed = (uint32_t)set.seed * 7919u + 1u;
  publishStd(T);
  publishNormalisation(T);
}

// ------------------------------------------------------------------ checkpoints
// A checkpoint holds everything to go on training: the networks with Adam's moments, the std, the observation
// normalisation, the learning rate. tools/export_policy.py reads it.

struct CheckpointHeader {
  char magic[8];  // "MJMPOL2"
  int32_t iteration, layers;
  int32_t actor[MAX_LAYERS + 1], critic[MAX_LAYERS + 1];
  int64_t adamSteps;
  double lr, normCount;
};

static void saveCheckpoint(const Trainer &T, const std::string &path) {
  std::string partial = path + ".part";
  FILE *file = fopen(partial.c_str(), "wb");
  if (!file) die("cannot write %s", partial.c_str());
  CheckpointHeader head = {};
  memcpy(head.magic, "MJMPOL2", 8);
  head.iteration = T.iteration;
  head.layers = T.actor.layers;
  memcpy(head.actor, T.actor.size, sizeof head.actor);
  memcpy(head.critic, T.critic.size, sizeof head.critic);
  head.adamSteps = T.adamSteps;
  head.lr = T.lr;
  head.normCount = T.normCount;
  fwrite(&head, sizeof head, 1, file);
  fwrite(T.normMean, 8, NCRITIC, file);
  fwrite(T.normVar, 8, NCRITIC, file);
  fwrite(T.logstdParam, 4, NACT, file);
  fwrite(T.logstdM, 4, NACT, file);
  fwrite(T.logstdV, 4, NACT, file);
  for (const Net *net : {&T.actor, &T.critic})
    for (int l = 0; l < net->layers; l++) {
      fwrite(net->w[l].contents, 4, net->count(l), file);
      fwrite(net->b[l].contents, 4, net->size[l + 1], file);
      fwrite(net->mw[l].data(), 4, net->count(l), file);
      fwrite(net->vw[l].data(), 4, net->count(l), file);
      fwrite(net->mb[l].data(), 4, net->size[l + 1], file);
      fwrite(net->vb[l].data(), 4, net->size[l + 1], file);
    }
  fclose(file);
  rename(partial.c_str(), path.c_str());  // never a half-written checkpoint under the final name
}

static void loadCheckpoint(Trainer &T, const std::string &path) {
  FILE *file = fopen(path.c_str(), "rb");
  if (!file) die("cannot read %s", path.c_str());
  CheckpointHeader head;
  bool ok = fread(&head, sizeof head, 1, file) == 1 && memcmp(head.magic, "MJMPOL2", 8) == 0 && head.layers == T.actor.layers &&
            memcmp(head.actor, T.actor.size, sizeof head.actor) == 0 && memcmp(head.critic, T.critic.size, sizeof head.critic) == 0;
  if (!ok) die("%s is not a checkpoint of this task with these hidden layers", path.c_str());
  T.iteration = head.iteration;
  T.adamSteps = head.adamSteps;
  T.lr = head.lr;
  T.normCount = head.normCount;
  size_t got = fread(T.normMean, 8, NCRITIC, file) + fread(T.normVar, 8, NCRITIC, file) + fread(T.logstdParam, 4, NACT, file) +
               fread(T.logstdM, 4, NACT, file) + fread(T.logstdV, 4, NACT, file);
  size_t want = 2 * NCRITIC + 3 * NACT;
  for (Net *net : {&T.actor, &T.critic})
    for (int l = 0; l < net->layers; l++) {
      got += fread(net->w[l].contents, 4, net->count(l), file) + fread(net->b[l].contents, 4, net->size[l + 1], file) +
             fread(net->mw[l].data(), 4, net->count(l), file) + fread(net->vw[l].data(), 4, net->count(l), file) +
             fread(net->mb[l].data(), 4, net->size[l + 1], file) + fread(net->vb[l].data(), 4, net->size[l + 1], file);
      want += 3 * (size_t)net->count(l) + 3 * (size_t)net->size[l + 1];
    }
  fclose(file);
  if (got != want) die("%s is cut short", path.c_str());
  publishStd(T);
  publishNormalisation(T);
}

// ------------------------------------------------------------------ a rollout

static void startRobots(Trainer &T, bool randomAge) {
  @autoreleasepool {
    id<MTLCommandBuffer> cb = [gpu.queue commandBuffer];
    run(cb, @"mjt_start_kernel", {{T.mf}, {T.mi}, {T.wp}, {T.st}, {T.ws}, {T.wi}, {T.ts}, {T.ti}, {T.out}, {T.obs}, {T.bank}, {T.robot}},
        {(uint32_t)T.n, (uint32_t)T.set.evaluation, (uint32_t)T.nbank, (uint32_t)T.set.seed, (uint32_t)randomAge}, {}, (size_t)T.n);
    finish(cb);
  }
}

// The critic's value of the observations of rollout row t.
static void encodeValue(id<MTLCommandBuffer> cb, Trainer &T, int t, bool normalise) {
  size_t n = (size_t)T.n;
  if (normalise)
    run(cb, @"mjl_normalize", {{T.obs, 4 * t * n * NCRITIC}, {T.mean}, {T.scale}, {T.x}}, {(uint32_t)n, NCRITIC}, {}, n * NCRITIC);
  forward(cb, T.critic, Mat{T.x, 0, T.n, NCRITIC, NCRITIC}, T.h, Mat{T.values, 4 * t * n, T.n, 1, 1});
  run(cb, @"mjl_bias", {{T.values, 4 * t * n}, {T.critic.outputBias()}}, {(uint32_t)n, 1}, {}, n);
}

// The policy for rollout row t: the action of every robot (with exploration noise unless `exact`), its log-probability, the value.
static void encodePolicy(id<MTLCommandBuffer> cb, Trainer &T, int t, bool exact) {
  size_t n = (size_t)T.n;
  run(cb, @"mjl_normalize", {{T.obs, 4 * t * n * NCRITIC}, {T.mean}, {T.scale}, {T.x}}, {(uint32_t)n, NCRITIC}, {}, n * NCRITIC);
  forward(cb, T.actor, Mat{T.x, 0, T.n, NOBS, NCRITIC}, T.h, Mat{T.mu, 4 * t * n * NACT, T.n, NACT, NACT});
  run(cb, @"mjl_sample", {{T.mu, 4 * t * n * NACT}, {T.actor.outputBias()}, {T.logstd}, {T.action, 4 * t * n * NACT}, {T.logp, 4 * t * n}},
      {(uint32_t)n, NACT, T.noiseSeed++, (uint32_t)exact}, {}, n);
  encodeValue(cb, T, t, false);
}

// One policy step of every robot: reads the actions of row t, writes the record of row t and the observations of row t + 1.
static void encodeRobots(id<MTLCommandBuffer> cb, Trainer &T, int t) {
  size_t n = (size_t)T.n;
  run(cb, @"mjt_step_kernel",
      {{T.mf}, {T.mi}, {T.wp}, {T.st}, {T.ws}, {T.wi}, {T.ts}, {T.ti}, {T.out, 4 * t * n * NOUT}, {T.obs, 4 * (t + 1) * n * NCRITIC},
       {T.bank}, {T.robot}, {T.action, 4 * t * n * NACT}},
      {(uint32_t)n, (uint32_t)T.set.evaluation, (uint32_t)T.nbank, 0, 0}, {}, n);
}

struct RolloutTimes {
  double policy = 0, robots = 0, policyGpu = 0, robotsGpu = 0;
};

static RolloutTimes rollout(Trainer &T, bool exact) {
  RolloutTimes times;
  for (int t = 0; t < T.steps; t++) {
    @autoreleasepool {
      double t0 = now();
      id<MTLCommandBuffer> cb = [gpu.queue commandBuffer];
      encodePolicy(cb, T, t, exact);
      times.policyGpu += finish(cb);
      double t1 = now();
      cb = [gpu.queue commandBuffer];
      encodeRobots(cb, T, t);
      times.robotsGpu += finish(cb);
      times.policy += t1 - t0;
      times.robots += now() - t1;
    }
  }
  return times;
}

// After a rollout: the value of the last observations, then returns and advantages.
static void finishRollout(Trainer &T) {
  @autoreleasepool {
    id<MTLCommandBuffer> cb = [gpu.queue commandBuffer];
    encodeValue(cb, T, T.steps, true);
    run(cb, @"mjl_gae", {{T.out}, {T.values}, {T.adv}, {T.ret}},
        {(uint32_t)T.n, (uint32_t)T.steps, NOUT, MJT_OUT_REWARD, MJT_OUT_DONE, MJT_OUT_TIMEOUT}, {(float)T.set.gamma, (float)T.set.lambda},
        (size_t)T.n);
    finish(cb);
  }
}

// The next rollout starts where this one ended.
static void carryOver(Trainer &T) {
  size_t row = 4 * (size_t)T.n * NCRITIC;
  memcpy(T.obs.contents, (char *)T.obs.contents + T.steps * row, row);
}

// What the rollout's records say: the mean of every record field over all robot-steps, and counts.
struct RolloutStats {
  double mean[NOUT];
  double episodes, mostContacts;
  // robot-steps with a tick where: an array was too small / a pivot was replaced / a line search ended wide / the solver ran out of iterations
  double flagged, pivots, searches, capped;
};

static RolloutStats rolloutStats(const Trainer &T) {
  int n = T.n, steps = T.steps;
  const int extra = 5;
  std::vector<double> sums((size_t)steps * (NOUT + extra), 0.0);
  double *sum = sums.data();
  const float *out = floats(T.out);
  dispatch_apply((size_t)steps, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t t) {
    double *s = sum + t * (NOUT + extra);
    const float *rows = out + t * (size_t)n * NOUT;
    for (int k = 0; k < n; k++) {
      const float *r = rows + (size_t)k * NOUT;
      for (int i = 0; i < NOUT; i++) s[i] += r[i];
      int flags = (int)r[MJT_OUT_SOLVER_FLAGS];
      if (flags & (MJM_FLAG_CONTACT_OVERFLOW | MJM_FLAG_ROW_OVERFLOW | MJM_FLAG_CCD_OVERFLOW)) s[NOUT] += 1.0;
      if (r[MJT_OUT_MOST_CONTACTS] > s[NOUT + 1]) s[NOUT + 1] = r[MJT_OUT_MOST_CONTACTS];
      if (flags & MJM_FLAG_PIVOT) s[NOUT + 2] += 1.0;
      if (flags & MJM_FLAG_SEARCH) s[NOUT + 3] += 1.0;
      if (flags & MJM_FLAG_CAPPED) s[NOUT + 4] += 1.0;
    }
  });
  RolloutStats stats = {};
  for (int t = 0; t < steps; t++) {
    const double *s = sum + (size_t)t * (NOUT + extra);
    for (int i = 0; i < NOUT; i++) stats.mean[i] += s[i];
    stats.flagged += s[NOUT];
    stats.mostContacts = std::max(stats.mostContacts, s[NOUT + 1]);
    stats.pivots += s[NOUT + 2];
    stats.searches += s[NOUT + 3];
    stats.capped += s[NOUT + 4];
  }
  stats.episodes = stats.mean[MJT_OUT_EP_END];
  for (int i = 0; i < NOUT; i++) stats.mean[i] /= (double)n * steps;
  return stats;
}

// A task metric over the rollout: a step metric's mean over all robot-steps, an episode metric's mean over the
// episodes that ended (NAN when none did).
static double metricMean(const RolloutStats &stats, int i) {
  double sum = stats.mean[MJT_OUT_METRICS + i];
  if (!sim::MJT_METRIC_EPISODE[i]) return sum;
  return stats.mean[MJT_OUT_EP_END] > 0 ? sum / stats.mean[MJT_OUT_EP_END] : NAN;
}

// rsl_rl's EmpiricalNormalization.update with all the rollout's observations as one batch.
static void updateNormalisation(Trainer &T) {
  int n = T.n, steps = T.steps;
  std::vector<double> sums((size_t)steps * 2 * NCRITIC, 0.0);
  double *sum = sums.data();
  const float *obs = floats(T.obs);
  dispatch_apply((size_t)steps, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t t) {
    double *s = sum + t * 2 * NCRITIC, *q = s + NCRITIC;
    const float *rows = obs + t * (size_t)n * NCRITIC;
    for (int k = 0; k < n; k++) {
      const float *r = rows + (size_t)k * NCRITIC;
      for (int i = 0; i < NCRITIC; i++) {
        double v = r[i];
        s[i] += v;
        q[i] += v * v;
      }
    }
  });
  double count = (double)n * steps;
  T.normCount += count;
  double rate = count / T.normCount;
  for (int i = 0; i < NCRITIC; i++) {
    double s = 0, q = 0;
    for (int t = 0; t < steps; t++) {
      s += sum[(size_t)t * 2 * NCRITIC + i];
      q += sum[(size_t)t * 2 * NCRITIC + NCRITIC + i];
    }
    double mean = s / count, var = std::max(q / count - mean * mean, 0.0);
    double delta = mean - T.normMean[i];
    T.normMean[i] += rate * delta;
    T.normVar[i] += rate * (var - T.normVar[i] + delta * (mean - T.normMean[i]));
  }
  publishNormalisation(T);
}

// ------------------------------------------------------------------ learning

// The loss of the minibatch in bx / baction / bmuOld / bs and its slope by every parameter: into gw, gb, bstatSum.
static void encodeLoss(id<MTLCommandBuffer> cb, Trainer &T, int rows) {
  Mat xa = {T.bx, 0, rows, NOBS, NCRITIC}, xc = {T.bx, 0, rows, NCRITIC, NCRITIC};
  Mat mu = {T.bmu, 0, rows, NACT, NACT}, v = {T.bv, 0, rows, 1, 1}, ones = {T.ones, 0, 1, rows, rows};
  forward(cb, T.actor, xa, T.ha, mu);
  forward(cb, T.critic, xc, T.hc, v);
  run(cb, @"mjl_ppo_grad",
      {{T.bmu}, {T.actor.outputBias()}, {T.logstd}, {T.logstdOld}, {T.baction}, {T.bmuOld}, {T.bs}, {T.bv}, {T.critic.outputBias()},
       {T.bstats}},
      {(uint32_t)rows}, {(float)T.set.clip, (float)T.set.valueCoef, 1.0f / (float)rows}, (size_t)rows);
  product(cb, ones, Mat{T.bstats, 0, rows, NSTAT, NSTAT}, Mat{T.bstatSum, 0, 1, NSTAT, NSTAT});
  backward(cb, T.actor, xa, T.ha, mu, T.d, ones);
  backward(cb, T.critic, xc, T.hc, v, T.d, ones);
}

static double squares(const Net &net) {
  double total = 0;
  for (int l = 0; l < net.layers; l++) {
    float part = 0;
    vDSP_svesq(floats(net.gw[l]), 1, &part, (vDSP_Length)net.count(l));
    total += part;
    vDSP_svesq(floats(net.gb[l]), 1, &part, (vDSP_Length)net.size[l + 1]);
    total += part;
  }
  return total;
}

// Adam (PyTorch's): w -= lr * m_hat / (sqrt(v_hat) + 1e-8), the gradient scaled by `clip` first
static void adam(float *w, const float *g, float *m, float *v, size_t count, float lr, float clip, float correct1, float correct2) {
  const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
  float step = lr / correct1, root = 1.0f / sqrtf(correct2);
  for (size_t i = 0; i < count; i++) {
    float gi = g[i] * clip;
    m[i] = b1 * m[i] + (1.0f - b1) * gi;
    v[i] = b2 * v[i] + (1.0f - b2) * gi * gi;
    w[i] -= step * m[i] / (sqrtf(v[i]) * root + eps);
  }
}

struct StepStats {
  double kl, surrogate, valueLoss, clipped;
};

// One gradient step from the slopes the GPU just left: learning rate by the KL divergence, clipping, Adam.
static StepStats applyGradients(Trainer &T) {
  const Settings &set = T.set;
  const float *sum = floats(T.bstatSum);
  StepStats stats = {sum[NACT], sum[NACT + 1], sum[NACT + 2], sum[NACT + 3]};
  if (stats.kl > 2.0 * set.desiredKl) T.lr = std::max(1e-5, T.lr / 1.5);
  else if (stats.kl < 0.5 * set.desiredKl && stats.kl > 0.0) T.lr = std::min(1e-2, T.lr * 1.5);
  // the std: the entropy bonus pulls it up. The parameter always gets its slope and publishStd puts it back
  // into its range. Without a slope at the edge of the range it would stay there for good.
  float stdSlope[NACT];
  double actorSquares = squares(T.actor), criticSquares = squares(T.critic);
  for (int j = 0; j < NACT; j++) {
    stdSlope[j] = sum[j] - (float)set.entropyCoef;
    actorSquares += (double)stdSlope[j] * stdSlope[j];
  }
  float clipActor = (float)std::min(1.0, set.maxGradNorm / (sqrt(actorSquares) + 1e-6));
  float clipCritic = (float)std::min(1.0, set.maxGradNorm / (sqrt(criticSquares) + 1e-6));
  T.adamSteps++;
  float correct1 = (float)(1.0 - pow(0.9, (double)T.adamSteps)), correct2 = (float)(1.0 - pow(0.999, (double)T.adamSteps));
  float lr = (float)T.lr;
  for (Net *net : {&T.actor, &T.critic}) {
    float clip = net == &T.actor ? clipActor : clipCritic;
    for (int l = 0; l < net->layers; l++) {
      adam(floats(net->w[l]), floats(net->gw[l]), net->mw[l].data(), net->vw[l].data(), (size_t)net->count(l), lr, clip, correct1, correct2);
      adam(floats(net->b[l]), floats(net->gb[l]), net->mb[l].data(), net->vb[l].data(), (size_t)net->size[l + 1], lr, clip, correct1, correct2);
    }
  }
  adam(T.logstdParam, stdSlope, T.logstdM, T.logstdV, NACT, lr, clipActor, correct1, correct2);
  publishStd(T);
  return stats;
}

struct UpdateStats {
  double kl = 0, surrogate = 0, valueLoss = 0, clipped = 0, gpu = 0;
  int count = 0;
};

static UpdateStats update(Trainer &T, Rng &rng) {
  const Settings &set = T.set;
  size_t total = (size_t)T.n * T.steps;
  int rows = T.batch, batches = (int)(total / (size_t)rows);
  // the advantages are standardised over the whole rollout
  const float *adv = floats(T.adv);
  double sum = 0, sq = 0;
  for (size_t i = 0; i < total; i++) sum += adv[i];
  double mean = sum / (double)total;
  for (size_t i = 0; i < total; i++) sq += (adv[i] - mean) * (adv[i] - mean);
  float scale = (float)(1.0 / (sqrt(sq / (double)(total - 1)) + 1e-8));
  memcpy(T.logstdOld.contents, T.logstd.contents, 4 * NACT);
  uint32_t *pick = (uint32_t *)T.pick.contents;
  UpdateStats stats;
  for (int epoch = 0; epoch < set.epochs; epoch++) {
    for (size_t i = 0; i < total; i++) pick[i] = (uint32_t)i;
    for (size_t i = total - 1; i > 0; i--) std::swap(pick[i], pick[rng.bits() % (i + 1)]);
    for (int b = 0; b < batches; b++) {
      @autoreleasepool {
        id<MTLCommandBuffer> cb = [gpu.queue commandBuffer];
        run(cb, @"mjl_gather",
            {{T.pick, 4 * (size_t)b * rows}, {T.obs}, {T.action}, {T.mu}, {T.logp}, {T.values}, {T.adv}, {T.ret}, {T.mean}, {T.scale},
             {T.bx}, {T.baction}, {T.bmuOld}, {T.bs}},
            {(uint32_t)rows, NCRITIC, NACT}, {(float)mean, scale}, (size_t)rows);
        encodeLoss(cb, T, rows);
        stats.gpu += finish(cb);
        StepStats step = applyGradients(T);
        stats.kl += step.kl;
        stats.surrogate += step.surrogate;
        stats.valueLoss += step.valueLoss;
        stats.clipped += step.clipped;
        stats.count++;
      }
    }
  }
  return stats;
}

// ------------------------------------------------------------------ self-test: the GPU against the CPU

static double largest(const float *a, const double *b, size_t count, double *scale) {
  double worst = 0, big = 0;
  for (size_t i = 0; i < count; i++) {
    worst = std::max(worst, fabs((double)a[i] - b[i]));
    big = std::max(big, fabs(b[i]));
  }
  if (scale) *scale = big;
  return worst;
}


// PPO's loss of a minibatch and its slopes in double precision, written out sample by sample (the reference).
struct Reference {
  std::vector<double> w[2][MAX_LAYERS], b[2][MAX_LAYERS], gw[2][MAX_LAYERS], gb[2][MAX_LAYERS];  // [0] the actor, [1] the critic
  double logstd[NACT], logstdOld[NACT], gstd[NACT], kl;
  int layers[2], size[2][MAX_LAYERS + 1];
};

static double referenceLoss(Reference &R, int rows, const float *x, const float *action, const float *muOld, const float *s, double clip,
                            double valueCoef, bool slopes) {
  if (slopes)
    for (int k = 0; k < 2; k++)
      for (int l = 0; l < R.layers[k]; l++) {
        R.gw[k][l].assign(R.w[k][l].size(), 0.0);
        R.gb[k][l].assign(R.b[k][l].size(), 0.0);
      }
  for (int j = 0; j < NACT; j++) R.gstd[j] = 0;
  R.kl = 0;
  double loss = 0, share = 1.0 / rows;
  std::vector<double> h[2][MAX_LAYERS + 1], dslope[2][MAX_LAYERS + 1];
  for (int r = 0; r < rows; r++) {
    for (int k = 0; k < 2; k++) {  // forward
      const int *size = R.size[k], L = R.layers[k];
      h[k][0].assign(x + (size_t)r * NCRITIC, x + (size_t)r * NCRITIC + size[0]);
      for (int l = 0; l < L; l++) {
        h[k][l + 1].assign((size_t)size[l + 1], 0.0);
        for (int o = 0; o < size[l + 1]; o++) {
          double z = R.b[k][l][(size_t)o];
          for (int i = 0; i < size[l]; i++) z += h[k][l][(size_t)i] * R.w[k][l][(size_t)i * size[l + 1] + o];
          h[k][l + 1][(size_t)o] = (l + 1 < L && z <= 0) ? exp(z) - 1.0 : z;
        }
      }
    }
    const std::vector<double> &mean = h[0][R.layers[0]];
    double logp = 0, z[NACT];
    for (int j = 0; j < NACT; j++) {
      double sigma = exp(R.logstd[j]), old = exp(R.logstdOld[j]), m = mean[(size_t)j];
      z[j] = (action[r * NACT + j] - m) / sigma;
      logp += -0.5 * z[j] * z[j] - R.logstd[j] - 0.9189385332046727;
      double dm = muOld[r * NACT + j] - m;
      R.kl += share * (R.logstd[j] - R.logstdOld[j] + (old * old + dm * dm) / (2 * sigma * sigma) - 0.5);
    }
    double advantage = s[r * 4 + 1], ratio = exp(logp - s[r * 4]);
    double surrogate = -advantage * ratio, clipped = -advantage * std::min(std::max(ratio, 1 - clip), 1 + clip);
    double value = h[1][R.layers[1]][0], target = s[r * 4 + 2], before = s[r * 4 + 3];
    double e1 = (value - target) * (value - target);
    double held = before + std::min(std::max(value - before, -clip), clip);
    double e2 = (held - target) * (held - target);
    loss += share * (std::max(surrogate, clipped) + valueCoef * std::max(e1, e2));
    if (!slopes) continue;
    double g = surrogate >= clipped ? surrogate * share : 0.0;
    dslope[0][R.layers[0]].assign(NACT, 0.0);
    for (int j = 0; j < NACT; j++) {
      dslope[0][R.layers[0]][(size_t)j] = g * z[j] / exp(R.logstd[j]);
      R.gstd[j] += g * (z[j] * z[j] - 1);
    }
    double valueSlope = e1 >= e2 ? 2 * (value - target) : (fabs(value - before) <= clip ? 2 * (held - target) : 0.0);
    dslope[1][R.layers[1]].assign(1, valueSlope * valueCoef * share);
    for (int k = 0; k < 2; k++) {  // backward
      const int *size = R.size[k];
      for (int l = R.layers[k] - 1; l >= 0; l--) {
        dslope[k][l].assign((size_t)size[l], 0.0);
        for (int o = 0; o < size[l + 1]; o++) {
          double d = dslope[k][l + 1][(size_t)o];
          if (d == 0) continue;
          R.gb[k][l][(size_t)o] += d;
          for (int i = 0; i < size[l]; i++) {
            R.gw[k][l][(size_t)i * size[l + 1] + o] += h[k][l][(size_t)i] * d;
            dslope[k][l][(size_t)i] += d * R.w[k][l][(size_t)i * size[l + 1] + o];
          }
        }
        if (l > 0)
          for (int i = 0; i < size[l]; i++)
            if (h[k][l][(size_t)i] <= 0) dslope[k][l][(size_t)i] *= h[k][l][(size_t)i] + 1.0;
      }
    }
  }
  return loss;
}

// PPO's slopes on the GPU against the double-precision reference, and the reference against differences of its own loss.
static bool testLearner(const std::string &data, const Settings &base) {
  Settings set = base;
  set.robots = 64;
  set.steps = 4;
  const int rows = 192;
  Trainer T;
  makeTrainer(T, set, data, rows);
  Rng rng(11);
  for (int j = 0; j < NACT; j++) {
    T.logstdParam[j] = (float)(log(0.3) + 0.3 * rng.normal());
    floats(T.logstdOld)[j] = (float)(log(0.3) + 0.3 * rng.normal());
  }
  publishStd(T);
  for (int i = 0; i < rows * NCRITIC; i++) floats(T.bx)[i] = (float)rng.normal();
  for (int i = 0; i < rows * NACT; i++) {
    floats(T.baction)[i] = (float)(0.5 * rng.normal());
    floats(T.bmuOld)[i] = (float)(0.3 * rng.normal());
  }
  for (int r = 0; r < rows; r++) {
    floats(T.bs)[r * 4] = (float)(-6.0 + 2.0 * rng.normal());
    floats(T.bs)[r * 4 + 1] = (float)rng.normal();
    floats(T.bs)[r * 4 + 2] = (float)(0.5 * rng.normal());
    floats(T.bs)[r * 4 + 3] = (float)(0.3 * rng.normal());
  }
  Reference R;
  const Net *nets[2] = {&T.actor, &T.critic};
  for (int k = 0; k < 2; k++) {
    R.layers[k] = nets[k]->layers;
    memcpy(R.size[k], nets[k]->size, sizeof R.size[k]);
    for (int l = 0; l < R.layers[k]; l++) {
      // biases away from zero, so that every path of the loss is exercised
      for (int i = 0; i < nets[k]->size[l + 1]; i++) floats(nets[k]->b[l])[i] = (float)(0.2 * rng.normal());
      R.w[k][l].assign(floats(nets[k]->w[l]), floats(nets[k]->w[l]) + nets[k]->count(l));
      R.b[k][l].assign(floats(nets[k]->b[l]), floats(nets[k]->b[l]) + nets[k]->size[l + 1]);
    }
  }
  for (int j = 0; j < NACT; j++) {
    R.logstd[j] = floats(T.logstd)[j];
    R.logstdOld[j] = floats(T.logstdOld)[j];
  }
  // the old log-probabilities near the new ones, so that some ratios are inside the clip range and some outside
  {
    std::vector<float> x(floats(T.bx), floats(T.bx) + rows * NCRITIC);
    for (int r = 0; r < rows; r++) {
      double logp = 0;
      std::vector<double> h(x.begin() + (size_t)r * NCRITIC, x.begin() + (size_t)r * NCRITIC + NOBS), next;
      for (int l = 0; l < R.layers[0]; l++) {
        next.assign((size_t)R.size[0][l + 1], 0.0);
        for (int o = 0; o < R.size[0][l + 1]; o++) {
          double z = R.b[0][l][(size_t)o];
          for (int i = 0; i < R.size[0][l]; i++) z += h[(size_t)i] * R.w[0][l][(size_t)i * R.size[0][l + 1] + o];
          next[(size_t)o] = (l + 1 < R.layers[0] && z <= 0) ? exp(z) - 1.0 : z;
        }
        h = next;
      }
      for (int j = 0; j < NACT; j++) {
        double zj = (floats(T.baction)[r * NACT + j] - h[(size_t)j]) / exp(R.logstd[j]);
        logp += -0.5 * zj * zj - R.logstd[j] - 0.9189385332046727;
      }
      floats(T.bs)[r * 4] = (float)(logp + 0.25 * rng.normal());
    }
  }
  const float *x = floats(T.bx), *action = floats(T.baction), *muOld = floats(T.bmuOld), *s = floats(T.bs);
  referenceLoss(R, rows, x, action, muOld, s, set.clip, set.valueCoef, true);
  // 1. the reference's slopes against differences of its own loss
  double worstNumeric = 0;
  for (int k = 0; k < 2; k++)
    for (int l = 0; l < R.layers[k]; l++)
      for (int trial = 0; trial < 6; trial++) {
        bool bias = trial >= 4;
        std::vector<double> &values = bias ? R.b[k][l] : R.w[k][l];
        size_t at = (size_t)(rng.bits() % values.size());
        double keep = values[at], h = 1e-5;
        values[at] = keep + h;
        double up = referenceLoss(R, rows, x, action, muOld, s, set.clip, set.valueCoef, false);
        values[at] = keep - h;
        double down = referenceLoss(R, rows, x, action, muOld, s, set.clip, set.valueCoef, false);
        values[at] = keep;
        double numeric = (up - down) / (2 * h), exact = (bias ? R.gb[k][l] : R.gw[k][l])[at];
        worstNumeric = std::max(worstNumeric, fabs(numeric - exact) / (fabs(exact) + 1e-6));
      }
  double stdSlopes[NACT];
  referenceLoss(R, rows, x, action, muOld, s, set.clip, set.valueCoef, true);
  memcpy(stdSlopes, R.gstd, sizeof stdSlopes);
  double klReference = R.kl;
  for (int j = 0; j < NACT; j++) {
    double keep = R.logstd[j], h = 1e-5;
    R.logstd[j] = keep + h;
    double up = referenceLoss(R, rows, x, action, muOld, s, set.clip, set.valueCoef, false);
    R.logstd[j] = keep - h;
    double down = referenceLoss(R, rows, x, action, muOld, s, set.clip, set.valueCoef, false);
    R.logstd[j] = keep;
    worstNumeric = std::max(worstNumeric, fabs((up - down) / (2 * h) - stdSlopes[j]) / (fabs(stdSlopes[j]) + 1e-6));
  }
  referenceLoss(R, rows, x, action, muOld, s, set.clip, set.valueCoef, true);
  // 2. the GPU's slopes against the reference's
  @autoreleasepool {
    id<MTLCommandBuffer> cb = [gpu.queue commandBuffer];
    encodeLoss(cb, T, rows);
    finish(cb);
  }
  double worst = 0;
  for (int k = 0; k < 2; k++)
    for (int l = 0; l < R.layers[k]; l++) {
      double scale, scaleB;
      double dw = largest(floats(nets[k]->gw[l]), R.gw[k][l].data(), R.gw[k][l].size(), &scale);
      double db = largest(floats(nets[k]->gb[l]), R.gb[k][l].data(), R.gb[k][l].size(), &scaleB);
      printf("  %s layer %d: weights' slopes differ by at most %.2e (largest %.2e), biases' by %.2e (largest %.2e)\n", k ? "critic" : "actor ",
             l, dw, scale, db, scaleB);
      worst = std::max(worst, std::max(dw / (scale + 1e-12), db / (scaleB + 1e-12)));
    }
  double scale;
  double dstd = largest(floats(T.bstatSum), stdSlopes, NACT, &scale);
  double dkl = fabs(floats(T.bstatSum)[NACT] - klReference);
  printf("  std's slopes differ by at most %.2e (largest %.2e), KL %.6f against %.6f\n", dstd, scale, floats(T.bstatSum)[NACT], klReference);
  worst = std::max(worst, std::max(dstd / (scale + 1e-12), dkl / (fabs(klReference) + 1e-12)));
  printf("  the reference's slopes against differences of its own loss: relative error at most %.2e\n", worstNumeric);
  printf("  the GPU's slopes against the reference: relative error at most %.2e\n", worst);
  return worstNumeric < 1e-4 && worst < 1e-3;
}

// The robots on the GPU against the same C source compiled for the CPU: start, then a few policy steps with random actions.
static bool testRobots(const std::string &data, const Settings &base) {
  Settings set = base;
  set.robots = 256;
  set.steps = 3;
  Trainer T;
  makeTrainer(T, set, data, 64);
  int n = T.n;
  std::vector<float> st((size_t)n * MJM_NST), ws((size_t)n * MJM_NWS), ts((size_t)n * MJT_NTS), out((size_t)n * NOUT),
      obs((size_t)n * NCRITIC);
  std::vector<int> wi((size_t)n * MJM_NWI), ti((size_t)n * MJT_NTI);
  auto world = [&](int k) {
    sim::MjtCtx t;
    t.c.mf = floats(T.mf);
    t.c.mi = (const int *)T.mi.contents;
    t.c.wp = floats(T.wp) + (size_t)k * MJM_NP;
    t.c.st = st.data() + (size_t)k * MJM_NST;
    t.c.ws = ws.data() + (size_t)k * MJM_NWS;
    t.c.wi = wi.data() + (size_t)k * MJM_NWI;
    t.ts = ts.data() + (size_t)k * MJT_NTS;
    t.ti = ti.data() + (size_t)k * MJT_NTI;
    t.out = out.data() + (size_t)k * NOUT;
    t.robot = floats(T.robot) + (size_t)k * MJT_NROBOT;
    t.bank = floats(T.bank);
    t.nbank = T.nbank;
    t.evaluation = 0;
    return t;
  };
  // per robot the largest difference over the first `fields` numbers of its row (rows are `rowSize` apart)
  auto compare = [&](const char *what, const float *gpuValues, const float *cpuValues, size_t rowSize, size_t fields) {
    std::vector<double> rows((size_t)n);
    for (int k = 0; k < n; k++) {
      double worst = 0;
      for (size_t i = 0; i < fields; i++) worst = std::max(worst, fabs((double)gpuValues[k * rowSize + i] - cpuValues[k * rowSize + i]));
      rows[(size_t)k] = worst;
    }
    std::sort(rows.begin(), rows.end());
    printf("  %-34s largest difference per robot: median %.2e, 90 %% %.2e, max %.2e\n", what, rows[(size_t)n / 2], rows[(size_t)n * 9 / 10],
           rows[(size_t)n - 1]);
    return rows[(size_t)n / 2];
  };
  startRobots(T, true);
  for (int k = 0; k < n; k++) sim::mjt_start(world(k), obs.data() + (size_t)k * NCRITIC, (sim::mjt_u32)set.seed, (sim::mjt_u32)k, 1);
  bool ok = compare("observation at the start", floats(T.obs), obs.data(), NCRITIC, NCRITIC) < 1e-5;
  Rng rng(5);
  for (int step = 0; step < set.steps; step++) {
    float *action = floats(T.action) + (size_t)step * n * NACT;
    for (int i = 0; i < n * NACT; i++) action[i] = (float)(1.3 * (2.0 * rng.uniform() - 1.0));
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [gpu.queue commandBuffer];
      encodeRobots(cb, T, step);
      finish(cb);
    }
    for (int k = 0; k < n; k++) sim::mjt_step(world(k), action + (size_t)k * NACT, obs.data() + (size_t)k * NCRITIC);
    char what[64];
    snprintf(what, sizeof what, "step %d: observation", step + 1);
    ok &= compare(what, floats(T.obs) + (size_t)(step + 1) * n * NCRITIC, obs.data(), NCRITIC, NCRITIC) < 1e-3;
    snprintf(what, sizeof what, "step %d: the step's record", step + 1);
    // without the solver's counters at the record's end: an iteration more or less is no difference in the result
    ok &= compare(what, floats(T.out) + (size_t)step * n * NOUT, out.data(), NOUT, MJT_OUT_SOLVER_ITERATIONS) < 1e-2;
  }
  return ok;
}

// ------------------------------------------------------------------ the app's live feed

#include "mjm_feed.h"

// ------------------------------------------------------------------ settings and the command line

// One JSON object on one line. A number that is not finite is written as null.
struct JsonLine {
  std::string text = "{";
  void raw(const std::string &name, const std::string &json) { text += (text.size() > 1 ? ", " : "") + quoted(name) + ": " + json; }
  void number(const std::string &name, double value) {
    char buf[40];
    snprintf(buf, sizeof buf, std::isfinite(value) ? "%.7g" : "null", value);
    raw(name, buf);
  }
  void list(const std::string &name, const float *values, int count) {
    std::string json = "[";
    for (int i = 0; i < count; i++) {
      char buf[32];
      snprintf(buf, sizeof buf, "%s%.6g", i ? ", " : "", values[i]);
      json += buf;
    }
    raw(name, json + "]");
  }
  std::string done() const { return text + "}"; }
};

// A number for the console: "-" when it does not exist.
static std::string shown(double value, const char *format) {
  if (!std::isfinite(value)) return "-";
  char buf[40];
  snprintf(buf, sizeof buf, format, value);
  return buf;
}

// The settings that task.json's "training" section and the command line can change, by task.json's names.
struct Option {
  const char *name;
  int *whole;
  double *real;
};

static std::vector<Option> settingOptions(Settings &s) {
  return {{"robots", &s.robots, nullptr},           {"steps", &s.steps, nullptr},
          {"iterations", &s.iterations, nullptr},   {"minibatches", &s.minibatches, nullptr},
          {"epochs", &s.epochs, nullptr},           {"save_interval", &s.saveInterval, nullptr},
          {"seed", &s.seed, nullptr},               {"learning_rate", nullptr, &s.learningRate},
          {"entropy", nullptr, &s.entropyCoef},     {"gamma", nullptr, &s.gamma},
          {"lambda", nullptr, &s.lambda},           {"clip", nullptr, &s.clip},
          {"value_coef", nullptr, &s.valueCoef},    {"desired_kl", nullptr, &s.desiredKl},
          {"max_grad_norm", nullptr, &s.maxGradNorm}, {"initial_std", nullptr, &s.initialStd},
          {"std_min", nullptr, &s.stdMin},          {"std_max", nullptr, &s.stdMax}};
}

static void readTaskSettings(Settings &set, const std::string &data) {
  NSData *bytes = [NSData dataWithContentsOfFile:@((data + "/task.json").c_str())];
  if (!bytes) die("cannot read %s/task.json. Is --data a build folder made by tools/build.py?", data.c_str());
  id task = [NSJSONSerialization JSONObjectWithData:bytes options:0 error:nil];
  NSDictionary *training = [task isKindOfClass:[NSDictionary class]] ? task[@"training"] : nil;
  if (![training isKindOfClass:[NSDictionary class]]) die("%s/task.json has no \"training\" section", data.c_str());
  for (const Option &o : settingOptions(set)) {
    NSNumber *value = training[@(o.name)];
    if (![value isKindOfClass:[NSNumber class]]) continue;
    if (o.whole) *o.whole = value.intValue;
    else *o.real = value.doubleValue;
  }
  NSArray *hidden = training[@"hidden"];
  if ([hidden isKindOfClass:[NSArray class]]) {
    set.hidden.clear();
    for (NSNumber *width in hidden) set.hidden.push_back(width.intValue);
  }
}

static double numberArgument(const std::string &key, const std::string &text) {
  char *end = nullptr;
  double value = strtod(text.c_str(), &end);
  if (text.empty() || *end || !std::isfinite(value)) die("--%s: \"%s\" is not a number", key.c_str(), text.c_str());
  return value;
}

static void checkSettings(const Settings &s) {
  auto need = [](bool ok, const char *what) {
    if (!ok) die("settings: %s", what);
  };
  need(s.robots >= 1 && s.steps >= 1, "robots and steps must be at least 1");
  need(s.iterations >= 0, "iterations cannot be negative");
  need(s.minibatches >= 1 && s.epochs >= 1 && s.saveInterval >= 1, "minibatches, epochs and save_interval must be at least 1");
  need(s.learningRate > 0 && s.initialStd > 0 && s.stdMin > 0 && s.stdMax >= s.stdMin,
       "learning_rate, initial_std and std_min must be positive and std_max at least std_min");
  need(s.gamma > 0 && s.gamma <= 1 && s.lambda >= 0 && s.lambda <= 1, "gamma must be in (0, 1] and lambda in [0, 1]");
  need(s.clip > 0 && s.desiredKl > 0 && s.maxGradNorm > 0, "clip, desired_kl and max_grad_norm must be positive");
}

static void usage() {
  printf("usage: mjm_train --data BUILD [--out RUN] [settings]                    train\n"
         "       mjm_train --data BUILD --selftest                                check the GPU against CPU references\n"
         "       mjm_train --data BUILD --checkpoint FILE --eval-steps N [--eval-trace FILE]   evaluate a policy\n"
         "\n"
         "  --checkpoint FILE   go on training from a checkpoint (with --freeze: run it without learning)\n"
         "  --seconds S         stop after the iteration in which S seconds have passed\n"
         "  --feed-robots N     robots whose poses the app gets (default 4096). --no-feed: none\n"
         "\n"
         "settings (the defaults come from the task file's \"training\" section):\n"
         "  --robots N  --steps N  --iterations N  --minibatches N  --epochs N  --hidden 256,128,64\n"
         "  --learning-rate X  --entropy X  --gamma X  --lambda X  --clip X  --value-coef X  --desired-kl X\n"
         "  --max-grad-norm X  --initial-std X  --std-min X  --std-max X  --save-interval N  --seed N\n");
}

static volatile sig_atomic_t stopAsked = 0;
static void onSignal(int) { stopAsked = 1; }

int main(int argc, const char **argv) {
  @autoreleasepool {
    std::map<std::string, std::string> arg;  // keys with underscores: --learning-rate and --learning_rate are the same
    for (int i = 1; i < argc; i++) {
      std::string key = argv[i];
      if (key == "-h" || key == "--help") {
        usage();
        return 0;
      }
      if (key.rfind("--", 0) != 0) die("unexpected argument %s (try --help)", argv[i]);
      bool flag = i + 1 >= argc || std::string(argv[i + 1]).rfind("--", 0) == 0;
      key = key.substr(2);
      std::replace(key.begin(), key.end(), '-', '_');
      arg[key] = flag ? "" : argv[++i];
    }
    std::string data = arg.count("data") ? arg["data"] : ".";
    Settings set;
    readTaskSettings(set, data);
    std::vector<Option> options = settingOptions(set);
    static const char *const others[] = {"data", "out", "checkpoint", "selftest", "eval_steps", "eval_trace",
                                         "freeze", "seconds", "feed_robots", "no_feed", "hidden"};
    for (const auto &entry : arg) {
      const std::string &key = entry.first, &value = entry.second;
      std::string shownKey = key;
      std::replace(shownKey.begin(), shownKey.end(), '_', '-');
      bool known = std::any_of(std::begin(others), std::end(others), [&](const char *o) { return key == o; });
      for (const Option &o : options) {
        if (key != o.name) continue;
        double v = numberArgument(shownKey, value);
        if (o.whole && v != floor(v)) die("--%s needs a whole number", shownKey.c_str());
        if (o.whole) *o.whole = (int)v;
        else *o.real = v;
        known = true;
      }
      if (!known) die("unknown option --%s (try --help)", shownKey.c_str());
    }
    if (arg.count("hidden")) {  // "256,128,64"
      set.hidden.clear();
      std::string list = arg["hidden"] + ",";
      for (size_t at = 0, comma; (comma = list.find(',', at)) != std::string::npos; at = comma + 1)
        set.hidden.push_back((int)numberArgument("hidden", list.substr(at, comma - at)));
    }
    checkSettings(set);
    int evalSteps = arg.count("eval_steps") ? (int)numberArgument("eval-steps", arg["eval_steps"]) : 0;

    gpu.device = MTLCreateSystemDefaultDevice();
    if (!gpu.device) die("no Metal GPU");
    gpu.queue = [gpu.device newCommandQueue];
    NSError *error = nil;
    gpu.library = [gpu.device newLibraryWithURL:[NSURL fileURLWithPath:@((data + "/mjm_train.metallib").c_str())] error:&error];
    if (!gpu.library) die("cannot load %s/mjm_train.metallib: %s", data.c_str(), error.localizedDescription.UTF8String);
    gpu.pipelines = [NSMutableDictionary new];
    gpu.products = [NSMutableDictionary new];

    if (arg.count("selftest")) {
      printf("learner: PPO's slopes\n");
      bool learner = testLearner(data, set);
      printf("robots: the GPU kernel against the same source on the CPU\n");
      bool robots = testRobots(data, set);
      printf("SELFTEST %s\n", learner && robots ? "passed" : "FAILED");
      return learner && robots ? 0 : 1;
    }

    Trainer T;
    if (evalSteps > 0) {
      if (!arg.count("checkpoint")) die("--eval-steps needs --checkpoint");
      set.evaluation = true;
      set.steps = 1;
      makeTrainer(T, set, data, 64);
      loadCheckpoint(T, arg["checkpoint"]);
      startRobots(T, false);
      // --eval-trace: one line per step with the means over the robots
      FILE *trace = arg.count("eval_trace") ? fopen(arg["eval_trace"].c_str(), "w") : nullptr;
      if (arg.count("eval_trace") && !trace) die("cannot write %s", arg["eval_trace"].c_str());
      std::vector<double> sums(NOUT, 0.0);
      double t0 = now();
      for (int step = 0; step < evalSteps; step++) {
        rollout(T, true);
        RolloutStats stats = rolloutStats(T);
        for (int i = 0; i < NOUT; i++) sums[i] += stats.mean[i] * T.n;
        if (trace) {
          JsonLine line;
          line.number("step", step);
          line.number("reward", stats.mean[MJT_OUT_REWARD]);
          line.number("ended", stats.mean[MJT_OUT_EP_END]);
          for (int i = 0; i < MJT_NM; i++)
            if (!sim::MJT_METRIC_EPISODE[i]) line.number(sim::MJT_METRIC_NAMES[i], stats.mean[MJT_OUT_METRICS + i]);
          fprintf(trace, "%s\n", line.done().c_str());
        }
        carryOver(T);
      }
      if (trace) fclose(trace);
      double robotSteps = (double)T.n * evalSteps, episodes = sums[MJT_OUT_EP_END];
      auto perEpisode = [&](double sum) { return episodes > 0 ? sum / episodes : NAN; };
      JsonLine metrics;
      for (int i = 0; i < MJT_NM; i++) {
        double sum = sums[MJT_OUT_METRICS + i];
        metrics.number(sim::MJT_METRIC_NAMES[i], sim::MJT_METRIC_EPISODE[i] ? perEpisode(sum) : sum / robotSteps);
      }
      JsonLine line;
      line.raw("checkpoint", quoted(arg["checkpoint"]));
      line.number("iteration", T.iteration);
      line.number("robots", T.n);
      line.number("steps", evalSteps);
      line.number("seconds", now() - t0);
      line.number("episodes", episodes);
      line.number("reward_per_step", sums[MJT_OUT_REWARD] / robotSteps);
      line.number("episode_return", perEpisode(sums[MJT_OUT_EP_RETURN]));
      line.number("episode_length", perEpisode(sums[MJT_OUT_EP_LENGTH]));
      line.number("failed_share", perEpisode(sums[MJT_OUT_FAILED]));
      line.raw("metrics", metrics.done());
      printf("EVAL %s\n", line.done().c_str());
      return 0;
    }

    makeTrainer(T, set, data, 0);
    if (arg.count("checkpoint")) loadCheckpoint(T, arg["checkpoint"]);
    std::string run = arg.count("out") ? arg["out"] : "";
    FILE *log = nullptr;
    if (!run.empty()) {
      [[NSFileManager defaultManager] createDirectoryAtPath:@(run.c_str()) withIntermediateDirectories:YES attributes:nil error:nil];
      log = fopen((run + "/train.jsonl").c_str(), "a");
      if (!log) die("cannot write in %s", run.c_str());
    }
    signal(SIGINT, onSignal);
    signal(SIGTERM, onSignal);
    Rng rng((uint64_t)set.seed + 1000);
    startRobots(T, true);
    Feed feed;
    int feedRobots = arg.count("feed_robots") ? (int)numberArgument("feed-robots", arg["feed_robots"]) : 4096;
    if (!run.empty() && !arg.count("no_feed")) feedStart(feed, run, data, T, feedRobots, arg.count("checkpoint") ? arg["checkpoint"] : "");
    printf("TRAIN %s: %d robots, %d steps per rollout, %d samples per iteration, minibatch %d x %d epochs, %d start states\n",
           MJT_TASK_NAME, T.n, T.steps, T.n * T.steps, T.batch, set.epochs, T.nbank);
    fflush(stdout);
    int last = T.iteration + set.iterations;
    // --freeze: the loaded policy and its normalisation stay as they are, to see its numbers under training conditions
    bool frozen = arg.count("freeze") > 0;
    double started = now(), limit = arg.count("seconds") ? numberArgument("seconds", arg["seconds"]) : 0;
    while (T.iteration < last && !stopAsked && !(limit > 0 && now() - started >= limit)) {
      feed.learning = 0;
      double t0 = now();
      RolloutTimes times = rollout(T, false);
      finishRollout(T);
      double t1 = now();
      RolloutStats stats = rolloutStats(T);
      feedRollout(feed, T, stats, T.iteration);  // the feed counts iterations from 0
      feed.learning = 1;
      UpdateStats learned = frozen ? UpdateStats{} : update(T, rng);
      if (!frozen) updateNormalisation(T);
      carryOver(T);
      double t2 = now();
      T.iteration++;
      double samples = (double)T.n * T.steps, steps = std::max(learned.count, 1);
      float sigma[NACT];
      for (int j = 0; j < NACT; j++) sigma[j] = expf(floats(T.logstd)[j]);
      auto perEpisode = [&](double mean) { return stats.episodes > 0 ? mean / stats.mean[MJT_OUT_EP_END] : NAN; };
      JsonLine rewards, metrics, line;
      for (int i = 0; i < MJT_NR; i++) rewards.number(sim::MJT_REWARD_NAMES[i], stats.mean[MJT_OUT_TERMS + i]);
      for (int i = 0; i < MJT_NM; i++) metrics.number(sim::MJT_METRIC_NAMES[i], metricMean(stats, i));
      line.number("iteration", T.iteration);
      line.number("samples", samples);
      line.number("seconds", t2 - t0);
      line.number("rollout_s", t1 - t0);
      line.number("robots_s", times.robots);
      line.number("policy_s", times.policy);
      line.number("learn_s", t2 - t1);
      line.number("learn_gpu_s", learned.gpu);
      line.number("samples_per_s", samples / (t2 - t0));
      line.number("reward", stats.mean[MJT_OUT_REWARD]);
      line.number("episodes", stats.episodes);
      line.number("episode_return", perEpisode(stats.mean[MJT_OUT_EP_RETURN]));
      line.number("episode_length", perEpisode(stats.mean[MJT_OUT_EP_LENGTH]));
      line.number("failed_share", perEpisode(stats.mean[MJT_OUT_FAILED]));
      line.raw("rewards", rewards.done());
      line.raw("metrics", metrics.done());
      line.number("value_loss", learned.valueLoss / steps);
      line.number("surrogate", learned.surrogate / steps);
      line.number("kl", learned.kl / steps);
      line.number("clipped", learned.clipped / steps);
      line.number("learning_rate", T.lr);
      line.list("std", sigma, NACT);
      line.number("solver_iterations", stats.mean[MJT_OUT_SOLVER_ITERATIONS]);
      line.number("most_contacts", stats.mostContacts);
      line.number("overflow_share", stats.flagged / samples);
      line.number("pivot_share", stats.pivots / samples);
      line.number("search_share", stats.searches / samples);
      line.number("capped_share", stats.capped / samples);
      line.number("broken", stats.mean[MJT_OUT_BROKEN]);
      if (log) {
        fprintf(log, "%s\n", line.done().c_str());
        fflush(log);
      }
      printf("iteration %d/%d  reward/step %s  episode return %s  length %s  failed %s  %s samples/s\n", T.iteration, last,
             shown(stats.mean[MJT_OUT_REWARD], "%.4f").c_str(), shown(perEpisode(stats.mean[MJT_OUT_EP_RETURN]), "%.2f").c_str(),
             shown(perEpisode(stats.mean[MJT_OUT_EP_LENGTH]), "%.0f").c_str(),
             shown(perEpisode(stats.mean[MJT_OUT_FAILED]), "%.3f").c_str(), shown(samples / (t2 - t0), "%.0f").c_str());
      fflush(stdout);
      feedIteration(feed, T, T.iteration - 1, stats, learned, t1 - t0, t2 - t1, sigma);
      if (!run.empty() && (T.iteration % set.saveInterval == 0 || T.iteration == last || stopAsked)) {
        char name[64];
        snprintf(name, sizeof name, "/model_%d.bin", T.iteration);
        saveCheckpoint(T, run + name);
        saveCheckpoint(T, run + "/model_latest.bin");
        printf("saved model_%d.bin\n", T.iteration);
        fflush(stdout);
      }
    }
    if (!run.empty()) {
      saveCheckpoint(T, run + "/model_latest.bin");
      printf("stopped after iteration %d. Checkpoint: %s/model_latest.bin\n", T.iteration, run.c_str());
    }
    feedStop(feed);
    if (log) fclose(log);
  }
  return 0;
}
