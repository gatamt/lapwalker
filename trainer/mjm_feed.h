// The live feed the training app reads while a training runs: <run>/live/.
//
// Part of the trainer (mjm_train.mm includes it after its own types). Files:
//
//   meta.json               once, at the start: robots, step time, joint names, what every field means
//   poses_<iteration>.npz   one per iteration, uncompressed: the poses of the first `shown` robots at every
//                           policy step of the rollout, their rewards, flags and the task's two display arrows
//   metrics.jsonl           one line per iteration: losses, rewards, the task's metrics, timing
//   alive.json              every 10 s: that the trainer lives, and whether it collects or learns.
//                           "stopped" when it ends
//   ../run_config.json      the trainer's settings, the task description and its layout
//   ../viewer/              the robot's geometry for the app, copied from the build
//
// Every file is written under another name and renamed, so a reader never sees half a file. The feed only reads
// the rollout's records. An error turns it off and leaves the training running. The newest `keep` iterations
// of poses are kept.

#include <atomic>
#include <dirent.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <thread>
#include <unistd.h>
#include <zlib.h>  // crc32 (the system's own libz)

// now, as Python's datetime.now(timezone.utc).isoformat() writes it
static std::string feedUtc() {
  struct timeval tv;
  gettimeofday(&tv, nullptr);
  struct tm tm;
  gmtime_r(&tv.tv_sec, &tm);
  char text[48];
  snprintf(text, sizeof text, "%04d-%02d-%02dT%02d:%02d:%02d.%06d+00:00", tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday, tm.tm_hour,
           tm.tm_min, tm.tm_sec, (int)tv.tv_usec);
  return text;
}

static bool feedWriteFile(const std::string &path, const std::string &text) {
  std::string partial = path + "." + std::to_string(getpid()) + ".tmp";
  FILE *file = fopen(partial.c_str(), "wb");
  if (!file) return false;
  bool ok = fwrite(text.data(), 1, text.size(), file) == text.size();
  ok = fclose(file) == 0 && ok;
  return ok && rename(partial.c_str(), path.c_str()) == 0;
}

static std::string feedReadFile(const std::string &path) {
  std::string text;
  FILE *file = fopen(path.c_str(), "rb");
  if (!file) return text;
  char block[65536];
  size_t got;
  while ((got = fread(block, 1, sizeof block, file)) > 0) text.append(block, got);
  fclose(file);
  return text;
}

// A .npz file as numpy.savez writes it: a zip archive without compression, one .npy file (format 1.0) per array.
struct Npz {
  struct Member {
    std::string name;
    uint32_t crc, size, offset;
  };
  FILE *file = nullptr;
  std::vector<Member> members;
  uint32_t at = 0;
  bool ok = true;

  explicit Npz(const std::string &path) : file(fopen(path.c_str(), "wb")) { ok = file != nullptr; }
  void bytes(const void *data, size_t count) {
    if (ok && fwrite(data, 1, count, file) != count) ok = false;
    at += (uint32_t)count;
  }
  void u16(uint16_t v) { bytes(&v, 2); }  // little endian, as this machine is
  void u32(uint32_t v) { bytes(&v, 4); }

  // One array: numpy's type string ("<f4", "<i4", "|u1", "<U1"), its shape, its bytes in C order.
  void add(const char *name, const char *descr, std::initializer_list<size_t> shape, const void *data, size_t count) {
    std::string dict = std::string("{'descr': '") + descr + "', 'fortran_order': False, 'shape': (";
    for (size_t s : shape) dict += std::to_string(s) + ",";
    dict += "), }";
    size_t length = 10 + dict.size() + 1;  // magic 6, version 2, length 2, then the text and its line end
    dict.append((length + 63) / 64 * 64 - length, ' ');
    dict += '\n';
    std::string head("\x93NUMPY\x01\x00", 8);
    uint16_t dictSize = (uint16_t)dict.size();
    head.append((const char *)&dictSize, 2);
    head += dict;
    Member m = {std::string(name) + ".npy", 0, (uint32_t)(head.size() + count), at};
    m.crc = (uint32_t)crc32(crc32(0L, (const Bytef *)head.data(), (uInt)head.size()), (const Bytef *)data, (uInt)count);
    u32(0x04034b50), u16(20), u16(0), u16(0), u16(0), u16(0x21);  // local header: stored, dated 1 January 1980
    u32(m.crc), u32(m.size), u32(m.size), u16((uint16_t)m.name.size()), u16(0);
    bytes(m.name.data(), m.name.size());
    bytes(head.data(), head.size());
    bytes(data, count);
    members.push_back(m);
  }

  bool close() {
    if (!file) return false;
    uint32_t start = at;
    for (const Member &m : members) {
      u32(0x02014b50), u16(20), u16(20), u16(0), u16(0), u16(0), u16(0x21);
      u32(m.crc), u32(m.size), u32(m.size), u16((uint16_t)m.name.size()), u16(0), u16(0), u16(0), u16(0), u32(0), u32(m.offset);
      bytes(m.name.data(), m.name.size());
    }
    uint32_t size = at - start;
    u32(0x06054b50), u16(0), u16(0), u16((uint16_t)members.size()), u16((uint16_t)members.size()), u32(size), u32(start), u16(0);
    ok = fclose(file) == 0 && ok;
    file = nullptr;
    return ok;
  }
};

struct Feed {
  bool on = false;
  std::string live;
  int shown = 0;                      // robots whose poses are written: the first `shown` of the training's
  int keep = 60;                      // iterations of poses kept
  std::vector<uint8_t> carry;         // per shown robot: bit 0 its episode ended at the step before, bit 1 it ended on time
  double meanReturn = NAN, meanLength = NAN;  // over the episodes that ended in the newest iteration in which any ended
  double totalSteps = 0, spentPoses = 0, spentNumbers = 0;
  float spacing = 2.0f;               // metres between the robots' squares of floor in the app
  int written = 0;
  std::atomic<int> seen{-1};          // the newest iteration a step was taken in
  std::atomic<int> learning{0};       // 0 collecting, 1 learning
  std::atomic<bool> quit{false};
  std::thread life;
};

static void feedOff(Feed &F, const char *why) {
  if (!F.on) return;
  F.on = false;
  printf("[feed] OFF (%s); the training goes on unchanged\n", why);
  fflush(stdout);
}

// The run's run_config.json: the trainer's settings, the task as the build wrote it, and the task's layout
// (every observation's and action's place in its vector, with the sizes worked out).
static void feedRunConfig(const std::string &run, const std::string &data, const Trainer &T, const std::string &from) {
  const Settings &s = T.set;
  std::string hidden;
  for (size_t i = 0; i < s.hidden.size(); i++) hidden += (i ? ", " : "") + std::to_string(s.hidden[i]);
  char text[1536];
  snprintf(text, sizeof text,
           "{\n \"utc\": \"%s\",\n \"trainer\": {\"first_iteration\": %d, \"iterations\": %d, \"robots\": %d, \"rollout_steps\": %d, "
           "\"minibatch\": %d, \"epochs\": %d, \"hidden\": [%s], "
           "\"learning_rate\": %g, \"entropy\": %g, \"gamma\": %g, \"lambda\": %g, \"clip\": %g, \"value_coef\": %g, \"desired_kl\": %g, "
           "\"max_grad_norm\": %g, \"initial_std\": %g, \"std_min\": %g, \"std_max\": %g, \"seed\": %d, \"from\": %s},\n \"task\": ",
           feedUtc().c_str(), T.iteration, s.iterations, T.n, T.steps, T.batch, s.epochs, hidden.c_str(), s.learningRate, s.entropyCoef, s.gamma, s.lambda, s.clip,
           s.valueCoef, s.desiredKl, s.maxGradNorm, s.initialStd, s.stdMin, s.stdMax, s.seed, quoted(from).c_str());
  std::string task = feedReadFile(data + "/task.json"), layout = feedReadFile(data + "/task_layout.json");
  std::string all = std::string(text) + (task.empty() ? "{}" : task) + ",\n \"layout\": " + (layout.empty() ? "{}" : layout) + "\n}\n";
  if (!feedWriteFile(run + "/run_config.json", all)) printf("[feed] could not write run_config.json\n");
}

// The robot's geometry for the app, copied into the run so that a run folder shows on its own.
static void feedViewer(const std::string &run, const std::string &data) {
  mkdir((run + "/viewer").c_str(), 0755);
  for (const char *name : {"model.json", "mesh.bin"}) {
    std::string bytes = feedReadFile(data + "/viewer/" + name);
    if (bytes.empty() || !feedWriteFile(run + "/viewer/" + name, bytes)) printf("[feed] could not copy viewer/%s\n", name);
  }
}

// how far the robot reaches from its root (viewer/model.json), to space the robots in the app
static float feedReach(const std::string &data) {
  std::string model = feedReadFile(data + "/viewer/model.json");
  size_t at = model.find("\"reach\":");
  return at == std::string::npos ? 0.5f : (float)atof(model.c_str() + at + 8);
}

static void feedStart(Feed &F, const std::string &run, const std::string &data, const Trainer &T, int shown, const std::string &from) {
  F.live = run + "/live";
  mkdir(F.live.c_str(), 0755);
  F.shown = std::max(1, std::min(shown, T.n));
  F.carry.assign((size_t)F.shown, 1);  // every robot starts a new episode
  F.seen = -1;
  F.spacing = std::max(1.0f, 5.0f * feedReach(data));
  feedRunConfig(run, data, T, from);
  feedViewer(run, data);

  std::string name = run.substr(run.find_last_of('/') + 1);
  std::string joints;
  for (int j = 0; j < MJM_NJ; j++) joints += std::string(j ? ", " : "") + quoted(sim::MJM_JOINT_NAMES[j]);
  char text[2048];
  snprintf(text, sizeof text,
           "{\n \"format\": 1,\n \"run\": %s,\n \"task\": %s,\n \"robots\": %d,\n \"robots_shown\": %d,\n"
           " \"policy_dt_s\": %.9g,\n \"rollout_steps\": %d,\n \"episode_length_steps\": %d,\n \"iteration_start\": %d,\n"
           " \"joint_names\": [%s],\n \"quat_order\": \"wxyz\",\n \"spacing_m\": %.3f,\n \"started_utc\": \"%s\",\n \"from\": %s,\n"
           " \"numbers_from\": \"all %d robots of the training; the poses are those of the first %d\",\n",
           quoted(name).c_str(), quoted(MJT_TASK_NAME).c_str(), T.n, F.shown, sim::POLICY_SECONDS, T.steps,
           MJT_MAX_EPISODE, T.iteration, joints.c_str(), F.spacing, feedUtc().c_str(), quoted(from).c_str(), T.n, F.shown);
  std::string meta = text;
  meta += " \"fields\": {\n"
          "  \"robot_id\": \"the robot's number in the training\",\n"
          "  \"origin\": \"m; where the robot's own square of floor is drawn in the app\",\n"
          "  \"root_pos\": \"m; the root body's position in its own world\",\n"
          "  \"root_quat\": \"the root body's orientation, w x y z\",\n"
          "  \"joint_pos\": \"rad; in the order of joint_names\",\n"
          "  \"target\": \"the task's first display arrow (task.json display.target), world coordinates\",\n"
          "  \"actual\": \"the task's second display arrow (task.json display.actual), world coordinates\",\n"
          "  \"reward\": \"the step's reward\",\n"
          "  \"flags\": \"bit 0 the policy steers (always); bit 1 the robot failed at this step; bit 2 this step belongs to a new "
          "episode; bit 4 (with bit 2) the episode before ended on time; bit 6 the task marked this step as good; bit 7 the "
          "robot's numbers were lost at this step (its pose is meaningless)\"\n }\n}\n";
  if (!feedWriteFile(F.live + "/meta.json", meta)) {
    printf("[feed] could not write %s/meta.json: no feed\n", F.live.c_str());
    return;
  }
  F.on = true;
  F.life = std::thread([&F] {  // the life sign, every 10 s
    while (!F.quit) {
      std::string utc = feedUtc();
      int seen = F.seen;
      char text[256];
      snprintf(text, sizeof text, "{\n \"utc\": \"%s\",\n \"iteration\": %s,\n \"phase\": \"%s\"\n}", utc.c_str(),
               seen < 0 ? "null" : std::to_string(seen).c_str(), F.learning ? "update" : "rollout");
      feedWriteFile(F.live + "/alive.json", text);
      for (int i = 0; i < 50 && !F.quit; i++) usleep(200000);
    }
  });
  printf("[feed] poses of %d of the %d robots -> %s (%d iterations kept)\n", F.shown, T.n, F.live.c_str(), F.keep);
  fflush(stdout);
}

static void feedStop(Feed &F) {
  F.quit = true;
  if (F.life.joinable()) F.life.join();
  if (!F.live.empty()) {  // the app shows the run as stopped at once, not when the life sign gets old
    int seen = F.seen;
    char text[256];
    snprintf(text, sizeof text, "{\n \"utc\": \"%s\",\n \"iteration\": %s,\n \"phase\": \"stopped\"\n}",
             feedUtc().c_str(), seen < 0 ? "null" : std::to_string(seen).c_str());
    feedWriteFile(F.live + "/alive.json", text);
  }
}

// Deletes the pose files of all but the newest `keep` iterations (only files with the feed's own names).
static void feedClean(const Feed &F) {
  std::vector<int> found;
  DIR *dir = opendir(F.live.c_str());
  if (!dir) return;
  while (struct dirent *entry = readdir(dir)) {
    int iteration = 0, used = 0;
    if (sscanf(entry->d_name, "poses_%d.npz%n", &iteration, &used) == 1 && used == (int)strlen(entry->d_name)) found.push_back(iteration);
  }
  closedir(dir);
  std::sort(found.begin(), found.end());
  for (size_t i = 0; i + (size_t)F.keep < found.size(); i++) unlink((F.live + "/poses_" + std::to_string(found[i]) + ".npz").c_str());
}

// After a rollout: the iteration's poses. `iteration` counts from 0.
static void feedRollout(Feed &F, const Trainer &T, const RolloutStats &stats, int iteration) {
  if (!F.on) return;
  double started = now();
  int n = T.n, steps = T.steps, shown = F.shown;
  const float *out = floats(T.out);
  if (stats.episodes > 0) {
    F.meanReturn = stats.mean[MJT_OUT_EP_RETURN] / stats.mean[MJT_OUT_EP_END];
    F.meanLength = stats.mean[MJT_OUT_EP_LENGTH] / stats.mean[MJT_OUT_EP_END];
  }

  size_t cells = (size_t)steps * shown;
  std::vector<float> pos(cells * 3), quat(cells * 4), joints(cells * std::max(MJM_NJ, 1)), target(cells * 3), actual(cells * 3),
      reward(cells);
  std::vector<uint8_t> flags(cells);
  for (int t = 0; t < steps; t++) {
    const float *rows = out + (size_t)t * n * NOUT;
    for (int k = 0; k < shown; k++) {
      const float *r = rows + (size_t)k * NOUT, *pose = r + MJT_OUT_POSE;
      size_t c = (size_t)t * shown + k;
      memcpy(&pos[c * 3], pose, 3 * sizeof(float));
      memcpy(&quat[c * 4], pose + 3, 4 * sizeof(float));
      memcpy(&joints[c * MJM_NJ], pose + 7, MJM_NJ * sizeof(float));
      memcpy(&target[c * 3], r + MJT_OUT_TARGET, 3 * sizeof(float));
      memcpy(&actual[c * 3], r + MJT_OUT_ACTUAL, 3 * sizeof(float));
      reward[c] = r[MJT_OUT_REWARD];
      uint8_t before = F.carry[k];
      flags[c] = (uint8_t)(1 | (r[MJT_OUT_FAILED] != 0 ? 2 : 0) | ((before & 1) ? 4 : 0) | (before == 3 ? 16 : 0) |
                           (r[MJT_OUT_GOOD] != 0 ? 64 : 0) | (r[MJT_OUT_BROKEN] != 0 ? 128 : 0));
      bool done = r[MJT_OUT_DONE] != 0;
      F.carry[k] = (uint8_t)((done ? 1 : 0) | (done && r[MJT_OUT_TIMEOUT] != 0 ? 2 : 0));
    }
  }
  // each shown robot's square of floor in the app: a square grid
  int side = (int)ceil(sqrt((double)shown));
  std::vector<int32_t> ids((size_t)shown);
  std::vector<float> origin((size_t)shown * 3, 0.0f);
  for (int k = 0; k < shown; k++) {
    ids[k] = k;
    origin[(size_t)k * 3] = F.spacing * ((float)(k % side) - 0.5f * (float)(side - 1));
    origin[(size_t)k * 3 + 1] = F.spacing * ((float)(k / side) - 0.5f * (float)(side - 1));
  }

  std::string path = F.live + "/poses_" + std::to_string(iteration) + ".npz", partial = path + "." + std::to_string(getpid()) + ".tmp";
  Npz npz(partial);
  size_t S = (size_t)steps, N = (size_t)shown;
  npz.add("robot_id", "<i4", {N}, ids.data(), N * 4);
  npz.add("origin", "<f4", {N, 3}, origin.data(), N * 12);
  npz.add("root_pos", "<f4", {S, N, 3}, pos.data(), cells * 12);
  npz.add("root_quat", "<f4", {S, N, 4}, quat.data(), cells * 16);
  npz.add("joint_pos", "<f4", {S, N, (size_t)MJM_NJ}, joints.data(), cells * MJM_NJ * 4);
  npz.add("target", "<f4", {S, N, 3}, target.data(), cells * 12);
  npz.add("actual", "<f4", {S, N, 3}, actual.data(), cells * 12);
  npz.add("reward", "<f4", {S, N}, reward.data(), cells * 4);
  npz.add("flags", "|u1", {S, N}, flags.data(), cells);
  if (!npz.close() || rename(partial.c_str(), path.c_str()) != 0) {
    unlink(partial.c_str());
    feedOff(F, "could not write the iteration's poses");
    return;
  }
  F.seen = iteration;
  F.written++;
  feedClean(F);
  F.spentPoses += now() - started;
}

// After an iteration: its numbers as one line of metrics.jsonl.
static void feedIteration(Feed &F, const Trainer &T, int iteration, const RolloutStats &stats, const UpdateStats &learned, double collect,
                          double learn, const float *sigma) {
  if (!F.on) return;
  double started = now();
  double samples = (double)T.n * T.steps, seconds = collect + learn;
  F.totalSteps += samples;
  std::string values;
  auto put = [&](const std::string &key, double value) {
    if (!std::isfinite(value)) return;  // a number that does not exist this iteration is left out
    char text[64];
    snprintf(text, sizeof text, "%.9g", value);
    values += (values.empty() ? "" : ", ") + quoted(key) + ": " + text;
  };
  for (int i = 0; i < MJT_NR; i++) put(std::string("Reward/") + sim::MJT_REWARD_NAMES[i], stats.mean[MJT_OUT_TERMS + i]);
  for (int i = 0; i < MJT_NM; i++) put(std::string("Task/") + sim::MJT_METRIC_NAMES[i], metricMean(stats, i));
  double stdMean = 0, entropy = 0;
  for (int j = 0; j < NACT; j++) stdMean += sigma[j] / NACT, entropy += 1.4189385332 + log((double)sigma[j]);  // 0.5 ln(2 pi e) + ln std
  int count = std::max(learned.count, 1);
  put("Mean value loss", learned.valueLoss / count);
  put("Mean surrogate loss", learned.surrogate / count);
  put("Mean entropy", entropy);
  put("Mean reward", F.meanReturn);
  put("Mean episode length", F.meanLength);
  put("Mean action std", stdMean);
  values += ", \"std_per_output\": [";
  for (int j = 0; j < NACT; j++) {
    char text[32];
    snprintf(text, sizeof text, "%s%.6f", j ? ", " : "", sigma[j]);
    values += text;
  }
  values += "]";
  put("Total steps", F.totalSteps);
  put("Steps per second", floor(samples / seconds));
  put("Collection time", collect);
  put("Learning time", learn);
  put("Iteration time", seconds);
  put("Learning rate", T.lr);
  put("Engine/kl", learned.kl / count);
  put("Engine/clip_fraction", learned.clipped / count);
  put("Engine/solver_iterations_per_tick", stats.mean[MJT_OUT_SOLVER_ITERATIONS]);
  put("Engine/most_contacts", stats.mostContacts);
  put("Engine/contact_overflow_share", stats.flagged / samples);
  put("Engine/broken_robot_steps", stats.mean[MJT_OUT_BROKEN] * samples);

  char head[160];
  snprintf(head, sizeof head, "{\"iteration\": %d, \"utc\": \"%s\", \"iteration_s\": %.4f, \"robots\": %d, \"values\": {", iteration,
           feedUtc().c_str(), seconds, T.n);
  std::string line = head + values + "}}\n";
  FILE *file = fopen((F.live + "/metrics.jsonl").c_str(), "a");
  if (!file || fwrite(line.data(), 1, line.size(), file) != line.size()) printf("[feed] metrics line failed\n");
  if (file) fclose(file);
  F.spentNumbers += now() - started;
}
