// Walk forward at a commanded speed: the hooks of the example task (see task/mjt_framework.h).
//
// Every policy step the action sets a target angle per hinge around the home pose, and a PD controller turns the
// targets into torques at each physics tick. The command, a forward speed, is drawn at the start of each episode.
// Nothing here knows the robot's shape: it uses the hinges, the root body and the home pose, so the same file
// trains the quadruped and the hexapod.

static void task_init(MjtCtx t) {}

static void task_reset(MjtCtx t) {
  // the home pose turned to a random heading, the hinges a little off home
  V3 home = mjt_root_pos(t);
  real yaw = t.evaluation ? MJM_R(0) : mjt_between(t, MJM_R(-3.14159265), MJM_R(3.14159265));
  mjt_set_root(t, home, q_mul(mjt_quat_yaw(yaw), mjt_root_quat(t)));
  for (int j = 0; j < MJM_NJ; j++) {
    real noise = t.evaluation ? MJM_R(0) : mjt_between(t, -MJT_P_START_NOISE, MJT_P_START_NOISE);
    mjt_set_q(t, j, mjt_home_q(t, j) + noise);
  }
  real middle = MJM_R(0.5) * (MJT_P_SPEED_MIN + MJT_P_SPEED_MAX);
  t.ts[MJT_TS_COMMAND] = t.evaluation ? middle : mjt_between(t, MJT_P_SPEED_MIN, MJT_P_SPEED_MAX);
  for (int i = 0; i < MJT_NACT; i++) t.ts[MJT_TS_ACTION + i] = 0;
  t.ts[MJT_TS_START_XY] = home.x;
  t.ts[MJT_TS_START_XY + 1] = home.y;
}

static void task_action(MjtCtx t, MJM_DEV real *action) {
  for (int i = 0; i < MJT_NACT; i++) {
    t.ts[MJT_TS_LAST_ACTION + i] = t.ts[MJT_TS_ACTION + i];
    t.ts[MJT_TS_ACTION + i] = mjt_clamp(action[i], MJM_R(-1), MJM_R(1));
  }
  t.ts[MJT_TS_TORQUE_SQ] = 0;
}

static void task_control(MjtCtx t, int tick) {
  for (int j = 0; j < MJM_NJ; j++) {
    real target = mjt_home_q(t, j) + MJT_P_ACTION_SCALE * t.ts[MJT_TS_ACTION + MJT_ACT_JOINT_TARGETS + j];
    real torque = mjt_clamp(mjt_pd(t, j, target, MJT_P_KP, MJT_P_KD), -MJT_P_TORQUE_LIMIT, MJT_P_TORQUE_LIMIT);
    mjt_set_torque(t, j, torque);
    t.ts[MJT_TS_TORQUE_SQ] += torque * torque / MJT_POLICY_TICKS;
  }
}

static void task_after_tick(MjtCtx t, int tick) {}

static int task_evaluate(MjtCtx t, MJM_DEV real *terms, MJM_DEV real *metrics) {
  V3 v = mjt_root_vel_local(t), w = mjt_root_angvel_local(t), g = mjt_gravity_local(t);
  real command = t.ts[MJT_TS_COMMAND];
  real tilt = mjt_tilt(t);
  real height = mjt_root_pos(t).z;
  int fell = tilt > MJT_P_FALL_TILT || height < MJT_P_FALL_HEIGHT_FRACTION * t.c.mf[MJM_F_HOME + 2];
  real rate = 0;
  for (int i = 0; i < MJT_NACT; i++) rate += mjt_square(t.ts[MJT_TS_ACTION + i] - t.ts[MJT_TS_LAST_ACTION + i]);

  terms[MJT_R_TRACK_SPEED] = exp(-mjt_square(v.x - command) / mjt_square(MJT_P_TRACKING_SIGMA));
  terms[MJT_R_SIDEWAYS] = v.y * v.y;
  terms[MJT_R_BOUNCE] = v.z * v.z;
  terms[MJT_R_TURNING] = w.z * w.z;
  terms[MJT_R_TILT] = g.x * g.x + g.y * g.y;
  terms[MJT_R_TORQUE] = t.ts[MJT_TS_TORQUE_SQ];
  terms[MJT_R_ACTION_RATE] = rate;
  terms[MJT_R_ALIVE] = 1;
  terms[MJT_R_FALL] = (real)fell;

  metrics[MJT_M_SPEED] = v.x;
  metrics[MJT_M_SPEED_ERROR] = fabs(v.x - command);
  metrics[MJT_M_TILT] = tilt * MJM_R(57.29577951);
  metrics[MJT_M_HEIGHT] = height;

  // the app draws the command and the actual velocity along the floor
  real heading = mjt_heading(t);
  V3 world = mjt_root_vel_world(t);
  mjt_show(t, mk3(command * cos(heading), command * sin(heading), 0), mk3(world.x, world.y, 0));
  if (fabs(v.x - command) < MJM_R(0.1) && tilt < MJM_R(0.3)) mjt_mark_good(t);
  return fell;
}

static void task_episode_end(MjtCtx t, MJM_DEV real *metrics, int failed) {
  V3 p = mjt_root_pos(t);
  metrics[MJT_M_DISTANCE] = sqrt(mjt_square(p.x - t.ts[MJT_TS_START_XY]) + mjt_square(p.y - t.ts[MJT_TS_START_XY + 1]));
  metrics[MJT_M_FELL] = (real)failed;
}

static void task_observe(MjtCtx t, MJM_DEV real *obs) {
  V3 w = mjt_root_angvel_local(t), g = mjt_gravity_local(t), v = mjt_root_vel_local(t);
  obs[MJT_OBS_ANGULAR_VELOCITY] = MJM_R(0.25) * w.x;
  obs[MJT_OBS_ANGULAR_VELOCITY + 1] = MJM_R(0.25) * w.y;
  obs[MJT_OBS_ANGULAR_VELOCITY + 2] = MJM_R(0.25) * w.z;
  obs[MJT_OBS_GRAVITY] = g.x;
  obs[MJT_OBS_GRAVITY + 1] = g.y;
  obs[MJT_OBS_GRAVITY + 2] = g.z;
  obs[MJT_OBS_COMMAND] = t.ts[MJT_TS_COMMAND];
  for (int j = 0; j < MJM_NJ; j++) {
    obs[MJT_OBS_JOINT_POS + j] = mjt_q(t, j) - mjt_home_q(t, j);
    obs[MJT_OBS_JOINT_VEL + j] = MJM_R(0.05) * mjt_qd(t, j);
  }
  for (int i = 0; i < MJT_NACT; i++) obs[MJT_OBS_LAST_ACTION + i] = t.ts[MJT_TS_ACTION + i];
  // what only the critic sees
  obs[MJT_OBS_LINEAR_VELOCITY] = v.x;
  obs[MJT_OBS_LINEAR_VELOCITY + 1] = v.y;
  obs[MJT_OBS_LINEAR_VELOCITY + 2] = v.z;
  obs[MJT_OBS_HEIGHT] = mjt_root_pos(t).z;
  for (int i = 0; i < MJT_NROBOT; i++) obs[MJT_OBS_ROBOT_VALUES + i] = t.robot[i];
}
