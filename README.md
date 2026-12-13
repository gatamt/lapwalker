# Lapwalker

Lapwalker trains walking robots on your laptop: reinforcement learning for legged robots on the GPU of a Mac with Apple silicon.

You describe a robot as a MuJoCo model and a task as a JSON file plus a few C functions. Lapwalker compiles them into one native program that simulates thousands of copies of the robot on the GPU and trains a policy for them with PPO. An app shows the robots and the numbers of the training while it runs.

The project exists to show that a MacBook is enough for this kind of work. On a MacBook Pro with an M4 Max the example quadruped walks after 23 seconds of training, and its whole training of 300 iterations takes less than three minutes. Simulation, rewards and learning all run on the Mac's own GPU in one process. There is no Python in the training loop, and the CPU and the GPU never copy data to each other, because on Apple silicon they share the same memory.

![The app after a training of the walk example: 4096 quadrupeds walking on the left, the status goals and the charts on the right](docs/app.jpg)

## Contents

1. [What this is](#what-this-is)
2. [Requirements](#requirements)
3. [Quick start](#quick-start)
4. [How it works](#how-it-works)
5. [Bringing your own robot](#bringing-your-own-robot)
6. [Defining a task](#defining-a-task)
7. [Training](#training)
8. [Watching in the app](#watching-in-the-app)
9. [Verifying physics against MuJoCo](#verifying-physics-against-mujoco)
10. [Limits](#limits)
11. [Troubleshooting](#troubleshooting)
12. [Credits](#credits)

## What this is

Lapwalker is a complete setup for training robot policies. It has four parts.

The physics engine runs MuJoCo 3.12's forward dynamics on the GPU, one thread per robot. It supports one class of robots: a free-floating body with a tree of hinge joints on a flat floor. Within that class it follows MuJoCo closely, and the tests in this repository measure how closely on your own robot.

The task layer is where your task lives. `task.json` declares the observations, actions, reward terms and metrics. A C file holds a few short functions that say what happens when an episode starts, how an action becomes joint torques, what the reward terms are and what the policy observes. The same C source runs on the GPU during training and on the CPU in the tests.

The trainer runs PPO the way rsl_rl 5.5 computes it, in one Objective-C++ program. The networks run on the GPU with Apple's matrix routines and a few Metal kernels.

The app draws the robots as they learn, 4096 of them by default, and charts every reward term and every metric of your task. It runs in the browser or as a small Mac app.

Two example robots come with it, a quadruped with 8 hinges and a hexapod with 12, both built from simple shapes. One example task, `walk`, teaches both of them to walk at a commanded speed. The task never names a part of a robot, so it is also a starting point for yours.

### Speed on a MacBook Pro

All numbers in this section were measured on one MacBook Pro with an Apple M4 Max (12 performance and 4 efficiency CPU cores, 40-core GPU, 48 GB memory, macOS 26.7.3). No other training ran while they were taken, and the app was closed.

The walk example trains its quadruped with 4096 robots at about 187,000 samples per second, simulation and learning together. A sample is one step of one robot, which is 5 physics ticks of 4 ms. The task's status goals are a speed error below 0.1 m/s, falls in less than 5 percent of the episodes and a tilt below 10 degrees. The app's Status table shows all three met after 41 iterations, 23 seconds after the start. The whole training of 300 iterations takes 2 minutes and 40 seconds. Meanwhile the trainer uses about 5 percent of one CPU core.

The engine alone, next to MuJoCo 3.12.0 on all 16 CPU cores of the same Mac, measured with `tools/benchmark.py`:

| Robots | GPU engine, ticks per second | MuJoCo on the CPU, ticks per second | GPU / CPU |
|---:|---:|---:|---:|
| 1,024 | 537,000 | 1,323,000 | 0.4x |
| 4,096 | 1,776,000 | 1,389,000 | 1.3x |
| 16,384 | 4,264,000 | 1,375,000 | 3.1x |
| 65,536 | 2,765,000 | 1,333,000 | 2.1x |

A tick advances one robot by one timestep. MuJoCo computes in double precision and the engine in float. For a robot this small MuJoCo is very fast on the CPU, and the GPU pulls ahead only from a few thousand robots on. Of the four sizes it is fastest at 16,384 robots. At 65,536 it slows down again, in a second measurement as well, and the reason has not been investigated. What the GPU gives is that the physics, the rewards and the learning run together on one chip while the CPU stays almost idle.

`tools/benchmark.py` times a training of only 12 iterations and reports about 179,000 samples per second for it.

## Requirements

- A Mac with Apple silicon. Only an M4 Max has been tested.
- macOS 14 or newer, because the Metal kernels use Metal 3.1. Only macOS 26 has been tested.
- Xcode, for the Metal compiler and clang. Recent versions of Xcode install the Metal compiler as a separate component, see [Troubleshooting](#troubleshooting).
- Python 3 with `mujoco` 3.12.0 and `numpy`, for the build, the tests and the app's server. Tested with Python 3.12. `torch` is only needed to export policies in rsl_rl's format.

The training itself needs no Python.

## Quick start

Open a terminal in the project folder and set up Python once:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Build the walk task for the quadruped. This checks and compiles the model and the task, then compiles the Metal kernels and the trainer into `build/walk`. It takes a few seconds.

```bash
python tools/build.py examples/walk/walk.json
```

Start a training in the background, then open the app in your browser:

```bash
scripts/train.sh start build/walk
```

```bash
scripts/app.sh start --open
```

You now see 4096 robots on a grid. At first they fall over. On the MacBook from the speed section most of them walk about half a minute later. The training stops by itself after 300 iterations and leaves its checkpoints in `runs/walk-<date>-<time>`.

```bash
scripts/train.sh status
```

```bash
scripts/train.sh stop
```

```bash
scripts/app.sh stop
```

To train the hexapod, build `examples/walk/hexapod.json` and start `build/walk-hexapod` the same way.

## How it works

A training goes through two programs: the build, which runs once per task, and the trainer.

### The build

`tools/build.py` prepares one task. It is written in Python and writes everything into a build folder.

1. `tools/compile_model.py` loads the MuJoCo model and checks that the engine supports everything in it. It turns the model into flat tables of numbers and writes a C header, `mjm_model.h`, with every size and offset.
2. `tools/compile_task.py` turns `task.json` into a second header, `mjt_task_model.h`. It gives every observation piece, action, reward term, metric, parameter and memory slot a name in C.
3. The build draws the randomized worlds, stores the start states and exports the robot's shapes for the app.
4. It compiles the Metal kernels and the trainer against the two headers, so every size of the model and the task is a constant in the compiled code.

After any change to the model, `task.json` or the task's C file you build again. It takes a few seconds. A build replaces its folder only when everything compiled, so a failed build leaves the last good one as it was. It refuses to replace a folder whose trainer is running. To try a change while a training runs, build into another folder with `--out`, for example `python tools/build.py examples/walk/walk.json --out build/walk-test`.

### The training

`mjm_train` is the trainer. A training is a series of iterations, and each iteration has two phases.

Collecting. Every robot takes a number of policy steps, 24 in the example. For each step the actor network turns the observations of all robots into actions. Then one GPU thread per robot runs a whole policy step of the task: the task's control function and the physics for a few ticks, the reward, a new episode when one ended, and the next observation.

Learning. PPO updates the actor and the critic from the collected steps in several epochs of minibatches. It uses the clipped surrogate loss, the clipped value loss, an entropy bonus, generalized advantage estimation, observation normalization, a learning rate that follows the KL divergence, and gradient clipping, as rsl_rl 5.5 does. The gradients are written out by hand in Metal. Adam updates the weights on the CPU.

The matrix products of the networks are Apple's (`MPSMatrixMultiplication`), and everything else on the GPU is a Metal kernel from `kernels/`. All arrays live in memory that the CPU and the GPU share, so nothing is copied between them.

### The feed and the app

While it trains, the trainer writes a small feed into `runs/<name>/live`: the poses of 4096 robots at every step (`--feed-robots` changes the number), and the numbers of every iteration. The app's server reads that folder and nothing else. It packs each iteration's poses into one texture, and the page moves the parts of every robot on the GPU with the same forward kinematics MuJoCo uses. The trainer never waits for the app.

### Where things are

| Folder | Contents |
|---|---|
| `engine/` | the physics engine: `mjm_core.h`, and `mjm_ccd.h` for collisions between two shapes |
| `task/` | the task layer: `mjt_framework.h` |
| `kernels/` | Metal kernels: the physics alone, one policy step of a task, the learner's pieces |
| `trainer/` | the trainer `mjm_train.mm` and its feed for the app `mjm_feed.h` |
| `tools/` | the build, the model and task compilers, policy export, a CPU runner for tasks, the benchmark |
| `tests/` | the engine against MuJoCo, and the GPU against the CPU |
| `testlib/` | the wrappers through which the Python tools call the C and Metal code |
| `app/` | the app: `server.py`, the web page in `web/`, and the Mac app in `native/` |
| `examples/` | the two robots and the walk task |
| `scripts/` | `train.sh` and `app.sh` |

## Bringing your own robot

Your robot is a MuJoCo model in MJCF. The engine is not a general MuJoCo: it supports one class of models, and the build refuses a model outside it. So a model that builds is one the engine simulates completely.

The model class:

- One robot: a body with a free joint (`<freejoint/>`) directly under `<worldbody>`. Every other body has exactly one hinge joint, and there is at least one hinge. Fixed-base robots are not supported.
- At most 31 degrees of freedom, which is the root's 6 and up to 25 hinges.
- The shapes that can collide are one floor plane, cylinders and convex meshes. A box can be written as a mesh with eight vertices, as the examples do. Shapes that never collide (`contype="0" conaffinity="0"`) can be of any type, and the app draws them.
- `integrator="implicitfast"`, `cone="elliptic"` and the Newton solver. Contacts have `condim` 3 or 4.
- No tendons, equality constraints, flexes, mocap bodies, explicit contact pairs, joint damping, joint springs, gravity compensation or fluid forces.

Which shapes collide follows MuJoCo's own rules (`contype`, `conaffinity`, excluded pairs, parent and child). In the examples the quadruped touches only the floor, while the hexapod's feet can also touch each other.

The model's actuators are not used. Your task's control function sets the torque on every hinge, so the motor model, gear ratios, gains and torque limits belong to your task.

The home pose is the keyframe named `home`, or the model's reference pose when there is none. Every episode starts in it, at rest, and then your task's reset function places the robot.

Check a model before anything else:

```bash
python tools/compile_model.py examples/robots/quadruped.xml
```

```
examples/robots/quadruped.xml: supported. 9 bodies, 8 hinges, 14 geoms, 13 floor pairs, 0 shape pairs, multiccd on
```

For a model outside the class it prints one line per problem, with the element's name and what to change.

Then point a task at the model. The quickest way is a task file that builds on the walk task and only changes what differs, the way `examples/walk/hexapod.json` does. For a model `my_robot/my_robot.xml`, write `my_robot/walk.json`:

```json
{
  "base": "../examples/walk/walk.json",
  "name": "my-robot-walk",
  "model": "my_robot.xml",
  "params": {"kp": 30.0, "kd": 1.0, "torque_limit": 10.0}
}
```

Paths in a task file are relative to that file. Build it, check the physics on your robot and train:

```bash
python tools/build.py my_robot/walk.json
```

```bash
python tests/check_physics.py build/my-robot-walk
```

```bash
scripts/train.sh start build/my-robot-walk
```

Three settings depend on the robot more than on the task. `policy_ticks` together with the model's time step sets how often the policy acts. `max_contacts` in the task file sets how many contacts one world can hold. When a world runs out of room the extra contacts are dropped, and the app's chart "Steps with too many contacts" shows it. Finally, with `multiccd` on, the engine gives a pair of touching shapes that includes a cylinder one contact point where MuJoCo gives several. `compile_model.py` mentions it when this applies to your model. Turn multiccd off to match MuJoCo exactly.

## Defining a task

A task is two files. `task.json` declares everything the trainer, your C code and the app share. A C file holds the task's functions. The example is `examples/walk/walk.json` with `examples/walk/task.h`, and reading the two side by side is the fastest way to learn the format.

### task.json

| Key | Meaning |
|---|---|
| `name` | The task's name. Its build goes to `build/<name>`. |
| `about` | A sentence or two for the app's Task panel. |
| `model` | The MuJoCo model. |
| `source` | The C file with the task's functions. |
| `policy_ticks` | Physics ticks per policy step. |
| `episode_steps` | Policy steps until an episode times out. |
| `max_contacts` | Room for contacts in one world. 48 when not given. |
| `broken_speed` | A root body faster than this, in m/s, counts as a lost simulation. 50 when not given. |
| `start_states` | Optional. A `.npy` file with one `qpos` per row, for your reset function to choose from. |
| `params` | Named numbers for your C code. |
| `memory` | Floats and ints that every robot keeps from step to step. |
| `observations` | The pieces of the actor's observation (`actor`), then the pieces only the critic sees (`critic`). |
| `actions` | The pieces of the action. |
| `rewards` | The reward terms and their weights. |
| `metrics` | Numbers the app charts, measured per step or per episode. |
| `randomize` | How many different worlds to draw, and the ranges of the mass and friction factors. |
| `display` | The app's words for its two arrows and for a good step. |
| `status` | Goals for the app's Status table. |
| `training` | PPO settings, see [Training](#training). |
| `base` | Another task file to start from. Keys given here replace the base's, and `params` and `training` are merged key by key. |

A key the build does not know stops it, in the file and in its sections, so a misspelt key cannot go unnoticed.

Sizes can be numbers or short expressions of the model's sizes: `NJ` (hinges), `NQ`, `NV`, `NBODY`, `NROBOT` (the number of randomized values) and `NACT` (the size of the action). The walk task's `joint_pos` piece has the size `NJ`, which is why the same file fits a robot with 8 hinges and one with 12.

Reward terms are written unweighted by your code. The framework multiplies each by its weight and adds them up. The walk task's `track_speed` term is `exp(-(v - command)^2 / sigma^2)`, a number between 0 and 1, and its weight of 1.5 makes it worth up to 1.5 per step.

Metrics of the kind `step` are averaged over every robot step of an iteration. Metrics of the kind `episode` are averaged over the episodes that ended in it.

`randomize` draws `worlds` different versions of the model before the training, each with its own mass and friction factors in the given ranges. Robot k uses world k, and the worlds repeat when there are fewer of them than robots. The robot's own factors are available to the task as `t.robot[...]`. The walk task gives them to the critic.

### Names in C

The build turns every name in `task.json` into a constant, so the C code never uses a bare index.

| In task.json | In C |
|---|---|
| observation piece `joint_pos` | `MJT_OBS_JOINT_POS`, its offset in the observation |
| action piece `joint_targets` | `MJT_ACT_JOINT_TARGETS`, its offset in the action |
| reward term `track_speed` | `MJT_R_TRACK_SPEED`, its index in `terms[]` |
| metric `speed_error` | `MJT_M_SPEED_ERROR`, its index in `metrics[]` |
| parameter `kp` | `MJT_P_KP`. A list of numbers becomes the array `mjt_p_<name>[]` of size `MJT_P_<NAME>_SIZE` |
| memory float `command` | `MJT_TS_COMMAND`, its offset in `t.ts[]` |
| memory int `phase` | `MJT_TI_PHASE`, its offset in `t.ti[]` |
| randomized value `mass_scale` | `MJT_ROBOT_MASS_SCALE`, its index in `t.robot[]` |

From the model come `MJM_NJ` (hinges), `MJM_NQ`, `MJM_NV`, `MJM_TIMESTEP`, and for every named hinge and body `MJM_JOINT_<NAME>` and `MJM_BODY_<NAME>`. From the task come `MJT_NACT`, `MJT_NOBS`, `MJT_POLICY_TICKS` and `MJT_MAX_EPISODE`.

### The task's functions

The C file defines eight functions. The framework calls them in this order:

```c
static void task_init(MjtCtx t);                                  // once per robot, when the run starts
static void task_reset(MjtCtx t);                                 // at the start of every episode
static void task_action(MjtCtx t, MJM_DEV real *action);          // once per policy step: the policy's output
static void task_control(MjtCtx t, int tick);                     // before every physics tick: set the torques
static void task_after_tick(MjtCtx t, int tick);                  // after every physics tick
static int  task_evaluate(MjtCtx t, MJM_DEV real *terms, MJM_DEV real *metrics);  // rewards and metrics
static void task_episode_end(MjtCtx t, MJM_DEV real *metrics, int failed);         // episode metrics
static void task_observe(MjtCtx t, MJM_DEV real *obs);            // the next observation
```

One policy step of one robot goes like this (`mjt_step` in `task/mjt_framework.h`):

1. `task_action` receives the policy's output for this robot. It is not clamped, so the task decides what range it accepts.
2. For each of the `policy_ticks` physics ticks, the joint torques are set to zero, `task_control` sets them, the engine advances one tick, and `task_after_tick` can look at the contacts of that tick.
3. The positions of all bodies are brought up to date for the state the step ended in.
4. `task_evaluate` fills in the reward terms and the step metrics. It returns nonzero when the robot has failed, for example by falling over.
5. The framework checks whether the world was lost: a position or velocity that is not a finite number, or a root body faster than `broken_speed`. A lost world ends its episode like a failure and counts as broken.
6. If neither happened and the episode has reached `episode_steps`, it timed out.
7. The reward is the sum of all terms times their weights. A term that is not a finite number counts as zero.
8. If the episode ended, `task_episode_end` fills in the episode metrics. Then the robot is put back into its home pose at rest, and `task_reset` places it for the next episode.
9. `task_observe` writes the next observation: the actor's pieces first, then the critic's. Values that are not finite numbers become zero.

PPO treats the two ways an episode can end differently. After a failure the episode is over. After a time-out the critic's value estimate is added to the last reward, so running out of time does not look like a mistake to the learner. rsl_rl does the same.

`task_reset` runs with the robot already in its home pose and at rest. It can turn and move the root (`mjt_set_root`), set joint angles, give the robot a velocity, pick a start state from the bank (`mjt_use_start_state(t, mjt_random_start_state(t))`) and draw a new command.

`t.evaluation` is 1 while a policy is evaluated, both in the trainer's evaluation and in `try_task.py --evaluation`. The task should draw no noise then. The walk task starts every evaluation episode facing the same way with the middle of the speed range as its command, so evaluations can be repeated.

### What the C code can use

Everything below is in `task/mjt_framework.h`, with a comment on each function.

- The hinges: `mjt_q(t, j)`, `mjt_qd(t, j)`, `mjt_home_q(t, j)`, `mjt_set_q`, `mjt_set_qd`, `mjt_set_torque(t, j, torque)`, and `mjt_pd(t, j, target, kp, kd)` for a PD torque.
- The root body: `mjt_root_pos`, `mjt_root_quat`, `mjt_root_vel_world`, `mjt_root_vel_local`, `mjt_root_angvel_local`, `mjt_gravity_local` (the direction of gravity seen from the root, `(0, 0, -1)` when level), `mjt_tilt`, `mjt_heading`, `mjt_set_root` and `mjt_set_root_vel`.
- Bodies and contacts: `mjt_body_pos(t, b)`, `mjt_body_quat`, `mjt_body_mat`, `mjt_floor_force(t, b)` for the floor's force on a body in the last tick, and `mjt_touches_floor(t, b)`.
- Random numbers: `mjt_uniform(t)`, `mjt_between(t, lo, hi)` and `mjt_normal(t)`. Every robot has its own sequence, so its numbers do not depend on the order in which the GPU runs the robots.
- Start states: `mjt_use_start_state(t, k)` and `mjt_random_start_state(t)`.
- The app: `mjt_show(t, target, actual)` sets the two arrows the app draws at a robot you follow, and `mjt_mark_good(t)` marks a good step, which the app colors green.
- Vector math: the types `V3`, `Q4` and `M3`, and `mk3`, `q_mul`, `q_rotate_inverse`, `mjt_quat_yaw`, `mjt_quat_rpy`, `mjt_clamp` and `mjt_square`.

### Writing C that runs on the GPU

The Metal compiler and clang both compile your C file, so it has to stay within what both accept:

- Use `real` for numbers and write constants as `MJM_R(0.5)`. `real` is `float` on the GPU and `float` or `double` on the CPU.
- Pointers into a robot's memory are `MJM_DEV real *`.
- No recursion, no memory allocation and no global variables that change. Whatever a robot has to remember goes into `t.ts` and `t.ti`.
- `sqrt`, `exp`, `cos`, `atan2` and the other usual math functions work on both. Metal has no `printf`, so keep debug output inside `#ifndef __METAL_VERSION__`.

### Trying a task before training

`tools/try_task.py` runs one robot of a build on the CPU, from the same C source, and prints every step: the reward, every weighted term and every metric. It catches most mistakes in a task within seconds.

```bash
python tools/try_task.py build/walk --steps 12 --every 4 --random
```

```
task walk: 31 observations (+6 for the critic), 8 actions, one step = 5 ticks, episodes of 500 steps
first observation: [ 0.     0.     0.     0.     0.    -1.     0.261  0.093  0.071 -0.03  -0.039  0.045  0.087 -0.066  0.089  0.     0.
  0.     0.     0.     0.     0.     0.     0.     0.     0.     0.     0.     0.     0.     0.   ]
step    4  reward -0.028  [track_speed +0.003 sideways -0.004 bounce -0.014 turning -0.003 tilt -0.001 torque -0.010 action_rate -0.099 alive +0.100 fall +0.000]  [speed -0.11 speed_error 0.371 tilt 1.31 height 0.273 distance 0 fell 0]
step    8  reward -0.073  [track_speed +0.005 sideways -0.069 bounce -0.001 turning -0.001 tilt -0.018 torque -0.014 action_rate -0.076 alive +0.100 fall +0.000]  [speed -0.0945 speed_error 0.356 tilt 5.52 height 0.269 distance 0 fell 0]
step   12  reward -0.008  [track_speed +0.002 sideways -0.008 bounce -0.010 turning -0.006 tilt -0.049 torque -0.010 action_rate -0.027 alive +0.100 fall +0.000]  [speed -0.132 speed_error 0.393 tilt 8.98 height 0.271 distance 0 fell 0]
```

Without `--random` the actions are zero. With `--policy policy.npz` the robot runs an exported policy, see [Exporting a policy](#exporting-a-policy).

## Training

```bash
scripts/train.sh start build/walk
```

starts the trainer in the background, so the training goes on when you close the terminal. The run is called after the build folder and the time unless you give a name with `--name` right after the build folder. All other options go to the trainer unchanged:

```bash
scripts/train.sh start build/walk --name long-run --iterations 1000 --robots 8192
```

`scripts/train.sh status` lists the runs and shows the newest iteration line of the one that is running. `scripts/train.sh stop` lets the trainer finish its iteration, save `model_latest.bin` and stop. Only one training runs at a time, because two trainings on one GPU slow each other down.

Every iteration prints one line to `runs/<name>/train.log`, and every checkpoint one more:

```
iteration 299/300  reward/step 1.5484  episode return 772.92  length 500  failed 0.000  192779 samples/s
iteration 300/300  reward/step 1.5490  episode return 772.07  length 500  failed 0.000  191863 samples/s
saved model_300.bin
```

`reward/step` is the mean reward over all robot steps of the iteration. `episode return` and `length` are means over the episodes that ended in it, and `failed` is the share of those that ended in a failure. `samples/s` counts robot steps per second, collecting and learning together.

### Settings

The trainer takes its settings from the `training` section of the task file, and the command line overrides them. On the command line they are written with dashes, for example `--learning-rate 0.0005` or `--hidden 512,256,128`.

| Setting | Default | Meaning |
|---|---|---|
| `robots` | 4096 | robots trained in parallel |
| `steps` | 24 | policy steps per robot in one iteration |
| `iterations` | 500 | iterations to run (the walk task sets 300) |
| `minibatches` | 4 | minibatches per epoch |
| `epochs` | 5 | passes over the collected steps per iteration |
| `hidden` | 256,128,64 | hidden layers of the actor and of the critic, at most 7 |
| `learning_rate` | 0.001 | the first learning rate. After that it follows the KL divergence |
| `desired_kl` | 0.01 | the KL divergence the learning rate aims for |
| `entropy` | 0.005 | weight of the entropy bonus |
| `gamma` | 0.99 | discount factor |
| `lambda` | 0.95 | lambda of generalized advantage estimation |
| `clip` | 0.2 | PPO's clip range |
| `value_coef` | 1.0 | weight of the value loss |
| `max_grad_norm` | 1.0 | gradients are scaled down to this norm |
| `initial_std` | 1.0 | the action noise at the start |
| `std_min`, `std_max` | 0.05, 2.0 | the range the action noise is kept in |
| `save_interval` | 50 | iterations between checkpoints |
| `seed` | 1 | the seed of the run |

`build/<task>/mjm_train --help` lists all options.

### A run folder

| File | Contents |
|---|---|
| `train.log` | what the trainer printed |
| `train.jsonl` | every number of every iteration, one JSON object per line |
| `run_config.json` | the settings, the task file and the layout of the observations and actions |
| `model_<N>.bin` | a checkpoint every `save_interval` iterations, and `model_latest.bin` at the end |
| `live/` | the feed for the app, with the poses of the newest 60 iterations |
| `viewer/` | the robot's shapes for the app |

### Continuing and evaluating

To continue a training from a checkpoint, start a new run with it. The iterations are counted on from the checkpoint:

```bash
scripts/train.sh start build/walk --checkpoint runs/<name>/model_latest.bin --iterations 100
```

To evaluate a policy, run it on the unchanged model, without exploration noise and without learning:

```bash
build/walk/mjm_train --data build/walk --checkpoint runs/<name>/model_latest.bin --eval-steps 500
```

Every robot runs `--eval-steps` steps with the policy's mean action, and an episode that ends starts again. The trainer prints one line. Step metrics are means over all robot steps, episode metrics means over the episodes that ended. For the quadruped after the 300 iterations of the walk example:

```
EVAL {"checkpoint": "runs/walk-20261213-103409/model_latest.bin", "iteration": 300, "robots": 4096, "steps": 500, "seconds": 3.97195, "episodes": 4096, "reward_per_step": 1.5672, "episode_return": 783.6002, "episode_length": 500, "failed_share": 0, "metrics": {"speed": 0.2480027, "speed_error": 0.0122265, "tilt": 1.182321, "height": 0.2287364, "distance": 2.46233, "fell": 0}}
```

All 4096 robots walked their full episode of 500 steps without falling, 0.012 m/s from their command on average.

### Exporting a policy

```bash
python tools/export_policy.py runs/<name>/model_latest.bin policy.npz
```

writes everything needed to run the actor in your own code: the observation normalization, the weights and biases of every layer, and the action noise at the end of training. The whole computation is the function `act` in `tools/export_policy.py`:

```python
def act(policy, observation):
    x = (observation - policy["obs_mean"]) * policy["obs_scale"]
    layers = int(policy["layers"])
    for i in range(layers):
        x = x @ policy[f"w{i}"] + policy[f"b{i}"]
        if i < layers - 1:
            x = np.where(x > 0, x, np.expm1(x))  # ELU
    return x
```

A target ending in `.pt` writes an rsl_rl 5.5 checkpoint instead (this needs `torch`), and a `.pt` source brings an rsl_rl checkpoint back into the trainer's format to continue here. To watch an exported policy step by step on the CPU:

```bash
python tools/try_task.py build/walk --policy policy.npz --evaluation
```

### Measuring speed

```bash
python tools/benchmark.py build/walk
```

measures three things one after the other: the engine alone on the GPU for 1024 to 65536 robots, MuJoCo on every CPU core with the same model and states, and the whole training. Stop any training and close the app before you run it, because drawing thousands of robots takes a noticeable share of the GPU.

## Watching in the app

```bash
scripts/app.sh start --open
```

starts a small server on `http://127.0.0.1:8790` and opens the page in your browser. The page shows the newest training that is running, or the newest run when none is. The Run menu at the top picks another run. The server only reads the runs folder, so you can start and stop it at any time, during a training or after it.

The view is three-dimensional. Drag to turn the camera around the robots, drag with the right mouse button to slide it over the floor, and scroll to move closer or further away.

The robots. Every robot in the feed (4096 by default, see `--feed-robots`) stands on its own square of floor. Their colors say how they are doing:

- green for a good step, as the task defines it with `mjt_mark_good`. In the walk task that is within 0.1 m/s of the command and upright.
- red for a robot that failed. It stays red for a second.
- amber for a new episode after a time-out, also for a second.
- blue for the robot you follow.

Click a robot to follow it. A line at the top shows its reward and the lengths of the two arrows the task draws with `mjt_show`, green for the target and blue for the actual value. In the walk task they are the commanded and the actual velocity. Esc stops following, and Space pauses.

The replay. The trainer hands over the poses of an iteration when the iteration is done, all 24 steps at once. The app plays them back at the speed they happened, 20 ms per step in the walk task. It plays the newest 10 iterations one after the other, then starts over with the newest 10, so what you see is at most about 10 iterations old. The bar at the top says which iteration and step you see, and Speed slows the replay down or speeds it up.

The charts. The Status table on the right holds the goals from the task's `status` section, the mean of the newest 5 iterations, and a dot that turns green when a goal is met. Below it, every chart shows one number per iteration as a thin line and its mean over 10 iterations as a thick one:

- Progress: episode return, episode length, samples per second and the action noise.
- Task metrics: every metric of your task, with the status goals as dashed lines.
- Reward terms: every term, weighted, per step.
- Learning: value loss, surrogate loss, KL divergence, learning rate, the share of clipped samples and the entropy.
- Engine: solver iterations per tick, the most contacts in one world, steps with too many contacts, broken robot steps, and the time spent collecting and learning.

The Task button opens a panel with the task's description, its timing and the offsets of every observation and action piece. Settings shows the trainer's settings of the run.

The view shares the GPU with the training. While one of the runs it lists is training, the app draws at most 30 frames per second at one pixel per point, and nothing at all while the replay is paused. With the walk example and the Mac app's window in front, the training ran 1 to 2 percent slower than with the app closed. The page draws nothing while its browser tab is in the background.

### The Mac app

```bash
bash app/native/build_app.sh
```

```bash
open app/native/build/Lapwalker.app
```

The Mac app shows the same page in its own window and starts the server if none answers yet. It remembers where the project folder is, so build it again after you move the folder. Closing the window quits the app and leaves the server running. `scripts/app.sh stop` stops it.

The server needs a Python with `numpy`. `app.sh` uses `PYTHON` when it is set, otherwise `.venv/bin/python` in the project folder, otherwise `python3`. `PORT=8791 scripts/app.sh start` uses another port, and `RUNS=/path/to/runs scripts/app.sh start` shows runs from another folder.

## Verifying physics against MuJoCo

The engine is a port of MuJoCo's forward dynamics, so the question for every new robot is how closely it agrees with MuJoCo. Three checks answer it. Run them on your robot before a long training.

### The engine against MuJoCo

```bash
python tests/check_physics.py build/walk
```

draws 300 random states of the robot, most of them touching the floor, and lets the engine and MuJoCo compute one tick from each. The engine runs as its CPU build in double precision. The test compares every stage and prints the largest difference over all states, relative to the size of the values. For the quadruped:

```
300 random states, double build, multiccd on; largest difference relative to 1 + the largest value:
  kinematics     4.5e-16   ok (limit 1e-12)
  mass matrix    5.7e-17   ok (limit 1e-12)
  smooth forces  1.7e-15   ok (limit 1e-10)
  solver         3.6e-07   ok (limit 1e-06)
                 (MuJoCo at the model's tolerance 1e-06: 8.9e-05 from the minimum)
  integration    8.1e-16   ok (limit 1e-12)
  constraint rows: another count than MuJoCo's in 0 states
contacts against MuJoCo's own:
  floor-cylinder: 38 touching pairs, only MuJoCo 0, only the engine 0; same points 38, other points 0, another number of points 0; deepest point differs by at most 1.3e-16 m; same points: depth 1.3e-16 m, position 3.3e-16 m, normal 0.00e+00 deg
  floor-mesh: 212 touching pairs, only MuJoCo 0, only the engine 0; same points 177, other points 1, another number of points 34; deepest point differs by at most 1.7e-15 m; same points: depth 1.7e-15 m, position 8.9e-16 m, normal 0.00e+00 deg
PASSED
```

Kinematics, the mass matrix and the forces without contacts agree to the last digits of double precision. The constraint solver is checked differently, because the engine stops its Newton iterations by another rule than MuJoCo: when the next Newton step promises less than the tolerance, where MuJoCo stops when an iteration improved the cost by less. Both minimize the same convex function, so the test compares the engine's answer with the exact minimum of the same problem. On the quadruped the engine ends up closer to that minimum than MuJoCo itself does at the model's tolerance.

The contacts are compared with the contacts MuJoCo finds itself. In both examples every touching pair is found by both, and cylinders on the floor get the same points. For meshes on the floor the engine picks at most 3 points by MuJoCo Warp's rule, while MuJoCo picks its own set, so in some pairs the points differ. The deepest point always agrees. The hexapod's feet also touch each other, and those mesh pairs get the same points as in MuJoCo.

`--float` runs the same test with the engine in single precision, as it runs on the GPU. The quadruped's solver then agrees to 2.6e-06 and the integration to 3.4e-07.

### The GPU against the CPU

```bash
python tests/check_gpu.py build/walk
```

runs 512 random states on the GPU and on the CPU build in single precision, tick by tick for 100 ticks. The two round floating point arithmetic slightly differently, so they drift apart slowly. The test passes when every world agrees to 1e-4 after one tick and the median stays below 1e-3 to the end.

```
512 worlds from random states, GPU against CPU float; difference of qpos and qvel relative to 1 + the largest value:
  after    1 ticks: median 7.9e-08, 90 % 4.7e-07, largest 7.4e-06; another number of contacts in 0 worlds
  after   10 ticks: median 1.3e-07, 90 % 4.2e-07, largest 2.9e-06; another number of contacts in 0 worlds
  after  100 ticks: median 1.7e-06, 90 % 7.0e-06, largest 8.8e-01; another number of contacts in 4 worlds
PASSED
```

The median stays near 1e-6. A few of the 512 worlds drift much further apart. In 4 of them a contact started or ended a tick apart on the two, and from such a moment on two simulations follow different paths.

### The trainer's self-test

```bash
build/walk/mjm_train --data build/walk --selftest
```

checks the two halves of the trainer. For the learner it computes PPO's gradients on the GPU and compares them with a reference on the CPU, which is itself checked against finite differences of its loss. For the robots it runs the task kernel on the GPU and the same source on the CPU and compares observations and step records. It ends with `SELFTEST passed` for both examples.

## Limits

- The engine supports only the model class described in [Bringing your own robot](#bringing-your-own-robot). The floor is flat, the root is free, and every joint below it is a hinge.
- Contacts differ from MuJoCo in two places: meshes on the floor get at most 3 points by MuJoCo Warp's rule, and a pair of shapes that includes a cylinder and is not the floor gets one point. The solver stops by its own rule. Everything else is checked to agree.
- The GPU computes in single precision.
- The observations are what your C code computes from the simulation. There are no cameras or rendered sensors.
- One training at a time on one Mac. Several GPUs or several Macs are not supported.
- An exported policy comes with the computation to run it, but there is no code for running it on a real robot.
- Everything was developed and tested on one Mac, an M4 Max with macOS 26.7.3. Other Apple silicon chips and macOS 14 and 15 should work but have not been tried.
- Two trainings of the walk task with the same seed and settings gave the same numbers in all 40 iterations that were compared. Whether another Mac gives the same numbers has not been checked.

## Troubleshooting

The build stops because `metal` is missing. Recent versions of Xcode install the Metal compiler as a separate component. Install it in Xcode under Settings, Components, or with `xcodebuild -downloadComponent MetalToolchain`.

The build lists problems with the model. Each line names the element and what to change. See [Bringing your own robot](#bringing-your-own-robot).

`app.sh: the app needs a Python with numpy`. Create the virtual environment from the [Quick start](#quick-start) in the project folder, or set `PYTHON` to a Python that has `numpy`.

The app's port is taken. Start it on another one with `PORT=8791 scripts/app.sh start`.

`train.sh` refuses to start because another run is training. Only one training runs at a time. Stop the other one with `scripts/train.sh stop`.

Robots disappear for a moment in the app. Their world was lost, counted as broken and reset. The Engine chart "Broken robot steps" shows how often it happens. A few of them do no harm, because the robot starts a new episode. The examples have none. Many of them usually mean that the gains or torque limits are too large for the model's time step.

The chart "Steps with too many contacts" is not zero. Raise `max_contacts` in the task file and build again.

## Credits

Lapwalker builds on the work of others.

- [MuJoCo](https://github.com/google-deepmind/mujoco) by DeepMind. The engine follows the sources of MuJoCo 3.12.0, and the tests compare it with MuJoCo itself.
- [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) by the Newton Developers, for the rule that picks the contact points of a mesh on a plane.
- [rsl_rl](https://github.com/leggedrobotics/rsl_rl) by ETH Zurich and NVIDIA. The trainer computes PPO as rsl_rl 5.5.1 does and reads and writes its checkpoints.
- [three.js](https://threejs.org) draws the app's 3D view.
- [lowbias32](https://github.com/skeeto/hash-prospector) by Chris Wellons hashes the random numbers.

## License

Apache License 2.0, see [LICENSE](LICENSE). [NOTICE](NOTICE) lists the work this project derives from and the licenses that come with it.
