# DQN training (`deepo.py`) — developer notes

`deepo.py` trains a Deep Q-Network (Stable-Baselines3) on MeteoGym. It is the neural
counterpart of the tabular agent (`q_learning_agent.py` + `train_qlearning.py`) and uses the
same simulator setup, custom reward, state discretizer and per-episode seeds, so results are
comparable.

## 1. Setup

Everything runs in the pyenv virtualenv `ApR-deepo` (Python 3.13). One-time install:

```bash
PY=~/.pyenv/versions/ApR-deepo/bin/python
$PY -m pip install --index-url https://download.pytorch.org/whl/cpu torch   # CPU-only build
$PY -m pip install stable-baselines3
$PY -m pip install -e '/path/to/APR_proyecto1/src[plot]'                   # meteogym + matplotlib
$PY -c "import torch, stable_baselines3, meteogym; print('ok')"
```

Run from `src/` (the script imports `state_discretizer`, `reward_function` and
`train_qlearning` from there):

```bash
cd src
~/.pyenv/versions/ApR-deepo/bin/python deepo.py -kseed 1 --n-envs 6
# or: pyenv activate ApR-deepo && python deepo.py -kseed 1 --n-envs 6
```

## 2. Where the training time goes

Measured on the default config (2 satellites, 100 users, 540 steps per episode):

| Part | Cost | Share |
|---|---|---|
| MeteoGym simulator (`env.step`) | ~24 ms/step → **~13 s/episode** | ~93 % |
| DQN gradient step (64×64 MLP, batch 64) | ~0.8 ms → ~0.1 s/episode | ~1 % |

So the **simulator is the bottleneck, not the neural network**. Giving PyTorch more threads
does not help (1 thread: 0.77 ms per gradient step, 6 threads: 0.81 ms). What does help is
running several simulators at once in separate processes (`--n-envs`, using SB3's
`SubprocVecEnv`). The network then learns from all of them.

## 3. Finding the best `--n-envs` for your CPU

### 3.1 Look at your CPU

```bash
nproc                                   # logical CPUs (threads)
LC_ALL=C lscpu | grep -E "Model name|Core\(s\) per socket|Thread\(s\) per core|Socket"
free -h                                 # available RAM
```

Physical cores = `Core(s) per socket × Socket(s)`. With hyper-threading (2 threads per core)
the extra logical CPUs give only a small boost for this kind of work.

### 3.2 Benchmark

Each value of `n` runs 2 episodes per environment into a throwaway folder and reports
throughput. Run it with the machine otherwise idle (and plugged in, on a laptop):

```bash
cd src
for n in 1 2 4 6 8 12; do
  t=$(python deepo.py --episodes $((2*n)) --n-envs $n -kseed $((900+n)) \
        --output-dir /tmp/dqn_bench | awk '/Duración total/ {print $4}')
  awk -v n=$n -v t=$t 'BEGIN {printf "n_envs=%2d  %6.1f s  %5.2f episodes/min\n", n, t, 2*n*60/t}'
done
rm -rf /tmp/dqn_bench
```

Adjust the list of `n` to your CPU (don't go above `nproc`).

### 3.3 Choosing

- Pick the **smallest `n` after which episodes/min stops growing much**. That is usually
  around the number of physical cores, and often one less so the main process (network
  training) and the OS keep a core.
- Short benchmark runs include a few seconds of start-up per run, so they slightly
  underestimate the speed of large `n`. Compare the trend, not the exact numbers.
- **RAM**: each worker process uses roughly 230 MB (it imports PyTorch and the simulator).
  Check `n × 230 MB` against `free -h`.
- **Laptops**: with all cores busy for hours the CPU may throttle. If episodes/min drops
  during a long run, use a smaller `n`.

Reference measurements on an Intel i5-11400H (6 cores / 12 threads):

| `--n-envs` | episodes/min | 500 episodes |
|---|---|---|
| 1 | 4.4 | ~1 h 55 min |
| 4 | 14.8 | ~34 min |
| 8 | 16.6 | ~30 min |
| 12 | 19.0 | ~26 min |

### 3.4 What changes with `n > 1`

- Episodes run in **batches of `n`** that all start and end at the same time, sharing the
  same network weights and epsilon. Results are therefore **not bit-identical** to `n = 1`,
  but each episode still gets the same seed set (`base_seed … base_seed + episodes − 1`).
- The learning ratio is kept: one gradient step per 4 collected transitions
  (`gradient_steps = n`), and the target network update is rescaled by SB3 automatically.
- If `--episodes` is not a multiple of `--n-envs`, it is rounded up and a notice is printed.

§4 explains how this works in detail.

## 4. How parallel simulation works

### 4.1 Processes

With `--n-envs 4` training uses 1 main process and 4 worker processes:

```
┌────────────────────────── MAIN PROCESS ──────────────────────────┐
│  DQN network (online + target)                                   │
│  ONE replay buffer, shared by all envs (100 000 transitions)     │
│  gradient steps, epsilon, logging callback, checkpoints          │
└──────┬───────────────┬───────────────┬───────────────┬───────────┘
   pipe│           pipe│           pipe│           pipe│
┌──────▼──────┐ ┌──────▼──────┐ ┌──────▼──────┐ ┌──────▼──────┐
│  worker 0   │ │  worker 1   │ │  worker 2   │ │  worker 3   │
│  MeteoGym   │ │  MeteoGym   │ │  MeteoGym   │ │  MeteoGym   │
│ + wrappers  │ │ + wrappers  │ │ + wrappers  │ │ + wrappers  │
└─────────────┘ └─────────────┘ └─────────────┘ └─────────────┘
```

Each worker builds its own simulator by calling the `make_env(...)` factory passed to SB3's
`SubprocVecEnv` (see `make_vec_env` in `deepo.py`). The wrappers are the same as with one env:
one-hot observation, custom reward, episode statistics. **Workers only simulate; they have
no neural network.** The network exists only in the main process.

### 4.2 The loop: decide → simulate → store → learn

One iteration is a *vector step*:

1. **Decide** (main): the N current observations are stacked into an `(N, 24)` array, and
   one forward pass of the network gives an `(N, 4)` table of Q-values (one row per env, one
   column per action 00/01/10/11). Each env gets the best action of its row, or a random
   one when exploring (§4.4).
2. **Simulate** (workers, in parallel): `step_async` sends action *i* to worker *i* through
   its pipe, and every worker runs `env.step(action)` at the same time. This is the ~24 ms of
   physics per step, and **this is where the speedup comes from**: N simulation steps in about
   the wall time of one. `step_wait` then waits for all N replies, so the slowest worker sets
   the pace. A worker whose episode ended resets itself with its next seed.
3. **Store** (main): the N transitions `(obs, action, reward, next_obs, done)` are added to
   the replay buffer. Nothing is learned at this point.
4. **Learn** (main, every 4 vector steps = 4N new transitions): N gradient steps. Each one
   draws a **random minibatch of 64 transitions from the whole buffer** (old and new, from any
   env and any past episode), computes the Bellman target `r + γ·max Q_target(s′)`, and updates
   the network. No learning happens until the buffer holds 1000 transitions
   (`learning_starts`).

```
vector step t   : N obs ─► network ─► N actions ─► N workers ─► N transitions ─► buffer
vector step t+1 : ...                                                           ─► buffer
vector step t+2 : ...                                                           ─► buffer
vector step t+3 : ...                                                           ─► buffer
                  └─► N × [ random 64 from the whole buffer ─► gradient step ]
```

So the network does **not** learn from "the N envs right now". It learns from a random mix of
past experience (*experience replay*), which breaks the correlation between consecutive
steps and keeps DQN stable. Parallel envs just fill the same buffer faster. The network also
updates *during* an episode batch, not after it.

Compare with the tabular agent: `QLearningAgent.update` changes `Q(s,a)` right away with the
transition it just saw, and never reuses it. DQN reuses each transition many times.

### 4.3 Episodes and seeds

All episodes have exactly 540 steps, so the N workers finish their episodes on the same
vector step (lock-step). Worker *i* uses seed `base_seed + start + i + N·j` for its *j*-th
episode, where `start` is the number of episodes already done (non-zero after `--resume`).
With N = 4 and `base_seed = 11000`:

```
            batch 0     batch 1     batch 2
worker 0:   11000       11004       11008
worker 1:   11001       11005       11009
worker 2:   11002       11006       11010
worker 3:   11003       11007       11011
```

These are the same seeds a 1-env run (and the tabular training) uses, played N at a time.

### 4.4 Differences from a 1-env run

- **Concurrent episodes.** With 1 env, episode 2 is played by a network that has already
  learned from all of episode 1. With N envs, episodes 1…N are played side by side by the same
  evolving network. Results are therefore not bit-identical, though statistically equivalent.
- **More varied replay data.** The buffer receives transitions from N different episodes at
  once, so minibatches mix more scenarios. This is generally good for DQN.
- **Shared epsilon.** Epsilon depends on the total timesteps, so all envs share the same value.
  SB3's `DQN.predict` also flips **one** explore/exploit coin per vector step for all envs:
  with probability ε all N envs take random actions, otherwise all N act greedily. Each env
  still explores with probability ε, but the envs explore together.
- **Target network.** SB3 divides `target_update_interval` by N internally, so the target
  network is still refreshed every 1000 transitions.

### 4.5 Why the speedup is not N×

Measured (§3.3): 3.4× with 4 envs, 3.8× with 8, 4.3× with 12. The reasons:

- **Sequential work in the main process.** The forward pass, the buffer insert and the gradient
  steps run in one process while the workers wait.
- **Waiting for the slowest worker.** Every vector step waits for all N replies.
- **Communication.** Observations and `info` dicts are pickled and sent through pipes every
  step.
- **Hardware.** Beyond the number of physical cores, hyper-threads share a core's execution
  units, and the CPU's turbo clock drops when every core is busy.

### 4.6 Ctrl+C with workers

Ctrl+C sends SIGINT to the whole process group. Workers ignore it (`ignore_sigint=True` in
`make_env`), so only the main process gets `KeyboardInterrupt`. It then closes the workers
cleanly through their pipes, with no flood of tracebacks, and prints how to resume (§5).

## 5. Pausing and resuming (multi-session training)

Every `--checkpoint-every` episodes (default 10) the script writes a resumable checkpoint
to `<run_dir>/checkpoint/`:

| File | Content |
|---|---|
| `model.zip` | network weights, optimizer, step counter, exploration schedule |
| `replay_buffer.pkl` | the replay buffer (~20 MB with the default 100 000 size) |
| `historial_episodios.csv` | per-episode history up to the checkpoint |
| `state.json` | episodes done, timesteps, elapsed time, and the full run config |

The checkpoint is written to `checkpoint_tmp/` first and then renamed, so pressing Ctrl+C
while it is being saved never corrupts the previous one.

**To pause**, press **Ctrl+C** at any time. All processes stop and the script prints the
command to continue:

```
[Interrumpido] Último checkpoint: episodio 120/500.
[Interrumpido] Para continuar: python deepo.py --resume resultados_entrega2/dqn_discrete_lr0.001_g0.95_k1
```

**To continue** (same day or a week later):

```bash
python deepo.py --resume resultados_entrega2/dqn_discrete_lr0.001_g0.95_k1
python deepo.py --resume resultados_entrega2/dqn_discrete_lr0.001_g0.95_k1 --n-envs 4   # other machine/load
```

- All hyperparameters come from the checkpoint. Command-line hyperparameters are ignored,
  except `--n-envs` and `--torch-threads` (if omitted, the saved values are used). The
  replay buffer is reshaped automatically if `--n-envs` changes.
- Epsilon, the step counter, episode numbering, environment seeds and total elapsed time
  continue where they stopped.
- **What is lost:** the episodes played since the last checkpoint (at most
  `--checkpoint-every`, rounded up to a batch of `n` episodes). They are replayed with the
  same seeds.
- A resume line is appended to `hiperparametros.txt`. Resuming a finished run just prints
  that it is finished.
- Starting a new run whose folder already exists fails with a hint to use `--resume`.

## 6. Episode length (`--duration-s`)

The number of decisions per episode is fixed at **540 steps** (`STEPS_PER_EPISODE`). A
longer simulated episode uses a larger step: `step_s = duration_s / 540`.

| `--duration-s` | `step_s` |
|---|---|
| 5400 (default) | 10 s |
| 10800 | 20 s |
| 16200 | 30 s |

Wall-clock time per episode stays about the same. Things to keep in mind:

- Each action now holds for longer simulated time (coarser control).
- Task deadlines are 60–180 s and the urgency threshold of the state is 30 s. With
  `step_s` above ~30 s (duration above ~16 200 s), tasks can arrive and expire inside a single
  step, and the "urgency" state feature loses meaning. Above ~60 s many tasks do.
- Evaluate a model with the **same `step_s`** it was trained with.
- Non-default durations add `_T<duration>` to the run folder name.

## 7. Argument reference

| Flag | Default | Meaning |
|---|---|---|
| `-kseed` | 1 | Seed factor. Agent seed `42 + k`, env seeds start at `10000 + 1000·k`. Use different values for independent replicas. |
| `--obs` | `discrete` | Network input. `discrete` = one-hot of the tabular agent's discretized state (12 values per satellite). `continuous` is not implemented yet (TODO). |
| `--episodes` | 500 | Episodes to train (rounded up to a multiple of `--n-envs`). |
| `--lr` | 1e-3 | Adam learning rate. |
| `--gamma` | 0.95 | Discount factor (same as the tabular agent). |
| `--buffer-size` | 100 000 | Replay buffer capacity in transitions (~185 episodes). |
| `--batch-size` | 64 | Transitions per gradient step. |
| `--exploration-fraction` | 0.5 | Fraction of the training during which epsilon decays **linearly** from 1.0 to 0.05. Unlike the tabular agent's multiplicative per-episode decay. |
| `--target-update` | 1000 | Copy the online network to the target network every N transitions. |
| `--duration-s` | 5400 | Simulated seconds per episode (see §6). |
| `--checkpoint-every` | 10 | Episodes between resumable checkpoints (see §5). |
| `--output-dir` | `resultados_entrega2` | Base folder for run folders. |
| `--n-envs` | 1 | Parallel simulators (see §3). |
| `--torch-threads` | 1 | PyTorch CPU threads. Leave at 1 (see §2). |
| `--resume RUN_DIR` | – | Continue the run saved in `RUN_DIR` (see §5). |

Fixed values (constants at the top of `deepo.py` / in `agent_params_from`):

| Setting | Value |
|---|---|
| Satellites / users | `(1034, 736)` / 100 |
| Reward weights | alpha 1.0, beta 1.0, gamma 2.0, delta 0.05, epsilon 0.02 (`reward_function.py`) |
| State thresholds | congestion 2.5, urgency 30 s (`state_discretizer.py`) |
| Network | MLP `[64, 64]`, output = 2^satellites = 4 Q-values |
| `learning_starts` | 1000 transitions before the first update |
| `train_freq` / `gradient_steps` | 4 / `n_envs` (1 gradient step per 4 transitions) |
| Epsilon | 1.0 → 0.05 |
| Checkpoint models | `dqn_model_ep{N}.zip` every 50 episodes |

## 8. Outputs

`<output-dir>/dqn_<obs>_lr<lr>_g<gamma>_k<k>[_T<duration>]/`:

| File | Content |
|---|---|
| `hiperparametros.txt` | full configuration, plus one line per resume |
| `historial_episodios.csv` | per episode: native/custom reward, completed/failed tasks, epsilon |
| `curva_entrenamiento.png` | custom and native reward curves (moving average) |
| `dqn_model_ep{N}.zip` | model every 50 episodes (for learning-curve evaluation) |
| `dqn_model.zip` | final model |
| `checkpoint/` | latest resumable state (§5) |

Load a trained model for evaluation. Same interface as `QLearningAgent`, so it can replace
it in `agent_evaluator.py`:

```python
from deepo import DeepQAgent
from state_discretizer import discretize_observation

agent = DeepQAgent(num_satellites=2)
agent.load("resultados_entrega2/dqn_discrete_lr0.001_g0.95_k1/dqn_model.zip")
state = discretize_observation(obs, 2.5, 30.0)
action = agent.select_action(state, training=False)   # e.g. array([1, 0]) for env.step()
```
