# deepo.py
"""
Agente Deep Q-Learning (DQN) para MeteoGym usando Stable-Baselines3.

Contraparte "profunda" del agente tabular de `q_learning_agent.py`: la tabla Q se
reemplaza por una red neuronal (MLP) que aproxima Q(s, a), con replay buffer y red
objetivo (target network) gestionados por Stable-Baselines3.

Ejecutar dentro del entorno virtual de pyenv `ApR-deepo` (ver readme-dev.md):

    cd src
    ~/.pyenv/versions/ApR-deepo/bin/python deepo.py -kseed 1 --n-envs 8
    # Ctrl+C para pausar; para continuar otro día:
    ~/.pyenv/versions/ApR-deepo/bin/python deepo.py --resume resultados_entrega2/<run>
"""
from __future__ import annotations

import argparse
import csv
import functools
import json
import math
import shutil
import signal
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import DQN
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv

import meteogym  # noqa: F401  (registra "MeteoGym-v0")
from meteogym import SimulationConfig
from reward_function import compute_custom_reward
from state_discretizer import discretize_observation
from train_qlearning import plot_learning_curve

# Cardinalidad de cada variable discreta por satélite (ver state_discretizer.py):
# energía (0-3), solar (0-1), congestión (0-2), urgencia (0-2)
STATE_SIZES = (4, 2, 3, 3)
ONE_HOT_DIM_PER_SAT = sum(STATE_SIZES)  # 12
OBS_MODES = ("discrete", "continuous")

# Pasos de decisión por episodio: fijo. step_s = duration_s / STEPS_PER_EPISODE.
STEPS_PER_EPISODE = 540
DEFAULT_DURATION_S = 5400.0
MILESTONE_EVERY = 50  # modelos dqn_model_ep{N}.zip para curvas de evaluación

SATELLITE_IDS = (1034, 736)
NUM_USERS = 100
CONGESTION_THRESHOLD = 2.5
URGENCY_THRESHOLD_S = 30.0
REWARD_WEIGHTS = {"alpha": 1.0, "beta": 1.0, "gamma": 2.0, "delta": 0.05, "epsilon": 0.02}


def _continuous_not_implemented() -> None:
    # TODO: implementar observación continua (SoC, sunlit, charging, n° tareas,
    #       deadline mínimo normalizado, MB restantes, contact_count, fracción de tiempo).
    print("not implemented")
    sys.exit(1)


def encode_state(state: tuple) -> np.ndarray:
    """Convierte el estado discretizado ((e, c, cong, urg), ...) en un vector one-hot."""
    vec = np.zeros(len(state) * ONE_HOT_DIM_PER_SAT, dtype=np.float32)
    offset = 0
    for sat_state in state:
        for value, size in zip(sat_state, STATE_SIZES):
            vec[offset + int(value)] = 1.0
            offset += size
    return vec


def idx_to_action_array(action_idx: int, num_satellites: int) -> np.ndarray:
    """Índice discreto (ej. 3) -> vector binario (ej. [1, 1]). Mismo orden de bits que el tabular."""
    return np.array([(int(action_idx) >> s) & 1 for s in range(num_satellites)], dtype=np.int8)


# =====================================================================
# 1. WRAPPERS DEL ENTORNO
# =====================================================================
class DiscreteActionWrapper(gym.ActionWrapper):
    """DQN requiere acciones Discrete: Discrete(2^S) -> MultiBinary(S)."""

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        self.num_satellites = int(env.action_space.n)
        self.action_space = spaces.Discrete(2 ** self.num_satellites)

    def action(self, action) -> np.ndarray:
        return idx_to_action_array(int(action), self.num_satellites)


class MeteoObsRewardWrapper(gym.Wrapper):
    """
    - Traduce la observación Dict de MeteoGym a un vector plano para la MLP.
    - Reemplaza la recompensa nativa por la recompensa custom (shaping).
    - Semilla de cada reset: base_seed + start_episode + seed_offset + seed_stride * n_local.
      Con N entornos paralelos (offset=i, stride=N) se cubren exactamente las semillas
      base_seed ... base_seed + episodios - 1, igual que el entrenamiento tabular.
    - Al terminar un episodio deja sus estadísticas en info["episode_stats"].
    """

    def __init__(
        self,
        env: gym.Env,
        reward_weights: dict[str, float],
        obs_mode: str = "discrete",
        congestion_threshold: float = CONGESTION_THRESHOLD,
        urgency_threshold_s: float = URGENCY_THRESHOLD_S,
        base_seed: int | None = None,
        start_episode: int = 0,
        seed_offset: int = 0,
        seed_stride: int = 1,
    ) -> None:
        super().__init__(env)
        if obs_mode == "continuous":
            _continuous_not_implemented()
        if obs_mode not in OBS_MODES:
            raise ValueError(f"obs_mode debe ser uno de {OBS_MODES}")

        self.obs_mode = obs_mode
        self.reward_weights = reward_weights
        self.congestion_threshold = congestion_threshold
        self.urgency_threshold_s = urgency_threshold_s
        self.base_seed = base_seed
        self.start_episode = start_episode
        self.seed_offset = seed_offset
        self.seed_stride = seed_stride
        self.episode_count = 0
        self._ep_custom_reward = 0.0

        num_sats = env.unwrapped.num_satellites
        self.observation_space = spaces.Box(
            0.0, 1.0, shape=(num_sats * ONE_HOT_DIM_PER_SAT,), dtype=np.float32
        )

    def _encode(self, obs: dict) -> np.ndarray:
        state = discretize_observation(obs, self.congestion_threshold, self.urgency_threshold_s)
        return encode_state(state)

    def reset(self, *, seed=None, options=None):
        # SB3 inyecta su propia semilla en el primer reset; si hay base_seed la
        # ignoramos para seguir la secuencia de semillas por episodio.
        if self.base_seed is not None:
            seed = (self.base_seed + self.start_episode + self.seed_offset
                    + self.seed_stride * self.episode_count)
        self.episode_count += 1
        self._ep_custom_reward = 0.0
        obs, info = self.env.reset(seed=seed, options=options)
        return self._encode(obs), info

    def step(self, action):
        obs, _native_reward, terminated, truncated, info = self.env.step(action)
        custom_reward, _ = compute_custom_reward(obs, info, **self.reward_weights)
        self._ep_custom_reward += custom_reward

        if terminated or truncated:
            info["episode_stats"] = {
                "native_total_reward": float(info["total_reward"]),
                "custom_total_reward": self._ep_custom_reward,
                "completed_tasks": int(info["completed_tasks"]),
                "failed_tasks": int(info["failed_tasks"]),
            }
        return self._encode(obs), custom_reward, terminated, truncated, info


def make_env(
    config: SimulationConfig,
    reward_weights: dict[str, float],
    obs_mode: str = "discrete",
    congestion_threshold: float = CONGESTION_THRESHOLD,
    urgency_threshold_s: float = URGENCY_THRESHOLD_S,
    base_seed: int | None = None,
    start_episode: int = 0,
    seed_offset: int = 0,
    seed_stride: int = 1,
    ignore_sigint: bool = False,
) -> gym.Env:
    if ignore_sigint:
        # Procesos worker: solo el proceso principal atiende Ctrl+C y los cierra limpiamente.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    env = gym.make("MeteoGym-v0", config=config)
    env = DiscreteActionWrapper(env)
    return MeteoObsRewardWrapper(
        env, reward_weights, obs_mode, congestion_threshold, urgency_threshold_s,
        base_seed, start_episode, seed_offset, seed_stride,
    )


def make_vec_env(n_envs: int, start_episode: int = 0, **env_kwargs) -> VecEnv:
    """n_envs=1 -> DummyVecEnv (mismo proceso); n_envs>1 -> SubprocVecEnv (un proceso por simulador)."""
    if n_envs == 1:
        return DummyVecEnv([functools.partial(make_env, start_episode=start_episode, **env_kwargs)])
    factories = [
        functools.partial(make_env, start_episode=start_episode, seed_offset=i,
                          seed_stride=n_envs, ignore_sigint=True, **env_kwargs)
        for i in range(n_envs)
    ]
    return SubprocVecEnv(factories)


# =====================================================================
# 2. AGENTE DEEP Q-LEARNING
# =====================================================================
class DeepQAgent:
    """
    Agente DQN (Off-Policy) sobre Stable-Baselines3 con la misma interfaz que
    QLearningAgent: select_action(state, training) / save / load / epsilon.

    `state` es la tupla discretizada de `discretize_observation`, por lo que el agente
    es intercambiable con el tabular en `agent_evaluator.py`.

    Nota: en SB3 epsilon decae LINEALMENTE desde `exploration_initial_eps` hasta
    `exploration_final_eps` durante `exploration_fraction` del total de timesteps
    (no multiplicativamente por episodio como en el agente tabular).
    """

    def __init__(
        self,
        num_satellites: int,
        env: gym.Env | VecEnv | None = None,
        obs_mode: str = "discrete",
        learning_rate: float = 1e-3,
        gamma: float = 0.95,
        buffer_size: int = 100_000,
        batch_size: int = 64,
        learning_starts: int = 1_000,
        train_freq: int = 4,
        gradient_steps: int = 1,
        target_update_interval: int = 1_000,
        exploration_initial_eps: float = 1.0,
        exploration_final_eps: float = 0.05,
        exploration_fraction: float = 0.5,
        net_arch: tuple[int, ...] = (64, 64),
        seed: int | None = None,
        device: str = "cpu",
        verbose: int = 0,
    ) -> None:
        if obs_mode == "continuous":
            _continuous_not_implemented()
        self.num_satellites = num_satellites
        self.num_actions = 2 ** num_satellites
        self.obs_mode = obs_mode
        self.device = device
        self.model: DQN | None = None

        # Sin entorno el agente solo sirve para cargar un modelo (evaluación / reanudación).
        if env is not None:
            self.model = DQN(
                "MlpPolicy",
                env,
                learning_rate=learning_rate,
                gamma=gamma,
                buffer_size=buffer_size,
                batch_size=batch_size,
                learning_starts=learning_starts,
                train_freq=train_freq,
                gradient_steps=gradient_steps,
                target_update_interval=target_update_interval,
                exploration_initial_eps=exploration_initial_eps,
                exploration_final_eps=exploration_final_eps,
                exploration_fraction=exploration_fraction,
                policy_kwargs={"net_arch": list(net_arch)},
                seed=seed,
                device=device,
                verbose=verbose,
            )

    @property
    def epsilon(self) -> float:
        return float(self.model.exploration_rate) if self.model is not None else 0.0

    def select_action(self, state: tuple, training: bool = False) -> np.ndarray:
        """Greedy (training=False) o epsilon-greedy (training=True). Retorna vector binario."""
        obs = encode_state(state)
        action_idx, _ = self.model.predict(obs, deterministic=not training)
        return idx_to_action_array(int(action_idx), self.num_satellites)

    def learn(self, total_timesteps: int, callback: BaseCallback | None = None,
              reset_num_timesteps: bool = True) -> None:
        self.model.learn(total_timesteps=total_timesteps, callback=callback,
                         reset_num_timesteps=reset_num_timesteps)

    def save(self, filepath: Path | str) -> None:
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        self.model.save(filepath)

    def load(self, filepath: Path | str, env: VecEnv | None = None) -> None:
        """Carga un modelo. Con `env` queda listo para seguir entrenando."""
        self.model = DQN.load(Path(filepath), env=env, device=self.device)


def resize_replay_buffer(old: ReplayBuffer, n_envs: int) -> ReplayBuffer:
    """
    El replay buffer de SB3 guarda transiciones con forma (filas, n_envs, ...). Si se
    reanuda con otro --n-envs, se reacomodan las transiciones (de la más antigua a la
    más reciente) a la nueva forma, conservando las más recientes si no caben.
    """
    total_capacity = old.buffer_size * old.n_envs
    new = ReplayBuffer(
        total_capacity, old.observation_space, old.action_space, device=old.device,
        n_envs=n_envs, optimize_memory_usage=False,
        handle_timeout_termination=old.handle_timeout_termination,
    )
    rows = old.buffer_size if old.full else old.pos
    order = (np.arange(rows) + (old.pos if old.full else 0)) % old.buffer_size
    n_transitions = rows * old.n_envs
    new_rows = min(n_transitions // n_envs, new.buffer_size)
    keep = new_rows * n_envs

    fields = ["observations", "next_observations", "actions", "rewards", "dones", "timeouts"]
    for name in fields:
        arr = getattr(old, name)[order]
        flat = arr.reshape(n_transitions, *arr.shape[2:])[n_transitions - keep:]
        getattr(new, name)[:new_rows] = flat.reshape(new_rows, n_envs, *arr.shape[2:])
    new.pos = new_rows % new.buffer_size
    new.full = new_rows == new.buffer_size
    return new


# =====================================================================
# 3. REGISTRO DE EPISODIOS Y CHECKPOINTS
# =====================================================================
def write_history_csv(output_dir: Path, episodes_summary: list[dict]) -> None:
    if not episodes_summary:
        return
    with (output_dir / "historial_episodios.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(episodes_summary[0].keys()))
        writer.writeheader()
        writer.writerows(episodes_summary)


def read_history_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    int_cols = {"completed_tasks", "failed_tasks", "episode"}
    with path.open(newline="", encoding="utf-8") as f:
        return [
            {k: int(v) if k in int_cols else float(v) for k, v in row.items()}
            for row in csv.DictReader(f)
        ]


def find_checkpoint(run_dir: Path) -> Path | None:
    """Último checkpoint válido (checkpoint_old cubre un corte justo durante el renombrado)."""
    for name in ("checkpoint", "checkpoint_old"):
        if (run_dir / name / "state.json").exists():
            return run_dir / name
    return None


def save_checkpoint(run_dir: Path, agent: DeepQAgent, episodes_summary: list[dict],
                    cfg: dict, elapsed_s: float, finished: bool) -> None:
    """Guarda el checkpoint rodante de forma atómica (tmp + renombrado)."""
    tmp, final, old = run_dir / "checkpoint_tmp", run_dir / "checkpoint", run_dir / "checkpoint_old"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    agent.model.save(tmp / "model.zip")
    agent.model.save_replay_buffer(tmp / "replay_buffer.pkl")
    write_history_csv(tmp, episodes_summary)
    state = {
        "episodes_done": len(episodes_summary),
        "num_timesteps": int(agent.model.num_timesteps),
        "elapsed_s": elapsed_s,
        "finished": finished,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "config": cfg,
    }
    (tmp / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    if final.exists():
        shutil.rmtree(old, ignore_errors=True)
        final.rename(old)
    tmp.rename(final)
    shutil.rmtree(old, ignore_errors=True)


class EpisodeLoggerCallback(BaseCallback):
    """
    Registra estadísticas por episodio, imprime progreso, guarda checkpoints y
    detiene el entrenamiento al llegar al número de episodios objetivo.
    """

    def __init__(
        self,
        agent: DeepQAgent,
        run_dir: Path,
        cfg: dict,
        episodes_summary: list[dict] | None = None,
        elapsed_before_s: float = 0.0,
        print_every: int = 10,
    ) -> None:
        super().__init__()
        self.agent = agent
        self.run_dir = run_dir
        self.cfg = cfg
        self.num_episodes = cfg["episodes"]
        self.checkpoint_every = cfg["checkpoint_every"]
        self.print_every = print_every
        self.episodes_summary: list[dict] = list(episodes_summary or [])
        self.elapsed_before_s = elapsed_before_s
        self.session_start_episode = len(self.episodes_summary)
        self.last_checkpoint_episode = len(self.episodes_summary)
        self.session_start = time.perf_counter()
        self.batch_start = self.session_start

    @property
    def elapsed_s(self) -> float:
        return self.elapsed_before_s + (time.perf_counter() - self.session_start)

    @property
    def done(self) -> bool:
        return len(self.episodes_summary) >= self.num_episodes

    def _on_step(self) -> bool:
        finished_any = False
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if not done or "episode_stats" not in info or self.done:
                continue
            finished_any = True
            ep = len(self.episodes_summary) + 1
            stats = {**info["episode_stats"], "final_epsilon": self.agent.epsilon, "episode": ep}
            self.episodes_summary.append(stats)
            self._report(ep, stats)
            if ep % MILESTONE_EVERY == 0:
                self.agent.save(self.run_dir / f"dqn_model_ep{ep}.zip")
                write_history_csv(self.run_dir, self.episodes_summary)
                plot_learning_curve(self.episodes_summary, self.run_dir)

        if not finished_any:
            return True
        self.batch_start = time.perf_counter()
        if self.done:
            return False  # el checkpoint final lo guarda train()
        if len(self.episodes_summary) - self.last_checkpoint_episode >= self.checkpoint_every:
            save_checkpoint(self.run_dir, self.agent, self.episodes_summary, self.cfg,
                            self.elapsed_s, finished=False)
            self.last_checkpoint_episode = len(self.episodes_summary)
        return True

    def _report(self, ep: int, stats: dict) -> None:
        if not (ep % self.print_every == 0 or ep == 1 or ep == self.num_episodes):
            return
        now = time.perf_counter()
        session_elapsed = now - self.session_start
        session_eps = ep - self.session_start_episode
        remaining = session_elapsed / max(session_eps, 1) * (self.num_episodes - ep)
        eta = datetime.now() + timedelta(seconds=remaining)
        print(f"[Progreso] Ep {ep:03d}/{self.num_episodes} ({ep / self.num_episodes * 100:5.1f}%) | "
              f"R_Custom: {stats['custom_total_reward']:7.1f} | "
              f"R_Nativa: {stats['native_total_reward']:7.1f} | "
              f"Éxitos: {stats['completed_tasks']:3d} | "
              f"Epsilon: {stats['final_epsilon']:.3f} | "
              f"Tiempo: {self.elapsed_s:.1f}s | "
              f"ETA: {eta.strftime('%H:%M:%S')} | "
              f"Lote actual: {now - self.batch_start:.1f}s", flush=True)


# =====================================================================
# 4. CONFIGURACIÓN DEL RUN
# =====================================================================
def sim_config_from(cfg: dict) -> SimulationConfig:
    return SimulationConfig(
        satellite_ids=SATELLITE_IDS,
        num_users=NUM_USERS,
        duration_s=cfg["duration_s"],
        step_s=cfg["duration_s"] / STEPS_PER_EPISODE,
    )


def agent_params_from(cfg: dict, n_envs: int) -> dict:
    return {
        "learning_rate": cfg["lr"],
        "gamma": cfg["gamma"],
        "buffer_size": cfg["buffer_size"],
        "batch_size": cfg["batch_size"],
        "learning_starts": 1_000,
        "train_freq": 4,
        # 1 paso de gradiente cada 4 transiciones, sin importar cuántos entornos haya
        "gradient_steps": n_envs,
        "target_update_interval": cfg["target_update"],
        "exploration_initial_eps": 1.0,
        "exploration_final_eps": 0.05,
        "exploration_fraction": cfg["exploration_fraction"],
        "net_arch": (64, 64),
        "seed": 42 + cfg["kseed"],
    }


def base_seed_from(cfg: dict) -> int:
    return 10000 + 1000 * cfg["kseed"]


def run_name(cfg: dict) -> str:
    name = f"dqn_{cfg['obs']}_lr{cfg['lr']}_g{cfg['gamma']}_k{cfg['kseed']}"
    if cfg["duration_s"] != DEFAULT_DURATION_S:
        name += f"_T{int(cfg['duration_s'])}"
    return name


def save_training_hyperparameters(run_dir: Path, cfg: dict, n_envs: int, torch_threads: int) -> None:
    config = sim_config_from(cfg)
    agent_params = agent_params_from(cfg, n_envs)
    base_seed = base_seed_from(cfg)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "==========================================================",
        f" REGISTRO DE ENTRENAMIENTO DQN - {run_dir.name.upper()}",
        f" Fecha: {timestamp}",
        "==========================================================",
        "",
        "[1. Parámetros de DQN (Stable-Baselines3)]",
        f"Episodios de train   : {cfg['episodes']}",
        f"Pasos por episodio   : {STEPS_PER_EPISODE}",
        f"Observación          : {cfg['obs']}",
        *[f"{k:20s} : {v}" for k, v in agent_params.items()],
        "Nota: epsilon decae linealmente durante exploration_fraction de los timesteps.",
        "",
        "[2. Parámetros del Espacio de Estados]",
        f"Umbral congestión    : {CONGESTION_THRESHOLD}",
        f"Umbral urgencia (s)  : {URGENCY_THRESHOLD_S}",
        "",
        "[3. Pesos de la Recompensa Custom]",
        *[f"{k:20s} : {v}" for k, v in REWARD_WEIGHTS.items()],
        "",
        "[4. Configuración del Simulador]",
        f"Satélites            : {len(config.satellite_ids)} (IDs: {config.satellite_ids})",
        f"Usuarios             : {config.num_users}",
        f"Duración (s)         : {config.duration_s}",
        f"Paso de simulación (s): {config.step_s}",
        "",
        "[5. Semillas del run]",
        f"k-seed               : {cfg['kseed']}",
        f"Semilla agente       : {agent_params['seed']}",
        f"Semillas de entorno  : {base_seed} - {base_seed + cfg['episodes'] - 1}",
        "",
        "[6. Ejecución]",
        f"Entornos paralelos   : {n_envs}",
        f"Hilos de torch       : {torch_threads}",
        f"Checkpoint cada      : {cfg['checkpoint_every']} episodios",
        "==========================================================",
    ]
    (run_dir / "hiperparametros.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def append_resume_note(run_dir: Path, episodes_done: int, n_envs: int, torch_threads: int) -> None:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with (run_dir / "hiperparametros.txt").open("a", encoding="utf-8") as f:
        f.write(f"Reanudado: {timestamp} desde episodio {episodes_done} "
                f"(n_envs={n_envs}, torch_threads={torch_threads})\n")


# =====================================================================
# 5. ORQUESTADOR PRINCIPAL
# =====================================================================
def train(cfg: dict, run_dir: Path, n_envs: int, torch_threads: int,
          checkpoint_dir: Path | None = None) -> None:
    """Entrena desde cero (checkpoint_dir=None) o continúa desde un checkpoint."""
    torch.set_num_threads(torch_threads)
    cfg = {**cfg, "n_envs": n_envs, "torch_threads": torch_threads}

    state = None
    history: list[dict] = []
    if checkpoint_dir is not None:
        state = json.loads((checkpoint_dir / "state.json").read_text(encoding="utf-8"))
        history = read_history_csv(checkpoint_dir / "historial_episodios.csv")
    episodes_done = len(history)
    remaining = cfg["episodes"] - episodes_done

    print(f"\n[Inicio] {'Reanudando' if state else 'Entrenando'} DQN: episodio "
          f"{episodes_done}/{cfg['episodes']} | entornos paralelos: {n_envs} | "
          f"paso: {cfg['duration_s'] / STEPS_PER_EPISODE:g}s x {STEPS_PER_EPISODE} pasos")
    print(f"[Inicio] Hora de inicio: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"[Ruta] Guardando en: {run_dir}")

    vec_env = make_vec_env(
        n_envs,
        start_episode=episodes_done,
        config=sim_config_from(cfg),
        reward_weights=REWARD_WEIGHTS,
        obs_mode=cfg["obs"],
        congestion_threshold=CONGESTION_THRESHOLD,
        urgency_threshold_s=URGENCY_THRESHOLD_S,
        base_seed=base_seed_from(cfg),
    )

    num_sats = len(SATELLITE_IDS)
    if state is None:
        agent = DeepQAgent(num_satellites=num_sats, env=vec_env, obs_mode=cfg["obs"],
                           **agent_params_from(cfg, n_envs))
    else:
        agent = DeepQAgent(num_satellites=num_sats, obs_mode=cfg["obs"])
        agent.load(checkpoint_dir / "model.zip", env=vec_env)
        agent.model.load_replay_buffer(checkpoint_dir / "replay_buffer.pkl")
        if agent.model.replay_buffer.n_envs != n_envs:
            agent.model.replay_buffer = resize_replay_buffer(agent.model.replay_buffer, n_envs)
        agent.model.gradient_steps = n_envs

    callback = EpisodeLoggerCallback(
        agent, run_dir, cfg, episodes_summary=history,
        elapsed_before_s=state["elapsed_s"] if state else 0.0,
    )
    # Cota superior: el callback detiene el entrenamiento al completar los episodios.
    # (+1 por paso cubre un posible paso extra por redondeo de step_s.)
    upper_bound = remaining * (STEPS_PER_EPISODE + 1)

    try:
        agent.learn(upper_bound, callback=callback, reset_num_timesteps=state is None)
    except KeyboardInterrupt:
        try:
            vec_env.close()
        except Exception:
            pass
        ckpt = find_checkpoint(run_dir)
        last = json.loads((ckpt / "state.json").read_text())["episodes_done"] if ckpt else 0
        print(f"\n[Interrumpido] Último checkpoint: episodio {last}/{cfg['episodes']}.")
        if ckpt:
            print(f"[Interrumpido] Para continuar: python deepo.py --resume {run_dir}")
        else:
            print("[Interrumpido] Aún no había checkpoint; habrá que empezar de nuevo.")
        sys.exit(130)
    vec_env.close()

    summary = callback.episodes_summary
    save_checkpoint(run_dir, agent, summary, cfg, callback.elapsed_s, finished=True)
    agent.save(run_dir / "dqn_model.zip")
    write_history_csv(run_dir, summary)
    if len(summary) > 1:
        plot_learning_curve(summary, run_dir)

    total = callback.elapsed_s
    print("\n[OK] Entrenamiento finalizado con éxito.")
    print(f"[Tiempo] Duración total: {total:.1f} segundos ({total / 60:.1f} minutos)")
    print(f"[Stats] Archivos exportados a: {run_dir.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Entrenamiento de un agente DQN para MeteoGym.")
    parser.add_argument("-kseed", type=int, default=1, help="Factor de semilla (default: 1).")
    parser.add_argument("--obs", choices=OBS_MODES, default="discrete",
                        help="Representación de la observación (continuous: TODO).")
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--buffer-size", type=int, default=100_000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--exploration-fraction", type=float, default=0.5)
    parser.add_argument("--target-update", type=int, default=1_000)
    parser.add_argument("--duration-s", type=float, default=DEFAULT_DURATION_S,
                        help=f"Duración simulada del episodio; step_s = duration_s/{STEPS_PER_EPISODE}.")
    parser.add_argument("--checkpoint-every", type=int, default=10,
                        help="Episodios entre checkpoints reanudables (default: 10).")
    parser.add_argument("--output-dir", type=Path, default=Path("resultados_entrega2"),
                        help="Carpeta base de salida (default: resultados_entrega2).")
    parser.add_argument("--n-envs", type=int, default=None,
                        help="Simuladores en paralelo (default: 1; al reanudar, el guardado).")
    parser.add_argument("--torch-threads", type=int, default=None,
                        help="Hilos de PyTorch (default: 1; al reanudar, el guardado).")
    parser.add_argument("--resume", type=Path, default=None, metavar="RUN_DIR",
                        help="Continúa el entrenamiento guardado en RUN_DIR (ignora los "
                             "hiperparámetros de la línea de comandos salvo --n-envs/--torch-threads).")
    args = parser.parse_args()

    if args.resume is not None:
        run_dir = args.resume
        ckpt = find_checkpoint(run_dir)
        if ckpt is None:
            print(f"[Error] No hay checkpoint en {run_dir}/checkpoint.")
            sys.exit(1)
        state = json.loads((ckpt / "state.json").read_text(encoding="utf-8"))
        cfg = state["config"]
        if state["finished"]:
            print(f"[OK] El entrenamiento en {run_dir} ya terminó ({state['episodes_done']} episodios).")
            return
        if cfg["obs"] == "continuous":
            _continuous_not_implemented()
        n_envs = args.n_envs or cfg["n_envs"]
        torch_threads = args.torch_threads or cfg["torch_threads"]
        append_resume_note(run_dir, state["episodes_done"], n_envs, torch_threads)
        train(cfg, run_dir, n_envs, torch_threads, checkpoint_dir=ckpt)
        return

    if args.obs == "continuous":
        _continuous_not_implemented()
    n_envs = args.n_envs or 1
    torch_threads = args.torch_threads or 1

    episodes = args.episodes
    if episodes % n_envs:
        episodes = math.ceil(episodes / n_envs) * n_envs
        print(f"[Aviso] --episodes {args.episodes} no es múltiplo de --n-envs {n_envs}; "
              f"se usarán {episodes} episodios.")

    cfg = {
        "kseed": args.kseed,
        "obs": args.obs,
        "episodes": episodes,
        "lr": args.lr,
        "gamma": args.gamma,
        "buffer_size": args.buffer_size,
        "batch_size": args.batch_size,
        "exploration_fraction": args.exploration_fraction,
        "target_update": args.target_update,
        "duration_s": args.duration_s,
        "checkpoint_every": args.checkpoint_every,
    }
    run_dir = args.output_dir / run_name(cfg)
    try:
        run_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        print(f"[Error] {run_dir} ya existe. Para continuar ese entrenamiento usa "
              f"--resume {run_dir}; para uno nuevo cambia -kseed o --output-dir.")
        sys.exit(1)

    save_training_hyperparameters(run_dir, cfg, n_envs, torch_threads)
    train(cfg, run_dir, n_envs, torch_threads)


if __name__ == "__main__":
    main()
