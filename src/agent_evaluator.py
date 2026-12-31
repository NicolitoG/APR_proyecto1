from __future__ import annotations
 
import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
 
import numpy as np
import matplotlib
 
matplotlib.use("Agg")  # guarda los gráficos en archivos, sin abrir ventanas
import matplotlib.pyplot as plt
 
import gymnasium as gym
import meteogym  
from meteogym import SimulationConfig
from q_learning_agent import QLearningAgent
from random_agent import RandomAgent
from random_agent import RandomAgent
from state_discretizer import discretize_observation
from reward_function import compute_custom_reward
 
try:  # SciPy solo se usa para los valores p; el resto funciona sin él
    from scipy import stats as sps
except ImportError:
    sps = None
 
 
# =====================================================================
# 1. CONFIGURACIÓN Y REPRODUCIBILIDAD
# =====================================================================
@dataclass(frozen=True)
class EvalConfig:
    """Todos los parámetros de la evaluación en un solo lugar.
 
    frozen=True: una vez creada, la configuración no se puede modificar
    por accidente a mitad del experimento.
    """
 
    # Tablas Q finales: una por run de entrenamiento
    final_q_tables: tuple[str, ...]
    # Carpetas con las copias q_table_ep{N}.pkl (para la curva de aprendizaje)
    checkpoint_dirs: tuple[str, ...] = ()
 
    # Entorno: DEBE coincidir con el entrenamiento
    satellite_ids: tuple[int, ...] = (1034, 736)
    num_users: int = 100
    duration_s: float = 5400.0
    step_s: float = 10.0
 
    # Discretización
    congestion_threshold: float = 2.5
    urgency_threshold_s: float = 30.0
 
    # Semillas usadas en los entrenamientos
    train_seed_ranges: tuple[tuple[int, int], ...] = (
        (1000, 1499),     # ejecución 15
        (11000, 11499),   # kseed 1
        (12000, 12499),   # kseed 2
        (13000, 13499),   # kseed 3
        (14000, 14499),   # kseed 4
    )
 
    # Semillas de prueba 
    test_seed_start: int = 3000
    num_test_seeds: int = 30
 
    # Semillas para la curva de aprendizaje
    curve_seed_start: int = 4000
    num_curve_seeds: int = 5
    checkpoint_every: int = 50
    num_train_episodes: int = 500
 
   
    random_agent_seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    q_eval_seed: int = 12345  # desempates del Q-Learning (estados no vistos = empate total)
 
    # Pesos de la recompensa moldeada
    reward_weights: dict = field(default_factory=lambda: {
        "alpha": 1.0, "beta": 1.0, "gamma": 2.0, "delta": 0.05, "epsilon": 0.02,
    })

    # Estudio de hiperparámetros (sensibilidad)
    runs_dir: str = "resultados_entrega1"
    sens_base: dict = field(default_factory=lambda: {"alpha": 0.25, "gamma": 0.95, "epsilon_decay": 0.995})
    sens_values: dict = field(default_factory=lambda: {
        "alpha": (0.05, 0.25, 0.5),
        "gamma": (0.7, 0.8, 0.95),
        "epsilon_decay": (0.99, 0.995, 0.998),
    })
    sens_replicas: tuple[int, ...] = (1, 2, 3) 
    sens_seed_start: int = 4000                   # semillas de VALIDACIÓN (no las de prueba)
    num_sens_seeds: int = 10
    sens_checkpoint_every: int = 500
 
    
    
    @property
    def sens_seeds(self) -> list[int]:
        return list(range(self.sens_seed_start, self.sens_seed_start + self.num_sens_seeds))
 
    @property
    def sens_checkpoint_episodes(self) -> list[int]:
        return list(range(self.sens_checkpoint_every, self.num_train_episodes + 1, self.sens_checkpoint_every))
 
    def sens_run_dir(self, params: dict, k: int) -> Path:
        """Carpeta del run, con el mismo nombre que le pone train_qlearning.py."""
        if params == self.sens_base:
            return Path(self.runs_dir) / f"qlearning_run_k{k}"
        return Path(self.runs_dir) / (
            f"qlearning_a{params['alpha']}_g{params['gamma']}_d{params['epsilon_decay']}_k{k}"
        )
    @property
    def test_seeds(self) -> list[int]:
        return list(range(self.test_seed_start, self.test_seed_start + self.num_test_seeds))
    
    @property
    def curve_seeds(self) -> list[int]:
        return list(range(self.curve_seed_start, self.curve_seed_start + self.num_curve_seeds))
 
    @property
    def checkpoint_episodes(self) -> list[int]:
        return list(range(self.checkpoint_every, self.num_train_episodes + 1, self.checkpoint_every))
 
    def validate(self, need_final: bool = True, need_checkpoints: bool = False) -> None:
        """Detiene la evaluación antes de empezar si algo está mal."""
        if need_final:
            if not self.final_q_tables:
                raise ValueError("Se necesita al menos una tabla Q final.")
            missing = [p for p in self.final_q_tables if not Path(p).exists()]
            if missing:
                raise FileNotFoundError(f"No existen estas tablas Q: {missing}")
        if need_checkpoints:
            missing = [
                str(Path(d) / f"q_table_ep{ep}.pkl")
                for d in self.checkpoint_dirs
                for ep in self.checkpoint_episodes
                if not (Path(d) / f"q_table_ep{ep}.pkl").exists()
            ]
            if not self.checkpoint_dirs or missing:
                raise FileNotFoundError(f"Faltan copias de la tabla Q: {missing[:5]} ...")
        if len(set(self.satellite_ids)) != len(self.satellite_ids):
            raise ValueError("Hay IDs de satélite repetidos.")
 
        # Las semillas de prueba y de curva no pueden haberse usado para entrenar,
        # ni cruzarse entre sí.
        test, curve, sens = set(self.test_seeds), set(self.curve_seeds), set(self.sens_seeds)
        if test & curve or test & sens:
            raise ValueError("Las semillas de prueba se cruzan con las de validación.")
        for lo, hi in self.train_seed_ranges:
            train = set(range(lo, hi + 1))
            if train & test or train & curve or train & sens:
                raise ValueError(f"Semillas de evaluación dentro del rango de entrenamiento {lo}-{hi}.")
 
 
def save_metadata(cfg: EvalConfig, out_dir: Path, part: str) -> None:
    """Guarda la configuración en JSON (para leerla con código) y en TXT"""
    data = asdict(cfg)
    data["parte"] = part
    data["test_seeds"] = cfg.test_seeds
    data["curve_seeds"] = cfg.curve_seeds
    data["fecha"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
 
    (out_dir / f"config_{part}.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    lines = [f"REGISTRO DE EVALUACIÓN ({part}): Q-LEARNING VS. ALEATORIO", ""]
    lines += [f"{k:24s}: {v}" for k, v in data.items()]
    (out_dir / f"config_{part}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
 
 
def make_env(cfg: EvalConfig) -> gym.Env:
    sim_config = SimulationConfig(
        satellite_ids=cfg.satellite_ids,
        num_users=cfg.num_users,
        duration_s=cfg.duration_s,
        step_s=cfg.step_s,
    )
    return gym.make("MeteoGym-v0", config=sim_config)
 
 
# =====================================================================
# 2. AGENTES Y EJECUCIÓN DE UN EPISODIO
# =====================================================================
def make_random_agent(cfg: EvalConfig, seed: int):
    """Agente aleatorio (baseline) con su propia semilla, para que sea reproducible."""
    return RandomAgent(num_satellites=len(cfg.satellite_ids), seed=seed)
 
 
def make_q_agent(cfg: EvalConfig, path: str | Path):
    """Carga una tabla Q y guarda qué estados conocía ANTES de evaluar.
 
    La tabla es un defaultdict: solo consultar un estado nuevo lo agrega con ceros.
    Por eso la lista de estados conocidos se toma aquí, una sola vez.
    """
    agent = QLearningAgent(num_satellites=len(cfg.satellite_ids), seed=cfg.q_eval_seed)
    agent.load(path)
    known_states = frozenset(agent.q_table.keys())
    return agent, known_states
 
 
def run_episode(env, agent, kind: str, seed: int, cfg: EvalConfig, known_states=frozenset()):
    """Ejecuta un episodio SIN aprendizaje.
 
    Devuelve:
      - row: resumen del episodio (métricas principales + diagnósticos)
      - native_steps: recompensa nativa de cada step (para el gráfico por step)
    """
    obs, info = env.reset(seed=seed)
    n_sats = len(cfg.satellite_ids)
    terminated = truncated = False
 
    native_steps: list[float] = []
    custom_total = 0.0
    on_counts = np.zeros(n_sats)    # steps encendido, por satélite
    unseen_steps = 0                # steps en estados que la tabla Q no conocía
    breakdown_sums: dict[str, float] = {}
 
    while not (terminated or truncated):
        # 1. Acción (sin exploración en el caso de Q-Learning)
        if kind == "qlearning":
            state = discretize_observation(obs, cfg.congestion_threshold, cfg.urgency_threshold_s)
            if state not in known_states:
                unseen_steps += 1
            action = agent.select_action(state, training=False)
        else:
            action = agent.select_action(obs)
        action = np.asarray(action).reshape(-1)
 
        # 2. Transición del entorno
        obs, native_reward, terminated, truncated, info = env.step(action)
 
        # 3. Métricas del step
        custom_reward, breakdown = compute_custom_reward(obs, info, **cfg.reward_weights)
        native_steps.append(float(native_reward))
        custom_total += float(custom_reward)
        on_counts += action[:n_sats] > 0
        for key, value in (breakdown or {}).items():
            if isinstance(value, (int, float, np.integer, np.floating)):
                breakdown_sums[key] = breakdown_sums.get(key, 0.0) + float(value)
 
    n_steps = len(native_steps)
    row = {
        "native_total_reward": float(info["total_reward"]),
        "custom_total_reward": custom_total,
        "completed_tasks": int(info["completed_tasks"]),
        "failed_tasks": int(info["failed_tasks"]),
        "n_steps": n_steps,
        "unseen_state_frac": unseen_steps / n_steps if kind == "qlearning" else math.nan,
    }
    for s in range(n_sats):
        row[f"on_frac_sat{s}"] = on_counts[s] / n_steps
    for key, value in breakdown_sums.items():
        row[f"bd_{key}"] = value
    return row, np.asarray(native_steps)
 
 
# =====================================================================
# 3. PARTES DEL EXPERIMENTO
# =====================================================================
def write_csv(path: Path, rows: list[dict]) -> None:
    """Escribe filas que pueden tener columnas distintas (une todas las columnas)."""
    fieldnames: list[str] = []
    for r in rows:
        fieldnames += [k for k in r if k not in fieldnames]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(rows)
 
 
def read_csv(path: Path) -> list[dict]:
    """Lee un CSV y convierte a número todo lo que se pueda."""
    def convert(v: str):
        if v == "":
            return math.nan
        try:
            return float(v)
        except ValueError:
            return v
    with path.open(encoding="utf-8") as f:
        return [{k: convert(v) for k, v in row.items()} for row in csv.DictReader(f)]
 
 
def stack_curves(curves: list[np.ndarray]) -> np.ndarray:
    """Apila curvas por step en una matriz (episodios x steps), con NaN si alguna es más corta."""
    length = max(len(c) for c in curves)
    m = np.full((len(curves), length), np.nan)
    for i, c in enumerate(curves):
        m[i, :len(c)] = c
    return m
 
 
def progress(done: int, total: int, label: str) -> None:
    print(f"  [{done:4d}/{total}] {label}", flush=True)
 
 
def run_final(cfg: EvalConfig, out_dir: Path) -> None:
    """Evaluación final: cada réplica de cada agente en todas las semillas de prueba."""
    env = make_env(cfg)
    rows: list[dict] = []
    steps = {"qlearning": [], "random": []}
    total = (len(cfg.final_q_tables) + len(cfg.random_agent_seeds)) * cfg.num_test_seeds
    done = 0
 
    try:
        for replica, path in enumerate(cfg.final_q_tables):
            agent, known = make_q_agent(cfg, path)
            print(f"[Q-Learning réplica {replica}] {path} | estados conocidos: {len(known)}")
            for seed in cfg.test_seeds:
                row, native_steps = run_episode(env, agent, "qlearning", seed, cfg, known)
                rows.append({"agent": "qlearning", "replica": replica, "source": str(path), "seed": seed, **row})
                steps["qlearning"].append(native_steps)
                done += 1
                progress(done, total, f"Q r{replica} semilla {seed} | R_nativa {row['native_total_reward']:.1f}")
 
        for replica, rseed in enumerate(cfg.random_agent_seeds):
            agent = make_random_agent(cfg, rseed)
            print(f"[Aleatorio réplica {replica}] semilla del agente {rseed}")
            for seed in cfg.test_seeds:
                row, native_steps = run_episode(env, agent, "random", seed, cfg)
                rows.append({"agent": "random", "replica": replica, "source": f"random_seed_{rseed}", "seed": seed, **row})
                steps["random"].append(native_steps)
                done += 1
                progress(done, total, f"Aleatorio r{replica} semilla {seed} | R_nativa {row['native_total_reward']:.1f}")
    finally:
        env.close()
 
    write_csv(out_dir / "episodios_final.csv", rows)
    np.savez(out_dir / "recompensa_por_step.npz",
             qlearning=stack_curves(steps["qlearning"]), random=stack_curves(steps["random"]))
    print(f"[OK] Evaluación final guardada en {out_dir}")
 
 
def run_curves(cfg: EvalConfig, out_dir: Path) -> None:
    """Curva de aprendizaje: evalúa (sin exploración) las copias guardadas durante el entrenamiento."""
    env = make_env(cfg)
    rows: list[dict] = []
    total = (len(cfg.checkpoint_dirs) * len(cfg.checkpoint_episodes) + len(cfg.random_agent_seeds)) * cfg.num_curve_seeds
    done = 0
 
    try:
        for replica, run_dir in enumerate(cfg.checkpoint_dirs):
            for ep in cfg.checkpoint_episodes:
                agent, known = make_q_agent(cfg, Path(run_dir) / f"q_table_ep{ep}.pkl")
                for seed in cfg.curve_seeds:
                    row, _ = run_episode(env, agent, "qlearning", seed, cfg, known)
                    rows.append({"agent": "qlearning", "replica": replica, "source": str(run_dir),
                                 "train_episode": ep, "known_states": len(known), "seed": seed, **row})
                    done += 1
                    progress(done, total, f"Q r{replica} ep{ep} semilla {seed}")
 
        # Referencia: el aleatorio en las mismas semillas (no aprende, es una línea horizontal)
        for replica, rseed in enumerate(cfg.random_agent_seeds):
            agent = make_random_agent(cfg, rseed)
            for seed in cfg.curve_seeds:
                row, _ = run_episode(env, agent, "random", seed, cfg)
                rows.append({"agent": "random", "replica": replica, "source": f"random_seed_{rseed}",
                             "train_episode": math.nan, "known_states": math.nan, "seed": seed, **row})
                done += 1
                progress(done, total, f"Aleatorio r{replica} semilla {seed}")
    finally:
        env.close()
 
    write_csv(out_dir / "curva_aprendizaje.csv", rows)
    print(f"[OK] Curva de aprendizaje guardada en {out_dir}")

def run_sensitivity(cfg: EvalConfig, out_dir: Path, param: str) -> None:
    """Estudio de un hiperparámetro: evalúa sin exploración las copias de cada run.
 
    Los runs que todavía no existen se saltan con un aviso, así puedes analizar
    resultados parciales mientras siguen los entrenamientos.
    """
    env = make_env(cfg)
    rows: list[dict] = []
    try:
        for value in cfg.sens_values[param]:
            params = {**cfg.sens_base, param: value}
            for k in cfg.sens_replicas:
                run_dir = cfg.sens_run_dir(params, k)
                needed = [run_dir / f"q_table_ep{ep}.pkl" for ep in cfg.sens_checkpoint_episodes]
                if not all(p.exists() for p in needed):
                    print(f"[AVISO] Falta {run_dir} (o sus copias): se salta.")
                    continue
                print(f"[{param} = {value} | k{k}] {run_dir}")
                for ep, path in zip(cfg.sens_checkpoint_episodes, needed):
                    agent, known = make_q_agent(cfg, path)
                    for seed in cfg.sens_seeds:
                        row, _ = run_episode(env, agent, "qlearning", seed, cfg, known)
                        rows.append({"param": param, "value": value, "is_base": value == cfg.sens_base[param],
                                     "replica": k, "train_episode": ep, "seed": seed, **row})
                    print(f"  ep {ep}: R_nativa media "
                          f"{np.mean([r['native_total_reward'] for r in rows[-cfg.num_sens_seeds:]]):.1f}", flush=True)
    finally:
        env.close()
 
    if rows:
        write_csv(out_dir / f"sensibilidad_{param}.csv", rows)
        print(f"[OK] Estudio de {param} guardado en {out_dir}")
    else:
        print(f"[AVISO] No se encontró ningún run para {param}.")
 
 
# =====================================================================
# 4. ESTADÍSTICA
# =====================================================================
MAIN_METRICS = ["native_total_reward", "completed_tasks", "failed_tasks"]
BOOT = 10_000
RNG_STATS = np.random.default_rng(2026)  # el bootstrap también lleva semilla
 
 
def sd(x) -> float:
    x = np.asarray(x, dtype=float)
    return float(np.std(x, ddof=1)) if len(x) > 1 else math.nan
 
 
def boot_ci_mean(x) -> tuple[float, float]:
    """IC 95 % de la media por bootstrap (no supone normalidad)."""
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return math.nan, math.nan
    means = RNG_STATS.choice(x, size=(BOOT, len(x)), replace=True).mean(axis=1)
    return tuple(np.percentile(means, [2.5, 97.5]))
 
 
def boot_ci_diff(a, b) -> tuple[float, float]:
    """IC 95 % de mean(a) - mean(b) con grupos independientes."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) < 2 or len(b) < 2:
        return math.nan, math.nan
    da = RNG_STATS.choice(a, size=(BOOT, len(a)), replace=True).mean(axis=1)
    db = RNG_STATS.choice(b, size=(BOOT, len(b)), replace=True).mean(axis=1)
    return tuple(np.percentile(da - db, [2.5, 97.5]))
 
 
def group(rows, agent, key_fn):
    """Agrupa filas de un agente por una clave (por ejemplo, la réplica o la semilla)."""
    out: dict = {}
    for r in rows:
        if r["agent"] == agent:
            out.setdefault(key_fn(r), []).append(r)
    return out
 
 
def replica_means(rows, agent, metric) -> np.ndarray:
    """Media de cada réplica sobre las semillas: una observación por run de entrenamiento."""
    g = group(rows, agent, lambda r: r["replica"])
    return np.array([np.mean([r[metric] for r in g[k]]) for k in sorted(g)])
 
 
def seed_means(rows, agent, metric) -> dict:
    """Media por semilla sobre las réplicas: una observación por escenario."""
    g = group(rows, agent, lambda r: r["seed"])
    return {k: np.mean([r[metric] for r in g[k]]) for k in g}
 
 
def summarize(rows: list[dict]) -> str:
    """Construye el resumen estadístico en texto."""
    metrics = MAIN_METRICS + [k for k in rows[0] if k.startswith("on_frac_") or k.startswith("bd_")]
    metrics += ["custom_total_reward"]
    lines = ["RESUMEN ESTADÍSTICO: Q-LEARNING VS. ALEATORIO", "=" * 60, ""]
 
    n_q = len(set(r["replica"] for r in rows if r["agent"] == "qlearning"))
    n_r = len(set(r["replica"] for r in rows if r["agent"] == "random"))
    n_s = len(set(r["seed"] for r in rows))
    lines += [f"Réplicas Q-Learning: {n_q} | Réplicas aleatorio: {n_r} | Semillas de prueba: {n_s}", ""]
 
    # --- A. Fuentes de variabilidad del Q-Learning ---
    lines += ["A. VARIABILIDAD DEL Q-LEARNING (recompensa nativa)", "-" * 60]
    by_rep = group(rows, "qlearning", lambda r: r["replica"])
    within = [sd([r["native_total_reward"] for r in v]) for v in by_rep.values()]
    between = sd(replica_means(rows, "qlearning", "native_total_reward"))
    lines += [
        f"  Desv. entre semillas, dentro de un mismo run (entorno)  : {np.nanmean(within):8.2f}",
        f"  Desv. entre medias de los runs (aprendizaje)            : {between:8.2f}",
        "  Nota: la segunda incluye un poco de ruido del entorno, porque cada media",
        f"  se calcula con {n_s} semillas.",
        "",
    ]
    if "unseen_state_frac" in rows[0]:
        for k in sorted(by_rep):
            frac = np.mean([r["unseen_state_frac"] for r in by_rep[k]])
            lines.append(f"  Run {int(k)}: {100 * frac:5.1f} % de los steps en estados no vistos al entrenar")
        lines.append("")
 
    # --- B. Comparación por métrica ---
    lines += ["B. COMPARACIÓN POR MÉTRICA", "-" * 60]
    for m in metrics:
        if m not in rows[0]:
            continue
        q_rep, r_rep = replica_means(rows, "qlearning", m), replica_means(rows, "random", m)
        q_seed, r_seed = seed_means(rows, "qlearning", m), seed_means(rows, "random", m)
        common = sorted(set(q_seed) & set(r_seed))
        d = np.array([q_seed[s] - r_seed[s] for s in common])
 
        lines.append(f"\n[{m}]" + ("   <- diagnóstico, no métrica principal" if m not in MAIN_METRICS else ""))
        lines.append(f"  Q-Learning : media {q_rep.mean():9.2f} | desv. entre runs {sd(q_rep):7.2f}")
        lines.append(f"  Aleatorio  : media {r_rep.mean():9.2f} | desv. entre réplicas {sd(r_rep):7.2f}")
 
        # Nivel aprendizaje: una observación por run (n pequeño -> IC ancho, es honesto)
        lo, hi = boot_ci_diff(q_rep, r_rep)
        p_runs = sps.ttest_ind(q_rep, r_rep, equal_var=False).pvalue if sps and len(q_rep) > 1 and len(r_rep) > 1 else math.nan
        lines.append(f"  Por runs     : dif {q_rep.mean() - r_rep.mean():+8.2f}  IC95 [{lo:+.2f}, {hi:+.2f}]  p(Welch)={p_runs:.3g}")
 
        # Nivel entorno: pareado por semilla (cada escenario comparado consigo mismo)
        if len(d) > 1:
            lo, hi = boot_ci_mean(d)
            p_pair = sps.ttest_rel([q_seed[s] for s in common], [r_seed[s] for s in common]).pvalue if sps else math.nan
            dz = d.mean() / sd(d) if sd(d) > 0 else math.nan
            wins = int(np.sum(d > 0))
            lines.append(f"  Pareado/sem. : dif {d.mean():+8.2f}  IC95 [{lo:+.2f}, {hi:+.2f}]  p(pareado)={p_pair:.3g}  "
                         f"dz={dz:.2f}  Q > aleatorio en {wins}/{len(d)} semillas")
 
    lines += [
        "", "CÓMO LEER ESTO",
        "  - 'Por runs' responde: ¿el MÉTODO (repetir el entrenamiento) supera al aleatorio?",
        "  - 'Pareado/sem.' responde: ¿en los mismos escenarios, el Q-Learning rinde más?",
        "  - Un IC que no contiene 0 indica una diferencia clara. dz es el tamaño del efecto",
        "    (aprox.: 0,2 pequeño, 0,5 mediano, 0,8 grande).",
    ]
    return "\n".join(lines)
 
 
# =====================================================================
# 5. GRÁFICOS
# =====================================================================
COLORS = {"qlearning": "#257de0", "random": "#f47230"}
LABELS = {"qlearning": "Q-Learning", "random": "Aleatorio"}
AGENTS = ["random", "qlearning"]
TEXT_2 = "#6b6b6b"
 
 
def style_axes(ax, ylabel: str, title: str, title_size: int = 11) -> None:
    ax.set_title(title, loc="left", fontsize=title_size, fontweight="bold")
 
 
def plot_replicas(rows, out_dir: Path) -> None:
    """Episodios (puntos claros) y media de cada réplica (puntos grandes) por agente."""
    titles = {"native_total_reward": "Recompensa nativa por episodio",
              "completed_tasks": "Tareas completadas por episodio",
              "failed_tasks": "Tareas fallidas por episodio"}
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, m in zip(axes, MAIN_METRICS):
        for x, agent in enumerate(AGENTS):
            ep_vals = [r[m] for r in rows if r["agent"] == agent]
            rep_vals = replica_means(rows, agent, m)
            ax.scatter(x + rng.normal(0, 0.06, len(ep_vals)), ep_vals, s=10,
                       color=COLORS[agent], alpha=0.25, linewidths=0)
            ax.scatter(np.full(len(rep_vals), x + 0.28), rep_vals, s=60, color=COLORS[agent],
                       edgecolors="white", linewidths=1.5, zorder=3)
            ax.hlines(rep_vals.mean(), x - 0.2, x + 0.38, color="#333333", linewidth=2, zorder=4)
        ax.set_xticks(range(len(AGENTS)), [LABELS[a] for a in AGENTS])
        ax.set_xlim(-0.5, len(AGENTS) - 0.4)
        style_axes(ax, "", titles[m])
    fig.text(0.01, 0.01, "Puntos claros: episodios (variabilidad del entorno). Puntos grandes: media de cada "
             "réplica (variabilidad del aprendizaje). Línea: media general.", color=TEXT_2, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out_dir / "comparacion_replicas.png", dpi=150)
    plt.close(fig)
 
 
def plot_paired(rows, out_dir: Path, metric: str = "native_total_reward") -> None:
    """Cada punto es un escenario: aleatorio (x) contra Q-Learning (y). Arriba de la diagonal gana Q."""
    q, r = seed_means(rows, "qlearning", metric), seed_means(rows, "random", metric)
    seeds = sorted(set(q) & set(r))
    x, y = np.array([r[s] for s in seeds]), np.array([q[s] for s in seeds])
    lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
    pad = 0.05 * (hi - lo if hi > lo else 1)
 
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="#9c9c9c", linewidth=1, linestyle="--")
    ax.scatter(x, y, s=50, color=COLORS["qlearning"], edgecolors="white", linewidths=1.5, zorder=3)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlabel("Aleatorio (media de réplicas)")
    style_axes(ax, "Q-Learning (media de runs)", "Recompensa nativa por escenario (semilla)")
    ax.text(0.03, 0.97, "Arriba de la diagonal: gana Q-Learning", transform=ax.transAxes,
            va="top", color=TEXT_2, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "pareado_por_semilla.png", dpi=150)
    plt.close(fig)
 
 
def t_ci_half(values) -> float:
    """Medio ancho del IC 95 % con la t de Student (adecuado para pocos runs)."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n < 2:
        return math.nan
    t = sps.t.ppf(0.975, n - 1) if sps else 1.96
    return t * sd(values) / math.sqrt(n)
 
 
def plot_learning_curve(rows, out_dir: Path, metric: str = "native_total_reward") -> None:
    """Curva de aprendizaje con evaluación greedy de las copias de la tabla Q."""
    q_rows = [r for r in rows if r["agent"] == "qlearning"]
    episodes = sorted(set(r["train_episode"] for r in q_rows))
    replicas = sorted(set(r["replica"] for r in q_rows))
 
    # media por (réplica, episodio) sobre las semillas de curva
    per_rep = {rep: [np.mean([r[metric] for r in q_rows if r["replica"] == rep and r["train_episode"] == ep])
                     for ep in episodes] for rep in replicas}
    mat = np.array([per_rep[rep] for rep in replicas])
    mean = mat.mean(axis=0)
    half = np.array([t_ci_half(mat[:, j]) for j in range(mat.shape[1])])
 
    unseen = np.array([[np.mean([r["unseen_state_frac"] for r in q_rows if r["replica"] == rep and r["train_episode"] == ep])
                        for ep in episodes] for rep in replicas])
 
    rnd = replica_means(rows, "random", metric)
 
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.8))
    for rep in replicas:
        ax1.plot(episodes, per_rep[rep], color=COLORS["qlearning"], alpha=0.3, linewidth=1)
    ax1.plot(episodes, mean, color=COLORS["qlearning"], linewidth=2, label=f"Q-Learning (media de {len(replicas)} runs)")
    if not np.all(np.isnan(half)):
        ax1.fill_between(episodes, mean - half, mean + half, color=COLORS["qlearning"], alpha=0.15, linewidth=0,
                         label="IC 95 % entre runs")
    ax1.axhline(rnd.mean(), color=COLORS["random"], linewidth=2, linestyle="--", label="Aleatorio (media)")
    ax1.set_xlabel("Episodios de entrenamiento")
    style_axes(ax1, "Recompensa nativa (evaluación sin exploración)", "Curva de aprendizaje")
    ax1.legend(frameon=False, fontsize=9)
 
    for i, rep in enumerate(replicas):
        ax2.plot(episodes, 100 * unseen[i], color=COLORS["qlearning"], alpha=0.3, linewidth=1)
    ax2.plot(episodes, 100 * unseen.mean(axis=0), color=COLORS["qlearning"], linewidth=2)
    ax2.set_xlabel("Episodios de entrenamiento")
    style_axes(ax2, "% de steps", "Steps en estados no vistos (el agente actúa al azar)")
 
    fig.tight_layout()
    fig.savefig(out_dir / "curva_aprendizaje.png", dpi=150)
    plt.close(fig)
 
 
def plot_reward_vs_steps(npz_path: Path, out_dir: Path) -> None:
    """Recompensa nativa acumulada a lo largo del episodio (media e IC 95 % entre episodios)."""
    data = np.load(npz_path)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for agent in AGENTS:
        cum = np.nancumsum(data[agent], axis=1)
        n = cum.shape[0]
        mean = cum.mean(axis=0)
        half = 1.96 * cum.std(axis=0, ddof=1) / math.sqrt(n) if n > 1 else np.zeros_like(mean)
        steps = np.arange(1, cum.shape[1] + 1)
        ax.plot(steps, mean, color=COLORS[agent], linewidth=2, label=f"{LABELS[agent]} ({n} episodios)")
        ax.fill_between(steps, mean - half, mean + half, color=COLORS[agent], alpha=0.15, linewidth=0)
    ax.set_xlabel("Step de la simulación (10 s)")
    style_axes(ax, "Recompensa nativa acumulada", "Recompensa acumulada dentro del episodio")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "recompensa_vs_steps.png", dpi=150)
    plt.close(fig)
 
 
def plot_behavior(rows, out_dir: Path) -> None:
    """Qué hace cada agente: tiempo encendido por satélite y desglose de la recompensa moldeada."""
    on_keys = sorted(k for k in rows[0] if k.startswith("on_frac_"))
    bd_keys = sorted(k for k in rows[0] if k.startswith("bd_"))
    ncols = 2 if bd_keys else 1
    fig, axes = plt.subplots(1, ncols, figsize=(7 * ncols, 4.8), squeeze=False)
    width = 0.38
 
    ax = axes[0, 0]
    x = np.arange(len(on_keys))
    for i, agent in enumerate(AGENTS):
        vals = [100 * np.mean([r[k] for r in rows if r["agent"] == agent]) for k in on_keys]
        ax.bar(x + (i - 0.5) * width, vals, width * 0.94, color=COLORS[agent], label=LABELS[agent])
    ax.set_xticks(x, [k.replace("on_frac_sat", "Satélite ") for k in on_keys])
    style_axes(ax, "% del tiempo encendido", "Tiempo encendido por satélite")
    ax.legend(frameon=False, fontsize=9)
 
    if bd_keys:
        ax = axes[0, 1]
        y = np.arange(len(bd_keys))
        for i, agent in enumerate(AGENTS):
            vals = [np.mean([r[k] for r in rows if r["agent"] == agent]) for k in bd_keys]
            ax.barh(y + (i - 0.5) * width, vals, width * 0.94, color=COLORS[agent], label=LABELS[agent])
        ax.set_yticks(y, [k[3:] for k in bd_keys])
        ax.axvline(0, color="#9c9c9c", linewidth=1)
        style_axes(ax, "", "Desglose de la recompensa moldeada (suma por episodio)")
        ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
        ax.grid(axis="y", visible=False)
 
    fig.tight_layout()
    fig.savefig(out_dir / "comportamiento.png", dpi=150)
    plt.close(fig)

def plot_variability_by_run(rows, out_dir: Path, metric: str = "native_total_reward") -> None:
    """Gráfico para presentar: una columna por entrenamiento del Q-Learning.
 
    Dentro de cada columna (puntos claros) se ve la variabilidad del ENTORNO;
    entre columnas (puntos grandes) se ve la variabilidad del APRENDIZAJE.
    El aleatorio aparece como referencia: línea = media, franja = 95 % central de sus episodios.
    """
    by_rep = group(rows, "qlearning", lambda r: r["replica"])
    rnd = np.array([r[metric] for r in rows if r["agent"] == "random"], dtype=float)
    rng = np.random.default_rng(0)
 
    with plt.rc_context({"font.size": 14}):
        fig, ax = plt.subplots(figsize=(12, 6))
        if len(rnd):
            lo, hi = np.percentile(rnd, [2.5, 97.5])
            ax.axhspan(lo, hi, color=COLORS["random"], alpha=0.10, linewidth=0)
            ax.axhline(rnd.mean(), color=COLORS["random"], linestyle="--", linewidth=2)
            ax.text(-0.42, hi - 8, "Aleatorio: línea = media, franja = 95 % de sus episodios",
                    color="#c2531b", va="top", fontsize=12)
        reps = sorted(by_rep)
        for i, k in enumerate(reps):
            v = np.array([r[metric] for r in by_rep[k]], dtype=float)
            ax.scatter(i + rng.normal(0, 0.07, len(v)), v, s=22, color=COLORS["qlearning"], alpha=0.30, linewidths=0)
            ax.scatter(i, v.mean(), s=140, color=COLORS["qlearning"], edgecolors="white", linewidths=2, zorder=4)
        ax.set_xticks(range(len(reps)), [f"Entrenamiento\n{i + 1}" for i in range(len(reps))])
        ax.set_xlim(-0.5, len(reps) - 0.5)
        style_axes(ax, "Recompensa nativa por episodio",
                   f"Q-Learning: {len(reps)} entrenamientos × {len(by_rep[reps[0]])} escenarios", title_size=16)
        fig.text(0.01, 0.01, "Puntos claros: un escenario cada uno.  Punto grande: media del entrenamiento.",
                 color=TEXT_2, fontsize=11)
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        fig.savefig(out_dir / "variabilidad_por_entrenamiento.png", dpi=170)
        plt.close(fig)
 
 
def plot_behavior_presentation(rows, out_dir: Path) -> None:
    """Gráfico para presentar: tiempo encendido por satélite y tareas completadas/fallidas asignadas.
 
    Deja fuera las tareas fallidas no asignadas (son casi iguales para ambos agentes
    y, por su tamaño, aplastarían las demás barras).
    """
    def mean(agent, key):
        return np.mean([r[key] for r in rows if r["agent"] == agent])
 
    on_keys = sorted(k for k in rows[0] if k.startswith("on_frac_"))
    task_keys = [(k, name) for k, name in [("completed_tasks", "Completadas"),
                                           ("bd_n_tasks_fallidas_asignadas", "Fallidas\n(asignadas)")]
                 if k in rows[0]]
    width = 0.38
 
    with plt.rc_context({"font.size": 14}):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.6))
        for ax, keys, labels, fmt, offset in (
            (ax1, on_keys, [f"Satélite {int(k.replace('on_frac_sat', '')) + 1}" for k in on_keys], "{:.0f} %", 1.5),
            (ax2, [k for k, _ in task_keys], [n for _, n in task_keys], "{:.0f}", None),
        ):
            x = np.arange(len(keys))
            top = 0.0
            for i, agent in enumerate(AGENTS):
                vals = [mean(agent, k) * (100 if ax is ax1 else 1) for k in keys]
                top = max(top, max(vals, default=0))
                bars = ax.bar(x + (i - 0.5) * width, vals, width * 0.94, color=COLORS[agent], label=LABELS[agent])
                for bar, val in zip(bars, vals):
                    pad = offset if offset is not None else 0.02 * top
                    ax.text(bar.get_x() + bar.get_width() / 2, val + pad, fmt.format(val),
                            ha="center", color="#333333")
            ax.set_xticks(x, labels)
            ax.set_ylim(0, top * (1.4 if ax is ax1 else 1.18))
        style_axes(ax1, "% del tiempo encendido", "Tiempo encendido", title_size=16)
        ax1.legend(frameon=False, loc="upper left", ncol=2)
        style_axes(ax2, "Tareas por episodio (media)", "Tareas de los satélites", title_size=16)
        fig.tight_layout()
        fig.savefig(out_dir / "comportamiento_presentacion.png", dpi=170)
        plt.close(fig)
 
 
SENS_LABELS = {"alpha": "α (tasa de aprendizaje)", "gamma": "γ (descuento)", "epsilon_decay": "Decaimiento de ε"}
SENS_RAMP = ["#84b9f3", "#257de0", "#0f4a96"] 

SENS_LABELS = {"alpha": "α (tasa de aprendizaje)", "gamma": "γ (descuento)", "epsilon_decay": "Decaimiento de ε"}
SENS_RAMP = ["#84b9f3", "#257de0", "#0f4a96"]
 
def summarize_sensitivity(rows: list[dict], metric: str = "native_total_reward") -> str:
    """Tabla por valor del hiperparámetro: desempeño final, área bajo la curva, estabilidad y diagnósticos."""
    param = rows[0]["param"]
    values = sorted(set(r["value"] for r in rows))
    last_ep = max(r["train_episode"] for r in rows)
    on_keys = sorted(k for k in rows[0] if k.startswith("on_frac_"))
 
    def per_replica(value, fn):
        reps = sorted(set(r["replica"] for r in rows if r["value"] == value))
        return {k: fn([r for r in rows if r["value"] == value and r["replica"] == k]) for k in reps}
 
    final = {v: per_replica(v, lambda rs: np.mean([r[metric] for r in rs if r["train_episode"] == last_ep])) for v in values}
    auc = {v: per_replica(v, lambda rs: np.mean([r[metric] for r in rs])) for v in values}
    base_value = next(r["value"] for r in rows if r["is_base"] in (True, "True", 1.0)) if any(
        r["is_base"] in (True, "True", 1.0) for r in rows) else None
 
    lines = [f"ESTUDIO DE HIPERPARÁMETRO: {SENS_LABELS.get(param, param)}", "=" * 72,
             f"Métrica: {metric} | evaluación sin exploración en semillas de validación", "",
             f"{'valor':>8} {'runs':>5} {'final (ep ' + str(int(last_ep)) + ')':>16} {'desv. runs':>11} "
             f"{'área curva':>11} {'dif. vs base':>13} {'no vistos':>10} " + " ".join(f"{'encend. ' + k[8:]:>13}" for k in on_keys)]
    for v in values:
        f_vals = np.array(list(final[v].values()))
        a_vals = np.array(list(auc[v].values()))
        if base_value is not None and v != base_value:
            common = sorted(set(final[v]) & set(final[base_value]))   # pareado: mismo k = mismas semillas
            diff = np.mean([final[v][k] - final[base_value][k] for k in common]) if common else math.nan
            diff_txt = f"{diff:+13.2f}"
        else:
            diff_txt = f"{'(base)':>13}"
        last = [r for r in rows if r["value"] == v and r["train_episode"] == last_ep]
        unseen = 100 * np.mean([r["unseen_state_frac"] for r in last])
        on = " ".join(f"{100 * np.mean([r[k] for r in last]):12.1f}%" for k in on_keys)
        lines.append(f"{v:>8g} {len(f_vals):>5d} {f_vals.mean():16.2f} {sd(f_vals):11.2f} "
                     f"{a_vals.mean():11.2f} {diff_txt} {unseen:9.1f}% {on}")
    lines += ["",
              "  - 'final': desempeño de la tabla del último episodio (media de los runs).",
              "  - 'área curva': promedio a lo largo de las copias; mayor = aprendió antes.",
              "  - 'dif. vs base': pareada por k (mismas semillas de entorno y de agente).",
              "  - Con pocos runs por valor, interpreta TENDENCIAS, no diferencias significativas."]
    return "\n".join(lines)
 
 
def plot_sensitivity(rows: list[dict], out_dir: Path, metric: str = "native_total_reward") -> None:
    param = rows[0]["param"]
    values = sorted(set(r["value"] for r in rows))
    episodes = sorted(set(r["train_episode"] for r in rows))
    last_ep = episodes[-1]
    colors = dict(zip(values, SENS_RAMP if len(values) == 3 else plt.cm.Blues(np.linspace(0.4, 0.9, len(values)))))
 
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17, 4.8))
    for v in values:
        reps = sorted(set(r["replica"] for r in rows if r["value"] == v))
        mat = np.array([[np.mean([r[metric] for r in rows if r["value"] == v and r["replica"] == k and r["train_episode"] == ep])
                         for ep in episodes] for k in reps])
        unseen = np.array([[np.mean([r["unseen_state_frac"] for r in rows if r["value"] == v and r["replica"] == k and r["train_episode"] == ep])
                            for ep in episodes] for k in reps])
        is_base = any(r["is_base"] in (True, "True", 1.0) for r in rows if r["value"] == v)
        label = f"{v:g}" + (" (base)" if is_base else "") + f"  [{len(reps)} runs]"
 
        mean = mat.mean(axis=0)
        ax1.plot(episodes, mean, color=colors[v], linewidth=2, marker="o", markersize=5, label=label)
        if len(reps) > 1:
            ax1.fill_between(episodes, mat.min(axis=0), mat.max(axis=0), color=colors[v], alpha=0.12, linewidth=0)
 
        x = values.index(v)
        final = mat[:, -1]
        ax2.scatter(np.full(len(final), x), final, s=60, color=colors[v], edgecolors="white", linewidths=1.5, zorder=3)
        ax2.hlines(final.mean(), x - 0.25, x + 0.25, color="#333333", linewidth=2, zorder=4)
 
        ax3.plot(episodes, 100 * unseen.mean(axis=0), color=colors[v], linewidth=2, marker="o", markersize=5)
 
    ax1.set_xlabel("Episodios de entrenamiento")
    style_axes(ax1, "Recompensa nativa (sin exploración)", f"Curva de aprendizaje según {SENS_LABELS.get(param, param)}")
    ax1.legend(frameon=False, fontsize=9, title=SENS_LABELS.get(param, param), title_fontsize=9)
    ax2.set_xticks(range(len(values)), [f"{v:g}" for v in values])
    ax2.set_xlabel(SENS_LABELS.get(param, param))
    style_axes(ax2, "Recompensa nativa", f"Desempeño final (ep {int(last_ep)}): puntos = runs")
    ax3.set_xlabel("Episodios de entrenamiento")
    style_axes(ax3, "% de steps", "Steps en estados no vistos")
    fig.text(0.01, 0.01, "Banda: rango entre runs (mín.–máx.). Línea negra: media de los runs.",
             color=TEXT_2, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out_dir / f"sensibilidad_{param}.png", dpi=150)
    plt.close(fig)
 
 
def run_analysis(out_dir: Path) -> None:
    """Lee lo que se simuló y genera estadística y gráficos. Se puede repetir sin simular."""
    final_csv, curve_csv, npz = out_dir / "episodios_final.csv", out_dir / "curva_aprendizaje.csv", out_dir / "recompensa_por_step.npz"
    if final_csv.exists():
        rows = read_csv(final_csv)
        text = summarize(rows)
        (out_dir / "resumen_estadistico.txt").write_text(text + "\n", encoding="utf-8")
        print(text)
        plot_replicas(rows, out_dir)
        plot_paired(rows, out_dir)
        plot_behavior(rows, out_dir)
        plot_variability_by_run(rows, out_dir)       # versión para presentación
        plot_behavior_presentation(rows, out_dir)    # versión para presentación
    else:
        print(f"[AVISO] No existe {final_csv}: corre primero la parte 'final'.")
    if npz.exists():
        plot_reward_vs_steps(npz, out_dir)
    if curve_csv.exists():
        plot_learning_curve(read_csv(curve_csv), out_dir)
    else:
        print(f"[AVISO] No existe {curve_csv}: corre la parte 'curvas' si quieres la curva de aprendizaje.")
    for sens_csv in sorted(out_dir.glob("sensibilidad_*.csv")):
        rows = read_csv(sens_csv)
        text = summarize_sensitivity(rows)
        (out_dir / f"{sens_csv.stem}_resumen.txt").write_text(text + "\n", encoding="utf-8")
        print("\n" + text)
        plot_sensitivity(rows, out_dir)
    print(f"[OK] Análisis guardado en {out_dir.resolve()}")
 
 
# =====================================================================
# 6. ORQUESTADOR PRINCIPAL
# =====================================================================
def build_config() -> EvalConfig:
    """EDITA AQUÍ las rutas de tus runs."""
    base = Path("resultados_entrega1")
    nuevos = [base / f"qlearning_run_k{k}" for k in (1, 2, 3, 4)]  # cambia si tus carpetas se llaman distinto
    return EvalConfig(
        final_q_tables=tuple(str(p) for p in
                             [base / "qlearning_ejecución_15" / "q_table.pkl"] + [d / "q_table.pkl" for d in nuevos]),
        checkpoint_dirs=tuple(str(d) for d in nuevos),  # la ejecución 15 no tiene copias intermedias
    )
 
 
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluación Q-Learning vs. aleatorio en MeteoGym.")
    parser.add_argument("parte", choices=["prueba", "final", "curvas", "sensibilidad", "analisis"])
    parser.add_argument("--param", choices=["alpha", "gamma", "epsilon_decay"],
                        help="Hiperparámetro a estudiar (solo para la parte 'sensibilidad').")
    parser.add_argument("--out", default="resultados_evaluacion/evaluacion_final",
                        help="Carpeta de resultados (la misma para todas las partes).")
    args = parser.parse_args()
 
    cfg = build_config()
    out_dir = Path(args.out)
 
    if args.parte == "prueba":
        # Prueba rápida: solo la ejecución 15, 2 semillas y 1 réplica del aleatorio
        cfg = EvalConfig(final_q_tables=cfg.final_q_tables[:1], num_test_seeds=2, random_agent_seeds=(0,))
        out_dir = Path("resultados_evaluacion/prueba")
        cfg.validate(need_final=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        save_metadata(cfg, out_dir, "prueba")
        run_final(cfg, out_dir)
        run_analysis(out_dir)
    elif args.parte == "final":
        cfg.validate(need_final=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        save_metadata(cfg, out_dir, "final")
        run_final(cfg, out_dir)
    elif args.parte == "curvas":
        cfg.validate(need_final=False, need_checkpoints=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        save_metadata(cfg, out_dir, "curvas")
        run_curves(cfg, out_dir)
    elif args.parte == "sensibilidad":
        if args.param is None:
            parser.error("la parte 'sensibilidad' necesita --param alpha|gamma|epsilon_decay")
        cfg.validate(need_final=False)
        out_dir.mkdir(parents=True, exist_ok=True)
        save_metadata(cfg, out_dir, f"sensibilidad_{args.param}")
        run_sensitivity(cfg, out_dir, args.param)
    else:
        run_analysis(out_dir)