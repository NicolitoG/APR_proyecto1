# sensibilidad_historial.py
"""
Estudio de α y γ a partir de los historiales de entrenamiento (sin simular nada).

Lee historial_episodios.csv de cada run y compara cada valor con la base.

Por qué sirve para α y γ (y NO para el decaimiento de ε):
- Todos estos runs usan el mismo calendario de exploración (decaimiento 0,995),
  así que la exploración afecta a todas las curvas por igual.
- El run k1 de cada configuración usa las mismas semillas de entorno que la base k1:
  el episodio N enfrentó el mismo escenario en ambos, y se pueden comparar episodio
  a episodio (diseño pareado).

Uso:
    python sensibilidad_historial.py
    python sensibilidad_historial.py --runs resultados_entrega1 --out resultados_evaluacion/sensibilidad_historial

Genera, por hiperparámetro:
    sens_hist_<param>.png       curvas (media móvil) + desempeño final
    sens_hist_resumen.txt       tabla con las cifras
    sens_hist_slide.png         gráfico de 2 paneles (α y γ) para la presentación
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------
# Configuración: EDITA si cambian tus valores o carpetas
# ---------------------------------------------------------------------
BASE = {"alpha": 0.25, "gamma": 0.95, "epsilon_decay": 0.995}
VALUES = {
    "alpha": (0.05, 0.25, 0.5),
    "gamma": (0.7, 0.8, 0.95),
}
BASE_KS = (1, 2, 3, 4)      # runs base disponibles (sirven para medir la variación entre entrenamientos)
NEW_KS = (1, 2, 3)          # k que se buscan para los valores nuevos (los que no existan se saltan)
METRIC = "native_total_reward"
WINDOW = 25                 # media móvil (episodios)
FINAL_LAST = 50             # "desempeño final" = promedio de los últimos N episodios

LABELS = {"alpha": "α (tasa de aprendizaje)", "gamma": "γ (descuento)"}
RAMP = ["#84b9f3", "#257de0", "#0f4a96"]   # un tono, de claro a oscuro: valores ordenados
TEXT_2 = "#6b6b6b"


# ---------------------------------------------------------------------
# Lectura
# ---------------------------------------------------------------------
def run_dir(runs: Path, params: dict, k: int) -> Path:
    """Mismo nombre de carpeta que pone train_qlearning.py."""
    if params == BASE:
        return runs / f"qlearning_run_k{k}"
    return runs / f"qlearning_a{params['alpha']}_g{params['gamma']}_d{params['epsilon_decay']}_k{k}"


def read_history(path: Path, metric: str) -> np.ndarray | None:
    """Devuelve la métrica por episodio, ordenada por número de episodio."""
    csv_path = path / "historial_episodios.csv"
    if not csv_path.exists():
        return None
    with csv_path.open(encoding="utf-8") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["episode"]))
    return np.array([float(r[metric]) for r in rows])


def load_param(runs: Path, param: str, metric: str) -> dict[float, dict[int, np.ndarray]]:
    """{valor: {k: serie}} con todos los runs que existan."""
    data: dict[float, dict[int, np.ndarray]] = {}
    for value in VALUES[param]:
        params = {**BASE, param: value}
        ks = BASE_KS if params == BASE else NEW_KS
        for k in ks:
            series = read_history(run_dir(runs, params, k), metric)
            if series is None:
                continue
            data.setdefault(value, {})[k] = series
        if value not in data:
            print(f"[AVISO] {param} = {value}: no se encontró ningún run.")
    return data


# ---------------------------------------------------------------------
# Cálculos
# ---------------------------------------------------------------------
def moving_average(x: np.ndarray, w: int) -> np.ndarray:
    """Media móvil 'hacia atrás': el punto N promedia los episodios N-w+1 ... N."""
    c = np.cumsum(np.insert(x, 0, 0.0))
    out = np.full(len(x), np.nan)
    out[w - 1:] = (c[w:] - c[:-w]) / w
    return out


def sd(x) -> float:
    x = np.asarray(x, dtype=float)
    return float(np.std(x, ddof=1)) if len(x) > 1 else float("nan")


def summarize(param: str, data: dict) -> list[str]:
    base_value = BASE[param]
    base = data.get(base_value, {})
    base_finals = [s[-FINAL_LAST:].mean() for s in base.values()]
    spread = sd(base_finals)

    lines = [f"ESTUDIO DE {LABELS[param]} (historial de entrenamiento, métrica: {METRIC})", "=" * 78,
             f"{'valor':>7} {'runs':>5} {'final (últ. ' + str(FINAL_LAST) + ')':>18} {'área curva':>12} "
             f"{'dif. vs base k1':>17}"]
    for value in sorted(data):
        runs = data[value]
        finals = np.array([s[-FINAL_LAST:].mean() for s in runs.values()])
        areas = np.array([s.mean() for s in runs.values()])
        if value == base_value:
            diff_txt = "(base)"
        elif 1 in runs and 1 in base:
            n = min(len(runs[1]), len(base[1]))
            # pareado: mismo k = mismos escenarios episodio a episodio
            diff = (runs[1][:n] - base[1][:n])[-FINAL_LAST:].mean()
            diff_txt = f"{diff:+.1f}"
        else:
            diff_txt = "sin k1"
        lines.append(f"{value:>7g} {len(runs):>5d} {finals.mean():18.1f} {areas.mean():12.1f} {diff_txt:>17}")
    lines += [
        "",
        f"Variación normal entre entrenamientos de la base (desv. de su 'final', {len(base_finals)} runs): "
        f"{spread:.1f}",
        "  -> Una diferencia con la base menor que ~1-2 veces este valor no se distingue de la suerte.",
        "  - 'final': promedio de los últimos episodios (incluye ~8 % de exploración).",
        "  - 'área curva': promedio de todo el entrenamiento; mayor = aprendió antes.",
        "  - 'dif. vs base k1': pareada episodio a episodio (mismos escenarios).",
        "",
    ]
    return lines


# ---------------------------------------------------------------------
# Gráficos
# ---------------------------------------------------------------------
def style(ax, ylabel: str, title: str, size: int = 13) -> None:
    ax.set_title(title, loc="left", fontsize=size, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#bdbdbd")
    ax.spines["bottom"].set_color("#bdbdbd")
    ax.tick_params(colors="#555555")


def colors_for(param: str) -> dict:
    return dict(zip(sorted(VALUES[param]), RAMP))


def plot_final_panel(ax, param: str, data: dict, title_size: int = 13) -> None:
    """Desempeño final: un punto por run, línea negra = media."""
    col = colors_for(param)
    values = sorted(data)
    for x, value in enumerate(values):
        finals = np.array([s[-FINAL_LAST:].mean() for s in data[value].values()])
        ax.scatter(np.full(len(finals), x), finals, s=70, color=col[value],
                   edgecolors="white", linewidths=1.5, zorder=3)
        ax.hlines(finals.mean(), x - 0.25, x + 0.25, color="#333333", linewidth=2, zorder=4)
    ax.set_xticks(range(len(values)),
                  [f"{v:g}" + ("\n(base)" if v == BASE[param] else "") for v in values])
    ax.set_xlabel(LABELS[param])
    ax.set_xlim(-0.6, len(values) - 0.4)
    style(ax, f"Recompensa nativa (últimos {FINAL_LAST} episodios)", f"Efecto de {LABELS[param]}", title_size)


def plot_param(param: str, data: dict, out_dir: Path) -> None:
    col = colors_for(param)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [2, 1]})
    for value in sorted(data):
        runs = data[value]
        n = min(len(s) for s in runs.values())
        w = min(WINDOW, n)
        mat = np.array([moving_average(s[:n], w)[w - 1:] for s in runs.values()])
        episodes = np.arange(w, n + 1)
        label = f"{value:g}" + (" (base)" if value == BASE[param] else "") + f"  [{len(runs)} run(s)]"
        ax1.plot(episodes, mat.mean(axis=0), color=col[value], linewidth=2, label=label)
        if len(runs) > 1:
            ax1.fill_between(episodes, mat.min(axis=0), mat.max(axis=0),
                             color=col[value], alpha=0.15, linewidth=0)
    ax1.set_xlabel("Episodio de entrenamiento")
    style(ax1, f"Recompensa nativa (media móvil {WINDOW})", f"Curvas de entrenamiento según {LABELS[param]}")
    ax1.legend(frameon=False, fontsize=10, title=LABELS[param], title_fontsize=10)
    plot_final_panel(ax2, param, data)
    fig.text(0.01, 0.01, "Curvas de entrenamiento: incluyen exploración (igual para todos los valores). "
             "Banda: rango entre runs de la base.", color=TEXT_2, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out_dir / f"sens_hist_{param}.png", dpi=150)
    plt.close(fig)


def plot_slide(all_data: dict, out_dir: Path) -> None:
    """Dos paneles (α y γ) con el desempeño final, para la presentación."""
    params = [p for p in ("alpha", "gamma") if all_data.get(p)]
    with plt.rc_context({"font.size": 14}):
        fig, axes = plt.subplots(1, len(params), figsize=(7 * len(params), 5.6), sharey=True, squeeze=False)
        for ax, param in zip(axes[0], params):
            plot_final_panel(ax, param, all_data[param], title_size=16)
        for ax in axes[0][1:]:
            ax.set_ylabel("")
        fig.text(0.01, 0.01, f"Punto: un entrenamiento (promedio de sus últimos {FINAL_LAST} episodios). "
                 "Línea: media. La base tiene varios runs; los demás valores, uno.", color=TEXT_2, fontsize=11)
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        fig.savefig(out_dir / "sens_hist_slide.png", dpi=170)
        plt.close(fig)


# ---------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Sensibilidad de α y γ con los historiales de entrenamiento.")
    parser.add_argument("--runs", default="resultados_entrega1", help="Carpeta con los runs de entrenamiento.")
    parser.add_argument("--out", default="resultados_evaluacion/sensibilidad_historial")
    args = parser.parse_args()

    runs, out_dir = Path(args.runs), Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    lines, all_data = [], {}
    for param in VALUES:
        data = load_param(runs, param, METRIC)
        if not data:
            continue
        all_data[param] = data
        lines += summarize(param, data)
        plot_param(param, data, out_dir)

    if not all_data:
        print("[ERROR] No se encontró ningún historial. Revisa --runs.")
        return
    plot_slide(all_data, out_dir)
    text = "\n".join(lines)
    (out_dir / "sens_hist_resumen.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"[OK] Resultados en {out_dir.resolve()}")


if __name__ == "__main__":
    main()
