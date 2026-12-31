# visualizar_tabla_q.py
"""
Muestra qué estados aparecieron en una tabla Q entrenada.

Cada satélite tiene 40 estados locales posibles:
    4 niveles de energía × 2 de sol × 5 combinaciones de tareas (congestión, urgencia).
El gráfico dibuja esa cuadrícula de 4 × 10 por satélite y pinta las celdas que
aparecen en la tabla Q. Como el entrenamiento agrega a la tabla cada estado que
visita, una celda vacía significa que ese estado nunca ocurrió en el entrenamiento.

Uso:
    python visualizar_tabla_q.py resultados_entrega1/qlearning_run_k1/q_table.pkl
    python visualizar_tabla_q.py ruta/q_table.pkl --out estados_tabla_q.png

Genera:
    estados_tabla_q.png     qué estados aparecieron (cuadrícula 4 × 10 por satélite)
    tabla_q_completa.csv    la tabla completa, legible (se abre en Excel)
    politica_tabla_q.png    qué acción elige el agente en cada estado (2 satélites)
"""
from __future__ import annotations

import argparse
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ENERGY = ["Bloqueado", "Baja (≤ 40 %)", "Media (40–70 %)", "Alta (> 70 %)"]
SUN = ["Eclipse", "Iluminado"]
TASKS = [(0, 0), (1, 1), (1, 2), (2, 1), (2, 2)]   # (congestión, urgencia) válidas
TASK_LABELS = ["Sin\ntareas", "Pocas", "Pocas\nurgente", "Muchas", "Muchas\nurgente"]

FILLED, EMPTY, INK, MUTED = "#257de0", "#eef1f5", "#333333", "#6b6b6b"


class SafeUnpickler(pickle.Unpickler):
    """Solo permite reconstruir diccionarios y arreglos de NumPy (no ejecuta código del archivo)."""
    ALLOWED = {
        ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
        ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
        ("numpy", "ndarray"), ("numpy", "dtype"),
        ("collections", "defaultdict"), ("builtins", "dict"),
    }

    def find_class(self, module, name):
        if (module, name) in self.ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"Objeto no permitido en la tabla Q: {module}.{name}")


def load_states(path: Path) -> list[tuple]:
    with path.open("rb") as f:
        return list(SafeUnpickler(f).load().keys())


def local_grid(states: list[tuple], sat: int) -> np.ndarray:
    """Matriz 4 × 10: cuántos estados conjuntos de la tabla contienen cada estado local."""
    counts = Counter(s[sat] for s in states)
    grid = np.zeros((len(ENERGY), len(SUN) * len(TASKS)), dtype=int)
    for e in range(len(ENERGY)):
        for si in range(len(SUN)):
            for ti, (c, u) in enumerate(TASKS):
                grid[e, si * len(TASKS) + ti] = counts.get((e, si, c, u), 0)
    return grid


def draw(states: list[tuple], out: Path) -> None:
    n_sats = len(states[0])
    with plt.rc_context({"font.size": 13}):
        fig, axes = plt.subplots(n_sats, 1, figsize=(13, 3.6 * n_sats), squeeze=False)
        for sat, ax in enumerate(axes[:, 0]):
            grid = local_grid(states, sat)
            seen = grid > 0
            ax.imshow(np.where(seen, 1, 0), cmap=matplotlib.colors.ListedColormap([EMPTY, FILLED]),
                      vmin=0, vmax=1, aspect="auto")
            # separación blanca entre celdas
            ax.set_xticks(np.arange(-0.5, grid.shape[1], 1), minor=True)
            ax.set_yticks(np.arange(-0.5, grid.shape[0], 1), minor=True)
            ax.grid(which="minor", color="white", linewidth=3)
            ax.tick_params(which="minor", length=0)
            # línea más gruesa entre eclipse e iluminado
            ax.axvline(len(TASKS) - 0.5, color="white", linewidth=8)

            ax.set_yticks(range(len(ENERGY)), ENERGY)
            ax.set_xticks(range(grid.shape[1]), TASK_LABELS * len(SUN), fontsize=10)
            ax.tick_params(length=0, colors=INK)
            for spine in ax.spines.values():
                spine.set_visible(False)
            for i, name in enumerate(SUN):
                ax.text(i * len(TASKS) + (len(TASKS) - 1) / 2, -0.75, name, ha="center",
                        va="bottom", fontweight="bold", color=INK)
            ax.set_title(f"Satélite {sat + 1}: {int(seen.sum())} de {seen.size} estados aparecieron",
                         loc="left", fontweight="bold", fontsize=15, pad=30)

        fig.text(0.01, 0.01, f"Celda azul: el estado apareció en el entrenamiento. Celda gris: nunca ocurrió. "
                 f"Tabla con {len(states)} estados conjuntos.", color=MUTED, fontsize=11)
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fig.savefig(out, dpi=170)
        plt.close(fig)


# ---------------------------------------------------------------------
# Tabla completa: CSV legible y mapa de la política aprendida
# ---------------------------------------------------------------------
ACTION_NAMES = ["Ambos apagados", "Solo satélite 1", "Solo satélite 2", "Ambos encendidos"]
ACTION_COLORS = ["#d9dde3", "#84b9f3", "#f4a261", "#0f4a96"]


def local_label(local: tuple) -> str:
    e, sun, c, u = local
    return f"{ENERGY[e]} | {SUN[sun]} | {TASK_LABELS[TASKS.index((c, u))].replace(chr(10), ' ')}"


def load_table(path: Path) -> dict:
    with path.open("rb") as f:
        return dict(SafeUnpickler(f).load())


def export_csv(table: dict, out: Path) -> None:
    """Una fila por estado conjunto: estado de cada satélite, valor Q de cada acción y acción elegida."""
    import csv
    n_sats = len(next(iter(table)))
    n_actions = len(next(iter(table.values())))
    names = ACTION_NAMES if n_actions == 4 else [f"accion_{a}" for a in range(n_actions)]
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        header = []
        for s in range(n_sats):
            header += [f"sat{s + 1}_energia", f"sat{s + 1}_sol", f"sat{s + 1}_tareas"]
        header += [f"Q[{n}]" for n in names] + ["mejor_accion"]
        w.writerow(header)
        for state in sorted(table):
            row = []
            for e, sun, c, u in state:
                row += [ENERGY[e], SUN[sun], TASK_LABELS[TASKS.index((c, u))].replace("\n", " ")]
            q = np.asarray(table[state], dtype=float)
            row += [f"{v:.2f}" for v in q] + [names[int(np.argmax(q))]]
            w.writerow(row)


def draw_policy(table: dict, out: Path) -> None:
    """Mapa 10 × 10 (solo 2 satélites): qué acción elige el agente en cada estado conjunto."""
    if len(next(iter(table))) != 2:
        print("[AVISO] El mapa de política solo se dibuja para 2 satélites.")
        return
    locals_ = sorted({st[0] for st in table} | {st[1] for st in table})
    idx = {l: i for i, l in enumerate(locals_)}
    grid = np.full((len(locals_), len(locals_)), np.nan)
    for (a, b), q in table.items():
        grid[idx[a], idx[b]] = int(np.argmax(np.asarray(q, dtype=float)))
    short = [f"{SUN[l[1]]}\n{TASK_LABELS[TASKS.index((l[2], l[3]))].replace(chr(10), ' ')}" for l in locals_]
    cmap = matplotlib.colors.ListedColormap(ACTION_COLORS)
    with plt.rc_context({"font.size": 12}):
        fig, ax = plt.subplots(figsize=(13, 11))
        ax.imshow(np.ma.masked_invalid(grid), cmap=cmap, vmin=-0.5, vmax=3.5)
        ax.set_xticks(np.arange(-0.5, len(locals_), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(locals_), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="both", length=0)
        ax.set_xticks(range(len(locals_)), short, fontsize=9, rotation=90)
        ax.set_yticks(range(len(locals_)), short, fontsize=9)
        ax.set_xlabel("Estado del satélite 2", fontsize=13)
        ax.set_ylabel("Estado del satélite 1", fontsize=13)
        for sp in ax.spines.values():
            sp.set_visible(False)
        handles = [matplotlib.patches.Patch(color=c, label=n) for c, n in zip(ACTION_COLORS, ACTION_NAMES)]
        ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False,
                  title="Acción elegida")
        ax.set_title("Política aprendida: acción con mayor valor Q en cada estado", loc="left",
                     fontweight="bold", fontsize=15)
        fig.tight_layout()
        fig.savefig(out, dpi=150)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualiza qué estados aparecen en una tabla Q.")
    parser.add_argument("tabla", help="Ruta a q_table.pkl")
    parser.add_argument("--out", default="estados_tabla_q.png")
    parser.add_argument("--csv", default="tabla_q_completa.csv", help="Tabla completa legible.")
    parser.add_argument("--politica", default="politica_tabla_q.png", help="Mapa de la acción elegida.")
    args = parser.parse_args()

    table = load_table(Path(args.tabla))
    states = list(table)
    draw(states, Path(args.out))
    export_csv(table, Path(args.csv))
    draw_policy(table, Path(args.politica))

    for sat in range(len(states[0])):
        levels = sorted(set(s[sat][0] for s in states))
        print(f"Satélite {sat + 1}: niveles de energía presentes = {[ENERGY[e] for e in levels]}")
    print(f"[OK] Gráfico guardado en {Path(args.out).resolve()}")


if __name__ == "__main__":
    main()
