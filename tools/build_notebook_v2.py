#!/usr/bin/env python3
"""Build notebooks/lab4_v2_perceiver.ipynb (lab 4, second version) from the cells below.

Usage:  python tools/build_notebook_v2.py
The text of the report lives here; the code – in scmformer/, the training – in scripts/.
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "notebooks" / "lab4_v2_perceiver.ipynb"
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n")})


# ============================================================================
md(r"""
# Лабораторная работа 4, версия 2. Perceiver на сырых данных и расширенная коллекция

Первая версия (`lab4_loop_transformer.ipynb`) прогнозировала граф SCM петлевым трансформером по **23 признакам,
придуманным вручную** (корреляции, критерий ЛР 2 и др.), а коллекция состояла из двух физических семейств и
случайных SCM. Во второй версии проверяются три предложения:

| № | предложение | что сделано | гипотеза |
|:--|:--|:--|:--|
| 1 | расширить коллекцию репозиториями команды, чтобы уменьшить переобучение | 7 новых семейств SCM из ЛР 1–3 участников команды | **H1** разнообразие данных улучшает перенос на незнакомую физику |
| 2 | Perceiver (латентный массив + перекрёстное внимание) вместо признаков под формат архитектуры | `scmformer/perceiver.py`: токен — одна ячейка таблицы | **H2** Perceiver на сырых ячейках заменяет ручные признаки; **H4** нет зависимости от размерности |
|   | «большой латентный вектор — граф за одну итерацию» | сетка $L\times K$ | **H3** большой $L$ при $K=1$ не хуже малого $L$ при $K=4$ |
| 3 | понятный ноутбук и схемы архитектуры | схемы, карта внимания латентов | — |

**Содержание**
1. Окружение и тесты
2. Расширенная коллекция: семь семейств команды
3. Perceiver для структуры SCM: схема и обоснование
4. Эксперименты: H1–H4
5. Прогноз на реальных случаях: последовательность графов
6. Что «видят» латенты
7. Модель на спрогнозированном графе (обтекание цилиндра)
8. Выводы и источники

Обучение всех моделей (≈ 2.5 ч на 2 ядрах CPU) вынесено в скрипты; ноутбук загружает сохранённые модели
и таблицы из `results/` и сам считает только прогнозы для отдельных выборок.
""")

md(r"""
## 1. Окружение

Как в первой версии: локально папки ЛР 1–3 (`rlc_project/RLC.lab`, `euler-quadrants-lab`) лежат рядом с этой работой,
в Colab они клонируются с GitHub. Воспроизведение с нуля:

```bash
python scripts/build_data.py                     # пулы семейств, ≈ 10 мин
python scripts/run_experiments.py --worker A &   # Perceiver (H2)
python scripts/run_experiments.py --worker B     # петлевой трансформер (H1, H2), сетка L×K (H3)
python scripts/score_experiments.py              # таблицы results/v2/*.csv
```
""")

code(r"""
import os, sys, subprocess, json, time, warnings
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if IN_COLAB:
    found = [p.parent.parent for p in Path("/content").glob("**/scmformer/__init__.py")]
    if not found and Path("/content/fourth_lab.zip").exists():
        subprocess.run(["unzip", "-q", "-o", "/content/fourth_lab.zip", "-d", "/content/lab4"], check=True)
        found = [p.parent.parent for p in Path("/content").glob("**/scmformer/__init__.py")]
    assert found, "Загрузите fourth_lab.zip (папка «fourth lab» целиком) в /content"
    ROOT = found[0]
    for url, dest in [("https://github.com/papayiv/RLC.lab.git", "/content/RLC.lab"),
                      ("https://github.com/papayiv/euler-quadrants-lab.git", "/content/euler-quadrants-lab")]:
        if not Path(dest).exists():
            subprocess.run(["git", "clone", "-q", url, dest], check=True)
    DEPS = [Path("/content/RLC.lab"), Path("/content/euler-quadrants-lab/src")]
else:
    DEPS = [ROOT.parent / "rlc_project" / "RLC.lab", ROOT.parent / "euler-quadrants-lab" / "src"]
for p in [ROOT, *DEPS]:
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))
FIG, RES, RUNS, V2 = ROOT / "figures", ROOT / "results", ROOT / "results" / "runs", ROOT / "results" / "v2"
FIG.mkdir(exist_ok=True)

import numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt
from IPython.display import display
warnings.filterwarnings("ignore", category=RuntimeWarning)
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight", "axes.grid": True,
                     "grid.alpha": 0.25, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
print("ROOT:", ROOT, "| torch", torch.__version__)
T_START = time.perf_counter()
""")

code(r"""
env = dict(os.environ, PYTHONPATH=os.pathsep.join(str(p) for p in [ROOT, *DEPS]))
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"], cwd=ROOT, env=env, capture_output=True, text=True)
print(r.stdout[-800:], r.stderr[-800:])
assert r.returncode == 0, "тесты не прошли – см. вывод выше"
""")

code(r"""
from rlcfreq.structure import OBS, regime_name
from scmformer import augment, collection, fitting, graphs, pipeline, plotting, schemes, sources
from scmformer import team_sources as ts
from scmformer.collection import FAMILIES, BASE_FAMILIES
from scmformer.train import load
P = schemes.PALETTE
SERIES = [P["blue"], P["orange"], P["aqua"], P["yellow"], P["magenta"], P["green"], P["violet"], P["red"]]
""")

# ============================================================================
md(r"""
## 2. Расширенная коллекция: семь семейств команды

Каждый репозиторий из `tips/git_repos_list.txt` содержит уравнение, которое участник команды исследовал в ЛР 1–3,
в виде **дерева выражения**. Чтобы получить пары (выборка, граф), дерево превращается в SCM над столбцами так же, как
в первой версии были построены уравнения Эйлера (`scmformer/formula.py`):

* **корни** — переменные состояния: значение поля и его производные в ячейке (PDE) или состояние ОДУ в момент времени;
  берутся из симуляции или из данных;
* **узлы** — промежуточные термы уравнения, каждый вычисляется по формуле от объявленных родителей;
* **интервенция** — сдвиг $X_j := X_j+\delta s_j$, доходит только до потомков через формулы;
* где в ЛР 3 участник выбирал между структурами (ветви A/V/D, порядок модели Yeoh, связи контуров), структура
  выбирается случайно — одно семейство даёт много разных графов.

Истинный граф — объявленные родители, поэтому тест `test_team_family_ground_truth` численно проверяет, что каждая
формула использует **только** своих родителей (сдвиг не-предка не меняет узел).
""")

code(r"""
info = pd.DataFrame([
    ("maxwell", "gkarpeev/fda_lab3", "связанные контуры считыватель–метка (M, R_m, S_m, E_2) и дисперсия Зельмейера"),
    ("yeoh", "VseMeshkov/lab3_intsystems", "гиперупругая модель Yeoh, P(λ), порядок 1–3"),
    ("wave", "mikhmed-nabiev/WavePropagation", "u_tt = c(x)²Δu + f и реакция–диффузия (ветка lab3)"),
    ("acoustic", "Chessmatus/navie-stocks-aero", "акустика в неоднородной среде p_tt = K∂_i(ρ⁻¹∂_i p) ± затухание/реакция"),
    ("burgers", "TeoSable/fda_lab3", "u_t = −θ_A(∇u)u + θ_Vν Δu − θ_D u, 7 наборов ветвей"),
    ("navier", "ILIAHHne63/lab3", "импульс Навье–Стокса; корни — обтекание цилиндра Re=100 или случайные поля"),
    ("quarter_car", "RubtsovDN/Mass-Spring", "Quanser 2-DOF: кузов, колесо, шина"),
], columns=["семейство", "репозиторий", "модель"]).set_index("семейство")
pools = ROOT / "data" / "pools"
if pools.exists():
    stats = {}
    for f in FAMILIES:
        c = collection.Collection.load(pools / f"{f}_train.npz")
        s = c.summary()[f]
        stats[f] = dict(моделей=s["models"], выборок=s["samples"], столбцов=round(s["columns_mean"], 1),
                        рёбер=round(s["edges_mean"], 1))
    stats = pd.DataFrame(stats).T
    display(info.join(stats, how="right").fillna("первая версия"))
else:
    display(info)
""")

code(r"""
rng = np.random.default_rng(4)
examples = {"rlc": sources.rlc_case(rng, n=200), "euler": sources.euler_case(rng, n=200, grid=16),
            "random": sources.random_case(rng, n_vars=8), "maxwell": ts.maxwell_circuit_case(rng),
            "yeoh": ts.yeoh_case(rng), "wave": ts.wave_case(rng), "acoustic": ts.acoustic_case(rng),
            "burgers": ts.burgers_case(rng, branches="AVD"), "navier": ts.navier_case(rng, real=True),
            "quarter_car": ts.quarter_car_case(rng)}
fig = schemes.families_figure(examples)
fig.savefig(FIG / "collection_families.png"); plt.show()
""")

md(r"""
**Реальные данные.** Для семейства `navier` корни берутся из численного решения обтекания цилиндра (Nektar++, Re = 100,
данные Raissi et al., 2019, использованные ILIAHHne63 в ЛР 2/3). Проверка: по производным пятиточечной схемы
уравнение импульса с $\beta=1,\ \nu=0.01$ выполняется в данных с $R^2$:
""")

code(r"""
d = ts.load_cylinder_wake()
pred = -(d["u"] * d["u_x"] + d["v"] * d["u_y"]) - d["p_x"] + 0.01 * (d["u_xx"] + d["u_yy"])
print(f"{len(pred)} точек, R² = {1 - np.var(d['u_t'] - pred) / np.var(d['u_t']):.5f}")
""")

md(r"""
В обучающих выборках `navier` коэффициенты $\beta,\nu$ случайные, а $u_t$ вычисляется по формуле. Отдельный внешний
случай `cylinder_wake` использует **измеренное** $u_t$ (как измеренное давление The Well в первой версии) — его сеть не видела.
""")

# ============================================================================
md(r"""
## 3. Perceiver для структуры SCM

**Чем мешал формат первой версии.** Сеть первой версии принимала не данные, а 10 признаков столбца и 13 признаков пары,
которые нужно было придумать (и под каждое новое семейство — проверить, что их хватает: для Эйлера понадобились
корреляции логарифмов). Таблица дополнялась нулями до $N=12$ столбцов — это нужно только для пакетной обработки,
но сами признаки и есть «изобретение велосипеда» под формат.

**Идея Perceiver** (Jaegle et al., 2021): вход любой природы — множество токенов; небольшой латентный массив
$z\in\mathbb R^{L\times d}$ многократно читает вход перекрёстным вниманием, стоимость $O(L\cdot M)$ вместо $O(M^2)$.
В нашей задаче токен — **одна ячейка** $x_{tj}$ (строка $t$ какого-то режима, столбец $j$):
""")

code(r"""
schemes.perceiver_scheme(); plt.savefig(FIG / "arch_perceiver.png"); plt.show()
""")

md(r"""
* **Идентичность столбца** $\mathrm{id}_j$ — случайный гауссов вектор, новый при каждом проходе: сеть не может
  запомнить «столбец 3 — причина столбца 5», прогноз эквивариантен к перестановке столбцов (тест
  `test_perceiver_permutation_equivariance`), число столбцов любое (тест на 17 столбцах при обучении на ≤ 12).
* **Внимание внутри строки** — единственное место, где ячейки одной строки видят друг друга: без него множество ячеек
  теряло бы совместное распределение, а значит, и зависимости.
* **Флаги режима** у ячейки: строка наблюдательная / под $do$ этого столбца / под $do$ другого столбца — то, что знает и
  первая версия; никакой статистики, только числа (стандартизованные по наблюдательному режиму).
* **Узкое место на длинной оси.** Столбцов ≤ 12, а строк — сотни в 13 режимах: в модели ≈ 1250 ячеек на выборку
  (32 наблюдательные строки и по 6 строк на режим $do$).
* **Последовательность графов.** На каждой итерации латенты дочитывают ячейки и декодируются запросами пар
  (Perceiver IO, Jaegle et al., 2022); запрос пары получает $\Gamma_{k-1}$ — уточнение предыдущего прогноза.
* **Обученное вложение интервенций** (`pair_pool=True`) — для пары $(i,j)$ к запросу добавляется разность средних
  *обученных* токенов столбца $i$ под $do(X_j)$ и в наблюдении: это MMD-подобное сравнение распределений с обучаемыми
  признаками — обучаемый аналог критерия ЛР 2, без ручной статистики.
* **Гибрид** (`hybrid=True`) — тот же Perceiver, к запросам столбцов и пар добавлены ручные признаки первой версии:
  абляция «сколько стоит отказ от критерия ЛР 2» (обучался 12 эпох вместо 20 — см. кривые обучения).

Для сравнения — первая версия:
""")

code(r"""
schemes.loop_scheme(); plt.savefig(FIG / "arch_loop.png"); plt.show()
schemes.comparison_scheme(); plt.savefig(FIG / "arch_comparison.png"); plt.show()
""")

code(r"""
models = {}
for name in ["loop_all", "perceiver_L64_K4", "perceiver_pool_L64_K4", "perceiver_hybrid_L64_K4", "loop_base"]:
    if (RUNS / f"{name}.pt").exists():
        models[name] = load(RUNS / f"{name}.pt")
pd.DataFrame({n: dict(параметров=sum(p.numel() for p in m.parameters()),
                      итераций=m.cfg.loops,
                      латентов=getattr(m.cfg, "latents", "—"),
                      эпох=len(h), минут_обучения=round(h[-1].get("time_s", np.nan) / 60, 1))
              for n, (m, h) in models.items()}).T
""")

# ============================================================================
md(r"""
## 4. Эксперименты

Все модели обучаются одной целевой функцией первой версии (BCE + сложность + устойчивость к интервенциям +
ацикличность), оценка — на отложенных моделях каждого семейства (75–135 моделей × 2 вида). Метрика по умолчанию —
F1 ориентированных рёбер графа $[\Gamma_K\ge 0.5]$ (быстро считается для всех запусков и итераций); для трёх главных
моделей дополнительно — DAG из ЦЛП ЛР 3 (до 5 родителей: у узлов $di_1$, $F_x$, $(u\cdot\nabla)u$ их 4–5).
""")

code(r"""
thr = pd.read_csv(V2 / "threshold_all.csv")
hist = pd.read_csv(V2 / "histories.csv")
last = thr[thr.loop == thr.groupby("run").loop.transform("max")]
print("запусков:", thr.run.nunique())
""")

md(r"""
### 4.1 Кривые обучения
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for c, r in zip(SERIES, ["loop_base", "loop_all", "perceiver_L64_K4", "perceiver_pool_L64_K4", "perceiver_hybrid_L64_K4"]):
    h = hist[hist.run == r]
    if h.empty:
        continue
    f1 = [c_ for c_ in h.columns if c_.startswith("val_f1_loop")]
    axes[0].plot(h.epoch, h.train_total, color=c, lw=2, label=f"{r} train")
    axes[0].plot(h.epoch, h.val_total, color=c, lw=2, ls="--", label=f"{r} val")
    axes[1].plot(h.epoch, h[f1].ffill(axis=1).iloc[:, -1], color=c, lw=2, label=r)
axes[0].set(xlabel="эпоха", ylabel="потери", title="потери (сплошная — обучение, пунктир — валидация)")
axes[1].set(xlabel="эпоха", ylabel="F1 валидации, последняя итерация", title="F1 на валидации")
axes[0].legend(fontsize=7, ncol=2); axes[1].legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "v2_training.png"); plt.show()
""")

md(r"""
### 4.2 H1: разнообразие данных и перенос на незнакомую физику

Leave-one-project-out: для каждого семейства команды $F$ петлевой трансформер обучается на семействах первой версии
**и шести других** семействах команды, а тестируется на $F$ — физике, которой он не видел. Контроль — та же модель,
обученная только на семействах первой версии. **Объём обучения одинаковый** (4600 выборок), меняется только разнообразие.
""")

code(r"""
team = list(ts.TEAM_FAMILIES)
base_last = last[(last.run == "loop_base")]
rows = {}
for f in team:
    lopo = last[(last.run == f"loop_lopo_{f}") & (last.family == f)]
    b = base_last[base_last.family == f]
    if len(lopo) and len(b):
        rows[f] = {"F1 только v1-семейства": b.f1.mean(), "F1 v1 + 6 семейств команды": lopo.f1.mean(),
                   "SHD только v1": b.shd.mean(), "SHD v1 + 6": lopo.shd.mean()}
h1 = pd.DataFrame(rows).T
h1["ΔF1"] = h1.iloc[:, 1] - h1.iloc[:, 0]
h1.loc["среднее"] = h1.mean()
display(h1.round(3))

fig, ax = plt.subplots(figsize=(10, 3.8))
x = np.arange(len(team))
hh = h1.drop("среднее")
ax.bar(x - 0.2, hh.iloc[:, 0], 0.38, color=P["grid"], label="обучение: rlc, euler, random")
ax.bar(x + 0.2, hh.iloc[:, 1], 0.38, color=P["blue"], label="обучение: + 6 других семейств команды")
ax.set_xticks(x, list(hh.index)); ax.set_ylabel("F1 на незнакомом семействе"); ax.set_ylim(0, 1)
ax.set_title("H1: перенос на физику, которой не было в обучении (одинаковый объём данных)")
ax.legend(fontsize=8, loc="lower right")
fig.tight_layout(); fig.savefig(FIG / "v2_h1_lopo.png"); plt.show()
""")

code(r"""
# переобучение: разрыв между потерями обучения и валидации в конце обучения
gap = {}
for r in ["loop_base", "loop_all"]:
    h = hist[hist.run == r]
    if len(h):
        tail = h.tail(5)
        gap[r] = dict(train=tail.train_total.mean(), val=tail.val_total.mean(),
                      разрыв=tail.val_total.mean() - tail.train_total.mean(),
                      лучшая_эпоха_val=int(h.loc[h.val_total.idxmin(), "epoch"]), эпох=len(h))
pd.DataFrame(gap).T.round(3)
""")

md(r"""
### 4.3 H2: Perceiver на сырых ячейках против ручных признаков
""")

code(r"""
main = ["loop_all", "perceiver_L64_K4", "perceiver_pool_L64_K4", "perceiver_hybrid_L64_K4"]
FAM = list(FAMILIES)
tab = last[last.run.isin(main)].pivot_table(index="family", columns="run", values="f1").reindex(FAM)
tab = tab[[m for m in main if m in tab.columns]]
tab.loc["среднее"] = tab.mean()
display(tab.round(3))

fig, ax = plt.subplots(figsize=(12, 3.8))
x = np.arange(len(FAM))
w = 0.8 / len(tab.columns)
for k, (m, c) in enumerate(zip(tab.columns, [P["orange"], P["blue"], P["aqua"], P["violet"]])):
    ax.bar(x + (k - (len(tab.columns) - 1) / 2) * w, tab.loc[FAM, m].to_numpy(), w * 0.92, color=c, label=m)
ax.set_xticks(x, FAM, rotation=20); ax.set_ylim(0, 1); ax.set_ylabel("F1, $[\\Gamma_K\\geq 0.5]$")
ax.set_title("H2: все модели обучены на всей расширенной коллекции")
ax.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.22))
fig.tight_layout(); fig.savefig(FIG / "v2_h2_families.png"); plt.show()
""")

code(r"""
ilp = pd.concat([pd.read_csv(p) for p in sorted(V2.glob("ilp_*.csv"))]) if list(V2.glob("ilp_*.csv")) else None
if ilp is not None:
    t = ilp.groupby("run")[["f1", "shd", "precision", "recall", "skeleton_f1"]].mean()
    display(t.round(3))
    display(ilp.pivot_table(index="family", columns="run", values="shd").reindex(list(FAMILIES)).round(2))
""")

code(r"""
# влияние интервенций: F1 по доле столбцов с do
d = last[last.run.isin(main)].copy()
d["доля do"] = pd.cut(d.frac_do, [-0.01, 0.0, 0.5, 1.0], labels=["0", "(0, ½]", "(½, 1]"])
d.pivot_table(index="доля do", columns="run", values="f1", observed=True).round(3)
""")

md(r"""
### 4.4 H3: большой латентный массив и одна итерация
""")

code(r"""
grid = last[last.run.str.startswith("grid_L")].copy()
grid["L"] = grid.run.str.extract(r"L(\d+)").astype(int)
grid["K"] = grid.run.str.extract(r"K(\d+)").astype(int)
heat = grid.pivot_table(index="L", columns="K", values="f1")
display(heat.round(3))
loop_small = last[last.run == "grid_loop"].f1.mean() if (last.run == "grid_loop").any() else np.nan
print(f"петлевой трансформер на том же подмножестве: F1 = {loop_small:.3f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
im = axes[0].imshow(heat.values, cmap="Blues", vmin=np.nanmin(heat.values) - 0.05, vmax=np.nanmax(heat.values))
for i in range(heat.shape[0]):
    for j in range(heat.shape[1]):
        axes[0].text(j, i, f"{heat.values[i, j]:.3f}", ha="center", va="center", fontsize=11)
axes[0].set_xticks(range(heat.shape[1]), [f"K = {k}" for k in heat.columns])
axes[0].set_yticks(range(heat.shape[0]), [f"L = {l}" for l in heat.index]); axes[0].grid(False)
axes[0].set_title("F1 (3000 выборок, 12 эпох)")
it = thr[thr.run.str.match(r"grid_L\d+_K4")].groupby(["run", "loop"]).f1.mean().unstack(0)
for c, r in zip([P["aqua"], P["blue"], P["violet"]], it.columns):
    axes[1].plot(it.index, it[r], marker="o", color=c, lw=2, label=r)
for c, r in zip([P["aqua"], P["blue"], P["violet"]], [f"grid_L{l}_K1" for l in (16, 64, 256)]):
    v = last[last.run == r].f1.mean()
    axes[1].axhline(v, color=c, ls=":", lw=1.5)
axes[1].set(xlabel="итерация k", ylabel="F1 $\\Gamma_k$", title="по итерациям (точки — K=4, пунктир — K=1)")
axes[1].set_xticks([1, 2, 3, 4]); axes[1].legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "v2_h3_grid.png"); plt.show()
""")

md(r"""
Сетка на 3000 выборках × 12 эпох почти не различает конфигурации: при таком бюджете Perceiver выучивает только
грубый прогноз. Поэтому H3 проверяется ещё и на **всей** коллекции для лучшего Perceiver (`pair_pool`):
$L=256,\ K=1$ и $L=16,\ K=1$ (8 эпох) против $L=64,\ K=4$ — сравнение при равном числе эпох; плюс вклад итераций
в главных моделях.
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for c, r, lab in zip([P["blue"], P["violet"], P["aqua"]],
                     ["perceiver_pool_L64_K4", "h3full_pool_L256_K1", "h3full_pool_L16_K1"],
                     ["L=64, K=4 (20 эпох)", "L=256, K=1 (8 эпох)", "L=16, K=1 (8 эпох)"]):
    h = hist[hist.run == r]
    if len(h):
        f1 = [c_ for c_ in h.columns if c_.startswith("val_f1_loop")]
        axes[0].plot(h.epoch, h[f1].ffill(axis=1).iloc[:, -1], marker="o", ms=3, color=c, lw=2, label=lab)
axes[0].set(xlabel="эпоха", ylabel="F1 валидации (последняя итерация)", title="H3 на всей коллекции, Perceiver + do-вложение")
axes[0].legend(fontsize=8)
per_it = thr[thr.run.isin(["loop_all", "perceiver_L64_K4", "perceiver_pool_L64_K4"])].groupby(["run", "loop"]).f1.mean().unstack(0)
for c, r in zip([P["orange"], P["green"], P["blue"]], per_it.columns):
    axes[1].plot(per_it.index, per_it[r], marker="o", color=c, lw=2, label=r)
axes[1].set(xlabel="итерация k", ylabel="F1 $\\Gamma_k$ (тест)", title="вклад итераций")
axes[1].set_xticks([1, 2, 3, 4]); axes[1].legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "v2_h3_full.png"); plt.show()
h3full = {r: last[last.run == r].f1.mean() for r in ["perceiver_pool_L64_K4", "h3full_pool_L256_K1", "h3full_pool_L16_K1"]
          if (last.run == r).any()}
display(per_it.round(3).T)
print("тест F1:", {k: round(v, 3) for k, v in h3full.items()})
""")

md(r"""
### 4.5 H4: графы больше, чем в обучении

100 случайных SCM с 14–20 переменными; после аугментации (удаление до 2 столбцов) в выборках 12–20 столбцов, в обучении было ≤ 12. Петлевой трансформер технически тоже работает на любом $N$
(признаки считаются для любого числа столбцов), Perceiver — по построению.
""")

code(r"""
h4 = pd.read_csv(V2 / "h4_big.csv")
h4l = h4[h4.loop == h4.groupby("run").loop.transform("max")].copy()
h4l["столбцов"] = pd.cut(h4l.n_vars, [11, 14, 17, 20])
display(h4l.pivot_table(index="столбцов", columns="run", values="f1", observed=True).round(3))
r_small = last[last.run.isin(h4l.run.unique()) & (last.family == "random")].groupby("run").f1.mean()
print("для сравнения, random с 4–12 столбцами:", r_small.round(3).to_dict())
""")

# ============================================================================
md(r"""
## 5. Прогноз на реальных случаях: последовательность графов

Четыре выборки, которых не было в обучении: цепь ЛР 3, задача Римана ANU 3, кадры The Well и обтекание цилиндра
с измеренным $u_t$. Прогноз делает **лучшая модель по H2** — петлевой трансформер, обученный на расширенной коллекции
(`loop_all`); для сравнения рядом — лучший Perceiver.
Верхний ряд — скелет $\max(\Gamma_k,\Gamma_k^\top)\ge\tau$, нижний — $Z_k=\mathrm{ILP}(\Gamma_k)$: зелёное — верное ребро,
красное — лишнее, оранжевое — обратное, серое — пропущенное.
""")

code(r"""
special = collection.special_cases(n=1000)
PERC = max([m for m in ("perceiver_L64_K4", "perceiver_pool_L64_K4") if m in models],
           key=lambda m: last[last.run == m].f1.mean())
perc = models[PERC][0]
loop = models["loop_all"][0]
print("лучший Perceiver:", PERC)
fcs = {}
for name, case in special.items():
    for tag, targets in (("все do", case.variables), ("без do", [])):
        v = augment.view(case, targets)
        fcs[(name, tag, "perceiver")] = pipeline.forecast(perc, v, draws=4)
        fcs[(name, tag, "loop")] = pipeline.forecast(loop, v)
rows = []
for (name, tag, m), fc in fcs.items():
    rows.append(dict(случай=name, режим=tag, модель=m, **{f"SHD k={k + 1}": x["shd"] for k, x in enumerate(fc.metrics)}))
pd.DataFrame(rows).set_index(["случай", "режим", "модель"])
""")

code(r"""
for name in ("cylinder_wake", "anu3"):
    for tag in ("без do", "все do"):
        fc = fcs[(name, tag, "loop")]
        fig = plotting.draw_sequence(fc, title=f"{name}: {tag}, петлевой трансформер (расширенная коллекция)")
        fig.savefig(FIG / f"v2_sequence_{name}{'_no_do' if tag == 'без do' else ''}.png"); plt.show()
""")

code(r"""
fc = fcs[("cylinder_wake", "все do", "perceiver")]
fig = plotting.draw_sequence(fc, title=f"cylinder_wake: все do, {PERC}")
fig.savefig(FIG / "v2_sequence_cylinder_wake_perceiver.png"); plt.show()
""")

# ============================================================================
md(r"""
## 6. Что «видят» латенты

Веса перекрёстного внимания латентов лучшего Perceiver на ячейки обтекания цилиндра (все интервенции). Слева — масса внимания каждого
латента по столбцам на последней итерации, справа — доля внимания на наблюдательные строки и на каждый блок $do$ по итерациям.
""")

code(r"""
case = augment.view(special["cylinder_wake"], special["cylinder_wake"].variables)
fig = plotting.draw_latent_attention(perc, case, pipeline.case_batch(case), title="cylinder_wake:")
fig.savefig(FIG / "v2_latent_attention.png"); plt.show()
""")

# ============================================================================
md(r"""
## 7. Модель на спрогнозированном графе: обтекание цилиндра

По графу $Z_K$ настраиваются уравнения (как в первой версии, `scmformer/fitting.py`, жадный выбор термов).
Для узла $u_t$ с родителями $(u\cdot\nabla)u,\ p_x,\ \Delta u$ уравнение линейное, и его коэффициенты — физические
параметры: $-\beta$, $-1/\rho$ и $\nu$ (истина: $\beta=1,\ \rho=1,\ \nu=0.01$).
""")

code(r"""
fc = fcs[("cylinder_wake", "все do", "loop")]
print("ребра в u_t:", sorted(p for p, c in fc.final if c == "u_t"))
for c_, e in fc.fits[-1].items():
    print("  ", e, f"(R² = {e.r2:.5f})")
display(fc.parameters().round(5))
""")

code(r"""
# устойчивость: уравнение u_t, настроенное по наблюдательным данным, на режимах do(adv) и do(lap)
eqs = fc.fits[-1]
for target in ("adv", "lap", "p_x"):
    df_do = special["cylinder_wake"].regimes[regime_name(target)]
    pr = fitting.predict({"u_t": eqs["u_t"]}, df_do, chain=False)
    print(f"под do({target}):  R²(u_t) = {fitting.r2_table(pr, df_do)['u_t']:.4f}")
""")

# ============================================================================
md(r"""
## 8. Выводы

Выводы записаны по таблицам этого запуска (числа в ячейках выше; сводка — `results/v2/summary_v2.json`).

**H1 (расширенная коллекция) — подтверждена.**
* При **одинаковом объёме** обучения (4600 выборок) добавление шести семейств команды повышает F1 на незнакомом
  седьмом семействе **во всех 7 случаях**: в среднем 0.514 → 0.635 (от +0.03 у `maxwell` до +0.24 у `burgers`), SHD 10.8 → 7.2.
  Модель учится не «уравнениям RLC и Эйлера», а признакам причинности, которые переносятся на новую физику.
* Переобучение меньше: разрыв потерь валидации и обучения 0.235 → 0.173.
* Модель на всей коллекции (`loop_all`): DAG через ЦЛП — F1 0.840, SHD 2.5 по всем 10 семействам (модель первой версии
  на тех же тестах — 0.632 / 7.4). Старые семейства не пострадали: rlc 0.862 → 0.860, random 0.771 → 0.769, euler 0.910 → 0.884.

**H2 (Perceiver вместо ручных признаков) — при нашем бюджете не подтверждена.**
* F1 $[\Gamma_K\ge0.5]$: Perceiver на сырых ячейках **0.456**, с обучаемым do-вложением **0.565**, гибрид с ручными
  признаками **0.686** против **0.848** у петлевого трансформера (DAG через ЦЛП: 0.440 / 0.548 / 0.665 против 0.840).
  Отставание есть в каждом из 10 семейств.
* Без интервенций Perceiver почти не находит рёбер (F1 0.03 против 0.59): по наблюдательным данным причинность видна
  только в тонких свойствах совместного распределения (нелинейность, условные независимости), а их латентный массив не выучил.
* Почему: (1) **бюджет** — 20 эпох на 11.6 тыс. выборок на CPU; амортизированные модели такого рода обучают на
  непрерывном потоке симуляций на порядки большего объёма (Lorch et al., 2022); (2) **узкое место не там**: внимание
  латентов почти равномерно (раздел 6) — латенты усредняют ячейки, а прогноз нужен *для каждой пары* столбцов;
  даже с теми же ручными признаками (гибрид) Perceiver уступает петлевому трансформеру 0.16, потому что признак пары
  проходит через 64 латента, а в петлевом трансформере он прямо смещает внимание пары; (3) самый полезный элемент —
  обучаемое do-вложение (+0.11 к чистому Perceiver): сравнение распределений под $do(X_j)$ и в наблюдении нужно
  сети, и проще дать его явно (обучаемым или как критерий ЛР 2), чем ждать, что латенты выведут его сами.
* Свобода формата входа действительно есть (один код для 10 семейств и для 20 столбцов), но **её давал и петлевой
  трансформер**: его признаки определены для любого числа столбцов, дополнение нулями до $N=12$ нужно только для пакетов.

**H3 (большой латентный вектор — граф за одну итерацию) — не подтверждена.**
* Размер латентного массива не важен: на всей коллекции $L=16,\ K=1$; $L=256,\ K=1$ и $L=64,\ K=4$ дают одно и то же
  (F1 валидации после 8 эпох 0.585 / 0.594 / 0.585; на сетке 3000 выборок все шесть конфигураций ≈ 0.38).
* Граф за одну итерацию Perceiver выдаёт и так: $\Gamma_1$ не хуже $\Gamma_4$ (0.564 и 0.563) — итерации ему ничего
  не дают, потому что вход между итерациями не меняется. В петлевом трансформере итерации полезны (0.783 → 0.844):
  каждая петля убирает слабые пары из маски внимания и меняет то, что видит следующая.

**H4 (независимость от размерности) — формально да, по качеству нет.** На графах с 12–20 столбцами Perceiver работает,
но теряет больше (0.36 → 0.21, с do-вложением 0.48 → 0.40), чем петлевой трансформер (0.77 → 0.73).

**Реальные данные.** Петлевой трансформер на расширенной коллекции восстанавливает все четыре внешних случая
с интервенциями точно (SHD 0), включая обтекание цилиндра, которого не было в обучении; без интервенций последовательность
графов работает: ANU 3 — SHD 12 → 1 → 1 → 0, цилиндр — 2 → 0. По графу цилиндра восстанавливается уравнение
$u_t=-0.9989\,(u\cdot\nabla)u-0.9997\,p_x+0.00994\,\Delta u$ (истина $\beta=1,\ \rho=1,\ \nu=0.01$), $R^2=0.998$,
и оно устойчиво под интервенциями ($R^2\approx0.998$ под $do$ каждого родителя).

**Итог.** Основной моделью остаётся петлевой трансформер, обученный на расширенной коллекции. Perceiver оставлен
в пакете как проверенная альтернатива с понятными направлениями: больше данных и GPU, обучаемое do-вложение,
латенты, привязанные к парам столбцов.

**Ограничения.** Семейства команды — SCM на ячейках по уравнениям, а не измерения; гибрид обучен 12 эпох вместо 20
(по кривым он ещё рос); сетка $L\times K$ на малом подмножестве недообучена — поэтому H3 проверена и на всей коллекции.

### Источники

1. A. Jaegle, F. Gimeno, A. Brock, A. Zisserman, O. Vinyals, J. Carreira. Perceiver: general perception with iterative attention. *ICML* 2021.
2. A. Jaegle et al. Perceiver IO: a general architecture for structured inputs & outputs. *ICLR* 2022.
3. A. Vaswani et al. Attention is all you need. *NeurIPS* 2017.
4. M. Dehghani et al. Universal Transformers. *ICLR* 2019.
5. L. Lorch, S. Sussex, J. Rothfuss, A. Krause, B. Schölkopf. Amortized inference for causal structure learning. *NeurIPS* 2022.
6. N. R. Ke et al. Learning to induce causal structure. *ICLR* 2023.
7. X. Zheng, B. Aragam, P. Ravikumar, E. P. Xing. DAGs with NO TEARS. *NeurIPS* 2018.
8. M. Raissi, P. Perdikaris, G. E. Karniadakis. Physics-informed neural networks. *J. Comput. Phys.* 378, 2019 (данные обтекания цилиндра).
9. R. Ohana et al. The Well: a large-scale collection of diverse physics simulations for machine learning. *NeurIPS D&B* 2024.
10. Репозитории команды: gkarpeev/fda_lab3, VseMeshkov/lab3_intsystems, mikhmed-nabiev/WavePropagation (lab3),
    Chessmatus/navie-stocks-aero, TeoSable/fda_lab3, ILIAHHne63/lab3, RubtsovDN/Mass-Spring.
11. Код ЛР 1–3: `RLC.lab` (пакет `rlcfreq`), `euler-quadrants-lab` (пакет `euler_lab`); первая версия ЛР 4 — `lab4_loop_transformer.ipynb`.
""")

code(r"""
summary = dict(
    h1_lopo=h1.round(4).to_dict(orient="index"),
    h2_threshold=tab.round(4).to_dict(),
    h2_ilp=(ilp.groupby("run")[["f1", "shd"]].mean().round(4).to_dict(orient="index") if ilp is not None else None),
    h3_grid=heat.round(4).to_dict(), h3_full={k: round(v, 4) for k, v in h3full.items()},
    h3_per_iteration=per_it.round(4).to_dict(), h3_loop_same_subset=None if np.isnan(loop_small) else round(float(loop_small), 4),
    h4=h4l.groupby("run").f1.mean().round(4).to_dict(),
    special={f"{n} | {t} | {m}": [x["shd"] for x in fc.metrics] for (n, t, m), fc in fcs.items()},
    cylinder_equation=str(fcs[("cylinder_wake", "все do", "loop")].fits[-1].get("u_t")),
    runtime_s=time.perf_counter() - T_START)
(V2 / "summary_v2.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str))
print(json.dumps({k: summary[k] for k in ("h2_ilp", "h4", "runtime_s")}, ensure_ascii=False, indent=1))
""")

# ============================================================================
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
for k, c in enumerate(nb["cells"]):
    c["id"] = f"lab4v2-{k:02d}"
OUT.parent.mkdir(exist_ok=True)
OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf8")
print("cells:", len(cells), "->", OUT)
