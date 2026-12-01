#!/usr/bin/env python3
"""Build notebooks/lab4_v3_feature_perceiver.ipynb (lab 4, third and final version).

Usage:  python tools/build_notebook_v3.py
The text of the report lives here; the code – in scmformer/, the training – in scripts/.
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "notebooks" / "lab4_v3_feature_perceiver.ipynb"
CONCLUSIONS = Path(__file__).resolve().parent / "v3_conclusions.md"
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n")})


# ============================================================================
md(r"""
# Лабораторная работа 4, версия 3 (финальная). Feature Perceiver и причинный граф реальных данных

Итог второй версии: Perceiver на **сырых ячейках** (≈ 1000 токенов на выборку, случайные идентификаторы столбцов)
обучается медленно и уступает петлевому трансформеру (F1 0.46–0.57 против 0.85), поэтому гипотеза H2
(«Perceiver может заменить петлевой трансформер») не подтвердилась. В третьей версии проверяются три предложения:

| № | предложение | что сделано | гипотеза |
|:--|:--|:--|:--|
| 1 | Perceiver на **10 + 13 признаках** петлевого трансформера: признаки столбцов и пар входят в перекрёстное внимание через MLP; большой латентный массив v2 сохранить как замороженные веса | `scmformer/feature_perceiver.py`: на 1-й итерации латенты читают $N$ токенов столбцов, на следующих — $N^2$ токенов пар с $\Gamma_{k-1}$; `latent0` и латентный блок взяты из `perceiver_pool_L64_K4.pt` и заморожены | **H5** с компактными признаками Perceiver обучается быстро и достигает уровня петлевого трансформера (H2 в новой постановке); **H6** замороженные латенты v2 переиспользуемы — не хуже обученных с нуля; **H7** итерации Perceiver теперь полезны |
| 2 | подробные схемы: каждая размерность, каждая функция со входом и выходом | раздел 2: схема конвейера, таблица всех 23 признаков, послойная схема модели, блок внимания, функция потерь и **таблица форм, снятая с реального прохода** | — |
| 3 | граф причинности для `cardekho.csv` (категориальные признаки — one-hot) лучшей моделью, без интервенций | раздел 7: подготовка данных, выбор модели по тесту *без интервенций*, последовательность графов, сравнение с ожиданиями и с алгоритмом PC | правильного ответа нет — сравниваем с реальностью |

**Содержание**
1. Окружение и тесты
2. Подробные схемы: конвейер, признаки, Feature Perceiver, внимание, потери, формы тензоров
3. Данные третьей версии
4. Обучение: скорость и кривые
5. Результаты: H5–H7, широкие графы, тест без интервенций
6. Последовательность графов на внешнем случае
7. CarDekho: причинный граф подержанных автомобилей
8. Выводы и источники

Обучение (≈ 2.5 ч на 2 ядрах CPU) вынесено в скрипты; ноутбук загружает сохранённые модели и таблицы
из `results/` и сам считает прогнозы для отдельных выборок и для CarDekho.
""")

md(r"""
## 1. Окружение

Как в предыдущих версиях: локально папки ЛР 1–3 (`rlc_project/RLC.lab`, `euler-quadrants-lab`) лежат рядом,
в Colab они клонируются с GitHub. Для сравнения с классическим методом нужен `causal-learn` (алгоритм PC).
Воспроизведение с нуля:

```bash
python scripts/build_data_v3.py                        # пулы признаков, 11 семейств, ≈ 8 мин
python scripts/run_v3.py --run v3_frozen  --epochs 20  # Feature Perceiver, латенты v2 заморожены
python scripts/run_v3.py --run v3_scratch --epochs 20  # то же, латенты с нуля (H6)
python scripts/run_v3.py --run v3_frozen_40 --epochs 20  # ещё 20 эпох v3_frozen (всего 40, как у петлевого)
python scripts/run_v3.py --run loop_v3    --epochs 40  # петлевой трансформер на тех же данных
python scripts/score_v3.py && python scripts/baseline_pc.py   # таблицы results/v3/*.csv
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
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "causal-learn"], check=False)
    DEPS = [Path("/content/RLC.lab"), Path("/content/euler-quadrants-lab/src")]
else:
    DEPS = [ROOT.parent / "rlc_project" / "RLC.lab", ROOT.parent / "euler-quadrants-lab" / "src"]
for p in [ROOT, *DEPS]:
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))
FIG, RES, RUNS = ROOT / "figures", ROOT / "results", ROOT / "results" / "runs"
V2, V3 = RES / "v2", RES / "v3"
FIG.mkdir(exist_ok=True)

import numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt
from IPython.display import display, Markdown
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight", "axes.grid": True,
                     "grid.alpha": 0.25, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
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
from scmformer import augment, collection, features, fitting, graphs, pipeline, plotting, realdata, sources
from scmformer import schemes, schemes_v3
from scmformer.collection import FAMILIES, ALL_FAMILIES
from scmformer.feature_perceiver import FeaturePerceiver, shape_trace
from scmformer.train import load
P = schemes.PALETTE
RUN_COLOR = {"loop_all": P["ink2"], "loop_v3": P["blue"], "v3_frozen": P["violet"], "v3_scratch": P["orange"],
             "v3_frozen_40": P["aqua"], "perceiver_pool_L64_K4": P["yellow"], "PC": P["red"]}
RUN_NAME = {"loop_all": "петлевой, v2 (данные v2)", "loop_v3": "петлевой, данные v3",
            "v3_frozen": "Feature Perceiver, латенты v2 ❄", "v3_scratch": "Feature Perceiver, латенты с нуля",
            "v3_frozen_40": "Feature Perceiver ❄, 40 эпох", "perceiver_pool_L64_K4": "Perceiver v2 (сырые ячейки)",
            "PC": "PC (classic, α = 0.01)"}
RUNS_V3 = [r for r in ["loop_all", "loop_v3", "v3_frozen", "v3_scratch", "v3_frozen_40"] if (RUNS / f"{r}.pt").exists()]
models = {r: load(RUNS / f"{r}.pt")[0] for r in RUNS_V3}
print("модели:", RUNS_V3)
""")

# ============================================================================
md(r"""
## 2. Подробные схемы

Обозначения размерностей во всех схемах: $B$ — батч, $N$ — число столбцов (выборки дополняются до $N=12$,
широкие — до $N=20$), $L=64$ — латенты, $d=64$ — ширина, $H=4$ головы по $d_h=16$, $K=4$ итерации,
$T$ — число строк режима. Парные тензоры индексируются $[i,j]$ = кандидат в ребро $X_j\to X_i$ (строка — потомок,
столбец — родитель), как матрица $Z$ в ЛР 1–3.

### 2.1 Конвейер: функции пакета, их входы и выходы
""")

code(r"""
ax = schemes_v3.pipeline_scheme()
ax.figure.savefig(FIG / "v3_pipeline.png"); plt.show()
""")

md(r"""
### 2.2 Вход сети: 10 признаков столбца и 13 признаков пары

Все признаки вычисляются из самой выборки (`scmformer/features.py`), поэтому один и тот же код работает и на коллекции,
и на новых данных. $z$ — стандартизованный столбец наблюдательного режима, $J_{ij}$ — симметричная KL (критерий Джеффриса
ЛР 2) между распределением $X_i$ в наблюдательном режиме и под $do(X_j)$ в нормальном приближении.
Если интервенций нет (CarDekho), признаки 7–12 пар и 4–7 столбцов равны нулю, и сеть опирается на наблюдательные.
""")

code(r"""
node_desc = {
    "skew": ("коэффициент асимметрии $z_i$, обрезан до ±5, /5", "форма распределения: корни vs. суммы"),
    "kurt": ("эксцесс $z_i$, обрезан до [−2, 10], /10", "тяжёлые хвосты, смеси"),
    "R2": ("$R^2$ регрессии $z_i$ на все остальные: $1-1/(C^{-1})_{ii}$", "насколько столбец объясним"),
    "R2_log": ("то же для $\\log|x|$", "мультипликативные связи"),
    "do_self": ("1, если есть режим $do(X_i)$", "доступность интервенции"),
    "desc_frac": ("доля столбцов с $J_{ki}\\ge 2$ под $do(X_i)$", "оценка числа потомков"),
    "anc_frac": ("доля интервенций, сдвинувших $X_i$", "оценка числа предков"),
    "frac_do": ("доля столбцов с интервенцией (одна на выборку)", "контекст: сколько do"),
    "n_vars": ("$N/12$", "контекст: размер графа"),
    "log_n": ("$\\log T_0 / \\log 1000$", "контекст: объём выборки"),
}
pair_desc = {
    "corr": ("корреляция Пирсона $\\rho(z_i,z_j)$", "наблюдательная"),
    "pcorr": ("частная корреляция из $(C+10^{-3}I)^{-1}$", "наблюдательная"),
    "spearman": ("ранговая корреляция", "наблюдательная"),
    "corr_log": ("корреляция $\\log|x_i|$, $\\log|x_j|$", "наблюдательная"),
    "pcorr_log": ("частная корреляция в логарифмах", "наблюдательная"),
    "corr_x_sq": ("$\\rho(z_i, z_j^2)$", "чётные нелинейности"),
    "corr_sq_x": ("$\\rho(z_i^2, z_j)$", "чётные нелинейности"),
    "J_ij": ("$\\log(1+J_{ij})/5$: сдвиг $X_i$ под $do(X_j)$", "интервенционная (ЛР 2)"),
    "do_j": ("1, если есть $do(X_j)$", "флаг"),
    "J_ji": ("$\\log(1+J_{ji})/5$ — обратное направление", "интервенционная"),
    "do_i": ("1, если есть $do(X_i)$", "флаг"),
    "J_ij>=2": ("правило ЛР 2: $J_{ij}\\ge 2$", "интервенционная"),
    "effect": ("$\\Delta\\bar x_i/\\Delta\\bar x_j$ под $do(X_j)$, обрезан ±5", "полный эффект"),
}
t1 = pd.DataFrame([(k, n, *node_desc[n]) for k, n in enumerate(features.NODE_FEATURES)],
                  columns=["#", "признак столбца g_i", "формула", "зачем"]).set_index("#")
t2 = pd.DataFrame([(k, n, *pair_desc[n]) for k, n in enumerate(features.PAIR_FEATURES)],
                  columns=["#", "признак пары f_ij", "формула", "тип"]).set_index("#")
display(t1); display(t2)
""")

md(r"""
### 2.3 Feature Perceiver слой за слоем

Предложенная архитектура: признаки столбцов и пар превращаются MLP в векторы ширины $d$ и становятся **токенами**,
которые читает латентный массив через перекрёстное внимание. На первой итерации латенты читают $N$ токенов столбцов
(«что за переменные»), на следующих — $N^2$ токенов пар, в каждый из которых добавлен прогноз $\Gamma_{k-1}$
предыдущей итерации («как они зависят друг от друга, с учётом текущей гипотезы»). Пары, выпавшие из скелета
($\max(\Gamma_{ij},\Gamma_{ji})<0.1$), из входа удаляются — так же, как петлевой трансформер сужает маску внимания.
Декодер — Perceiver IO: у каждой упорядоченной пары свой запрос $q_{ij}$, который читает латенты.

**Позиционные эмбеддинги не нужны:** столбец узнаётся по своим признакам $h_i$, пара — по $e_{ij}$; латенты видят
*множество* токенов, поэтому модель точно перестановочно-эквивариантна (тест `test_permutation_equivariance`).
Пунктирные блоки ❄ — `latent0` (64×64) и латентное самовнимание, перенесённые из обученного Perceiver v2 и не обучаемые.
""")

code(r"""
ax = schemes_v3.feature_perceiver_scheme()
ax.figure.savefig(FIG / "v3_arch_feature_perceiver.png"); plt.show()
""")

md(r"""
### 2.4 Блок внимания (используется четыре раза: `read_node`, `read_pair`, `process`, `decode`)
""")

code(r"""
ax = schemes_v3.attention_scheme()
ax.figure.savefig(FIG / "v3_attention.png"); plt.show()
""")

md(r"""
### 2.5 Формы тензоров на реальном проходе

Схема выше нарисована вручную; таблица ниже снята **хуками с настоящего прямого прохода** обученной модели
на двух выборках коллекции ($B=2$, $N=12$, $K=4$), поэтому она проверяет каждую размерность схемы.
Строки повторяются по итерациям: на $k=1$ работает `read_node`, на $k=2..4$ — `gamma_tok` и `read_pair`
(у `read_pair` вход ключей $B\times(1+N^2)\times d = 2\times145\times64$).
""")

code(r"""
test_small = collection.Collection.load(ROOT / "data" / "pools_v3" / "random_test.npz") \
    if (ROOT / "data" / "pools_v3" / "random_test.npz").exists() else collection.build(2, seed=3, mix={"random": 1.0}, raw=False)
fp_name = "v3_frozen" if "v3_frozen" in models else None
fp = models[fp_name] if fp_name else FeaturePerceiver()
b2 = dict(node=test_small.node[:2], pair=test_small.pair[:2], mask=test_small.mask[:2])
trace = shape_trace(fp, b2)
trace["iteration"] = (trace.module == "decode").cumsum().shift(fill_value=0) + 1
pd.set_option("display.max_rows", 80)
display(trace[["iteration", "module", "type", "input", "output", "params", "frozen"]])
groups = {"входные MLP": ("node_in", "pair_in", "child", "parent", "pair_q"),
          "токены Γ / запросы Γ": ("gamma_tok", "prev"), "перекрёстное внимание (чтение)": ("read_node", "read_pair"),
          "латенты ❄": ("latent0", "process"), "декодер": ("decode", "head", "null")}
rows = []
for g, pref in groups.items():
    ps = [(n, p) for n, p in fp.named_parameters() if n.split(".")[0] in pref]
    rows.append((g, sum(p.numel() for _, p in ps), sum(p.numel() for _, p in ps if not p.requires_grad)))
ptab = pd.DataFrame(rows, columns=["группа", "параметров", "из них заморожено"]).set_index("группа")
ptab.loc["всего"] = ptab.sum()
display(ptab)
print("петлевой трансформер:", sum(p.numel() for p in models.get("loop_v3", models.get("loop_all")).parameters()), "параметров")
""")

md(r"""
### 2.6 Для сравнения: петлевой трансформер слой за слоем, и функция потерь (общая для всех моделей)
""")

code(r"""
ax = schemes_v3.loop_detailed_scheme(); ax.figure.savefig(FIG / "v3_arch_loop.png"); plt.show()
ax = schemes_v3.loss_scheme(); ax.figure.savefig(FIG / "v3_loss.png"); plt.show()
""")

# ============================================================================
md(r"""
## 3. Данные третьей версии

Те же десять семейств, что во второй версии (RLC, Эйлер, случайные SCM и семь семейств команды), но **только признаки**
(сырые ячейки больше не нужны) — сборка в 3 раза быстрее. Добавлено одиннадцатое семейство `random_big` — случайные
SCM с **13–20 столбцами**: в v2 модели видели не больше 12 столбцов, а в CarDekho после one-hot их 16.
Широкие пулы хранятся с $N=20$, узкие — с $N=12$; при обучении батчи берутся из одного пула (`train.multi_batches`),
так что узкие выборки не дополняются до 20.
""")

code(r"""
pools = ROOT / "data" / "pools_v3"
if pools.exists():
    rows = {}
    for f in ALL_FAMILIES:
        for split in ("train", "val", "test"):
            p = pools / f"{f}_{split}.npz"
            if p.exists():
                c = collection.Collection.load(p)
                nv, ne = c.mask.sum(1), c.Z.sum((1, 2))
                rows.setdefault(f, {})[split] = len(c)
                if split == "train":
                    rows[f].update({"столбцов (ср.)": nv.mean().round(1), "рёбер (ср.)": ne.mean().round(1),
                                    "N хранения": c.mask.shape[1]})
    dtab = pd.DataFrame(rows).T[["train", "val", "test", "столбцов (ср.)", "рёбер (ср.)", "N хранения"]]
    dtab.loc["всего", ["train", "val", "test"]] = dtab[["train", "val", "test"]].sum()
    display(dtab)
else:
    print("пулы не собраны: python scripts/build_data_v3.py")
""")

# ============================================================================
md(r"""
## 4. Обучение: скорость и кривые

Все модели обучались на одном ядре CPU каждая с одинаковой функцией потерь (раздел 2.6), AdamW + OneCycle.
Для сравнения добавлены кривые v2: Perceiver на сырых ячейках (`perceiver_pool_L64_K4`, 20 эпох)
и петлевой трансформер v2 (`loop_all`, 40 эпох; время v2 измерено на другой машине — сравнимы эпохи, а не секунды).
""")

code(r"""
hist = {}
for r in RUNS_V3 + ["perceiver_pool_L64_K4"]:
    p = RUNS / f"{r}.pt"
    if p.exists():
        ck = torch.load(p, map_location="cpu", weights_only=False)
        hist[r] = pd.DataFrame(ck["history"])
fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
for r, h in hist.items():
    f1 = [c for c in h.columns if c.startswith("val_f1_loop")]
    last = sorted(f1, key=lambda c: int(c.replace("val_f1_loop", "")))[-1]
    kw = dict(color=RUN_COLOR[r], label=RUN_NAME[r], lw=1.8, ls="--" if r in ("loop_all", "perceiver_pool_L64_K4") else "-")
    axes[0].plot(h.epoch, h[last], **kw)
    axes[1].plot(h.time_s / 60, h[last], **kw)
    axes[2].plot(h.epoch, h.val_total, **kw)
axes[0].set(xlabel="эпоха", ylabel="F1 валидации (последняя итерация, Γ ≥ 0.5)", title="качество по эпохам")
axes[1].set(xlabel="минуты (v2 – другая машина)", ylabel="F1 валидации", title="качество по времени")
axes[2].set(xlabel="эпоха", ylabel="функция потерь (валидация)", title="потери", ylim=(0.2, 1.0))
axes[0].legend(fontsize=8, loc="lower right")
fig.savefig(FIG / "v3_training.png"); plt.show()
ttab = pd.DataFrame({RUN_NAME[r]: {"эпох": len(h), "с/эпоха": round(float(h.time_s.iloc[-1] / len(h)), 1),
                                   "F1 валид. (послед.)": round(float(h[[c for c in h.columns if c.startswith('val_f1_loop')][-1]].iloc[-1]), 3),
                                   "эпох до F1 ≥ 0.7": int((h[[c for c in h.columns if c.startswith('val_f1_loop')][-1]] >= 0.7).idxmax() + 1)
                                   if (h[[c for c in h.columns if c.startswith('val_f1_loop')][-1]] >= 0.7).any() else "—"}
                     for r, h in hist.items()}).T
display(ttab)
""")

# ============================================================================
md(r"""
## 5. Результаты

Тест — `data/pools_v3/*_test.npz`: 2200 выборок десяти семейств v2 (с интервенциями, как в коллекции) и 270 широких.
Две метрики графа: порог $\Gamma\ge0.5$ (все выборки, все итерации) и DAG по ILP ЛР 3 (по одному виду модели,
≤ 600 узких + 100 широких выборок). Модель v2 `loop_all` обучена на пулах v2 того же распределения, но без `random_big`.
""")

code(r"""
def read(kind, r):
    f = V3 / f"{kind}_{r}.csv"
    return pd.read_csv(f).assign(run=r) if f.exists() else None

thr = pd.concat([d for r in RUNS_V3 if (d := read("thr", r)) is not None])
last = thr[thr.loop == thr.loop.max()]
fam_tab = last.pivot_table(index="family", columns="run", values="f1").reindex(list(ALL_FAMILIES))[RUNS_V3]
fam_tab.loc["среднее (10 семейств v2)"] = fam_tab.loc[list(FAMILIES)].mean()
v2s = json.loads((V2 / "summary_v2.json").read_text())
fam_tab["perceiver_pool_L64_K4 (v2, тест v2)"] = pd.Series(v2s["h2_threshold"]["perceiver_pool_L64_K4"]).rename(
    {"среднее": "среднее (10 семейств v2)"})
display(fam_tab.rename(columns=RUN_NAME).round(3))
fig, ax = plt.subplots(figsize=(15, 4.2))
w = 0.8 / len(RUNS_V3)
x = np.arange(len(ALL_FAMILIES))
for k, r in enumerate(RUNS_V3):
    ax.bar(x + (k - len(RUNS_V3) / 2 + 0.5) * w, fam_tab.loc[list(ALL_FAMILIES), r], w, color=RUN_COLOR[r], label=RUN_NAME[r])
ax.set_xticks(x, ALL_FAMILIES)
ax.set(ylabel="F1 (Γ ≥ 0.5, последняя итерация)", ylim=(0, 1), title="Качество по семействам (тест v3)")
ax.legend(fontsize=8, ncol=3, loc="lower right")
fig.savefig(FIG / "v3_families.png"); plt.show()
""")

code(r"""
ilp = pd.concat([d for r in RUNS_V3 if (d := read("ilp", r)) is not None])
ilp["набор"] = np.where(ilp.family == "random_big", "широкие (13–20 столбцов)", "10 семейств v2")
itab = ilp.groupby(["run", "набор"])[["f1", "shd", "precision", "recall"]].mean().unstack("набор")
display(itab.rename(index=RUN_NAME).round(3))
""")

md(r"""
### H7: полезны ли итерации?

В v2 Perceiver давал на первой итерации тот же граф, что и на четвёртой: вход между итерациями не менялся.
Теперь вход меняется — после первой итерации латенты читают пары вместе с $\Gamma_{k-1}$.
""")

code(r"""
per_loop = thr[thr.family != "random_big"].groupby(["run", "loop"]).f1.mean().unstack("run")[RUNS_V3]
display(per_loop.rename(columns=RUN_NAME).round(3))
fig, ax = plt.subplots(figsize=(6.5, 3.8))
for r in RUNS_V3:
    ax.plot(per_loop.index, per_loop[r], "o-", color=RUN_COLOR[r], label=RUN_NAME[r])
if "h3_per_iteration" in v2s:
    pv2 = pd.DataFrame(v2s["h3_per_iteration"])
    col = [c for c in pv2.columns if "pool" in c]
    if col:
        ax.plot(pv2.index.astype(int), pv2[col[0]], "o--", color=RUN_COLOR["perceiver_pool_L64_K4"], label=RUN_NAME["perceiver_pool_L64_K4"] + " (v2)")
ax.set(xlabel="итерация k", ylabel="F1 (Γ_k ≥ 0.5)", title="Качество по итерациям", xticks=[1, 2, 3, 4])
ax.legend(fontsize=7.5)
fig.savefig(FIG / "v3_iterations.png"); plt.show()
""")

md(r"""
### Без интервенций — ситуация CarDekho

Отдельный тест: по 30 **новых** моделей каждого из 11 семейств, у каждой только наблюдательный режим
(`experiments.obs_only_cases`). Для ориентира — классический алгоритм PC (causal-learn, тест Фишера, α = 0.01);
неориентированные рёбра CPDAG ориентируются случайно, поэтому для PC честнее смотреть F1 скелета.
Эта таблица — критерий выбора модели для CarDekho.
""")

code(r"""
obs = pd.concat([d for r in RUNS_V3 + ["pc"] if (d := read("obs", r)) is not None] +
                ([pd.read_csv(V3 / "obs_pc.csv").assign(run="PC")] if (V3 / "obs_pc.csv").exists() else []))
obs["набор"] = np.where(obs.family == "random_big", "широкие", "10 семейств v2")
otab = obs.groupby(["run", "набор"])[["f1", "skeleton_f1", "shd"]].mean().unstack("набор")
display(otab.rename(index=RUN_NAME).round(3))
ofam = obs.pivot_table(index="family", columns="run", values="f1").reindex(list(ALL_FAMILIES))
display(ofam.rename(columns=RUN_NAME).round(3))
score = obs[obs.run.isin(RUNS_V3)].groupby("run").f1.mean()
BEST = score.idxmax()
display(Markdown(f"**Лучшая модель без интервенций (средний F1 по 11 семействам): `{BEST}` — {RUN_NAME[BEST]}, "
                 f"F1 = {score.max():.3f}.** Она и используется для CarDekho; для сравнения показан лучший Feature Perceiver."))
fp_runs = [r for r in score.index if r.startswith("v3_")]
SECOND = score[fp_runs].idxmax() if fp_runs else score.drop(BEST).idxmax()
""")

# ============================================================================
md(r"""
## 6. Последовательность графов на внешнем случае

Обтекание цилиндра Re = 100 (Nektar++, данные команды): корни — измеренные поля, а не симуляция коллекции.
Показан лучший Feature Perceiver (новая архитектура этой версии). Строка 1 — скелет, который латенты ещё читают
($A_{k-1}$), строка 2 — $Z_k = \mathrm{ILP}(\Gamma_k)$.
""")

code(r"""
special = collection.special_cases()
cyl = special["cylinder_wake"]
fp_best = models[SECOND] if SECOND in models else fp
for title, case in [("все do", cyl), ("без интервенций", augment.view(cyl, [], None))]:
    fc = pipeline.forecast(fp_best, case, fit=False)
    fig = plotting.draw_sequence(fc, title=f"cylinder_wake, {title}: {RUN_NAME[SECOND]}")
    fig.savefig(FIG / f"v3_sequence_cylinder_{'do' if title == 'все do' else 'no_do'}.png"); plt.show()
""")

# ============================================================================
md(r"""
## 7. CarDekho: причинный граф подержанных автомобилей

`data/cardekho.csv` — 8128 объявлений о продаже подержанных автомобилей в Индии (CarDekho): год выпуска, цена продажи,
пробег, тип топлива, продавец, коробка передач, номер владельца, расход (км/л или км/кг), объём двигателя,
мощность, число мест. **Интервенций нет** — только наблюдательные данные, и истинного графа никто не знает.

### 7.1 Подготовка (`realdata.load_cardekho`)

* `name` удалён (≈ 2000 моделей — идентификатор, а не переменная); `max_power` переведён в число;
* удалены строки без технических данных (≈ 2.7 %) и 5 строк «Test Drive Car»;
* категориальные признаки закодированы **one-hot с опорным уровнем**: самый частый уровень удаляется
  (топливо = Diesel, продавец = Individual, коробка = Manual, владелец = первый). Полный набор индикаторов
  одной категории в сумме равен 1 — это детерминированная линейная зависимость, не причинная, и она ломает частные корреляции;
* больше ничего: признаки сами стандартизуют столбцы и содержат статистики $\log|x|$.
""")

code(r"""
car, info = realdata.load_cardekho(ROOT / "data" / "cardekho.csv")
print({k: v for k, v in info.items() if k != "columns"})
print("столбцы:", info["columns"])
display(car.head())
display(car.describe().T[["mean", "std", "min", "max"]].round(2))
case_car = realdata.cardekho_case(car)
fig, ax = plt.subplots(figsize=(8.5, 7))
C = car.corr()
im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(C)), C.columns, rotation=60, ha="right"); ax.set_yticks(range(len(C)), C.columns)
for i in range(len(C)):
    for j in range(len(C)):
        if i != j and abs(C.iloc[i, j]) >= 0.3:
            ax.text(j, i, f"{C.iloc[i, j]:.1f}", ha="center", va="center", fontsize=6.5,
                    color="white" if abs(C.iloc[i, j]) > 0.6 else "#222")
ax.grid(False); plt.colorbar(im, ax=ax, shrink=0.7); ax.set_title("Корреляции Пирсона (|ρ| ≥ 0.3 подписаны)")
fig.savefig(FIG / "v3_cardekho_corr.png"); plt.show()
""")

md(r"""
### 7.2 Чего можно ожидать — список «здравого смысла»

Это не истинный граф, а ориентир для обсуждения (`realdata.DOMAIN_PRIOR`): связи, которые ожидал бы человек,
знающий рынок подержанных машин. Направление в нём — причинное (год выпуска влияет на цену, а не наоборот).
""")

code(r"""
display(pd.DataFrame(realdata.DOMAIN_PRIOR, columns=["причина", "следствие", "почему"]))
""")

md(r"""
### 7.3 Прогноз лучшей модели: последовательность графов

Модель видит 16 столбцов (больше 12 — поэтому в v3 добавлено семейство `random_big`), только наблюдательный режим.
Граф на каждой итерации — $Z_k=\mathrm{ILP}(\Gamma_k)$ (не более 5 родителей у вершины). Цвет ребра — отношение к списку
ожиданий, толщина — $\Gamma$ ребра; пунктир — ожидаемая связь, которой в прогнозе нет. Вершины сгруппированы:
возраст и использование (синие), техника (зелёные), рынок (оранжевые).
""")

code(r"""
t0 = time.perf_counter()
fc_car = {}
for r in dict.fromkeys([BEST, SECOND]):
    if r in models:
        fc_car[r] = pipeline.forecast(models[r], case_car, fit=False)
print(f"прогнозы: {time.perf_counter() - t0:.0f} с")
fc = fc_car[BEST]
K = len(fc.graphs)
fig, axes = plt.subplots(1, K, figsize=(5.2 * K, 4.6))
for k in range(K):
    h = realdata.draw_real_graph(axes[k], fc.graphs[k], case_car.variables, fc.gammas[k],
                                 title=f"$Z_{k + 1}$ = ILP($\\Gamma_{k + 1}$): {len(fc.graphs[k])} рёбер",
                                 show_missing=False)
fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.05))
fig.suptitle(f"CarDekho, {RUN_NAME[BEST]}: граф по итерациям", fontsize=11)
fig.savefig(FIG / "v3_cardekho_sequence.png"); plt.show()
""")

code(r"""
fig, ax = plt.subplots(figsize=(11, 8.5))
h = realdata.draw_real_graph(ax, fc.final, case_car.variables, fc.gamma,
                             title=f"CarDekho: итоговый граф ({RUN_NAME[BEST]}, итерация {K})")
ax.legend(handles=h, loc="upper left", fontsize=8.5, frameon=False)
fig.savefig(FIG / "v3_cardekho_graph.png"); plt.show()
fig, ax = plt.subplots(figsize=(9, 8))
plotting.draw_gamma(ax, fc.gamma, case_car.variables,
                    title=f"$\\Gamma_{K}$: вероятность ребра $X_j \\to X_i$ ({RUN_NAME[BEST]})")
fig.savefig(FIG / "v3_cardekho_gamma.png"); plt.show()
""")

md(r"""
### 7.4 Сравнение с ожиданиями, с другими моделями и с PC
""")

code(r"""
display(realdata.compare_with_prior(fc.final, fc.gamma, case_car.variables).set_index(["cause", "effect"]))
from scmformer.experiments import pc_baseline
try:
    pc_edges, pc_und = pc_baseline(car, alpha=0.01)
    pc_dir = pc_edges - {(b, a) for a, b in pc_und} - set(pc_und)
except Exception as e:                       # causal-learn не установлен
    print("PC недоступен:", e); pc_edges, pc_und, pc_dir = set(), set(), set()
cmp = {RUN_NAME[r]: realdata.prior_scores(f.final) for r, f in fc_car.items()}
cmp[RUN_NAME["PC"] + ", скелет"] = realdata.prior_scores(pc_edges)
display(pd.DataFrame(cmp).T)
print(f"PC: {len(pc_dir)} ориентированных и {len(pc_und)} неориентированных рёбер (CPDAG)")
""")

code(r"""
# устойчивые рёбра: найдены (в каком-либо направлении) всеми сетями и PC
und = lambda E: {frozenset(e) for e in E}
nets = [und(f.final) for f in fc_car.values()]
common = set.intersection(*nets) if nets else set()
rows = []
for e in sorted(common, key=lambda s: sorted(s)):
    a, b = sorted(e)
    dirs = {RUN_NAME[r]: ("→" if (a, b) in f.final else "←") for r, f in fc_car.items()}
    rows.append({"пара": f"{a} — {b}", **dirs, "PC": "есть" if e in und(pc_edges) else "нет",
                 "в списке ожиданий": "да" if any(e == frozenset((x, y)) for x, y, _ in realdata.DOMAIN_PRIOR) else "нет"})
stab = pd.DataFrame(rows).set_index("пара") if rows else pd.DataFrame()
print(f"рёбер, общих для всех сетей: {len(common)}"); display(stab)
fig, axes = plt.subplots(1, 2, figsize=(18, 7.5))
other = SECOND if SECOND in fc_car else "loop_all"
realdata.draw_real_graph(axes[0], fc_car[other].final, case_car.variables, fc_car[other].gamma,
                         title=f"{RUN_NAME[other]}")
h = realdata.draw_real_graph(axes[1], pc_edges, case_car.variables, None,
                             title=f"PC (α = 0.01; {len(pc_und)} неориентированных рёбер ориентированы случайно)")
fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=9)
fig.savefig(FIG / "v3_cardekho_compare.png"); plt.show()
""")

md(r"""
### 7.5 Модель на спрогнозированном графе: уравнение цены

Как в ЛР 3, по графу подбираются уравнения $f_G(\hat w, x)$: разреженная регрессия каждого столбца на полиномиальную
библиотеку его родителей (`fitting.fit_graph`). Для цены — признак `price` в рупиях; для наглядности показано также
уравнение для $\log$ цены на тех же родителях (стандартная форма для цен).
""")

code(r"""
eqs = fitting.fit_graph(fc.final, car, case_car.variables)
etab = pd.DataFrame([(c, ", ".join(sorted(p for p, ch in fc.final if ch == c)), round(e.r2, 3), str(e))
                     for c, e in eqs.items() if any(ch == c for _, ch in fc.final)],
                    columns=["столбец", "родители в графе", "R²", "уравнение"]).set_index("столбец")
display(etab)
pa = sorted(p for p, c in fc.final if c == "price")
if pa:
    X = car[pa].to_numpy(float); X = np.c_[np.ones(len(X)), (X - X.mean(0)) / X.std(0)]
    y = np.log(car["price"].to_numpy(float))
    w, *_ = np.linalg.lstsq(X, y, rcond=None)
    r2 = 1 - ((y - X @ w) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    display(pd.Series(np.round(w[1:], 3), index=pa, name="вклад в log(price) на 1 ст. откл.").to_frame()
            .assign(**{"R² модели log(price)": round(float(r2), 3)}))
""")

# ============================================================================
md(r"""
## 8. Выводы
""")

md(CONCLUSIONS.read_text(encoding="utf8") if CONCLUSIONS.exists() else "_выводы будут добавлены_")

code(r"""
def flat(df):
    df = df.copy()
    df.columns = [" | ".join(map(str, c)) if isinstance(c, tuple) else str(c) for c in df.columns]
    df.index = [" | ".join(map(str, i)) if isinstance(i, tuple) else str(i) for i in df.index]
    return df.round(4).to_dict()
summary = dict(
    families=flat(fam_tab), ilp=flat(itab), per_loop=flat(per_loop), obs=flat(otab), best=BEST, second=SECOND,
    cardekho={RUN_NAME[r]: sorted(map(list, f.final)) for r, f in fc_car.items()},
    cardekho_prior=cmp, runtime_s=time.perf_counter() - T_START)
(V3 / "notebook_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str))
print(f"время выполнения ноутбука: {summary['runtime_s'] / 60:.1f} мин")
""")

# ============================================================================
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
for k, c in enumerate(nb["cells"]):
    c["id"] = f"lab4v3-{k:02d}"
OUT.parent.mkdir(exist_ok=True)
OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf8")
print("cells:", len(cells), "->", OUT)
