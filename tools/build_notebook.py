#!/usr/bin/env python3
"""Build notebooks/lab4_loop_transformer.ipynb (lab 4) from the cells below.

Usage:  python tools/build_notebook.py
The text of the report lives here; the code of the method – in scmformer/.
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "notebooks" / "lab4_loop_transformer.ipynb"
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n")})


# ----------------------------------------------------------------------------
md(r"""
# Лабораторная работа 4. Прогноз структуры причинно-следственной модели петлевым трансформером

**Цель** (из задания). Решить *прямую* задачу: по выборке спрогнозировать математическую модель.
Коллекция состоит из пар (выборка, целевая модель); прогноз делает нейросеть, обученная на всей коллекции.
Процедура прогноза показывается последовательностью графов, по выбранному графу настраиваются параметры модели.

| пункт задания | выбор |
|:--|:--|
| уравнения ЛР 1 | RLC-цепь `RLC.lab` (8 столбцов, линейная SCM) и уравнения Эйлера `euler-quadrants-lab` (10 столбцов, нелинейная SCM) |
| модели с большим числом переменных | случайные SCM с 4–12 столбцами, линейные и нелинейные механизмы |
| критерий из ЛР 2 | симметричное расстояние Кульбака–Лейблера $J_{ij}$ между распределениями $X_i$ до и после $do(X_j)$, правило $J\ge 2$ |
| метод прогноза (задача 8) | **трансформер**, а именно петлевой (weight-tied) трансформер: один блок применяется $K$ раз |
| целевая функция | точность (BCE) + сложность (ожидаемое число рёбер) + устойчивость к интервенциям (+ ацикличность) |
| выбор итогового графа | ЦЛП из ЛР 3: $\mathrm{ILP}(\Gamma, P_X)\to Z\to f_G$ |

ЛР 3 решала *обратную* задачу: перебирала графы и оценивала каждый по данным (минуты на одну выборку).
Здесь сеть один раз обучается на коллекции и затем выдаёт вероятности рёбер $\Gamma$ для новой выборки за один проход.

**Содержание**
1. Окружение
2. Постановка и обозначения
3. Коллекция: модели, интервенции, аугментация, признаки
4. Метод: петлевой трансформер и обоснование
5. Обучение
6. Качество на отложенных моделях
7. Прогноз для RLC-цепи, задачи Римана ANU 3 и данных The Well: последовательность графов
8. Модель на спрогнозированном графе: параметры и аппроксимация данных
9. Выводы и источники

Код — пакет [`scmformer/`](../scmformer), тесты — [`tests/`](../tests). Код ЛР 1–3 используется как библиотека и не меняется.
""")

md(r"""
## 1. Окружение

Ячейка ниже работает и локально, и в Google Colab.

* **Локально** папки `rlc_project/RLC.lab` и `euler-quadrants-lab` должны лежать рядом с папкой этой работы (как в `~/fad`).
* **В Colab** код ЛР 1–3 клонируется с GitHub, а папку этой работы нужно загрузить архивом `fourth_lab.zip`
  в `/content` (меню «Файлы» слева). PyTorch в Colab уже установлен; GPU не нужен.

Затем запускаются тесты, включая проверку модели на PyTorch (форма выходов, градиенты, эквивариантность, короткое обучение).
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
FIG, RES, DATA = ROOT / "figures", ROOT / "results", ROOT / "data"
for d in (FIG, RES, DATA):
    d.mkdir(exist_ok=True)

import numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore", category=RuntimeWarning)
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight", "axes.grid": True,
                     "grid.alpha": 0.25, "font.size": 10})
print("ROOT:", ROOT, "| torch", torch.__version__, "| CPU threads", torch.get_num_threads())
T_START = time.perf_counter()
""")

code(r"""
env = dict(os.environ, PYTHONPATH=os.pathsep.join(str(p) for p in [ROOT, *DEPS]))
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"], cwd=ROOT, env=env, capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-1500:])
assert r.returncode == 0, "тесты не прошли – см. вывод выше"
""")

code(r"""
from rlcfreq.structure import OBS, regime_name
from scmformer import augment, collection, features, fitting, graphs, pipeline, plotting, sources
from scmformer.collection import FAMILIES
from scmformer.model import LoopConfig
from scmformer.train import TrainConfig, train, save, load
""")

# ----------------------------------------------------------------------------
md(r"""
## 2. Постановка и обозначения

Выборка $x_B=\{X^{(r)}\}_{r\in\mathcal R}$ — таблицы со столбцами $X_1,\dots,X_n$ в режимах $r$: наблюдательном
($r=\mathrm{obs}$) и под интервенциями $do(X_j)$ для некоторых $j$. Интервенция, как в ЛР 3, — сдвиг
$X_j := X_j+\delta s_j$ ($s_j$ — стандартное отклонение столбца), изменение доходит только до потомков $X_j$.

Целевая модель — структурная причинно-следственная модель (SCM) $\hat x=f_G(w,x)$ с графом $G=(Z,X)$,
$Z_{ij}=1$, если $X_j$ — родитель $X_i$ (строка — потомок, как в ЛР 1–3).

Коллекция $\{(x_i,Z_i)\}_{i\in B}$. Фундаментальная модель (по заданию) возвращает не саму SCM, а вероятности рёбер:
$$
f_{ai}:\ x_B\mapsto \Gamma\in[0,1]^{n\times n},\qquad \mathrm{ILP}(\Gamma,P_X)\to Z\to f_G(\hat w,x),\quad \hat w=\arg\min_w L(w).
$$
У петлевого трансформера $f_{ai}$ выдаёт последовательность $\Gamma_1,\dots,\Gamma_K$ — по одной матрице после каждого
прохода общего блока; $Z_k=\mathrm{ILP}(\Gamma_k)$ — **последовательность графов** прогноза.
""")

# ----------------------------------------------------------------------------
md(r"""
## 3. Коллекция

### 3.1. Модели

| семейство | столбцы | рёбра | механизмы | откуда |
|:--|:--|:--|:--|:--|
| `rlc` | $v,q,i,\dot q,v_C,v_R,v_L,\dot\imath$ | 7 | линейные: $v_R=Ri$, $v_C=q/C$, $v_L=v-v_R-v_C$, $\dot\imath=v_L/L$ | `rlcfreq.structure.ColumnExperiment` (ЛР 3), случайные $R,L,C$ |
| `euler` | $\rho,m_x,m_y,E,u,v,K,p,F^E_x,F^E_y$ | 15 | $u=m_x/\rho$, $K=\rho(u^2+v^2)/2$, $p=(\gamma-1)(E-K)$, $F^E_x=(E+p)u$ | ячейки решения задачи Римана солвером `euler_lab` (ЛР 1 Эйлер), узлы графа ЛР 1 через `node_values` (ЛР 2) |
| `random` | 4–12 | ≤ 3 родителя | линейные, $\tanh$, квадрат, синус, произведение | случайные DAG |

Для `euler` начальные данные — случаи 3, 6, 12 ANU (Lax & Liu) или случайные состояния в квадрантах, $\gamma\sim U(1.15,1.67)$.
Данные The Well (Clawpack, $\gamma=1.4$) в обучение **не входят** — это внешняя проверка.

### 3.2. Аугментация и латентная проекция

Одна симуляция даёт много выборок: случайное подмножество интервенций, подвыборка строк, перестановка столбцов и
удаление 0–2 столбцов. При удалении столбца целевой граф — **латентная проекция** (Verma & Pearl 1990):
каждый родитель удалённой вершины соединяется с каждым её потомком.

**Утверждение 1.** Пусть $G$ — DAG на $V$, $H\subset V$ удаляется, $G'$ — результат последовательной проекции.
Тогда (а) $a\to b$ в $G'$ $\iff$ в $G$ есть ориентированный путь $a\to\dots\to b$, все внутренние вершины которого лежат в $H$;
(б) $G'$ — DAG; (в) $G'$ не зависит от порядка удаления.

*Доказательство.* (а) Индукция по $|H|$. Для одной вершины $h$ новые рёбра — ровно пути $a\to h\to b$. Пусть утверждение верно
для $H$ и удаляется $h\notin H$: ребро $a\to b$ после удаления $h$ — это либо ребро до удаления (путь через $H$), либо пара рёбер
$a\to h$, $h\to b$ до удаления, т.е. два пути через $H$, склеенные в $h$, — путь через $H\cup\{h\}$; обратно, путь через
$H\cup\{h\}$ либо не проходит $h$, либо разрезается в $h$ на два таких пути. (б) Цикл в $G'$ по (а) даёт замкнутый
ориентированный маршрут в $G$, а значит цикл — противоречие. (в) Описание (а) не зависит от порядка. $\square$

Интервенции над удалённым столбцом выбрасываются вместе с ним. Две разные выборки одной модели (одни столбцы, разные
интервенции и строки) — пара для слагаемого устойчивости.

### 3.3. Признаки

Токен сети — столбец; пара столбцов даёт смещение внимания. Признаки считаются только по выборке
(`scmformer/features.py`): корреляция Пирсона, частная, Спирмена; то же для $\log|x|$ (произведения и частные становятся суммами —
это нужно для уравнений Эйлера); $\mathrm{corr}(z_i,z_j^2)$; **критерий ЛР 2** $J_{ij}$ (нормальное приближение,
`rlcfreq.intervention.kl_gauss`), правило $J_{ij}\ge2$, обратное $J_{ji}$, флаги наличия интервенций; полный эффект
$\Delta\bar X_i/\Delta\bar X_j$ под $do(X_j)$. Отсутствующая интервенция даёт нули и нулевой флаг.
""")

code(r"""
N_TRAIN, N_VAL, N_TEST = 2500, 250, 400          # моделей; у каждой две выборки
paths = {k: DATA / f"{k}.npz" for k in ("train", "val", "test")}
t0 = time.perf_counter()
cols = {}
for k, n, seed in (("train", N_TRAIN, 1), ("val", N_VAL, 2), ("test", N_TEST, 3)):
    if paths[k].exists():
        cols[k] = collection.Collection.load(paths[k])
    else:
        cols[k] = collection.build(n, seed=seed)
        cols[k].save(paths[k])
print(f"коллекция: {time.perf_counter() - t0:.0f} с")
tab = pd.concat({k: pd.DataFrame(c.summary()).T for k, c in cols.items()})
tab.round(2)
""")

code(r"""
# пример: одна модель RLC без столбца v_L — латентная проекция добавляет рёбра v, v_R, v_C → di/dt
c = sources.rlc_case(np.random.default_rng(0), n=500)
c2 = augment.drop_columns(c, ["v_L"])
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
pos, lab, roots = plotting.layout(c.variables, "rlc")
from rlcfreq.structure import draw_column_graph, draw_criterion
draw_column_graph(axes[0], c.edges, None, title="истинный граф RLC (ЛР 3)", variables=c.variables, pos=pos,
                  labels=lab, roots=roots, node_size=520, font_size=9)
pos2 = {v: pos[v] for v in c2.variables}
draw_column_graph(axes[1], c2.edges, None, title="без $v_L$: латентная проекция", variables=c2.variables, pos=pos2,
                  labels=lab, roots=roots, node_size=520, font_size=9)
J = features.criterion_matrix(c.regimes, c.variables)
draw_criterion(axes[2], pd.DataFrame(J, index=c.variables, columns=c.variables), labels=lab,
               title="критерий ЛР 2: $J_{ij}$ (нормальное приближение)")
fig.savefig(FIG / "collection_example.png"); plt.show()
""")

# ----------------------------------------------------------------------------
md(r"""
## 4. Метод: петлевой трансформер

### 4.1. Алгоритм

Вход: признаки столбцов $g_i\in\mathbb R^{10}$ и пар $\varphi_{ij}\in\mathbb R^{13}$, маска реальных столбцов (выборки
дополняются до $N=12$). Параметры: одно преобразование входа, **один** блок трансформера, одна голова рёбер.

1. $h_0=\mathrm{MLP}(g)$, $e_{ij}=\mathrm{MLP}(\varphi_{ij}\oplus\varphi_{ji})$, смещение внимания $b_{ij}=W_b e_{ij}$ (своё для каждой головы).
2. $A_0$ — полный граф на реальных столбцах.
3. Для $k=1,\dots,K$:
   * $h_k=\mathrm{Block}(h_{k-1}+h_0;\ b,\ A_{k-1})$ — внимание разрешено только по парам из $A_{k-1}$ (и к себе);
   * $\Gamma_k=\sigma\big(\mathrm{MLP}(h_i\oplus h_j\oplus h_i\odot h_j\oplus e_{ij})\big)$, пары вне $A_{k-1}$ получают $\Gamma\approx 10^{-4}$;
   * $A_k=A_{k-1}\wedge[\max(\Gamma_k,\Gamma_k^\top)\ge\tau]$, $\tau=0.1$ — **слабые рёбра удаляются из маски**.
4. $Z_k=\mathrm{ILP}(\Gamma_k)$ — граф шага $k$; итог — $Z_K$.

Повторное применение блока с общими весами (Universal Transformers, Dehghani et al. 2019; looped transformers, Giannou et al. 2023)
даёт итеративное уточнение без роста числа параметров; маска превращает уточнение в последовательность графов от полного к итоговому.

### 4.2. Обоснование

**Утверждение 2 (эквивариантность).** Для перестановки столбцов $P$: $\Gamma_k(Px)=P\,\Gamma_k(x)\,P^\top$ для всех $k$.

*Доказательство.* $h_0$ и $e$ вычисляются построчно и попарно, т.е. эквивариантно. Если $h_{k-1}$, $A_{k-1}$ эквивариантны,
то логиты внимания $q_i^\top k_j+b_{ij}$ и маска переставляются как $P(\cdot)P^\top$, softmax берётся по строке —
перестановка элементов строки не меняет результата с точностью до той же перестановки; полносвязные слои действуют
построчно. Значит $h_k$ эквивариантно, голова рёбер — попарная функция, $\Gamma_k$ и $A_k=f(\Gamma_k)\wedge A_{k-1}$
эквивариантны. Индукция по $k$. $\square$

Следствие: прогноз не зависит от порядка столбцов в таблице (позиционного кодирования нет; проверено тестом).

**Утверждение 3 (вложенность).** $A_K\subseteq\dots\subseteq A_1\subseteq A_0$; пара, удалённая на шаге $k$, имеет
$\Gamma_m\approx0$ при всех $m>k$, так что множество возможных рёбер монотонно сужается. *Доказательство:* $A_k=A_{k-1}\wedge(\cdot)$. $\square$

**Утверждение 4 (выбор графа).** Пусть рёбра независимы, $Z_{ij}\sim\mathrm{Bernoulli}(\Gamma_{ij})$. Тогда ЦЛП с ценой
$c(i,S)=\sum_{j\in S}\big(-\operatorname{logit}\Gamma_{ij}+\lambda\big)$ находит DAG с не более чем 3 родителями из
кандидатов, максимизирующий $\log p(Z\mid\Gamma)-\lambda|Z|$.

*Доказательство.* $\log p(Z\mid\Gamma)=\sum_{ij}Z_{ij}\log\Gamma_{ij}+(1-Z_{ij})\log(1-\Gamma_{ij})=\sum_{ij}Z_{ij}\operatorname{logit}\Gamma_{ij}+\mathrm{const}$,
и сумма раскладывается по столбцам-потомкам. Ограничения ЦЛП ЛР 3 (по одному множеству родителей на столбец, кластерные
ограничения Jaakkola et al. 2010) задают ровно множество DAG. $\square$

При $\alpha>0$ к цене добавляется локальная оценка ЛР 3 по данным (точность, BIC, устойчивость) — это $P_X$ в $\mathrm{ILP}(\Gamma,P_X)$.

### 4.3. Целевая функция

$$
L=\sum_{k=1}^{K}w_k\Big[\underbrace{\mathrm{BCE}(\Gamma_k,Z)}_{\text{точность}}
+\lambda_s\underbrace{\overline{\Gamma_k}}_{\text{сложность}}
+\lambda_u\underbrace{\overline{(\Gamma_k^{a}-\Gamma_k^{b})^2}}_{\text{устойчивость к интервенциям}}\Big]
+\lambda_d\,\underbrace{\big(\operatorname{tr}e^{\Gamma_K\circ\Gamma_K}-n\big)}_{\text{ацикличность}},\qquad w_k\propto k.
$$
$\Gamma^a,\Gamma^b$ — прогнозы для двух выборок одной модели с разными интервенциями. Слагаемое устойчивости равно нулю
тогда и только тогда, когда прогноз структуры не зависит от того, какие интервенции сделаны; на истинном графе ($\Gamma=Z$)
обращаются в минимум и точность, и устойчивость, так что слагаемые не противоречат друг другу в точке оптимума.
Штраф ацикличности (NOTEARS, Zheng et al. 2018) равен нулю ровно для взвешенных графов без циклов; точный DAG всё равно даёт ЦЛП.
Вес $w_k\propto k$: ранние петли учатся грубому прогнозу, последняя — точному.
""")

# ----------------------------------------------------------------------------
md(r"""
## 5. Обучение

Обучение на CPU (≈ 70 тыс. параметров); время печатается по эпохам.
Если файл `results/loop_transformer.pt` уже есть, модель загружается из него (`RETRAIN = True` — обучить заново).
""")

code(r"""
MODEL_CFG = LoopConfig(d=64, heads=4, loops=4, tau=0.1)
TRAIN_CFG = TrainConfig(epochs=40, batch_models=32, lr=2e-3, pos_weight=4.0,
                        lam_sparse=0.05, lam_stab=0.5, lam_dag=0.01, seed=0)
CKPT = RES / "loop_transformer.pt"
RETRAIN = False
if CKPT.exists() and not RETRAIN:
    model, history = load(CKPT)
else:
    model, history = train(cols["train"], cols["val"], MODEL_CFG, TRAIN_CFG)
    save(model, history, CKPT, TRAIN_CFG)
print("параметров:", sum(p.numel() for p in model.parameters()))
fig = plotting.draw_history(history)
fig.savefig(FIG / "training.png"); plt.show()
""")

md(r"""
Слева — полная функция потерь на обучении и валидации; в центре — её слагаемые на валидации; справа — F1 рёбер
на валидации после каждой петли (порог 0.5). Разрыв между петлями показывает, что дают повторные проходы блока.
""")

# ----------------------------------------------------------------------------
md(r"""
## 6. Качество на отложенных моделях

Тестовые модели сгенерированы с другим зерном и в обучении не участвовали. Сравнение:

* **трансформер**, граф $Z_k=[\Gamma_k\ge0.5]$ после каждой петли и $Z_K=\mathrm{ILP}(\Gamma_K)$;
* **базовая модель без внимания** — логистическая регрессия на тех же признаках пары и двух вершин (`graphs.PairLogit`), затем ЦЛП.
""")

code(r"""
te = cols["test"]
t0 = time.perf_counter()
ev_thr = pipeline.evaluate(model, te, ilp=False)
ev_ilp = pipeline.evaluate(model, te, ilp=True, loops=[-1])
base = graphs.PairLogit().fit(cols["train"].node, cols["train"].pair, cols["train"].Z, cols["train"].mask)
ev_base = pipeline.evaluate(pipeline.OneStep(base), te, ilp=True)
print(f"оценка: {time.perf_counter() - t0:.0f} с")

cols_m = ["shd", "precision", "recall", "f1"]
per_loop = ev_thr.groupby("loop")[cols_m].mean()
per_loop.index = [f"петля {k}, порог 0.5" for k in per_loop.index]
summary_tab = pd.concat([per_loop,
                         ev_ilp[cols_m].mean().to_frame(f"петля {MODEL_CFG.loops}, ЦЛП").T,
                         ev_base[cols_m].mean().to_frame("без внимания, ЦЛП").T])
summary_tab.round(3)
""")

code(r"""
fam_tab = pd.concat({"трансформер + ЦЛП": ev_ilp.groupby("family")[cols_m].mean(),
                     "без внимания + ЦЛП": ev_base.groupby("family")[cols_m].mean()}, axis=1)
fam_tab.round(3)
""")

code(r"""
bins = [-0.01, 0.01, 0.5, 0.99, 1.01]
names = ["нет", "< 50 %", "50–99 %", "все"]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for ax, metric in zip(axes, ["f1", "shd"]):
    for ev, lab, color in ((ev_ilp, "трансформер + ЦЛП", plotting.BLUE), (ev_base, "без внимания + ЦЛП", "#eb6834")):
        g = ev.assign(b=pd.cut(ev.frac_do, bins, labels=names)).groupby(["b", "family"], observed=True)[metric].mean().unstack()
        for fam, ls in zip(FAMILIES, ["-", "--", ":"]):
            if fam in g:
                ax.plot(names, g[fam].reindex(names), ls=ls, color=color, marker="o", ms=3,
                        label=f"{lab}: {fam}" if metric == "f1" else None)
    ax.set_xlabel("доля столбцов с интервенцией в выборке")
    ax.set_title({"f1": "F1 рёбер", "shd": "SHD"}[metric])
    ax.spines[["top", "right"]].set_visible(False)
axes[0].legend(frameon=False, fontsize=7)
fig.savefig(FIG / "quality_vs_interventions.png"); plt.show()
""")

md(r"""
Без интервенций направление части рёбер не определяется данными (класс марковской эквивалентности), и качество
ограничено сверху; каждая интервенция $do(X_j)$ по критерию ЛР 2 отделяет потомков $X_j$ от остальных, поэтому
F1 растёт с долей интервенций — так же, как росла точность последовательности графов в ЛР 3.
""")

# ----------------------------------------------------------------------------
md(r"""
## 7. Прогноз: последовательность графов

Три выборки, которые сеть не видела:

* `rlc_lab3` — цепь ЛР 3 ($R=10$ Ом, $L=1$ мГн, $C=1$ мкФ, шум 2 %, $\delta=10$);
* `anu3` — задача Римана ANU 3, $\gamma=1.4$, наш солвер, сетка 48×48;
* `the_well` — кадры The Well (Clawpack, $\gamma=1.4$), давление измеренное, а не из уравнения состояния.

Для каждой — прогноз по выборке **со всеми интервенциями** и **без интервенций**.
Верхний ряд — маска внимания $A_{k-1}$, которую видит петля $k$; нижний — $Z_k=\mathrm{ILP}(\Gamma_k)$ в цветах:
зелёное — верное ребро, красное — лишнее, оранжевое — обратное, серое пунктирное — пропущенное.
""")

code(r"""
special = collection.special_cases(n=1000)
forecasts = {}
for name, case in special.items():
    for tag, targets in (("все do", case.variables), ("без do", [])):
        v = augment.view(case, targets)
        forecasts[(name, tag)] = pipeline.forecast(model, v)
for (name, tag), fc in forecasts.items():
    print(f"{name:9s} | {tag:6s} |", " → ".join(f"SHD {m['shd']}" for m in fc.metrics))
""")

code(r"""
for name in special:
    fc = forecasts[(name, "все do")]
    fig = plotting.draw_sequence(fc, title=f"{name}: все интервенции")
    fig.savefig(FIG / f"sequence_{name}.png"); plt.show()
    display(fc.table().round(3))
""")

code(r"""
fig, axes = plt.subplots(2, 3, figsize=(14, 8.6))
for col_k, name in enumerate(special):
    for row, tag in enumerate(("все do", "без do")):
        fc = forecasts[(name, tag)]
        _, lab, _ = plotting.layout(fc.case.variables, fc.case.family)
        plotting.draw_gamma(axes[row, col_k], fc.gamma, fc.case.variables, fc.case.edges, lab,
                            title=f"{name}, {tag}: $\\Gamma_{{{len(fc.gammas)}}}$ (рамка — истинное ребро)")
fig.tight_layout(); fig.savefig(FIG / "gamma_final.png"); plt.show()
""")

md(r"""
Со всеми интервенциями граф точен уже после первой петли: критерий ЛР 2 почти однозначно задаёт рёбра.
Работа петель видна там, где информации меньше, — **без интервенций**: маска сужается, и петли исправляют
ошибки первого прохода.
""")

code(r"""
for name in ("anu3", "the_well", "rlc_lab3"):
    fc = forecasts[(name, "без do")]
    fig = plotting.draw_sequence(fc, title=f"{name}: без интервенций")
    fig.savefig(FIG / f"sequence_{name}_no_do.png"); plt.show()
""")

md(r"""
Для RLC-цепи без интервенций часть рёбер ориентируется неверно: по наблюдательным данным линейная SCM определяется
лишь с точностью до класса марковской эквивалентности (если не опираться на негауссовость), а признаки сети в основном
корреляционные. Для уравнений Эйлера направление подсказывают нелинейности ($u=m_x/\rho$ — функция, обратная
зависимость функцией не является), поэтому там петли доводят граф до точного и без интервенций.
""")

# ----------------------------------------------------------------------------
md(r"""
## 8. Модель на спрогнозированном графе

Для каждого графа последовательности по наблюдательным данным настраиваются уравнения
$X_i=\sum_t w_t\,\theta_t(X_{\mathrm{pa}(i)})$, $\theta\in\{1,X_j,X_jX_k,X_jX_kX_l,X_j/X_k\}$ (деление — только на столбцы одного знака),
термы выбираются жадным добавлением, пока прирост $R^2$ не меньше $0.003$ (`scmformer/fitting.py`).

**Замечание 2 задания.** При переходе $Z_{k-1}\to Z_k$ уравнение столбца перенастраивается, только если изменилось
множество его родителей; иначе значения параметров **сохраняются** с предыдущего шага. Таблица ниже — все параметры по шагам
(пусто — параметра на этом шаге нет).
""")

code(r"""
for name in special:
    fc = forecasts[(name, "все do")]
    print(f"\n{name}: параметры по шагам последовательности (сохранённые уравнения не перенастраиваются)")
    display(fc.parameters().round(4))
    for c_, e in fc.fits[-1].items():
        print("  ", e, f"(R² = {e.r2:.4f})")
""")

code(r"""
phys = {}
for name, fam in (("rlc_lab3", "rlc"), ("anu3", "euler"), ("the_well", "euler")):
    case = special[name]
    fc = forecasts[(name, "все do")]
    true_fit = fitting.fit_graph(case.edges, case.regimes[OBS], case.variables)
    phys[name] = pd.DataFrame({"по прогнозу": fitting.physical_parameters(fc.fits[-1], fam),
                               "по истинному графу": fitting.physical_parameters(true_fit, fam)})
truth_par = {"rlc_lab3": dict(R=10.0, L=1e-3, C=1e-6), "anu3": dict(gamma_from_E=1.4, gamma_from_K=1.4),
             "the_well": dict(gamma_from_E=1.4, gamma_from_K=1.4)}
for name, t in phys.items():
    t["истина"] = pd.Series(truth_par[name])
pd.concat(phys)
""")

code(r"""
show = {"rlc_lab3": ["v_C", "v_R", "v_L", "di/dt"], "anu3": ["u", "K", "p", "FxE"], "the_well": ["u", "K", "p", "FxE"]}
r2_all = {}
for name, cols_ in show.items():
    case, fc = special[name], forecasts[(name, "все do")]
    _, lab, _ = plotting.layout(case.variables, case.family)
    df = case.regimes[OBS]
    pred = fitting.predict(fc.fits[-1], df)
    r2 = fitting.r2_table(pred, df)
    r2_all[name] = r2
    fig = plotting.draw_approximation(df, pred, cols_, lab, r2)
    fig.suptitle(f"{name}: данные и аппроксимация моделью на спрогнозированном графе (цепочка от входов)", fontsize=10, y=1.03)
    fig.savefig(FIG / f"approx_{name}.png"); plt.show()
""")

code(r"""
# устойчивость к интервенциям: та же модель под do(v) для RLC и do(u) для The Well (вмешанный столбец задаётся извне)
for name, target, cols_ in (("rlc_lab3", "v", ["v_L", "di/dt"]), ("the_well", "u", ["K", "FxE"])):
    case, fc = special[name], forecasts[(name, "все do")]
    df = case.regimes[regime_name(target)]
    pred = fitting.predict(fc.fits[-1], df, given=[target])
    print(f"{name} под do({target}):", fitting.r2_table(pred, df)[cols_].round(4).to_dict())
""")

md(r"""
**Граф верный, а форма уравнения — нет.** Для $F^E_x$ на The Well граф верен (родители $E, p, u$), но по наблюдательным
данным выбирается одночлен $1.30\,Eu$ вместо $(E+p)u$: в наблюдаемых ячейках $p\approx 0.3E$, и термы $Eu$ и $pu$
почти коллинеарны. Под $do(u)$ меняются $K$ и, значит, $p$, коллинеарность разрушается — и одночлен проваливается.
Это и есть проверка устойчивости к интервенциям в действии: она отличает причинную форму уравнения от совпадения
в наблюдательных данных. Если разрешить отбору больше термов, находится истинная форма, и она проходит проверку
на режиме $do(u)$, который в подгонке не участвовал:
""")

code(r"""
case = special["the_well"]
df_do = case.regimes[regime_name("u")]
for gain in (0.003, 0.001):
    e = fitting.fit_equation(case.regimes[OBS], "FxE", ("E", "p", "u"), min_gain=gain)
    r2 = fitting.r2_table(fitting.predict({"FxE": e}, df_do, chain=False), df_do)["FxE"]
    print(f"порог прироста R² {gain}:  {e}   →  R² под do(u) = {r2:.3f}")
""")

# ----------------------------------------------------------------------------
md(r"""
## 9. Выводы

Числа ниже — из запуска с сохранённой моделью `results/loop_transformer.pt` (обучение 40 эпох на CPU, ≈ 3.6 мин);
полный набор — в `results/summary.json`.

1. **Прямая задача решена одной обученной сетью.** На 800 отложенных выборках трансформер с ЦЛП даёт
   F1 рёбер 0.83 и SHD 2.3 против F1 0.62 и SHD 7.0 у логистической регрессии на тех же признаках:
   контекст остальных столбцов (внимание) существенно важен. Прогноз для новой выборки — один проход сети и одна задача ЦЛП
   (доли секунды), тогда как ЛР 3 тратила на одну выборку RLC-цепи 8 шагов ЦЛП и ≈ 160 с; на цепи ЛР 3 со всеми
   интервенциями результат тот же — SHD 0.
2. **Последовательность графов.** Повторные петли улучшают прогноз: F1 0.81 → 0.84 → 0.84 → 0.84
   (SHD 3.7 → 2.9 → 2.6 → 2.6), основной выигрыш даёт вторая петля. Нагляднее всего на ANU 3 без интервенций:
   маска сужается с 45 до 20 пар, SHD падает 8 → 1 → 0 → 0.
3. **Интервенции нужны.** Со всеми интервенциями все три внешних случая (RLC, ANU 3, The Well) восстанавливаются точно;
   без них The Well и RLC сохраняют ошибки (SHD 8 и 7): по наблюдательным данным граф определён лишь до класса эквивалентности.
   F1 растёт с долей интервенций во всех семействах.
4. **Параметры.** На спрогнозированном графе $R=9.99$ Ом, $L=1.0005$ мГн, $C=1.0009$ мкФ (истина 10, 1, 1),
   $\gamma=1.399$ (ANU 3) и $1.397$ (The Well, истина 1.4); параметры неизменных уравнений сохраняются между шагами (замечание 2).
5. **Устойчивость к интервенциям как проверка формы уравнения.** Верный граф не гарантирует верную форму уравнения:
   $F^E_x=1.30\,Eu$ подходит к наблюдательным данным, но не к $do(u)$ ($R^2=-8$); истинная форма $(E+p)u$ проходит проверку ($R^2=0.98$).
6. **Переобучение.** После ≈ 30 эпох потери на валидации растут, а F1 не меняется; ранняя остановка или больше моделей в коллекции — очевидное улучшение.

**Ограничения.** Коллекция синтетическая (два физических семейства и случайные SCM); на The Well проверяется
перенос на данные другого солвера, но не на измерения. Число столбцов ограничено $N=12$; ЦЛП с кластерными ограничениями
растёт как $2^n$. Нормальное приближение критерия ЛР 2 грубее ядерной оценки ЛР 3, зато в сотни раз быстрее.

### Источники

1. A. Vaswani et al. Attention is all you need. *NeurIPS* 2017.
2. M. Dehghani, S. Gouws, O. Vinyals, J. Uszkoreit, Ł. Kaiser. Universal Transformers. *ICLR* 2019.
3. A. Giannou, S. Rajput, J. Sohn, K. Lee, J. D. Lee, D. Papailiopoulos. Looped transformers as programmable computers. *ICML* 2023.
4. L. Lorch, S. Sussex, J. Rothfuss, A. Krause, B. Schölkopf. Amortized inference for causal structure learning. *NeurIPS* 2022.
5. N. R. Ke et al. Learning to induce causal structure. *ICLR* 2023.
6. X. Zheng, B. Aragam, P. Ravikumar, E. P. Xing. DAGs with NO TEARS: continuous optimization for structure learning. *NeurIPS* 2018.
7. T. Jaakkola, D. Sontag, A. Globerson, M. Meila. Learning Bayesian network structure using LP relaxations. *AISTATS* 2010.
8. T. Verma, J. Pearl. Equivalence and synthesis of causal models. *UAI* 1990.
9. J. Pearl. *Causality.* 2nd ed., Cambridge University Press, 2009.
10. J. Peters, P. Bühlmann, N. Meinshausen. Causal inference by using invariant prediction. *J. R. Stat. Soc. B* 78(5), 2016.
11. S. L. Brunton, J. L. Proctor, J. N. Kutz. Discovering governing equations from data by sparse identification of nonlinear dynamical systems. *PNAS* 113(15), 2016.
12. P. D. Lax, X.-D. Liu. Solution of two-dimensional Riemann problems of gas dynamics by positive schemes. *SIAM J. Sci. Comput.* 19(2), 1998.
13. R. Ohana et al. The Well: a large-scale collection of diverse physics simulations for machine learning. *NeurIPS Datasets and Benchmarks* 2024.
14. S. Kullback, R. A. Leibler. On information and sufficiency. *Ann. Math. Statist.* 22(1), 1951.
15. Код ЛР 1–3: `RLC.lab` (пакет `rlcfreq`), `euler-quadrants-lab` (пакет `euler_lab`).
""")

code(r"""
summary = dict(
    collection={k: c.summary() for k, c in cols.items()},
    model=model.config(), train=TRAIN_CFG.__dict__, epochs_trained=len(history),
    train_time_s=history[-1]["time_s"] if history else None,
    test_per_loop_threshold=per_loop.round(4).to_dict(orient="index"),
    test_transformer_ilp=ev_ilp[cols_m].mean().round(4).to_dict(),
    test_baseline_ilp=ev_base[cols_m].mean().round(4).to_dict(),
    test_by_family={m: fam_tab[m].round(4).to_dict(orient="index") for m in fam_tab.columns.get_level_values(0).unique()},
    special={f"{n} | {t}": dict(shd_by_loop=[m["shd"] for m in fc.metrics], final_edges=sorted(map(list, fc.final)))
             for (n, t), fc in forecasts.items()},
    physical_parameters={n: t.to_dict() for n, t in phys.items()},
    r2_obs={n: r.round(4).to_dict() for n, r in r2_all.items()},
    runtime_s=time.perf_counter() - T_START)
(RES / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str))
# таблица для слайдов (slides/lab4_presentation.tex подключает её, если файл есть)
rows = [rf"{n} & {r.shd:.2f} & {r.precision:.3f} & {r.recall:.3f} & {r.f1:.3f} \\" for n, r in summary_tab.iterrows()]
(RES / "slides_table.tex").write_text("\n".join([r"\begin{tabular}{lcccc}", r"\toprule",
    r"граф & SHD & точность & полнота & F1 \\", r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"]), encoding="utf8")
print(json.dumps({k: summary[k] for k in ("test_transformer_ilp", "test_baseline_ilp", "runtime_s")}, ensure_ascii=False, indent=1))
""")

# ----------------------------------------------------------------------------
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
for k, c in enumerate(nb["cells"]):
    c["id"] = f"lab4-{k:02d}"
OUT.parent.mkdir(exist_ok=True)
OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf8")
print("cells:", len(cells), "->", OUT)
