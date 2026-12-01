# Происхождение данных и кода второй версии

## Семейства коллекции из репозиториев команды

Все репозитории принадлежат участникам одной исследовательской группы; использование согласовано в команде
(список — `~/fad/tips/git_repos_list.txt`). Код из репозиториев **не копировался**: по каждому репозиторию прочитано
уравнение (дерево выражения ЛР 1–3) и параметры, и генератор SCM написан заново в `scmformer/team_sources.py`.
Единственный перенесённый файл — данные обтекания цилиндра (ниже).

| семейство | репозиторий (коммит на 30.11.2026) | что взято |
|:--|:--|:--|
| `maxwell` | https://github.com/gkarpeev/fda_lab3 | уравнение связанных контуров $Lq''+Rq'+Sq=e(t)$ с кандидатными связями $M, R_m, S_m, E_2$ (`src/emlab/lab3_circuit.py`); задача дисперсии Зельмейера (`lab3_graphs.py`) |
| `yeoh` | https://github.com/VseMeshkov/lab3_intsystems | дерево модели Yeoh $\lambda\to I_1\to s\to W'\to P$ (`lab3_output/lab2_core.py`), диапазон растяжений Treloar |
| `wave` | https://github.com/mikhmed-nabiev/WavePropagation (ветка `lab3`) | волновое уравнение с неоднородной скоростью $c(x)=c_0(1+a e^{-r^2/w})$, грамматика реакции–диффузии (`lab3/grammar.py`) |
| `acoustic` | https://github.com/Chessmatus/navie-stocks-aero | акустика $p_{tt}=K\partial_i(\rho^{-1}\partial_i p)$ и переключатели дополнительных ветвей (`lab03/README.md`) |
| `burgers` | https://github.com/TeoSable/fda_lab3 | ветви $A=-(\nabla u)u$, $V=\nu\Delta u$, $D=-u$ и 7 допустимых структур (`README.md`) |
| `navier` | https://github.com/ILIAHHne63/lab3 | уравнение импульса Навье–Стокса, пятиточечные производные (`src/lab3_core/dataset.py`), **данные** `data/processed/cylinder_wake.npz` |
| `quarter_car` | https://github.com/RubtsovDN/Mass-Spring | модель Quanser 2-DOF, номинальные параметры $m_s, m_u, k_s, k_t, c_s, c_t$ (`src/lab3_quanser_core.py`) |

## Данные обтекания цилиндра

`data/external/cylinder_wake.npz` — копия файла из репозитория ILIAHHne63/lab3; исходник — численное решение Nektar++
(Re = 100) из репозитория M. Raissi «PINNs» (`main/Data/cylinder_nektar_wake.mat`, ревизия 932f50a, лицензия MIT),
статья Raissi, Perdikaris, Karniadakis, *J. Comput. Phys.* 378 (2019). Происхождение и контрольные суммы —
`data/external/cylinder_wake_provenance.json`.

## Статья

`~/fad/tips/perceiver.pdf` — Jaegle et al., «Perceiver: General Perception with Iterative Attention», ICML 2021 (arXiv:2103.03206).
Архитектура `scmformer/perceiver.py` следует статье (асимметричное перекрёстное внимание в латентный массив, повторяемые
блоки с общими весами) и выходной части Perceiver IO (запросы на выходе); адаптация к таблицам (токен — ячейка,
случайные идентификаторы столбцов, внимание внутри строки) — собственная.

# Третья версия (01.12.2026)

## `data/cardekho.csv`

Файл передан пользователем (`~/fad/cardekho.csv`), скопирован в `data/` без изменений. 8128 строк, 12 столбцов
(`name, year, selling_price, km_driven, fuel, seller_type, transmission, owner, mileage(km/ltr/kg), engine, max_power, seats`).
По составу совпадает с таблицей «Car details v3» из открытого набора Kaggle «Vehicle dataset» (данные сайта CarDekho.com)
— источник и лицензию стоит уточнить у пользователя перед публикацией. Подготовка — `scmformer/realdata.py`
(удаление `name`, пропусков и 5 строк «Test Drive Car», one-hot с опорным уровнем).

## Замороженные веса

`latent0` (64×64) и блок латентного самовнимания Feature Perceiver загружаются из собственной модели второй версии
`results/runs/perceiver_pool_L64_K4.pt` (`feature_perceiver.load_v2_latents`); внешних весов нет.

## PC

Классический алгоритм PC — пакет `causal-learn` (CMU, лицензия MIT), используется только как ориентир в оценке.
