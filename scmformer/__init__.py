"""scmformer – forecasting the structure of a causal model from data with a loop transformer (lab 4).

Modules (torch is needed only by ``model`` and ``train``)
-------
sources     the collection's models: RLC circuit (labs 1–3, ``rlcfreq``), Euler equations
            (``euler_lab``), random SCMs; data under do-interventions
augment     latent projection when a column is dropped, permutation, views (interventions, rows)
features    node and pair features, incl. the lab-2 Jeffreys criterion
collection  padded arrays (sample, Z), build / save / load
graphs      ILP(Γ) → DAG (lab-3 ILP), SHD / precision / recall, logistic baseline
fitting     equations on a predicted graph, parameters kept along the sequence (Remark 2)
pipeline    forecast(predictor, case): Γ_1..Γ_K → Z_1..Z_K → f_G(ŵ)
plotting    sequence of graphs, Γ, training curves, data vs approximation
model       loop transformer (PyTorch)
train       objective (accuracy + complexity + stability + acyclicity) and training loop
"""
from . import augment, collection, features, fitting, graphs, pipeline, sources  # noqa: F401

__version__ = "0.1.0"
