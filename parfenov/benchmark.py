"""Подготовка данных и сравнение генераторов."""

import numpy as np
from imblearn.over_sampling import SMOTE
from scipy.spatial import cKDTree
from sklearn.datasets import load_breast_cancer, load_digits, load_wine
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .core import build_clusters, draw_points
from .filters import finite_diagram, geometry_reference, lifetimes, significant, topology_filter

SEEDS = (13, 42, 73, 101, 202)
TRAIN_SIZES = {"breast_cancer": (50, 140), "wine": (20, 42), "digits": (45, 120)}
MAX_FEATURES = 8
PH_MAX_POINTS, PH_REL_TAU = 160, 0.35
POOL_MULTIPLIER = 3

BASE, GEOM, TOPO = "Parfenov", "Parfenov+Geom", "Parfenov+Topo"


def smote_points(X, y, seed):
    n1, n0 = np.count_nonzero(y == 1), np.count_nonzero(y == 0)
    if n1 < 2 or n1 >= n0:
        return X[:0]
    sampler = SMOTE(k_neighbors=min(5, n1 - 1), random_state=seed)
    resampled, _ = sampler.fit_resample(X, y)
    return resampled[len(X) :]


def sample_methods(X, y, seed):
    minority, majority = X[y == 1], X[y == 0]
    target = len(majority) - len(minority)
    plan = build_clusters(minority, majority)
    rng = np.random.default_rng(seed)
    base = draw_points(minority, plan, target, rng)
    reserve = draw_points(minority, plan, (POOL_MULTIPLIER - 1) * target, rng)
    pool = np.vstack([base, reserve])
    spacing, radius = geometry_reference(minority)
    geom = pool[cKDTree(minority).query(pool)[0] <= radius]
    reference = significant(finite_diagram(minority), spacing)
    active = bool(len(reference))
    topo = geom[:target]
    if active:
        budget = min(target, PH_MAX_POINTS - len(minority))
        tau = PH_REL_TAU * lifetimes(reference)[0]
        topo = topology_filter(minority, geom, budget, spacing, reference, tau)
    n = len(topo)
    return {"none": X[:0], "SMOTE": smote_points(X, y, seed)[:n],
            BASE: base[:n], GEOM: geom[:n], TOPO: topo}, active


def load_real_dataset(name):
    # Фиксированная расшифровка меток делает положительный класс явным.
    settings = {
        "breast_cancer": (load_breast_cancer, 0, 1),
        "wine": (load_wine, 0, 1),
        "digits": (load_digits, 8, 3),
    }
    loader, positive, negative = settings[name]
    X, labels = loader(return_X_y=True)
    mask = np.isin(labels, (positive, negative))
    return X[mask].astype(float), (labels[mask] == positive).astype(int)


def subsample_train(X, y, n1, n0, seed):
    rng = np.random.default_rng(seed)
    selected = []
    for label, count in [(1, n1), (0, n0)]:
        indices = np.flatnonzero(y == label)
        if len(indices) < count:
            raise ValueError(
                f"В train для класса {label} доступно {len(indices)}, запрошено {count}"
            )
        selected.extend(rng.choice(indices, count, replace=False))
    indices = rng.permutation(selected)
    return X[indices], y[indices]


def prepare_dataset(name, seed):
    X, y = load_real_dataset(name)
    train, test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=seed
    )
    train, y_train = subsample_train(train, y_train, *TRAIN_SIZES[name], seed)
    dimensions = min(MAX_FEATURES, train.shape[1], len(train) - 1)
    transform = make_pipeline(StandardScaler(), PCA(n_components=dimensions, svd_solver="full"))
    return transform.fit_transform(train), y_train, transform.transform(test), y_test
