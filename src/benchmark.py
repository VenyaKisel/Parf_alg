import pandas as pd
import numpy as np
from imblearn.over_sampling import SMOTE
from scipy.spatial import cKDTree
from sklearn.datasets import load_breast_cancer, load_digits, load_wine, make_circles
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score, f1_score
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .core import build_clusters, draw_points
from .filters import finite_diagram, geometry_reference, lifetimes, significant, topology_filter

SEEDS = (13, 42, 73, 101, 202)
TRAIN_SIZES = {"breast_cancer": (50, 140), "wine": (20, 42), "digits": (45, 120)}
MAX_FEATURES = 8
PH_MAX_POINTS, PH_REL_TAU = 160, 0.35
POOL_MULTIPLIER = 3

BASE, GEOM, TOPO = "Base", "Base+Geom", "Base+Geom+Topo"


def smote_points(X, y, seed):
    n1, n0 = np.count_nonzero(y == 1), np.count_nonzero(y == 0)
    if n1 < 2 or n1 >= n0:
        return X[:0]
    sampler = SMOTE(k_neighbors=min(5, n1 - 1), random_state=seed)
    resampled, _ = sampler.fit_resample(X, y)
    return resampled[len(X) :]


def sample_stages(X, y, seed):
    minority, majority = X[y == 1], X[y == 0]
    target = len(majority) - len(minority)

    plan = build_clusters(minority, majority)
    rng = np.random.default_rng(seed)
    base = draw_points(minority, plan, target, rng)
    reserve = draw_points(minority, plan, (POOL_MULTIPLIER - 1) * target, rng)
    pool = np.vstack([base, reserve])

    spacing, radius = geometry_reference(minority)
    distances = cKDTree(minority).query(pool)[0]
    geom = pool[distances <= radius]

    reference = significant(finite_diagram(minority), spacing)
    active = bool(len(reference))

    if active:
        budget = max(0, min(target, PH_MAX_POINTS - len(minority)))
        tau = PH_REL_TAU * lifetimes(reference).max()
        topo = topology_filter(minority, geom, budget, spacing, reference, tau)
    else:
        topo = geom[:target]

    return {BASE: base, GEOM: geom, TOPO: topo}, active


def sample_methods(X, y, seed):
    stages, active = sample_stages(X, y, seed)
    n = len(stages[TOPO])
    methods = {
        "none": X[:0],
        "SMOTE": smote_points(X, y, seed)[:n],
        BASE: stages[BASE][:n],
        GEOM: stages[GEOM][:n],
        TOPO: stages[TOPO],
    }
    return methods, active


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


def make_concentric_rings(n_rings, minority_per_ring, seed, majority_total=120):
    rng = np.random.default_rng(seed)
    radii = 0.55 + 0.45 * np.arange(n_rings)

    majority_per_ring, extra = divmod(majority_total, n_rings // 2)
    clouds, labels = [], []

    for index, radius in enumerate(radii):
        label = int(index % 2 == 0)
        count = (
            minority_per_ring
            if label == 1
            else majority_per_ring + int(index // 2 < extra)
        )
        angles = rng.uniform(0, 2 * np.pi, size=count)
        points = radius * np.column_stack((np.cos(angles), np.sin(angles)))
        points += rng.normal(0, 0.035, size=points.shape)
        clouds.append(points)
        labels.append(np.full(count, label, dtype=int))

    return np.vstack(clouds), np.concatenate(labels), radii[::2]

def _evaluate_classifier(X_train, y_train, X_test, y_test, points):
    X_augmented = np.vstack([X_train, points])
    y_augmented = np.r_[y_train, np.ones(len(points), dtype=int)]

    model = SVC(C=2, kernel="rbf")
    model.fit(X_augmented, y_augmented)

    ap = average_precision_score(y_test, model.decision_function(X_test))
    f1 = f1_score(y_test, model.predict(X_test), zero_division=0)
    return ap, f1


def run_ring_benchmark(seeds=SEEDS, sizes=(12, 35), ring_counts=(2, 3, 4, 5)):
    """Одна строка на метод, конфигурацию колец и seed."""
    rows = []

    for seed in seeds:
        X, y = make_circles(
            n_samples=1200, factor=0.55, noise=0.035, random_state=seed
        )
        train, _, labels, _ = train_test_split(
            X, y, stratify=y, test_size=0.25, random_state=seed
        )

        for size in sizes:
            subset, y_subset = subsample_train(train, labels, size, 120, seed)
            rows.extend(
                _ring_metrics(
                    subset, y_subset, np.array([0.55]), seed,
                    experiment="make_circles", n_rings=2, size=size,
                )
            )

            for n_rings in ring_counts:
                X_ring, y_ring, radii = make_concentric_rings(n_rings, size, seed)
                rows.extend(
                    _ring_metrics(
                        X_ring, y_ring, radii, seed,
                        experiment="concentric", n_rings=n_rings, size=size,
                    )
                )

    return pd.DataFrame(rows)


def _ring_metrics(X, y, minority_radii, seed, *, experiment, n_rings, size):
    methods, active = sample_methods(X, y, seed)
    n_minority = np.count_nonzero(y == 1)
    target = np.count_nonzero(y == 0) - n_minority
    rows = []

    for method, points in methods.items():
        if method == "none":
            continue

        radius = np.linalg.norm(points, axis=1)
        error = np.abs(radius[:, None] - minority_radii).min(axis=1)
        rows.append({
            "experiment": experiment,
            "n_rings": n_rings,
            "minority_per_ring": size,
            "n_minority": n_minority,
            "target": target,
            "seed": seed,
            "method": method,
            "added": len(points),
            "has_synthetic": int(len(points) > 0),
            "radial_error": error.mean() if len(error) else np.nan,
            "off_ring": (error > 0.10).mean() if len(error) else np.nan,
            "ph_active": active if method == TOPO else np.nan,
        })

    return rows


def run_classification_benchmark(datasets=tuple(TRAIN_SIZES), seeds=SEEDS):
    """Одна строка на датасет, seed и метод дополнения."""
    rows = []

    for dataset in datasets:
        for seed in seeds:
            X, y, X_test, y_test = prepare_dataset(dataset, seed)
            methods, active = sample_methods(X, y, seed)
            
            for method, points in methods.items():
                ap, f1 = _evaluate_classifier(X, y, X_test, y_test, points)

                rows.append({
                    "dataset": dataset,
                    "seed": seed,
                    "method": method,
                    "added": len(points),
                    "ph_active": active if method == TOPO else np.nan,
                    "AP": ap,
                    "F1": f1,
                })

    return pd.DataFrame(rows)

