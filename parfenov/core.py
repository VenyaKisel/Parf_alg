"""Построение кластеров и генерация точек по Парфенову."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


@dataclass(frozen=True)
class ParfenovConfig:
    xi: float = 1e-7  # limit for future point
    zeta: float = 1e-9  # min residual for negative coefs
    max_size: int | None = None  # дополнительное ограничение эксперимента
    resolve_degenerate: bool = True  # using LP
    include_singletons: bool = True  # generate with 1-point claster

    def __post_init__(self):
        if not (np.isfinite(self.xi) and self.xi > 0 and np.isfinite(self.zeta) and self.zeta > 0):
            raise ValueError("xi и zeta должны быть положительными конечными числами")
        if self.max_size is not None and (not isinstance(self.max_size, int) or self.max_size < 1):
            raise ValueError("max_size должен быть положительным целым числом")


PAPER = ParfenovConfig()


def as_cloud(points, name):
    cloud = np.asarray(points, dtype=float)
    if cloud.ndim != 2 or not all(cloud.shape) or not np.isfinite(cloud).all():
        raise ValueError(f"{name}: ожидается непустая конечная матрица (объекты, признаки)")
    return cloud


def point_in_hull_lp(point, vertices, tol=1e-7):
    """Независимая проверка системы (1)–(2) с явным свидетелем принадлежности."""
    vertices = np.asarray(vertices, dtype=float)
    point = np.asarray(point, dtype=float)
    centered = (vertices - vertices[-1]).T
    result = linprog(
        np.zeros(len(vertices)),
        A_eq=np.vstack((centered, np.ones(len(vertices)))),
        b_eq=np.r_[point - vertices[-1], 1.0],
        bounds=(0, None),
        method="highs",
        options={"primal_feasibility_tolerance": 1e-10},
    )
    if result.status == 2:  # HiGHS удостоверил несовместность с заданной точностью.
        return False
    if not result.success:
        raise ArithmeticError(f"Не удалось проверить принадлежность оболочке: {result.message}")
    weights = np.maximum(result.x, 0)
    weights /= weights.sum()
    return np.linalg.norm(centered @ weights - (point - vertices[-1])) < tol


def pdf_witness(matrix, rhs, coefficients, cfg):
    """Шаги 4б–4в. Последняя вершина остаётся опорой при редукциях."""
    active = np.arange(matrix.shape[1])
    while len(active) > 1:
        keep = coefficients >= -cfg.zeta
        if keep.all():
            break
        # Если все коэффициенты отрицательны, оставляем ближайший к нулю
        # для предписанной в PDF последней проверки двух вершин.
        if not keep.any():
            keep[np.argmax(coefficients)] = True
        active = active[keep]
        coefficients = np.linalg.lstsq(matrix[:, active], rhs, rcond=None)[0]

    weights = np.r_[coefficients, 1.0 - coefficients.sum()]
    if weights.min() < -cfg.zeta or abs(weights.sum() - 1) > cfg.zeta:
        return False
    weights = np.maximum(weights, 0)
    weights /= weights.sum()
    return np.linalg.norm(matrix[:, active] @ weights[:-1] - rhs) < cfg.xi


def inspect_trial(vertices, majority, cfg):
    """Вернуть (есть свидетель из C₂, система (4) недоопределена)."""
    anchor = vertices[-1] # last vert in system 
    matrix = (vertices[:-1] - anchor).T # build the matrix of vertices
    # Один SVD даёт и псевдообратное действие для всех RHS, и численный ранг.
    left, singular, right_t = np.linalg.svd(matrix, full_matrices=False) # build the SVD-decomposition for find coef-s 
    # for another points
    # use deficient=True mean rank(matrix[v_i]) < count(matrix.shape[1])
    threshold = np.finfo(float).eps * max(matrix.shape) * singular[0]
    rank = int(np.count_nonzero(singular > threshold))
    deficient = rank < matrix.shape[1]
    inside_box = np.all(
        (majority >= vertices.min(axis=0) - cfg.xi) & (majority <= vertices.max(axis=0) + cfg.xi),
        axis=1,
    ) # delete points with this takes
    possible = majority[inside_box]
    rhs = possible - anchor # build the right part of equation
    estimates = ((rhs @ left[:, :rank]) / singular[:rank]) @ right_t[:rank]
    for point, point_delta, coefficients in zip(possible, rhs, estimates):
        if pdf_witness(matrix, point_delta, coefficients, cfg):
            return True, deficient
        if deficient and cfg.resolve_degenerate:
            if point_in_hull_lp(point, vertices, cfg.xi):
                return True, deficient
    return False, deficient


@dataclass(frozen=True)
class ClusterPlan:
    members: tuple[tuple[int, ...], ...]  # исходные индексы C₁ для каждого Q_k
    distances: np.ndarray  # single linkage от каждого Q_k до C₂


def build_clusters(minority, majority, cfg=PAPER):
    """Шаги 2–5. При равных расстояниях приоритет у меньшего входного индекса."""
    minority = as_cloud(minority, "C₁")
    majority = as_cloud(majority, "C₂")
    if minority.shape[1] != majority.shape[1]:
        raise ValueError("Число признаков C₁ и C₂ должно совпадать")
    boundary = cKDTree(majority).query(minority)[0] # build distances for point, which closest to maj-class
    if np.any(boundary < cfg.xi):
        raise ValueError(
            "Противоположные метки совпадают в пределах xi даже в одноточечном кластере"
        ) # if boundary < xi, minor-point is the same maj-point 
    pairwise = cdist(minority, minority) # count exact distance with clusters
    remaining = np.ones(len(minority), dtype=bool) # can points join in cluster?
    clusters, distances = [], []
    while remaining.any():
        start = int(np.argmin(np.where(remaining, boundary, np.inf))) # here we look which points are free, return arming
        cluster = [start] # build the cluster
        remaining[start] = False# remaining point changes
        candidates = remaining.copy()  
        nearest = pairwise[start].copy()
        while candidates.any() and (cfg.max_size is None or len(cluster) < cfg.max_size): # "while" with nearest free point
            index = int(np.argmin(np.where(candidates, nearest, np.inf)))
            candidates[index] = False
            unsafe, deficient = inspect_trial(minority[cluster + [index]], majority, cfg) # check the points: rank of matrix etc.
            if unsafe:
                continue
            cluster.append(index)
            remaining[index] = False
            if deficient:  # 
                break
            np.minimum(nearest, pairwise[index], out=nearest)
        clusters.append(tuple(cluster))
        distances.append(boundary[cluster].min())
    return ClusterPlan(tuple(clusters), np.asarray(distances))


def cluster_quotas(plan, count, include_singletons=True):
    """Шаг 6а. Метод наибольших остатков сохраняет целую сумму квот."""
    if not isinstance(count, (int, np.integer)) or count < 0:
        raise ValueError("count должен быть неотрицательным целым числом")
    eligible = np.array([include_singletons or len(ids) > 1 for ids in plan.members])
    quotas = np.zeros(len(plan.members), dtype=int)
    if count == 0 or not eligible.any():
        return quotas
    distances = plan.distances[eligible]
    inverse = distances.min() / distances  # пропорционально 1/d без переполнения
    ideal = count * inverse / inverse.sum()
    allocated = np.floor(ideal).astype(int)
    order = np.argsort(-(ideal - allocated), kind="stable")
    allocated[order[: count - allocated.sum()]] += 1
    quotas[eligible] = allocated
    return quotas


def draw_points(minority, plan, count, rng, cfg=PAPER):
    quotas = cluster_quotas(plan, count, cfg.include_singletons)
    groups = []
    for ids, quota in zip(plan.members, quotas):
        if quota:
            weights = rng.random((quota, len(ids)))
            totals = weights.sum(axis=1, keepdims=True)
            weights[totals[:, 0] == 0] = 1  # нулевая строка генератора
            weights /= weights.sum(axis=1, keepdims=True)
            groups.append(weights @ minority[list(ids)])
    if not groups:
        return minority[:0].copy()
    return rng.permutation(np.vstack(groups), axis=0)
