import numpy as np

from parfenov.core import (
    PAPER,
    ParfenovConfig,
    build_clusters,
    cluster_quotas,
    inspect_trial,
    point_in_hull_lp,
)


def test_triangle_membership():
    triangle = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    for point, expected in [([0.2, 0.3], True), ([0.5, 0.5], True), ([0.9, 0.9], False)]:
        assert point_in_hull_lp(point, triangle) == expected
        assert inspect_trial(triangle, np.array([point]), PAPER)[0] == expected


def test_unsafe_candidate_starts_next_cluster():
    # B отклоняется для A из-за середины отрезка, но становится началом следующего кластера.
    assert build_clusters([[0.0], [2.0]], [[1.0]]).members == ((0,), (1,))


def test_degenerate_system():
    # Минимум нормы в редуцированной системе даёт отрицательный опорный вес.
    square = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    interior = np.array([[0.05, 0.05]])
    assert inspect_trial(square, interior, ParfenovConfig(resolve_degenerate=False)) == (False, True)
    assert inspect_trial(square, interior, PAPER) == (True, True)


def test_one_dimensional_example():
    # Сквозной одномерный пример из сопровождающего разбора.
    example_minority = np.array([[0.0], [3.0], [4.0]])
    example_majority = np.array([[1.0], [8.0], [9.0], [10.0], [11.0], [12.0], [13.0], [14.0]])
    example_plan = build_clusters(example_minority, example_majority)
    assert example_plan.members == ((0,), (1, 2))
    np.testing.assert_array_equal(cluster_quotas(example_plan, 5), [3, 2])
