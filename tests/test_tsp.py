from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.tsp import TSPProblem, calculate_optimality_gap


@pytest.fixture
def square_problem() -> TSPProblem:
    """
    Instancia simétrica sencilla con cuatro ciudades formando un cuadrado.

    Distancias:
    - lados: 1
    - diagonales: sqrt(2)

    La ruta óptima 0-1-2-3 tiene longitud 4.
    """

    distance_matrix = np.array(
        [
            [0.0, 1.0, np.sqrt(2.0), 1.0],
            [1.0, 0.0, 1.0, np.sqrt(2.0)],
            [np.sqrt(2.0), 1.0, 0.0, 1.0],
            [1.0, np.sqrt(2.0), 1.0, 0.0],
        ],
        dtype=np.float64,
    )

    return TSPProblem(
        name="square4",
        dimension=4,
        node_ids=(1, 2, 3, 4),
        distance_matrix=distance_matrix,
        source_path=Path("square4.tsp"),
    )


def test_problem_initialization(square_problem: TSPProblem) -> None:
    assert square_problem.name == "square4"
    assert square_problem.dimension == 4
    assert square_problem.node_ids == (1, 2, 3, 4)
    assert square_problem.distance_matrix.shape == (4, 4)
    assert square_problem.distance_matrix.flags.writeable is False


def test_indices_property(square_problem: TSPProblem) -> None:
    expected = np.array([0, 1, 2, 3], dtype=np.int64)

    np.testing.assert_array_equal(square_problem.indices, expected)


def test_id_to_index_mapping(square_problem: TSPProblem) -> None:
    assert square_problem.id_to_index == {
        1: 0,
        2: 1,
        3: 2,
        4: 3,
    }


@pytest.mark.parametrize(
    "route",
    [
        np.array([0, 1, 2, 3], dtype=np.int64),
        [3, 2, 1, 0],
        (1, 3, 0, 2),
    ],
)
def test_validate_route_accepts_valid_routes(
    square_problem: TSPProblem,
    route: list[int] | tuple[int, ...] | np.ndarray,
) -> None:
    square_problem.validate_route(route)


@pytest.mark.parametrize(
    ("route", "expected_message"),
    [
        ([0, 1, 2], "debe contener 4 ciudades"),
        ([0, 1, 2, 4], "deben estar entre 0 y 3"),
        ([0, 1, 1, 3], "cada ciudad exactamente una vez"),
        ([[0, 1], [2, 3]], "vector unidimensional"),
        ([0.0, 1.5, 2.0, 3.0], "deben ser enteros"),
    ],
)
def test_validate_route_rejects_invalid_routes(
    square_problem: TSPProblem,
    route: object,
    expected_message: str,
) -> None:
    with pytest.raises(ValueError, match=expected_message):
        square_problem.validate_route(route)  # type: ignore[arg-type]


def test_route_length_for_optimal_square_route(
    square_problem: TSPProblem,
) -> None:
    route = np.array([0, 1, 2, 3], dtype=np.int64)

    length = square_problem.route_length(route)

    assert length == pytest.approx(4.0)


def test_route_length_closes_cycle_automatically(
    square_problem: TSPProblem,
) -> None:
    route = np.array([0, 1, 3, 2], dtype=np.int64)

    expected = (
        square_problem.distance_matrix[0, 1]
        + square_problem.distance_matrix[1, 3]
        + square_problem.distance_matrix[3, 2]
        + square_problem.distance_matrix[2, 0]
    )

    assert square_problem.route_length(route) == pytest.approx(expected)


def test_route_length_without_validation(
    square_problem: TSPProblem,
) -> None:
    route = np.array([0, 1, 2, 3], dtype=np.int64)

    length = square_problem.route_length(route, validate=False)

    assert length == pytest.approx(4.0)


def test_random_route_is_valid_and_reproducible(
    square_problem: TSPProblem,
) -> None:
    rng_a = np.random.default_rng(12345)
    rng_b = np.random.default_rng(12345)

    route_a = square_problem.random_route(rng_a)
    route_b = square_problem.random_route(rng_b)

    square_problem.validate_route(route_a)
    square_problem.validate_route(route_b)

    np.testing.assert_array_equal(route_a, route_b)


def test_random_route_requires_numpy_generator(
    square_problem: TSPProblem,
) -> None:
    with pytest.raises(TypeError, match="numpy.random.Generator"):
        square_problem.random_route(None)  # type: ignore[arg-type]


def test_nearest_neighbor_route_is_valid(
    square_problem: TSPProblem,
) -> None:
    route = square_problem.nearest_neighbor_route(start_city=0)

    square_problem.validate_route(route)
    assert route[0] == 0


def test_nearest_neighbor_route_is_deterministic(
    square_problem: TSPProblem,
) -> None:
    route_a = square_problem.nearest_neighbor_route(start_city=0)
    route_b = square_problem.nearest_neighbor_route(start_city=0)

    np.testing.assert_array_equal(route_a, route_b)


@pytest.mark.parametrize("start_city", [-1, 4])
def test_nearest_neighbor_rejects_invalid_start_city(
    square_problem: TSPProblem,
    start_city: int,
) -> None:
    with pytest.raises(ValueError, match="start_city"):
        square_problem.nearest_neighbor_route(start_city=start_city)


def test_internal_route_to_node_ids(
    square_problem: TSPProblem,
) -> None:
    route = np.array([0, 2, 1, 3], dtype=np.int64)

    node_ids = square_problem.internal_route_to_node_ids(route)

    assert node_ids == (1, 3, 2, 4)


def test_node_ids_to_internal_route(
    square_problem: TSPProblem,
) -> None:
    node_route = [1, 3, 2, 4]

    route = square_problem.node_ids_to_internal_route(node_route)

    expected = np.array([0, 2, 1, 3], dtype=np.int64)
    np.testing.assert_array_equal(route, expected)


def test_node_ids_to_internal_route_rejects_unknown_node(
    square_problem: TSPProblem,
) -> None:
    with pytest.raises(ValueError, match="no pertenece a la instancia"):
        square_problem.node_ids_to_internal_route([1, 2, 3, 99])


def test_calculate_optimality_gap_zero() -> None:
    assert calculate_optimality_gap(100.0, 100.0) == pytest.approx(0.0)


def test_calculate_optimality_gap_positive() -> None:
    assert calculate_optimality_gap(110.0, 100.0) == pytest.approx(10.0)


@pytest.mark.parametrize(
    ("route_length", "optimal_length"),
    [
        (np.inf, 100.0),
        (np.nan, 100.0),
        (100.0, 0.0),
        (100.0, -1.0),
        (100.0, np.inf),
        (100.0, np.nan),
    ],
)
def test_calculate_optimality_gap_rejects_invalid_values(
    route_length: float,
    optimal_length: float,
) -> None:
    with pytest.raises(ValueError):
        calculate_optimality_gap(route_length, optimal_length)


def test_calculate_optimality_gap_rejects_better_than_optimum() -> None:
    with pytest.raises(ValueError, match="menor que el óptimo conocido"):
        calculate_optimality_gap(99.0, 100.0)


@pytest.mark.parametrize(
    ("dimension", "node_ids", "distance_matrix", "expected_message"),
    [
        (
            1,
            (1,),
            np.array([[0.0]]),
            "al menos dos ciudades",
        ),
        (
            3,
            (1, 2),
            np.zeros((3, 3)),
            "identificadores de nodo",
        ),
        (
            3,
            (1, 2, 3),
            np.zeros((2, 2)),
            "forma",
        ),
        (
            3,
            (1, 2, 3),
            np.array(
                [
                    [0.0, 1.0, 1.0],
                    [1.0, 0.0, -1.0],
                    [1.0, -1.0, 0.0],
                ]
            ),
            "valores negativos",
        ),
        (
            3,
            (1, 2, 3),
            np.array(
                [
                    [1.0, 1.0, 1.0],
                    [1.0, 0.0, 1.0],
                    [1.0, 1.0, 0.0],
                ]
            ),
            "diagonal",
        ),
        (
            3,
            (1, 2, 3),
            np.array(
                [
                    [0.0, 1.0, 2.0],
                    [3.0, 0.0, 1.0],
                    [2.0, 1.0, 0.0],
                ]
            ),
            "simétricas",
        ),
    ],
)
def test_problem_rejects_invalid_configuration(
    dimension: int,
    node_ids: tuple[int, ...],
    distance_matrix: np.ndarray,
    expected_message: str,
) -> None:
    with pytest.raises(ValueError, match=expected_message):
        TSPProblem(
            name="invalid",
            dimension=dimension,
            node_ids=node_ids,
            distance_matrix=distance_matrix,
            source_path=Path("invalid.tsp"),
        )