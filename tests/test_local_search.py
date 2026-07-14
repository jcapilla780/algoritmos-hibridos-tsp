from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.local_search import (
    TwoOptResult,
    apply_two_opt_move,
    solve_two_opt,
    two_opt_delta,
    two_opt_search,
)
from src.tsp import TSPProblem


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def square_problem() -> TSPProblem:
    """
    Instancia de cuatro ciudades situadas en los vértices de un cuadrado.

    Los lados tienen longitud 1 y las diagonales longitud sqrt(2).
    La ruta 0-1-2-3 es óptima y tiene longitud 4.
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


@pytest.fixture
def pentagon_problem() -> TSPProblem:
    """
    Instancia euclídea de cinco ciudades.

    La matriz se construye directamente a partir de coordenadas para disponer
    de una instancia ligeramente mayor con varios movimientos 2-opt posibles.
    """

    coordinates = np.array(
        [
            [0.0, 0.0],
            [2.0, 0.0],
            [3.0, 2.0],
            [1.5, 4.0],
            [0.0, 2.0],
        ],
        dtype=np.float64,
    )

    differences = (
        coordinates[:, np.newaxis, :]
        - coordinates[np.newaxis, :, :]
    )
    distance_matrix = np.linalg.norm(differences, axis=2)

    return TSPProblem(
        name="pentagon5",
        dimension=5,
        node_ids=(1, 2, 3, 4, 5),
        distance_matrix=distance_matrix,
        source_path=Path("pentagon5.tsp"),
    )


@pytest.fixture
def triangle_problem() -> TSPProblem:
    """Instancia mínima sin movimientos 2-opt no redundantes."""

    distance_matrix = np.array(
        [
            [0.0, 1.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )

    return TSPProblem(
        name="triangle3",
        dimension=3,
        node_ids=(1, 2, 3),
        distance_matrix=distance_matrix,
        source_path=Path("triangle3.tsp"),
    )


# ---------------------------------------------------------------------------
# TwoOptResult
# ---------------------------------------------------------------------------


def test_two_opt_result_accepts_valid_data() -> None:
    route = np.array([0, 1, 2, 3], dtype=np.int64)

    result = TwoOptResult(
        route=route,
        initial_length=5.0,
        length=4.0,
        passes=2,
        accepted_moves=1,
        evaluated_moves=5,
        convergence_history=(5.0, 4.0),
    )

    assert result.initial_length == pytest.approx(5.0)
    assert result.length == pytest.approx(4.0)
    assert result.passes == 2
    assert result.accepted_moves == 1
    assert result.evaluated_moves == 5
    assert result.route.flags.writeable is False


def test_two_opt_result_calculates_improvements() -> None:
    result = TwoOptResult(
        route=np.array([0, 1, 2, 3], dtype=np.int64),
        initial_length=10.0,
        length=8.0,
        passes=2,
        accepted_moves=1,
        evaluated_moves=6,
        convergence_history=(10.0, 8.0),
    )

    assert result.absolute_improvement == pytest.approx(2.0)
    assert result.relative_improvement == pytest.approx(20.0)


def test_two_opt_result_relative_improvement_handles_zero_initial_length() -> None:
    result = TwoOptResult(
        route=np.array([0, 1], dtype=np.int64),
        initial_length=0.0,
        length=0.0,
        passes=0,
        accepted_moves=0,
        evaluated_moves=0,
        convergence_history=(0.0,),
    )

    assert result.relative_improvement == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("field", "value", "expected_message"),
    [
        ("passes", -1, "passes"),
        ("accepted_moves", -1, "accepted_moves"),
        ("evaluated_moves", -1, "evaluated_moves"),
    ],
)
def test_two_opt_result_rejects_negative_counters(
    field: str,
    value: int,
    expected_message: str,
) -> None:
    arguments = {
        "route": np.array([0, 1, 2, 3], dtype=np.int64),
        "initial_length": 5.0,
        "length": 4.0,
        "passes": 1,
        "accepted_moves": 1,
        "evaluated_moves": 3,
        "convergence_history": (5.0, 4.0),
    }
    arguments[field] = value

    with pytest.raises(ValueError, match=expected_message):
        TwoOptResult(**arguments)  # type: ignore[arg-type]


def test_two_opt_result_rejects_invalid_history_length() -> None:
    with pytest.raises(ValueError, match="una entrada adicional"):
        TwoOptResult(
            route=np.array([0, 1, 2, 3], dtype=np.int64),
            initial_length=5.0,
            length=4.0,
            passes=1,
            accepted_moves=1,
            evaluated_moves=3,
            convergence_history=(5.0,),
        )


def test_two_opt_result_rejects_increasing_history() -> None:
    with pytest.raises(ValueError, match="incrementos"):
        TwoOptResult(
            route=np.array([0, 1, 2, 3], dtype=np.int64),
            initial_length=5.0,
            length=6.0,
            passes=1,
            accepted_moves=1,
            evaluated_moves=3,
            convergence_history=(5.0, 6.0),
        )


def test_two_opt_result_rejects_non_integer_route() -> None:
    with pytest.raises(TypeError, match="índices enteros"):
        TwoOptResult(
            route=np.array([0.0, 1.0, 2.0, 3.0]),
            initial_length=5.0,
            length=5.0,
            passes=0,
            accepted_moves=0,
            evaluated_moves=0,
            convergence_history=(5.0,),
        )


# ---------------------------------------------------------------------------
# Cálculo del delta 2-opt
# ---------------------------------------------------------------------------


def test_two_opt_delta_matches_complete_recalculation(
    pentagon_problem: TSPProblem,
) -> None:
    route = np.array([0, 2, 1, 4, 3], dtype=np.int64)
    start = 1
    end = 3

    original_length = pentagon_problem.route_length(route)
    modified_route = apply_two_opt_move(route, start, end)
    modified_length = pentagon_problem.route_length(modified_route)

    delta = two_opt_delta(
        pentagon_problem,
        route,
        start,
        end,
    )

    assert delta == pytest.approx(
        modified_length - original_length,
        abs=1e-12,
    )


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (0, 1),
        (1, 2),
        (2, 3),
    ],
)
def test_two_opt_delta_matches_recalculation_for_square_moves(
    square_problem: TSPProblem,
    start: int,
    end: int,
) -> None:
    route = np.array([0, 2, 1, 3], dtype=np.int64)

    original_length = square_problem.route_length(route)
    modified_route = apply_two_opt_move(route, start, end)
    modified_length = square_problem.route_length(modified_route)

    delta = two_opt_delta(
        square_problem,
        route,
        start,
        end,
    )

    assert delta == pytest.approx(
        modified_length - original_length,
        abs=1e-12,
    )


def test_two_opt_delta_is_negative_for_improving_move(
    square_problem: TSPProblem,
) -> None:
    route = np.array([0, 2, 1, 3], dtype=np.int64)

    delta = two_opt_delta(
        square_problem,
        route,
        start=1,
        end=2,
    )

    assert delta < 0.0


def test_two_opt_delta_requires_tsp_problem() -> None:
    route = np.array([0, 1, 2, 3], dtype=np.int64)

    with pytest.raises(TypeError, match="TSPProblem"):
        two_opt_delta(
            None,  # type: ignore[arg-type]
            route,
            start=1,
            end=2,
        )


def test_two_opt_delta_rejects_invalid_route(
    square_problem: TSPProblem,
) -> None:
    route = np.array([0, 1, 1, 3], dtype=np.int64)

    with pytest.raises(
        ValueError,
        match="cada ciudad exactamente una vez",
    ):
        two_opt_delta(
            square_problem,
            route,
            start=1,
            end=2,
        )


@pytest.mark.parametrize(
    ("start", "end", "expected_message"),
    [
        (-1, 2, "start"),
        (1, 4, "end"),
        (2, 1, "start < end"),
        (1, 1, "start < end"),
        (0, 3, "dimension - 2"),
    ],
)
def test_two_opt_delta_rejects_invalid_move_indices(
    square_problem: TSPProblem,
    start: int,
    end: int,
    expected_message: str,
) -> None:
    route = np.array([0, 1, 2, 3], dtype=np.int64)

    with pytest.raises(ValueError, match=expected_message):
        two_opt_delta(
            square_problem,
            route,
            start=start,
            end=end,
        )


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (True, 2),
        (1.5, 2),
        (1, False),
        (1, 2.5),
    ],
)
def test_two_opt_delta_requires_integer_move_indices(
    square_problem: TSPProblem,
    start: object,
    end: object,
) -> None:
    route = np.array([0, 1, 2, 3], dtype=np.int64)

    with pytest.raises(TypeError):
        two_opt_delta(
            square_problem,
            route,
            start=start,  # type: ignore[arg-type]
            end=end,  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# Aplicación de movimientos
# ---------------------------------------------------------------------------


def test_apply_two_opt_move_reverses_selected_segment() -> None:
    route = np.array([0, 1, 2, 3, 4], dtype=np.int64)

    modified = apply_two_opt_move(
        route,
        start=1,
        end=3,
    )

    expected = np.array([0, 3, 2, 1, 4], dtype=np.int64)
    np.testing.assert_array_equal(modified, expected)


def test_apply_two_opt_move_does_not_modify_original_route() -> None:
    route = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    original = route.copy()

    apply_two_opt_move(route, start=1, end=3)

    np.testing.assert_array_equal(route, original)


def test_apply_two_opt_move_returns_independent_int64_array() -> None:
    route = [0, 1, 2, 3, 4]

    modified = apply_two_opt_move(
        route,
        start=1,
        end=3,
    )

    assert modified.dtype == np.int64
    assert not np.shares_memory(modified, np.asarray(route))


def test_apply_two_opt_move_accepts_integral_float_route() -> None:
    route = np.array(
        [0.0, 1.0, 2.0, 3.0],
        dtype=np.float64,
    )

    modified = apply_two_opt_move(
        route,
        start=1,
        end=2,
    )

    expected = np.array([0, 2, 1, 3], dtype=np.int64)
    np.testing.assert_array_equal(modified, expected)


def test_apply_two_opt_move_rejects_fractional_route() -> None:
    route = np.array([0.0, 1.5, 2.0, 3.0])

    with pytest.raises(ValueError, match="índices enteros"):
        apply_two_opt_move(route, start=1, end=2)


def test_apply_two_opt_move_rejects_non_vector_route() -> None:
    route = np.array(
        [
            [0, 1],
            [2, 3],
        ]
    )

    with pytest.raises(ValueError, match="vector unidimensional"):
        apply_two_opt_move(route, start=1, end=2)


def test_apply_two_opt_move_requires_at_least_four_cities() -> None:
    route = np.array([0, 1, 2], dtype=np.int64)

    with pytest.raises(ValueError, match="al menos cuatro ciudades"):
        apply_two_opt_move(route, start=1, end=2)


# ---------------------------------------------------------------------------
# Búsqueda local 2-opt
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("first_improvement", [True, False])
def test_two_opt_search_improves_crossed_square_route(
    square_problem: TSPProblem,
    first_improvement: bool,
) -> None:
    initial_route = np.array([0, 2, 1, 3], dtype=np.int64)
    initial_length = square_problem.route_length(initial_route)

    result = two_opt_search(
        square_problem,
        initial_route,
        first_improvement=first_improvement,
    )

    square_problem.validate_route(result.route)

    assert result.initial_length == pytest.approx(initial_length)
    assert result.length == pytest.approx(4.0)
    assert result.length < result.initial_length
    assert result.accepted_moves >= 1
    assert result.evaluated_moves >= result.accepted_moves


def test_two_opt_search_does_not_modify_initial_route(
    square_problem: TSPProblem,
) -> None:
    initial_route = np.array([0, 2, 1, 3], dtype=np.int64)
    original = initial_route.copy()

    two_opt_search(square_problem, initial_route)

    np.testing.assert_array_equal(initial_route, original)


def test_two_opt_search_returns_read_only_route(
    square_problem: TSPProblem,
) -> None:
    initial_route = np.array([0, 2, 1, 3], dtype=np.int64)

    result = two_opt_search(square_problem, initial_route)

    assert result.route.flags.writeable is False


def test_two_opt_search_keeps_already_optimal_square_route(
    square_problem: TSPProblem,
) -> None:
    initial_route = np.array([0, 1, 2, 3], dtype=np.int64)

    result = two_opt_search(
        square_problem,
        initial_route,
    )

    assert result.length == pytest.approx(4.0)
    assert result.initial_length == pytest.approx(4.0)
    assert result.accepted_moves == 0
    assert result.convergence_history == pytest.approx((4.0,))
    np.testing.assert_array_equal(result.route, initial_route)


def test_two_opt_search_history_matches_accepted_moves(
    pentagon_problem: TSPProblem,
) -> None:
    initial_route = np.array([0, 2, 4, 1, 3], dtype=np.int64)

    result = two_opt_search(
        pentagon_problem,
        initial_route,
    )

    assert (
        len(result.convergence_history)
        == result.accepted_moves + 1
    )
    assert result.convergence_history[0] == pytest.approx(
        result.initial_length
    )
    assert result.convergence_history[-1] == pytest.approx(
        result.length
    )

    differences = np.diff(result.convergence_history)
    assert np.all(differences <= 1e-9)


def test_best_improvement_evaluates_at_least_as_many_moves_as_first(
    square_problem: TSPProblem,
) -> None:
    initial_route = np.array([0, 2, 1, 3], dtype=np.int64)

    first_result = two_opt_search(
        square_problem,
        initial_route,
        first_improvement=True,
    )
    best_result = two_opt_search(
        square_problem,
        initial_route,
        first_improvement=False,
    )

    assert (
        best_result.evaluated_moves
        >= first_result.evaluated_moves
    )
    assert best_result.length == pytest.approx(first_result.length)


def test_two_opt_search_respects_max_passes(
    pentagon_problem: TSPProblem,
) -> None:
    initial_route = np.array([0, 2, 4, 1, 3], dtype=np.int64)

    result = two_opt_search(
        pentagon_problem,
        initial_route,
        max_passes=1,
    )

    assert result.passes == 1
    assert result.accepted_moves <= 1
    assert result.length <= result.initial_length + 1e-9


def test_two_opt_search_triangle_returns_without_moves(
    triangle_problem: TSPProblem,
) -> None:
    initial_route = np.array([0, 1, 2], dtype=np.int64)

    result = two_opt_search(
        triangle_problem,
        initial_route,
    )

    assert result.passes == 0
    assert result.accepted_moves == 0
    assert result.evaluated_moves == 0
    assert result.length == pytest.approx(result.initial_length)
    np.testing.assert_array_equal(result.route, initial_route)


def test_two_opt_search_requires_tsp_problem() -> None:
    route = np.array([0, 1, 2, 3], dtype=np.int64)

    with pytest.raises(TypeError, match="TSPProblem"):
        two_opt_search(
            None,  # type: ignore[arg-type]
            route,
        )


def test_two_opt_search_rejects_invalid_initial_route(
    square_problem: TSPProblem,
) -> None:
    route = np.array([0, 1, 1, 3], dtype=np.int64)

    with pytest.raises(
        ValueError,
        match="cada ciudad exactamente una vez",
    ):
        two_opt_search(square_problem, route)


@pytest.mark.parametrize("first_improvement", [0, 1, "yes", None])
def test_two_opt_search_requires_boolean_strategy(
    square_problem: TSPProblem,
    first_improvement: object,
) -> None:
    route = np.array([0, 1, 2, 3], dtype=np.int64)

    with pytest.raises(TypeError, match="booleano"):
        two_opt_search(
            square_problem,
            route,
            first_improvement=first_improvement,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("max_passes", [0, -1, -10])
def test_two_opt_search_rejects_non_positive_max_passes(
    square_problem: TSPProblem,
    max_passes: int,
) -> None:
    route = np.array([0, 1, 2, 3], dtype=np.int64)

    with pytest.raises(ValueError, match="positivo"):
        two_opt_search(
            square_problem,
            route,
            max_passes=max_passes,
        )


@pytest.mark.parametrize("max_passes", [1.5, True, "2"])
def test_two_opt_search_requires_integer_max_passes(
    square_problem: TSPProblem,
    max_passes: object,
) -> None:
    route = np.array([0, 1, 2, 3], dtype=np.int64)

    with pytest.raises(TypeError, match="entero o None"):
        two_opt_search(
            square_problem,
            route,
            max_passes=max_passes,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "improvement_tolerance",
    [-1.0, np.inf, np.nan],
)
def test_two_opt_search_rejects_invalid_tolerance(
    square_problem: TSPProblem,
    improvement_tolerance: float,
) -> None:
    route = np.array([0, 1, 2, 3], dtype=np.int64)

    with pytest.raises(ValueError, match="improvement_tolerance"):
        two_opt_search(
            square_problem,
            route,
            improvement_tolerance=improvement_tolerance,
        )


# ---------------------------------------------------------------------------
# Construcción y resolución mediante solve_two_opt
# ---------------------------------------------------------------------------


def test_solve_two_opt_random_initialization_is_reproducible(
    pentagon_problem: TSPProblem,
) -> None:
    rng_a = np.random.default_rng(20260701)
    rng_b = np.random.default_rng(20260701)

    result_a = solve_two_opt(
        pentagon_problem,
        rng_a,
        initialization="random",
    )
    result_b = solve_two_opt(
        pentagon_problem,
        rng_b,
        initialization="random",
    )

    np.testing.assert_array_equal(result_a.route, result_b.route)
    assert result_a.initial_length == pytest.approx(
        result_b.initial_length
    )
    assert result_a.length == pytest.approx(result_b.length)
    assert result_a.convergence_history == pytest.approx(
        result_b.convergence_history
    )


def test_solve_two_opt_random_initialization_returns_valid_route(
    pentagon_problem: TSPProblem,
) -> None:
    rng = np.random.default_rng(12345)

    result = solve_two_opt(
        pentagon_problem,
        rng,
        initialization="random",
    )

    pentagon_problem.validate_route(result.route)
    assert result.length <= result.initial_length + 1e-9


def test_solve_two_opt_nearest_neighbor_is_deterministic(
    pentagon_problem: TSPProblem,
) -> None:
    rng_a = np.random.default_rng(1)
    rng_b = np.random.default_rng(999)

    result_a = solve_two_opt(
        pentagon_problem,
        rng_a,
        initialization="nearest_neighbor",
        nearest_neighbor_start_city=0,
    )
    result_b = solve_two_opt(
        pentagon_problem,
        rng_b,
        initialization="nearest_neighbor",
        nearest_neighbor_start_city=0,
    )

    np.testing.assert_array_equal(result_a.route, result_b.route)
    assert result_a.initial_length == pytest.approx(
        result_b.initial_length
    )
    assert result_a.length == pytest.approx(result_b.length)


def test_solve_two_opt_respects_max_passes(
    pentagon_problem: TSPProblem,
) -> None:
    rng = np.random.default_rng(12345)

    result = solve_two_opt(
        pentagon_problem,
        rng,
        initialization="random",
        max_passes=1,
    )

    assert result.passes <= 1


def test_solve_two_opt_rejects_invalid_initialization(
    square_problem: TSPProblem,
) -> None:
    rng = np.random.default_rng(123)

    with pytest.raises(ValueError, match="Inicialización no válida"):
        solve_two_opt(
            square_problem,
            rng,
            initialization="invalid",
        )


def test_solve_two_opt_requires_numpy_generator(
    square_problem: TSPProblem,
) -> None:
    with pytest.raises(TypeError, match="numpy.random.Generator"):
        solve_two_opt(
            square_problem,
            rng=None,  # type: ignore[arg-type]
        )


def test_solve_two_opt_rejects_invalid_nearest_neighbor_start(
    square_problem: TSPProblem,
) -> None:
    rng = np.random.default_rng(123)

    with pytest.raises(ValueError, match="start_city"):
        solve_two_opt(
            square_problem,
            rng,
            initialization="nearest_neighbor",
            nearest_neighbor_start_city=4,
        )