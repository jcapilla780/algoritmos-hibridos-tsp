from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from config import (
    GeneticAlgorithmConfig,
    MemeticAlgorithmConfig,
    TwoOptConfig,
)
from src.genetic_algorithm import EvolutionResult, run_genetic_algorithm
from src.memetic_algorithm import (
    MemeticAlgorithmResult,
    run_memetic_algorithm,
)
from src.tsp import TSPProblem


# ---------------------------------------------------------------------------
# Fixtures y configuraciones auxiliares
# ---------------------------------------------------------------------------


@pytest.fixture
def hexagon_problem() -> TSPProblem:
    """
    Instancia euclídea regular de seis ciudades.

    Es suficientemente pequeña para mantener rápidos los tests, pero permite
    aplicar varios movimientos 2-opt y ejecutar distintas generaciones.
    """

    angles = np.linspace(
        0.0,
        2.0 * np.pi,
        num=6,
        endpoint=False,
    )
    coordinates = np.column_stack(
        (
            np.cos(angles),
            np.sin(angles),
        )
    )

    differences = (
        coordinates[:, np.newaxis, :]
        - coordinates[np.newaxis, :, :]
    )
    distance_matrix = np.linalg.norm(differences, axis=2)

    return TSPProblem(
        name="hexagon6",
        dimension=6,
        node_ids=(1, 2, 3, 4, 5, 6),
        distance_matrix=distance_matrix,
        source_path=Path("hexagon6.tsp"),
    )


@pytest.fixture
def small_ga_config() -> GeneticAlgorithmConfig:
    """Configuración evolutiva reducida para los tests."""

    return GeneticAlgorithmConfig(
        population_size=12,
        generations=6,
        tournament_size=3,
        crossover_probability=0.90,
        mutation_probability=0.20,
        elitism_size=2,
        crossover_operator="ordered",
        mutation_operator="swap",
    )


@pytest.fixture
def first_improvement_config() -> TwoOptConfig:
    """Configuración 2-opt mediante first improvement."""

    return TwoOptConfig(
        initialization="random",
        first_improvement=True,
        max_passes=None,
    )


@pytest.fixture
def best_improvement_config() -> TwoOptConfig:
    """Configuración 2-opt mediante best improvement."""

    return TwoOptConfig(
        initialization="random",
        first_improvement=False,
        max_passes=None,
    )


def build_evolution_result() -> EvolutionResult:
    """Construye un resultado evolutivo válido para tests unitarios."""

    return EvolutionResult(
        route=np.array([0, 1, 2, 3], dtype=np.int64),
        length=4.0,
        seed=123,
        generations=2,
        evaluations=30,
        elapsed_seconds=0.1,
        best_generation=1,
        best_history=(5.0, 4.0, 4.0),
        generation_best_history=(5.0, 4.0, 4.0),
        generation_mean_history=(6.0, 5.0, 4.5),
        generation_worst_history=(7.0, 6.0, 5.0),
    )


# ---------------------------------------------------------------------------
# MemeticAlgorithmResult
# ---------------------------------------------------------------------------


def test_memetic_result_accepts_valid_data() -> None:
    evolution = build_evolution_result()

    result = MemeticAlgorithmResult(
        evolution=evolution,
        local_search_candidates=20,
        local_search_applications=10,
        local_search_accepted_moves=15,
        local_search_evaluated_moves=80,
        local_search_absolute_improvement=12.5,
        local_search_probability=0.50,
        local_search_max_passes=5,
        first_improvement=True,
    )

    assert result.evolution is evolution
    assert result.local_search_candidates == 20
    assert result.local_search_applications == 10
    assert result.local_search_accepted_moves == 15
    assert result.local_search_evaluated_moves == 80
    assert result.local_search_absolute_improvement == pytest.approx(12.5)
    assert result.local_search_probability == pytest.approx(0.50)
    assert result.local_search_max_passes == 5
    assert result.first_improvement is True


def test_memetic_result_delegates_evolution_properties() -> None:
    evolution = build_evolution_result()

    result = MemeticAlgorithmResult(
        evolution=evolution,
        local_search_candidates=10,
        local_search_applications=5,
        local_search_accepted_moves=4,
        local_search_evaluated_moves=20,
        local_search_absolute_improvement=3.0,
        local_search_probability=0.50,
        local_search_max_passes=5,
        first_improvement=True,
    )

    assert result.route is evolution.route
    assert result.length == pytest.approx(evolution.length)
    assert result.seed == evolution.seed
    assert result.generations == evolution.generations
    assert result.evaluations == evolution.evaluations
    assert result.elapsed_seconds == pytest.approx(
        evolution.elapsed_seconds
    )
    assert result.best_generation == evolution.best_generation
    assert result.best_history == evolution.best_history
    assert (
        result.generation_best_history
        == evolution.generation_best_history
    )
    assert (
        result.generation_mean_history
        == evolution.generation_mean_history
    )
    assert (
        result.generation_worst_history
        == evolution.generation_worst_history
    )
    assert result.initial_best_length == pytest.approx(
        evolution.initial_best_length
    )
    assert result.absolute_improvement == pytest.approx(
        evolution.absolute_improvement
    )
    assert result.relative_improvement == pytest.approx(
        evolution.relative_improvement
    )


def test_memetic_result_calculates_local_search_metrics() -> None:
    result = MemeticAlgorithmResult(
        evolution=build_evolution_result(),
        local_search_candidates=20,
        local_search_applications=10,
        local_search_accepted_moves=15,
        local_search_evaluated_moves=80,
        local_search_absolute_improvement=12.0,
        local_search_probability=0.50,
        local_search_max_passes=5,
        first_improvement=True,
    )

    assert result.local_search_application_rate == pytest.approx(50.0)
    assert result.mean_local_search_improvement == pytest.approx(1.2)
    assert (
        result.mean_accepted_moves_per_application
        == pytest.approx(1.5)
    )


def test_memetic_result_handles_zero_local_search_activity() -> None:
    result = MemeticAlgorithmResult(
        evolution=build_evolution_result(),
        local_search_candidates=0,
        local_search_applications=0,
        local_search_accepted_moves=0,
        local_search_evaluated_moves=0,
        local_search_absolute_improvement=0.0,
        local_search_probability=0.0,
        local_search_max_passes=5,
        first_improvement=True,
    )

    assert result.local_search_application_rate == pytest.approx(0.0)
    assert result.mean_local_search_improvement == pytest.approx(0.0)
    assert (
        result.mean_accepted_moves_per_application
        == pytest.approx(0.0)
    )


def test_memetic_result_requires_evolution_result() -> None:
    with pytest.raises(TypeError, match="EvolutionResult"):
        MemeticAlgorithmResult(
            evolution=None,  # type: ignore[arg-type]
            local_search_candidates=0,
            local_search_applications=0,
            local_search_accepted_moves=0,
            local_search_evaluated_moves=0,
            local_search_absolute_improvement=0.0,
            local_search_probability=0.0,
            local_search_max_passes=5,
            first_improvement=True,
        )


@pytest.mark.parametrize(
    "field",
    [
        "local_search_candidates",
        "local_search_applications",
        "local_search_accepted_moves",
        "local_search_evaluated_moves",
    ],
)
def test_memetic_result_rejects_negative_counters(
    field: str,
) -> None:
    arguments: dict[str, object] = {
        "evolution": build_evolution_result(),
        "local_search_candidates": 10,
        "local_search_applications": 5,
        "local_search_accepted_moves": 4,
        "local_search_evaluated_moves": 20,
        "local_search_absolute_improvement": 3.0,
        "local_search_probability": 0.50,
        "local_search_max_passes": 5,
        "first_improvement": True,
    }
    arguments[field] = -1

    with pytest.raises(ValueError, match=field):
        MemeticAlgorithmResult(**arguments)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "field",
    [
        "local_search_candidates",
        "local_search_applications",
        "local_search_accepted_moves",
        "local_search_evaluated_moves",
    ],
)
@pytest.mark.parametrize("value", [1.5, True, "2"])
def test_memetic_result_requires_integer_counters(
    field: str,
    value: object,
) -> None:
    arguments: dict[str, object] = {
        "evolution": build_evolution_result(),
        "local_search_candidates": 10,
        "local_search_applications": 5,
        "local_search_accepted_moves": 4,
        "local_search_evaluated_moves": 20,
        "local_search_absolute_improvement": 3.0,
        "local_search_probability": 0.50,
        "local_search_max_passes": 5,
        "first_improvement": True,
    }
    arguments[field] = value

    with pytest.raises(TypeError, match=field):
        MemeticAlgorithmResult(**arguments)  # type: ignore[arg-type]


def test_memetic_result_rejects_more_applications_than_candidates() -> None:
    with pytest.raises(
        ValueError,
        match="no puede superar",
    ):
        MemeticAlgorithmResult(
            evolution=build_evolution_result(),
            local_search_candidates=5,
            local_search_applications=6,
            local_search_accepted_moves=4,
            local_search_evaluated_moves=20,
            local_search_absolute_improvement=3.0,
            local_search_probability=0.50,
            local_search_max_passes=5,
            first_improvement=True,
        )


@pytest.mark.parametrize(
    "improvement",
    [-1.0, np.inf, np.nan],
)
def test_memetic_result_rejects_invalid_local_improvement(
    improvement: float,
) -> None:
    with pytest.raises(
        ValueError,
        match="local_search_absolute_improvement",
    ):
        MemeticAlgorithmResult(
            evolution=build_evolution_result(),
            local_search_candidates=10,
            local_search_applications=5,
            local_search_accepted_moves=4,
            local_search_evaluated_moves=20,
            local_search_absolute_improvement=improvement,
            local_search_probability=0.50,
            local_search_max_passes=5,
            first_improvement=True,
        )


@pytest.mark.parametrize("probability", [-0.1, 1.1])
def test_memetic_result_rejects_invalid_probability(
    probability: float,
) -> None:
    with pytest.raises(
        ValueError,
        match="local_search_probability",
    ):
        MemeticAlgorithmResult(
            evolution=build_evolution_result(),
            local_search_candidates=10,
            local_search_applications=5,
            local_search_accepted_moves=4,
            local_search_evaluated_moves=20,
            local_search_absolute_improvement=3.0,
            local_search_probability=probability,
            local_search_max_passes=5,
            first_improvement=True,
        )


@pytest.mark.parametrize("max_passes", [0, -1])
def test_memetic_result_rejects_non_positive_max_passes(
    max_passes: int,
) -> None:
    with pytest.raises(
        ValueError,
        match="local_search_max_passes",
    ):
        MemeticAlgorithmResult(
            evolution=build_evolution_result(),
            local_search_candidates=10,
            local_search_applications=5,
            local_search_accepted_moves=4,
            local_search_evaluated_moves=20,
            local_search_absolute_improvement=3.0,
            local_search_probability=0.50,
            local_search_max_passes=max_passes,
            first_improvement=True,
        )


@pytest.mark.parametrize("max_passes", [1.5, True, "5"])
def test_memetic_result_requires_integer_max_passes(
    max_passes: object,
) -> None:
    with pytest.raises(
        TypeError,
        match="local_search_max_passes",
    ):
        MemeticAlgorithmResult(
            evolution=build_evolution_result(),
            local_search_candidates=10,
            local_search_applications=5,
            local_search_accepted_moves=4,
            local_search_evaluated_moves=20,
            local_search_absolute_improvement=3.0,
            local_search_probability=0.50,
            local_search_max_passes=max_passes,  # type: ignore[arg-type]
            first_improvement=True,
        )


@pytest.mark.parametrize("first_improvement", [0, 1, "yes", None])
def test_memetic_result_requires_boolean_strategy(
    first_improvement: object,
) -> None:
    with pytest.raises(TypeError, match="first_improvement"):
        MemeticAlgorithmResult(
            evolution=build_evolution_result(),
            local_search_candidates=10,
            local_search_applications=5,
            local_search_accepted_moves=4,
            local_search_evaluated_moves=20,
            local_search_absolute_improvement=3.0,
            local_search_probability=0.50,
            local_search_max_passes=5,
            first_improvement=first_improvement,  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# Ejecución con probabilidad cero
# ---------------------------------------------------------------------------


def test_probability_zero_matches_standard_genetic_algorithm(
    hexagon_problem: TSPProblem,
    small_ga_config: GeneticAlgorithmConfig,
    first_improvement_config: TwoOptConfig,
) -> None:
    memetic_config = MemeticAlgorithmConfig(
        local_search_probability=0.0,
        local_search_max_passes=5,
    )

    ga_result = run_genetic_algorithm(
        hexagon_problem,
        seed=20260701,
        config=small_ga_config,
    )
    memetic_result = run_memetic_algorithm(
        hexagon_problem,
        seed=20260701,
        genetic_config=small_ga_config,
        memetic_config=memetic_config,
        two_opt_config=first_improvement_config,
    )

    np.testing.assert_array_equal(
        memetic_result.route,
        ga_result.route,
    )
    assert memetic_result.length == pytest.approx(ga_result.length)
    assert memetic_result.best_generation == ga_result.best_generation
    assert memetic_result.evaluations == ga_result.evaluations
    assert memetic_result.best_history == pytest.approx(
        ga_result.best_history
    )
    assert (
        memetic_result.generation_best_history
        == pytest.approx(ga_result.generation_best_history)
    )
    assert (
        memetic_result.generation_mean_history
        == pytest.approx(ga_result.generation_mean_history)
    )
    assert (
        memetic_result.generation_worst_history
        == pytest.approx(ga_result.generation_worst_history)
    )


def test_probability_zero_records_no_local_search_activity(
    hexagon_problem: TSPProblem,
    small_ga_config: GeneticAlgorithmConfig,
    first_improvement_config: TwoOptConfig,
) -> None:
    memetic_config = MemeticAlgorithmConfig(
        local_search_probability=0.0,
        local_search_max_passes=5,
    )

    result = run_memetic_algorithm(
        hexagon_problem,
        seed=123,
        genetic_config=small_ga_config,
        memetic_config=memetic_config,
        two_opt_config=first_improvement_config,
    )

    assert result.local_search_candidates == 0
    assert result.local_search_applications == 0
    assert result.local_search_accepted_moves == 0
    assert result.local_search_evaluated_moves == 0
    assert result.local_search_absolute_improvement == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Ejecución con búsqueda local
# ---------------------------------------------------------------------------


def test_run_memetic_algorithm_returns_valid_result(
    hexagon_problem: TSPProblem,
    small_ga_config: GeneticAlgorithmConfig,
    first_improvement_config: TwoOptConfig,
) -> None:
    memetic_config = MemeticAlgorithmConfig(
        local_search_probability=0.50,
        local_search_max_passes=3,
    )

    result = run_memetic_algorithm(
        hexagon_problem,
        seed=20260701,
        genetic_config=small_ga_config,
        memetic_config=memetic_config,
        two_opt_config=first_improvement_config,
    )

    assert isinstance(result, MemeticAlgorithmResult)
    assert isinstance(result.evolution, EvolutionResult)

    hexagon_problem.validate_route(result.route)

    recalculated_length = hexagon_problem.route_length(result.route)

    assert result.length == pytest.approx(
        recalculated_length,
        abs=1e-12,
    )
    assert result.seed == 20260701
    assert result.generations == small_ga_config.generations


def test_memetic_algorithm_counts_evolutionary_evaluations(
    hexagon_problem: TSPProblem,
    small_ga_config: GeneticAlgorithmConfig,
    first_improvement_config: TwoOptConfig,
) -> None:
    memetic_config = MemeticAlgorithmConfig(
        local_search_probability=0.50,
        local_search_max_passes=3,
    )

    result = run_memetic_algorithm(
        hexagon_problem,
        seed=123,
        genetic_config=small_ga_config,
        memetic_config=memetic_config,
        two_opt_config=first_improvement_config,
    )

    expected_evaluations = (
        small_ga_config.population_size
        * (small_ga_config.generations + 1)
    )

    assert result.evaluations == expected_evaluations


def test_probability_one_applies_local_search_to_every_candidate(
    hexagon_problem: TSPProblem,
    small_ga_config: GeneticAlgorithmConfig,
    first_improvement_config: TwoOptConfig,
) -> None:
    memetic_config = MemeticAlgorithmConfig(
        local_search_probability=1.0,
        local_search_max_passes=3,
    )

    result = run_memetic_algorithm(
        hexagon_problem,
        seed=123,
        genetic_config=small_ga_config,
        memetic_config=memetic_config,
        two_opt_config=first_improvement_config,
    )

    expected_candidates = (
        small_ga_config.generations
        * (
            small_ga_config.population_size
            - small_ga_config.elitism_size
        )
    )

    assert result.local_search_candidates == expected_candidates
    assert result.local_search_applications == expected_candidates
    assert result.local_search_application_rate == pytest.approx(100.0)


def test_intermediate_probability_has_consistent_counts(
    hexagon_problem: TSPProblem,
    small_ga_config: GeneticAlgorithmConfig,
    first_improvement_config: TwoOptConfig,
) -> None:
    memetic_config = MemeticAlgorithmConfig(
        local_search_probability=0.50,
        local_search_max_passes=3,
    )

    result = run_memetic_algorithm(
        hexagon_problem,
        seed=123,
        genetic_config=small_ga_config,
        memetic_config=memetic_config,
        two_opt_config=first_improvement_config,
    )

    expected_candidates = (
        small_ga_config.generations
        * (
            small_ga_config.population_size
            - small_ga_config.elitism_size
        )
    )

    assert result.local_search_candidates == expected_candidates
    assert 0 <= result.local_search_applications <= expected_candidates
    assert result.local_search_accepted_moves >= 0
    assert result.local_search_evaluated_moves >= 0
    assert result.local_search_absolute_improvement >= 0.0


def test_local_search_evaluates_moves_when_applied(
    hexagon_problem: TSPProblem,
    small_ga_config: GeneticAlgorithmConfig,
    first_improvement_config: TwoOptConfig,
) -> None:
    memetic_config = MemeticAlgorithmConfig(
        local_search_probability=1.0,
        local_search_max_passes=2,
    )

    result = run_memetic_algorithm(
        hexagon_problem,
        seed=123,
        genetic_config=small_ga_config,
        memetic_config=memetic_config,
        two_opt_config=first_improvement_config,
    )

    assert result.local_search_applications > 0
    assert result.local_search_evaluated_moves > 0


def test_local_search_accepted_moves_do_not_exceed_evaluated_moves(
    hexagon_problem: TSPProblem,
    small_ga_config: GeneticAlgorithmConfig,
    first_improvement_config: TwoOptConfig,
) -> None:
    memetic_config = MemeticAlgorithmConfig(
        local_search_probability=1.0,
        local_search_max_passes=3,
    )

    result = run_memetic_algorithm(
        hexagon_problem,
        seed=123,
        genetic_config=small_ga_config,
        memetic_config=memetic_config,
        two_opt_config=first_improvement_config,
    )

    assert (
        result.local_search_accepted_moves
        <= result.local_search_evaluated_moves
    )


def test_memetic_algorithm_histories_are_complete(
    hexagon_problem: TSPProblem,
    small_ga_config: GeneticAlgorithmConfig,
    first_improvement_config: TwoOptConfig,
) -> None:
    memetic_config = MemeticAlgorithmConfig(
        local_search_probability=0.50,
        local_search_max_passes=3,
    )

    result = run_memetic_algorithm(
        hexagon_problem,
        seed=123,
        genetic_config=small_ga_config,
        memetic_config=memetic_config,
        two_opt_config=first_improvement_config,
    )

    expected_length = small_ga_config.generations + 1

    assert len(result.best_history) == expected_length
    assert len(result.generation_best_history) == expected_length
    assert len(result.generation_mean_history) == expected_length
    assert len(result.generation_worst_history) == expected_length


def test_memetic_best_history_is_monotonic(
    hexagon_problem: TSPProblem,
    small_ga_config: GeneticAlgorithmConfig,
    first_improvement_config: TwoOptConfig,
) -> None:
    memetic_config = MemeticAlgorithmConfig(
        local_search_probability=0.50,
        local_search_max_passes=3,
    )

    result = run_memetic_algorithm(
        hexagon_problem,
        seed=123,
        genetic_config=small_ga_config,
        memetic_config=memetic_config,
        two_opt_config=first_improvement_config,
    )

    assert np.all(np.diff(result.best_history) <= 1e-9)


def test_memetic_population_statistics_are_consistent(
    hexagon_problem: TSPProblem,
    small_ga_config: GeneticAlgorithmConfig,
    first_improvement_config: TwoOptConfig,
) -> None:
    memetic_config = MemeticAlgorithmConfig(
        local_search_probability=0.50,
        local_search_max_passes=3,
    )

    result = run_memetic_algorithm(
        hexagon_problem,
        seed=123,
        genetic_config=small_ga_config,
        memetic_config=memetic_config,
        two_opt_config=first_improvement_config,
    )

    generation_best = np.asarray(
        result.generation_best_history,
        dtype=np.float64,
    )
    generation_mean = np.asarray(
        result.generation_mean_history,
        dtype=np.float64,
    )
    generation_worst = np.asarray(
        result.generation_worst_history,
        dtype=np.float64,
    )

    assert np.all(generation_best <= generation_mean + 1e-9)
    assert np.all(generation_mean <= generation_worst + 1e-9)


def test_memetic_algorithm_is_reproducible(
    hexagon_problem: TSPProblem,
    small_ga_config: GeneticAlgorithmConfig,
    first_improvement_config: TwoOptConfig,
) -> None:
    memetic_config = MemeticAlgorithmConfig(
        local_search_probability=0.50,
        local_search_max_passes=3,
    )

    result_a = run_memetic_algorithm(
        hexagon_problem,
        seed=20260701,
        genetic_config=small_ga_config,
        memetic_config=memetic_config,
        two_opt_config=first_improvement_config,
    )
    result_b = run_memetic_algorithm(
        hexagon_problem,
        seed=20260701,
        genetic_config=small_ga_config,
        memetic_config=memetic_config,
        two_opt_config=first_improvement_config,
    )

    np.testing.assert_array_equal(result_a.route, result_b.route)

    assert result_a.length == pytest.approx(result_b.length)
    assert result_a.best_generation == result_b.best_generation
    assert result_a.evaluations == result_b.evaluations
    assert result_a.best_history == pytest.approx(
        result_b.best_history
    )
    assert (
        result_a.generation_best_history
        == pytest.approx(result_b.generation_best_history)
    )
    assert (
        result_a.generation_mean_history
        == pytest.approx(result_b.generation_mean_history)
    )
    assert (
        result_a.generation_worst_history
        == pytest.approx(result_b.generation_worst_history)
    )
    assert (
        result_a.local_search_candidates
        == result_b.local_search_candidates
    )
    assert (
        result_a.local_search_applications
        == result_b.local_search_applications
    )
    assert (
        result_a.local_search_accepted_moves
        == result_b.local_search_accepted_moves
    )
    assert (
        result_a.local_search_evaluated_moves
        == result_b.local_search_evaluated_moves
    )
    assert (
        result_a.local_search_absolute_improvement
        == pytest.approx(
            result_b.local_search_absolute_improvement
        )
    )


def test_memetic_algorithm_supports_best_improvement(
    hexagon_problem: TSPProblem,
    small_ga_config: GeneticAlgorithmConfig,
    best_improvement_config: TwoOptConfig,
) -> None:
    memetic_config = MemeticAlgorithmConfig(
        local_search_probability=1.0,
        local_search_max_passes=2,
    )

    result = run_memetic_algorithm(
        hexagon_problem,
        seed=123,
        genetic_config=small_ga_config,
        memetic_config=memetic_config,
        two_opt_config=best_improvement_config,
    )

    hexagon_problem.validate_route(result.route)

    assert result.first_improvement is False
    assert result.local_search_applications > 0


def test_memetic_algorithm_supports_unlimited_local_search_passes(
    hexagon_problem: TSPProblem,
    small_ga_config: GeneticAlgorithmConfig,
    first_improvement_config: TwoOptConfig,
) -> None:
    memetic_config = MemeticAlgorithmConfig(
        local_search_probability=0.25,
        local_search_max_passes=None,
    )

    result = run_memetic_algorithm(
        hexagon_problem,
        seed=123,
        genetic_config=small_ga_config,
        memetic_config=memetic_config,
        two_opt_config=first_improvement_config,
    )

    hexagon_problem.validate_route(result.route)

    assert result.local_search_max_passes is None


def test_memetic_algorithm_supports_odd_number_of_offspring(
    hexagon_problem: TSPProblem,
    first_improvement_config: TwoOptConfig,
) -> None:
    genetic_config = GeneticAlgorithmConfig(
        population_size=9,
        generations=4,
        tournament_size=3,
        crossover_probability=0.90,
        mutation_probability=0.20,
        elitism_size=2,
        crossover_operator="ordered",
        mutation_operator="swap",
    )
    memetic_config = MemeticAlgorithmConfig(
        local_search_probability=1.0,
        local_search_max_passes=2,
    )

    result = run_memetic_algorithm(
        hexagon_problem,
        seed=123,
        genetic_config=genetic_config,
        memetic_config=memetic_config,
        two_opt_config=first_improvement_config,
    )

    expected_candidates = (
        genetic_config.generations
        * (
            genetic_config.population_size
            - genetic_config.elitism_size
        )
    )

    assert result.local_search_candidates == expected_candidates
    assert result.local_search_applications == expected_candidates
    hexagon_problem.validate_route(result.route)


def test_elapsed_time_is_finite_and_non_negative(
    hexagon_problem: TSPProblem,
    small_ga_config: GeneticAlgorithmConfig,
    first_improvement_config: TwoOptConfig,
) -> None:
    memetic_config = MemeticAlgorithmConfig(
        local_search_probability=0.50,
        local_search_max_passes=2,
    )

    result = run_memetic_algorithm(
        hexagon_problem,
        seed=123,
        genetic_config=small_ga_config,
        memetic_config=memetic_config,
        two_opt_config=first_improvement_config,
    )

    assert np.isfinite(result.elapsed_seconds)
    assert result.elapsed_seconds >= 0.0


# ---------------------------------------------------------------------------
# Validación de argumentos
# ---------------------------------------------------------------------------


def test_run_memetic_algorithm_requires_tsp_problem(
    small_ga_config: GeneticAlgorithmConfig,
    first_improvement_config: TwoOptConfig,
) -> None:
    memetic_config = MemeticAlgorithmConfig(
        local_search_probability=0.50,
        local_search_max_passes=3,
    )

    with pytest.raises(TypeError, match="TSPProblem"):
        run_memetic_algorithm(
            None,  # type: ignore[arg-type]
            seed=123,
            genetic_config=small_ga_config,
            memetic_config=memetic_config,
            two_opt_config=first_improvement_config,
        )


def test_run_memetic_algorithm_requires_genetic_config(
    hexagon_problem: TSPProblem,
    first_improvement_config: TwoOptConfig,
) -> None:
    memetic_config = MemeticAlgorithmConfig(
        local_search_probability=0.50,
        local_search_max_passes=3,
    )

    with pytest.raises(
        TypeError,
        match="GeneticAlgorithmConfig",
    ):
        run_memetic_algorithm(
            hexagon_problem,
            seed=123,
            genetic_config=None,  # type: ignore[arg-type]
            memetic_config=memetic_config,
            two_opt_config=first_improvement_config,
        )


def test_run_memetic_algorithm_requires_memetic_config(
    hexagon_problem: TSPProblem,
    small_ga_config: GeneticAlgorithmConfig,
    first_improvement_config: TwoOptConfig,
) -> None:
    with pytest.raises(
        TypeError,
        match="MemeticAlgorithmConfig",
    ):
        run_memetic_algorithm(
            hexagon_problem,
            seed=123,
            genetic_config=small_ga_config,
            memetic_config=None,  # type: ignore[arg-type]
            two_opt_config=first_improvement_config,
        )


def test_run_memetic_algorithm_requires_two_opt_config(
    hexagon_problem: TSPProblem,
    small_ga_config: GeneticAlgorithmConfig,
) -> None:
    memetic_config = MemeticAlgorithmConfig(
        local_search_probability=0.50,
        local_search_max_passes=3,
    )

    with pytest.raises(TypeError, match="TwoOptConfig"):
        run_memetic_algorithm(
            hexagon_problem,
            seed=123,
            genetic_config=small_ga_config,
            memetic_config=memetic_config,
            two_opt_config=None,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "improvement_tolerance",
    [-1.0, np.inf, np.nan],
)
def test_run_memetic_algorithm_rejects_invalid_tolerance(
    hexagon_problem: TSPProblem,
    small_ga_config: GeneticAlgorithmConfig,
    first_improvement_config: TwoOptConfig,
    improvement_tolerance: float,
) -> None:
    memetic_config = MemeticAlgorithmConfig(
        local_search_probability=0.50,
        local_search_max_passes=3,
    )

    with pytest.raises(
        ValueError,
        match="improvement_tolerance",
    ):
        run_memetic_algorithm(
            hexagon_problem,
            seed=123,
            genetic_config=small_ga_config,
            memetic_config=memetic_config,
            two_opt_config=first_improvement_config,
            improvement_tolerance=improvement_tolerance,
        )


def test_run_memetic_algorithm_propagates_seed_validation(
    hexagon_problem: TSPProblem,
    small_ga_config: GeneticAlgorithmConfig,
    first_improvement_config: TwoOptConfig,
) -> None:
    memetic_config = MemeticAlgorithmConfig(
        local_search_probability=0.50,
        local_search_max_passes=3,
    )

    with pytest.raises(ValueError, match="seed no puede ser negativo"):
        run_memetic_algorithm(
            hexagon_problem,
            seed=-1,
            genetic_config=small_ga_config,
            memetic_config=memetic_config,
            two_opt_config=first_improvement_config,
        )

