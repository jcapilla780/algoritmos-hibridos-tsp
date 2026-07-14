from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from config import GeneticAlgorithmConfig
from src.genetic_algorithm import (
    EvolutionResult,
    evaluate_population,
    initialize_population,
    run_evolutionary_algorithm,
    run_genetic_algorithm,
)
from src.tsp import Route, TSPProblem


# ---------------------------------------------------------------------------
# Fixtures y configuraciones auxiliares
# ---------------------------------------------------------------------------


@pytest.fixture
def square_problem() -> TSPProblem:
    """
    Instancia simétrica de cuatro ciudades situadas en un cuadrado.

    La ruta 0-1-2-3 tiene longitud óptima 4.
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
def hexagon_problem() -> TSPProblem:
    """
    Instancia euclídea regular de seis ciudades.

    Proporciona una instancia pequeña pero suficientemente rica para probar
    varias generaciones del algoritmo genético.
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
    """
    Configuración reducida para mantener los tests rápidos y deterministas.
    """

    return GeneticAlgorithmConfig(
        population_size=12,
        generations=8,
        tournament_size=3,
        crossover_probability=0.90,
        mutation_probability=0.20,
        elitism_size=2,
        crossover_operator="ordered",
        mutation_operator="swap",
    )


# ---------------------------------------------------------------------------
# EvolutionResult
# ---------------------------------------------------------------------------


def test_evolution_result_accepts_valid_data() -> None:
    route = np.array([0, 1, 2, 3], dtype=np.int64)

    result = EvolutionResult(
        route=route,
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

    assert result.length == pytest.approx(4.0)
    assert result.seed == 123
    assert result.generations == 2
    assert result.evaluations == 30
    assert result.best_generation == 1
    assert result.route.flags.writeable is False


def test_evolution_result_copies_and_protects_route() -> None:
    route = np.array([0, 1, 2, 3], dtype=np.int64)

    result = EvolutionResult(
        route=route,
        length=4.0,
        seed=123,
        generations=0,
        evaluations=10,
        elapsed_seconds=0.0,
        best_generation=0,
        best_history=(4.0,),
        generation_best_history=(4.0,),
        generation_mean_history=(4.5,),
        generation_worst_history=(5.0,),
    )

    route[0] = 3

    expected = np.array([0, 1, 2, 3], dtype=np.int64)
    np.testing.assert_array_equal(result.route, expected)
    assert result.route.flags.writeable is False


def test_evolution_result_calculates_improvements() -> None:
    result = EvolutionResult(
        route=np.array([0, 1, 2, 3], dtype=np.int64),
        length=8.0,
        seed=123,
        generations=2,
        evaluations=30,
        elapsed_seconds=0.1,
        best_generation=1,
        best_history=(10.0, 8.0, 8.0),
        generation_best_history=(10.0, 8.0, 8.0),
        generation_mean_history=(11.0, 9.0, 8.5),
        generation_worst_history=(12.0, 10.0, 9.0),
    )

    assert result.initial_best_length == pytest.approx(10.0)
    assert result.absolute_improvement == pytest.approx(2.0)
    assert result.relative_improvement == pytest.approx(20.0)


def test_evolution_result_handles_zero_initial_length() -> None:
    result = EvolutionResult(
        route=np.array([0, 1], dtype=np.int64),
        length=0.0,
        seed=123,
        generations=0,
        evaluations=2,
        elapsed_seconds=0.0,
        best_generation=0,
        best_history=(0.0,),
        generation_best_history=(0.0,),
        generation_mean_history=(0.0,),
        generation_worst_history=(0.0,),
    )

    assert result.relative_improvement == pytest.approx(0.0)


def test_evolution_result_rejects_non_integer_route() -> None:
    with pytest.raises(TypeError, match="índices enteros"):
        EvolutionResult(
            route=np.array([0.0, 1.0, 2.0, 3.0]),
            length=4.0,
            seed=123,
            generations=0,
            evaluations=4,
            elapsed_seconds=0.0,
            best_generation=0,
            best_history=(4.0,),
            generation_best_history=(4.0,),
            generation_mean_history=(4.0,),
            generation_worst_history=(4.0,),
        )


@pytest.mark.parametrize(
    ("field", "value", "expected_message"),
    [
        ("generations", -1, "generations"),
        ("evaluations", 0, "evaluations"),
        ("elapsed_seconds", -1.0, "elapsed_seconds"),
        ("best_generation", -1, "best_generation"),
    ],
)
def test_evolution_result_rejects_invalid_scalar_fields(
    field: str,
    value: int | float,
    expected_message: str,
) -> None:
    arguments: dict[str, object] = {
        "route": np.array([0, 1, 2, 3], dtype=np.int64),
        "length": 4.0,
        "seed": 123,
        "generations": 1,
        "evaluations": 8,
        "elapsed_seconds": 0.1,
        "best_generation": 0,
        "best_history": (4.0, 4.0),
        "generation_best_history": (4.0, 4.0),
        "generation_mean_history": (4.5, 4.5),
        "generation_worst_history": (5.0, 5.0),
    }
    arguments[field] = value

    with pytest.raises(ValueError, match=expected_message):
        EvolutionResult(**arguments)  # type: ignore[arg-type]


def test_evolution_result_rejects_wrong_history_length() -> None:
    with pytest.raises(ValueError, match="best_history"):
        EvolutionResult(
            route=np.array([0, 1, 2, 3], dtype=np.int64),
            length=4.0,
            seed=123,
            generations=2,
            evaluations=12,
            elapsed_seconds=0.1,
            best_generation=0,
            best_history=(4.0, 4.0),
            generation_best_history=(4.0, 4.0, 4.0),
            generation_mean_history=(4.5, 4.5, 4.5),
            generation_worst_history=(5.0, 5.0, 5.0),
        )


def test_evolution_result_rejects_worsening_best_history() -> None:
    with pytest.raises(ValueError, match="no puede empeorar"):
        EvolutionResult(
            route=np.array([0, 1, 2, 3], dtype=np.int64),
            length=5.0,
            seed=123,
            generations=1,
            evaluations=8,
            elapsed_seconds=0.1,
            best_generation=0,
            best_history=(4.0, 5.0),
            generation_best_history=(4.0, 5.0),
            generation_mean_history=(4.5, 5.5),
            generation_worst_history=(5.0, 6.0),
        )


def test_evolution_result_rejects_inconsistent_population_statistics() -> None:
    with pytest.raises(ValueError, match="mejor valor"):
        EvolutionResult(
            route=np.array([0, 1, 2, 3], dtype=np.int64),
            length=4.0,
            seed=123,
            generations=0,
            evaluations=4,
            elapsed_seconds=0.1,
            best_generation=0,
            best_history=(4.0,),
            generation_best_history=(6.0,),
            generation_mean_history=(5.0,),
            generation_worst_history=(7.0,),
        )


def test_evolution_result_rejects_inconsistent_best_generation() -> None:
    with pytest.raises(ValueError, match="best_generation no coincide"):
        EvolutionResult(
            route=np.array([0, 1, 2, 3], dtype=np.int64),
            length=4.0,
            seed=123,
            generations=2,
            evaluations=12,
            elapsed_seconds=0.1,
            best_generation=2,
            best_history=(5.0, 4.0, 4.0),
            generation_best_history=(5.0, 4.0, 4.0),
            generation_mean_history=(6.0, 5.0, 5.0),
            generation_worst_history=(7.0, 6.0, 6.0),
        )


# ---------------------------------------------------------------------------
# Inicialización de población
# ---------------------------------------------------------------------------


def test_initialize_population_returns_valid_population(
    hexagon_problem: TSPProblem,
) -> None:
    rng = np.random.default_rng(12345)

    population = initialize_population(
        hexagon_problem,
        population_size=10,
        rng=rng,
    )

    assert population.shape == (10, hexagon_problem.dimension)
    assert population.dtype == np.int64

    for individual in population:
        hexagon_problem.validate_route(individual)


def test_initialize_population_is_reproducible(
    hexagon_problem: TSPProblem,
) -> None:
    rng_a = np.random.default_rng(20260701)
    rng_b = np.random.default_rng(20260701)

    population_a = initialize_population(
        hexagon_problem,
        population_size=12,
        rng=rng_a,
    )
    population_b = initialize_population(
        hexagon_problem,
        population_size=12,
        rng=rng_b,
    )

    np.testing.assert_array_equal(population_a, population_b)


def test_initialize_population_requires_tsp_problem() -> None:
    rng = np.random.default_rng(123)

    with pytest.raises(TypeError, match="TSPProblem"):
        initialize_population(
            None,  # type: ignore[arg-type]
            population_size=10,
            rng=rng,
        )


@pytest.mark.parametrize("population_size", [0, 1, -1])
def test_initialize_population_rejects_small_population(
    hexagon_problem: TSPProblem,
    population_size: int,
) -> None:
    rng = np.random.default_rng(123)

    with pytest.raises(ValueError, match="al menos 2"):
        initialize_population(
            hexagon_problem,
            population_size=population_size,
            rng=rng,
        )


@pytest.mark.parametrize("population_size", [2.5, True, "10"])
def test_initialize_population_requires_integer_size(
    hexagon_problem: TSPProblem,
    population_size: object,
) -> None:
    rng = np.random.default_rng(123)

    with pytest.raises(TypeError, match="número entero"):
        initialize_population(
            hexagon_problem,
            population_size=population_size,  # type: ignore[arg-type]
            rng=rng,
        )


def test_initialize_population_requires_numpy_generator(
    hexagon_problem: TSPProblem,
) -> None:
    with pytest.raises(TypeError, match="numpy.random.Generator"):
        initialize_population(
            hexagon_problem,
            population_size=10,
            rng=None,  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# Evaluación de población
# ---------------------------------------------------------------------------


def test_evaluate_population_matches_individual_route_lengths(
    square_problem: TSPProblem,
) -> None:
    population = np.array(
        [
            [0, 1, 2, 3],
            [0, 2, 1, 3],
            [3, 2, 1, 0],
        ],
        dtype=np.int64,
    )

    fitness_values = evaluate_population(
        square_problem,
        population,
    )

    expected = np.array(
        [
            square_problem.route_length(route)
            for route in population
        ],
        dtype=np.float64,
    )

    np.testing.assert_allclose(
        fitness_values,
        expected,
        rtol=0.0,
        atol=1e-12,
    )


def test_evaluate_population_returns_float64_vector(
    square_problem: TSPProblem,
) -> None:
    population = np.array(
        [
            [0, 1, 2, 3],
            [0, 2, 1, 3],
        ],
        dtype=np.int64,
    )

    fitness_values = evaluate_population(
        square_problem,
        population,
    )

    assert fitness_values.shape == (2,)
    assert fitness_values.dtype == np.float64


def test_evaluate_population_without_validation(
    square_problem: TSPProblem,
) -> None:
    population = np.array(
        [
            [0, 1, 2, 3],
            [3, 2, 1, 0],
        ],
        dtype=np.int64,
    )

    fitness_values = evaluate_population(
        square_problem,
        population,
        validate=False,
    )

    np.testing.assert_allclose(
        fitness_values,
        np.array([4.0, 4.0]),
        atol=1e-12,
    )


def test_evaluate_population_rejects_invalid_population(
    square_problem: TSPProblem,
) -> None:
    population = np.array(
        [
            [0, 1, 2, 3],
            [0, 1, 1, 3],
        ],
        dtype=np.int64,
    )

    with pytest.raises(
        ValueError,
        match="cada ciudad exactamente una vez",
    ):
        evaluate_population(
            square_problem,
            population,
        )


def test_evaluate_population_rejects_wrong_number_of_columns(
    square_problem: TSPProblem,
) -> None:
    population = np.array(
        [
            [0, 1, 2],
            [2, 1, 0],
        ],
        dtype=np.int64,
    )

    with pytest.raises(ValueError, match="4 ciudades"):
        evaluate_population(
            square_problem,
            population,
        )


def test_evaluate_population_requires_matrix(
    square_problem: TSPProblem,
) -> None:
    population = np.array([0, 1, 2, 3], dtype=np.int64)

    with pytest.raises(ValueError, match="matriz bidimensional"):
        evaluate_population(
            square_problem,
            population,
            validate=False,
        )


def test_evaluate_population_requires_tsp_problem() -> None:
    population = np.array(
        [
            [0, 1, 2, 3],
            [3, 2, 1, 0],
        ],
        dtype=np.int64,
    )

    with pytest.raises(TypeError, match="TSPProblem"):
        evaluate_population(
            None,  # type: ignore[arg-type]
            population,
        )


# ---------------------------------------------------------------------------
# Ejecución del algoritmo genético
# ---------------------------------------------------------------------------


def test_run_genetic_algorithm_returns_valid_result(
    hexagon_problem: TSPProblem,
    small_ga_config: GeneticAlgorithmConfig,
) -> None:
    result = run_genetic_algorithm(
        hexagon_problem,
        seed=20260701,
        config=small_ga_config,
    )

    assert isinstance(result, EvolutionResult)
    hexagon_problem.validate_route(result.route)

    recalculated_length = hexagon_problem.route_length(result.route)

    assert result.length == pytest.approx(
        recalculated_length,
        abs=1e-12,
    )
    assert result.generations == small_ga_config.generations
    assert result.seed == 20260701


def test_run_genetic_algorithm_counts_evaluations(
    hexagon_problem: TSPProblem,
    small_ga_config: GeneticAlgorithmConfig,
) -> None:
    result = run_genetic_algorithm(
        hexagon_problem,
        seed=123,
        config=small_ga_config,
    )

    expected_evaluations = (
        small_ga_config.population_size
        * (small_ga_config.generations + 1)
    )

    assert result.evaluations == expected_evaluations


def test_run_genetic_algorithm_records_complete_histories(
    hexagon_problem: TSPProblem,
    small_ga_config: GeneticAlgorithmConfig,
) -> None:
    result = run_genetic_algorithm(
        hexagon_problem,
        seed=123,
        config=small_ga_config,
    )

    expected_length = small_ga_config.generations + 1

    assert len(result.best_history) == expected_length
    assert len(result.generation_best_history) == expected_length
    assert len(result.generation_mean_history) == expected_length
    assert len(result.generation_worst_history) == expected_length


def test_run_genetic_algorithm_best_history_is_monotonic(
    hexagon_problem: TSPProblem,
    small_ga_config: GeneticAlgorithmConfig,
) -> None:
    result = run_genetic_algorithm(
        hexagon_problem,
        seed=123,
        config=small_ga_config,
    )

    differences = np.diff(result.best_history)

    assert np.all(differences <= 1e-9)


def test_run_genetic_algorithm_population_statistics_are_consistent(
    hexagon_problem: TSPProblem,
    small_ga_config: GeneticAlgorithmConfig,
) -> None:
    result = run_genetic_algorithm(
        hexagon_problem,
        seed=123,
        config=small_ga_config,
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


def test_run_genetic_algorithm_is_reproducible(
    hexagon_problem: TSPProblem,
    small_ga_config: GeneticAlgorithmConfig,
) -> None:
    result_a = run_genetic_algorithm(
        hexagon_problem,
        seed=20260701,
        config=small_ga_config,
    )
    result_b = run_genetic_algorithm(
        hexagon_problem,
        seed=20260701,
        config=small_ga_config,
    )

    np.testing.assert_array_equal(result_a.route, result_b.route)
    assert result_a.length == pytest.approx(result_b.length)
    assert result_a.best_generation == result_b.best_generation
    assert result_a.evaluations == result_b.evaluations
    assert result_a.best_history == pytest.approx(
        result_b.best_history
    )
    assert result_a.generation_best_history == pytest.approx(
        result_b.generation_best_history
    )
    assert result_a.generation_mean_history == pytest.approx(
        result_b.generation_mean_history
    )
    assert result_a.generation_worst_history == pytest.approx(
        result_b.generation_worst_history
    )


def test_run_genetic_algorithm_elapsed_time_is_non_negative(
    hexagon_problem: TSPProblem,
    small_ga_config: GeneticAlgorithmConfig,
) -> None:
    result = run_genetic_algorithm(
        hexagon_problem,
        seed=123,
        config=small_ga_config,
    )

    assert np.isfinite(result.elapsed_seconds)
    assert result.elapsed_seconds >= 0.0


def test_run_genetic_algorithm_with_full_elitist_pressure(
    hexagon_problem: TSPProblem,
) -> None:
    config = GeneticAlgorithmConfig(
        population_size=8,
        generations=5,
        tournament_size=3,
        crossover_probability=0.0,
        mutation_probability=0.0,
        elitism_size=7,
        crossover_operator="ordered",
        mutation_operator="swap",
    )

    result = run_genetic_algorithm(
        hexagon_problem,
        seed=123,
        config=config,
    )

    assert len(result.best_history) == config.generations + 1
    assert np.all(np.diff(result.best_history) <= 1e-9)


def test_run_genetic_algorithm_supports_odd_number_of_offspring(
    hexagon_problem: TSPProblem,
) -> None:
    config = GeneticAlgorithmConfig(
        population_size=9,
        generations=4,
        tournament_size=3,
        crossover_probability=0.9,
        mutation_probability=0.2,
        elitism_size=2,
        crossover_operator="ordered",
        mutation_operator="swap",
    )

    result = run_genetic_algorithm(
        hexagon_problem,
        seed=123,
        config=config,
    )

    hexagon_problem.validate_route(result.route)

    assert result.evaluations == (
        config.population_size * (config.generations + 1)
    )


def test_run_genetic_algorithm_requires_tsp_problem(
    small_ga_config: GeneticAlgorithmConfig,
) -> None:
    with pytest.raises(TypeError, match="TSPProblem"):
        run_genetic_algorithm(
            None,  # type: ignore[arg-type]
            seed=123,
            config=small_ga_config,
        )


def test_run_genetic_algorithm_requires_valid_config(
    hexagon_problem: TSPProblem,
) -> None:
    with pytest.raises(TypeError, match="GeneticAlgorithmConfig"):
        run_genetic_algorithm(
            hexagon_problem,
            seed=123,
            config=None,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("seed", [-1, -100])
def test_run_genetic_algorithm_rejects_negative_seed(
    hexagon_problem: TSPProblem,
    small_ga_config: GeneticAlgorithmConfig,
    seed: int,
) -> None:
    with pytest.raises(ValueError, match="seed no puede ser negativo"):
        run_genetic_algorithm(
            hexagon_problem,
            seed=seed,
            config=small_ga_config,
        )


@pytest.mark.parametrize("seed", [1.5, True, "123"])
def test_run_genetic_algorithm_requires_integer_seed(
    hexagon_problem: TSPProblem,
    small_ga_config: GeneticAlgorithmConfig,
    seed: object,
) -> None:
    with pytest.raises(TypeError, match="seed debe ser"):
        run_genetic_algorithm(
            hexagon_problem,
            seed=seed,  # type: ignore[arg-type]
            config=small_ga_config,
        )


# ---------------------------------------------------------------------------
# Motor evolutivo reutilizable
# ---------------------------------------------------------------------------


def test_run_evolutionary_algorithm_accepts_offspring_improver(
    hexagon_problem: TSPProblem,
) -> None:
    config = GeneticAlgorithmConfig(
        population_size=8,
        generations=3,
        tournament_size=3,
        crossover_probability=0.9,
        mutation_probability=0.2,
        elitism_size=2,
        crossover_operator="ordered",
        mutation_operator="swap",
    )

    calls = 0

    def identity_improver(
        problem: TSPProblem,
        route: Route,
        rng: np.random.Generator,
    ) -> Route:
        nonlocal calls

        assert problem is hexagon_problem
        assert isinstance(rng, np.random.Generator)

        calls += 1
        return route.copy()

    result = run_evolutionary_algorithm(
        hexagon_problem,
        seed=123,
        config=config,
        offspring_improver=identity_improver,
    )

    expected_calls = (
        config.generations
        * (config.population_size - config.elitism_size)
    )

    assert calls == expected_calls
    hexagon_problem.validate_route(result.route)


def test_run_evolutionary_algorithm_does_not_improve_discarded_child(
    hexagon_problem: TSPProblem,
) -> None:
    config = GeneticAlgorithmConfig(
        population_size=9,
        generations=3,
        tournament_size=3,
        crossover_probability=0.9,
        mutation_probability=0.2,
        elitism_size=2,
        crossover_operator="ordered",
        mutation_operator="swap",
    )

    calls = 0

    def identity_improver(
        problem: TSPProblem,
        route: Route,
        rng: np.random.Generator,
    ) -> Route:
        nonlocal calls
        calls += 1
        return route.copy()

    run_evolutionary_algorithm(
        hexagon_problem,
        seed=123,
        config=config,
        offspring_improver=identity_improver,
    )

    expected_calls = (
        config.generations
        * (config.population_size - config.elitism_size)
    )

    assert calls == expected_calls


def test_run_evolutionary_algorithm_validates_improved_route(
    hexagon_problem: TSPProblem,
    small_ga_config: GeneticAlgorithmConfig,
) -> None:
    def invalid_improver(
        problem: TSPProblem,
        route: Route,
        rng: np.random.Generator,
    ) -> Route:
        del problem, rng

        invalid = route.copy()
        invalid[0] = invalid[1]
        return invalid

    with pytest.raises(
        ValueError,
        match="cada ciudad exactamente una vez",
    ):
        run_evolutionary_algorithm(
            hexagon_problem,
            seed=123,
            config=small_ga_config,
            offspring_improver=invalid_improver,
        )


def test_run_evolutionary_algorithm_rejects_non_callable_improver(
    hexagon_problem: TSPProblem,
    small_ga_config: GeneticAlgorithmConfig,
) -> None:
    with pytest.raises(
        TypeError,
        match="offspring_improver debe ser invocable",
    ):
        run_evolutionary_algorithm(
            hexagon_problem,
            seed=123,
            config=small_ga_config,
            offspring_improver=42,  # type: ignore[arg-type]
        )


def test_standard_ga_matches_evolutionary_engine_without_improver(
    hexagon_problem: TSPProblem,
    small_ga_config: GeneticAlgorithmConfig,
) -> None:
    standard_result = run_genetic_algorithm(
        hexagon_problem,
        seed=20260701,
        config=small_ga_config,
    )
    engine_result = run_evolutionary_algorithm(
        hexagon_problem,
        seed=20260701,
        config=small_ga_config,
        offspring_improver=None,
    )

    np.testing.assert_array_equal(
        standard_result.route,
        engine_result.route,
    )
    assert standard_result.length == pytest.approx(
        engine_result.length
    )
    assert standard_result.best_history == pytest.approx(
        engine_result.best_history
    )
    assert standard_result.generation_best_history == pytest.approx(
        engine_result.generation_best_history
    )
    assert standard_result.generation_mean_history == pytest.approx(
        engine_result.generation_mean_history
    )
    assert standard_result.generation_worst_history == pytest.approx(
        engine_result.generation_worst_history
    )

