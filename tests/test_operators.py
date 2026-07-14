from __future__ import annotations

import numpy as np
import pytest

from src.operators import (
    ordered_crossover,
    swap_mutation,
    tournament_selection_index,
    validate_individual,
    validate_population,
)


# ---------------------------------------------------------------------------
# Validación de individuos
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "individual",
    [
        np.array([0, 1, 2, 3], dtype=np.int64),
        [3, 1, 0, 2],
        (1, 3, 2, 0),
        np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64),
    ],
)
def test_validate_individual_accepts_valid_permutations(
    individual: list[int] | tuple[int, ...] | np.ndarray,
) -> None:
    validate_individual(individual)


def test_validate_individual_accepts_explicit_dimension() -> None:
    individual = np.array([2, 0, 3, 1], dtype=np.int64)

    validate_individual(individual, dimension=4)


def test_validate_individual_requires_at_least_two_cities() -> None:
    individual = np.array([0], dtype=np.int64)

    with pytest.raises(ValueError, match="al menos dos ciudades"):
        validate_individual(individual)


@pytest.mark.parametrize(
    ("individual", "expected_message"),
    [
        (
            [[0, 1], [2, 3]],
            "vector unidimensional",
        ),
        (
            [0, 1, 2],
            "debe contener 4 ciudades",
        ),
        (
            [0, 1, 2, 4],
            "deben estar entre 0 y 3",
        ),
        (
            [-1, 0, 1, 2],
            "deben estar entre 0 y 3",
        ),
        (
            [0, 1, 1, 3],
            "cada ciudad exactamente una vez",
        ),
        (
            [0.0, 1.5, 2.0, 3.0],
            "índices enteros",
        ),
        (
            [0.0, 1.0, np.inf, 3.0],
            "valores no finitos",
        ),
        (
            [0.0, 1.0, np.nan, 3.0],
            "valores no finitos",
        ),
    ],
)
def test_validate_individual_rejects_invalid_permutations(
    individual: object,
    expected_message: str,
) -> None:
    individual_array = np.asarray(individual)
    dimension = 4 if individual_array.ndim == 1 else None

    with pytest.raises(ValueError, match=expected_message):
        validate_individual(
            individual,  # type: ignore[arg-type]
            dimension=dimension,
        )


def test_validate_individual_rejects_non_numeric_values() -> None:
    individual = ["a", "b", "c", "d"]

    with pytest.raises(TypeError, match="valores numéricos"):
        validate_individual(individual)  # type: ignore[arg-type]


@pytest.mark.parametrize("dimension", [0, 1, -1])
def test_validate_individual_rejects_invalid_dimension(
    dimension: int,
) -> None:
    individual = np.array([0, 1, 2, 3], dtype=np.int64)

    with pytest.raises(ValueError, match="dimension debe ser mayor que 1"):
        validate_individual(individual, dimension=dimension)


# ---------------------------------------------------------------------------
# Validación de poblaciones
# ---------------------------------------------------------------------------


@pytest.fixture
def valid_population() -> np.ndarray:
    return np.array(
        [
            [0, 1, 2, 3],
            [3, 2, 1, 0],
            [1, 3, 0, 2],
            [2, 0, 3, 1],
        ],
        dtype=np.int64,
    )


def test_validate_population_accepts_valid_population(
    valid_population: np.ndarray,
) -> None:
    validate_population(valid_population)


def test_validate_population_accepts_explicit_dimension(
    valid_population: np.ndarray,
) -> None:
    validate_population(valid_population, dimension=4)


def test_validate_population_accepts_integral_float_values() -> None:
    population = np.array(
        [
            [0.0, 1.0, 2.0, 3.0],
            [3.0, 2.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )

    validate_population(population)


def test_validate_population_rejects_non_matrix() -> None:
    population = np.array([0, 1, 2, 3], dtype=np.int64)

    with pytest.raises(ValueError, match="matriz bidimensional"):
        validate_population(population)


def test_validate_population_requires_at_least_two_individuals() -> None:
    population = np.array(
        [[0, 1, 2, 3]],
        dtype=np.int64,
    )

    with pytest.raises(ValueError, match="al menos dos individuos"):
        validate_population(population)


def test_validate_population_rejects_wrong_dimension(
    valid_population: np.ndarray,
) -> None:
    with pytest.raises(ValueError, match="debe contener 5 ciudades"):
        validate_population(valid_population, dimension=5)


@pytest.mark.parametrize("dimension", [0, 1, -3])
def test_validate_population_rejects_invalid_explicit_dimension(
    valid_population: np.ndarray,
    dimension: int,
) -> None:
    with pytest.raises(ValueError, match="dimension debe ser mayor que 1"):
        validate_population(valid_population, dimension=dimension)


def test_validate_population_rejects_out_of_range_indices() -> None:
    population = np.array(
        [
            [0, 1, 2, 3],
            [0, 1, 2, 4],
        ],
        dtype=np.int64,
    )

    with pytest.raises(ValueError, match="deben estar entre 0 y 3"):
        validate_population(population)


def test_validate_population_identifies_invalid_individuals() -> None:
    population = np.array(
        [
            [0, 1, 2, 3],
            [0, 1, 1, 3],
            [3, 2, 1, 0],
            [2, 2, 0, 1],
        ],
        dtype=np.int64,
    )

    with pytest.raises(
        ValueError,
        match=r"Individuos inválidos: 1, 3",
    ):
        validate_population(population)


def test_validate_population_rejects_fractional_values() -> None:
    population = np.array(
        [
            [0.0, 1.0, 2.0, 3.0],
            [0.0, 1.5, 2.0, 3.0],
        ],
        dtype=np.float64,
    )

    with pytest.raises(ValueError, match="índices enteros"):
        validate_population(population)


def test_validate_population_rejects_non_finite_values() -> None:
    population = np.array(
        [
            [0.0, 1.0, 2.0, 3.0],
            [0.0, 1.0, np.inf, 3.0],
        ],
        dtype=np.float64,
    )

    with pytest.raises(ValueError, match="valores no finitos"):
        validate_population(population)


def test_validate_population_rejects_non_numeric_values() -> None:
    population = [
        ["a", "b", "c"],
        ["c", "b", "a"],
    ]

    with pytest.raises(TypeError, match="valores numéricos"):
        validate_population(population)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Selección por torneo
# ---------------------------------------------------------------------------


def test_tournament_selection_returns_participant_with_best_fitness() -> None:
    fitness_values = np.array(
        [10.0, 5.0, 8.0, 2.0, 7.0],
        dtype=np.float64,
    )
    tournament_size = 3
    seed = 12345

    expected_rng = np.random.default_rng(seed)
    participants = expected_rng.choice(
        len(fitness_values),
        size=tournament_size,
        replace=False,
    )
    expected_winner = int(
        participants[np.argmin(fitness_values[participants])]
    )

    actual_rng = np.random.default_rng(seed)
    actual_winner = tournament_selection_index(
        fitness_values,
        tournament_size,
        actual_rng,
    )

    assert actual_winner == expected_winner


def test_tournament_selection_is_reproducible() -> None:
    fitness_values = np.array(
        [12.0, 4.0, 9.0, 7.0, 3.0, 11.0],
        dtype=np.float64,
    )

    rng_a = np.random.default_rng(20260701)
    rng_b = np.random.default_rng(20260701)

    selected_a = tournament_selection_index(
        fitness_values,
        tournament_size=4,
        rng=rng_a,
    )
    selected_b = tournament_selection_index(
        fitness_values,
        tournament_size=4,
        rng=rng_b,
    )

    assert selected_a == selected_b


def test_tournament_selection_uses_minimization() -> None:
    fitness_values = np.array(
        [100.0, 50.0, 25.0, 10.0],
        dtype=np.float64,
    )
    rng = np.random.default_rng(1)

    selected = tournament_selection_index(
        fitness_values,
        tournament_size=len(fitness_values),
        rng=rng,
    )

    assert selected == 3


def test_tournament_selection_accepts_negative_fitness_values() -> None:
    fitness_values = np.array(
        [2.0, -3.0, 1.0, -1.0],
        dtype=np.float64,
    )
    rng = np.random.default_rng(2)

    selected = tournament_selection_index(
        fitness_values,
        tournament_size=len(fitness_values),
        rng=rng,
    )

    assert selected == 1


@pytest.mark.parametrize(
    "fitness_values",
    [
        np.array([[1.0, 2.0], [3.0, 4.0]]),
        np.array([], dtype=np.float64),
        np.array([1.0, np.inf, 3.0]),
        np.array([1.0, np.nan, 3.0]),
    ],
)
def test_tournament_selection_rejects_invalid_fitness_values(
    fitness_values: np.ndarray,
) -> None:
    rng = np.random.default_rng(123)

    with pytest.raises(ValueError):
        tournament_selection_index(
            fitness_values,
            tournament_size=2,
            rng=rng,
        )


@pytest.mark.parametrize("tournament_size", [0, 1, 5, -1])
def test_tournament_selection_rejects_invalid_tournament_size(
    tournament_size: int,
) -> None:
    fitness_values = np.array(
        [4.0, 3.0, 2.0, 1.0],
        dtype=np.float64,
    )
    rng = np.random.default_rng(123)

    with pytest.raises(ValueError, match="tournament_size"):
        tournament_selection_index(
            fitness_values,
            tournament_size=tournament_size,
            rng=rng,
        )


@pytest.mark.parametrize(
    "tournament_size",
    [2.5, True, "3"],
)
def test_tournament_selection_requires_integer_tournament_size(
    tournament_size: object,
) -> None:
    fitness_values = np.array(
        [4.0, 3.0, 2.0, 1.0],
        dtype=np.float64,
    )
    rng = np.random.default_rng(123)

    with pytest.raises(TypeError, match="número entero"):
        tournament_selection_index(
            fitness_values,
            tournament_size=tournament_size,  # type: ignore[arg-type]
            rng=rng,
        )


def test_tournament_selection_requires_numpy_generator() -> None:
    fitness_values = np.array(
        [4.0, 3.0, 2.0, 1.0],
        dtype=np.float64,
    )

    with pytest.raises(TypeError, match="numpy.random.Generator"):
        tournament_selection_index(
            fitness_values,
            tournament_size=2,
            rng=None,  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# Cruce ordenado OX
# ---------------------------------------------------------------------------


@pytest.fixture
def crossover_parents() -> tuple[np.ndarray, np.ndarray]:
    parent_a = np.array(
        [0, 1, 2, 3, 4, 5, 6, 7],
        dtype=np.int64,
    )
    parent_b = np.array(
        [4, 6, 1, 0, 7, 3, 5, 2],
        dtype=np.int64,
    )

    return parent_a, parent_b


def test_ordered_crossover_produces_valid_children(
    crossover_parents: tuple[np.ndarray, np.ndarray],
) -> None:
    parent_a, parent_b = crossover_parents
    rng = np.random.default_rng(12345)

    child_a, child_b = ordered_crossover(
        parent_a,
        parent_b,
        rng,
    )

    validate_individual(child_a, dimension=len(parent_a))
    validate_individual(child_b, dimension=len(parent_b))


def test_ordered_crossover_returns_int64_arrays(
    crossover_parents: tuple[np.ndarray, np.ndarray],
) -> None:
    parent_a, parent_b = crossover_parents
    rng = np.random.default_rng(12345)

    child_a, child_b = ordered_crossover(
        parent_a,
        parent_b,
        rng,
    )

    assert child_a.dtype == np.int64
    assert child_b.dtype == np.int64


def test_ordered_crossover_is_reproducible(
    crossover_parents: tuple[np.ndarray, np.ndarray],
) -> None:
    parent_a, parent_b = crossover_parents

    rng_a = np.random.default_rng(20260701)
    rng_b = np.random.default_rng(20260701)

    children_a = ordered_crossover(parent_a, parent_b, rng_a)
    children_b = ordered_crossover(parent_a, parent_b, rng_b)

    np.testing.assert_array_equal(children_a[0], children_b[0])
    np.testing.assert_array_equal(children_a[1], children_b[1])


def test_ordered_crossover_preserves_selected_segments(
    crossover_parents: tuple[np.ndarray, np.ndarray],
) -> None:
    parent_a, parent_b = crossover_parents
    seed = 9876

    expected_rng = np.random.default_rng(seed)
    cut_points = np.sort(
        expected_rng.choice(
            len(parent_a),
            size=2,
            replace=False,
        )
    )
    start = int(cut_points[0])
    end = int(cut_points[1])

    actual_rng = np.random.default_rng(seed)
    child_a, child_b = ordered_crossover(
        parent_a,
        parent_b,
        actual_rng,
    )

    np.testing.assert_array_equal(
        child_a[start:end + 1],
        parent_a[start:end + 1],
    )
    np.testing.assert_array_equal(
        child_b[start:end + 1],
        parent_b[start:end + 1],
    )


def test_ordered_crossover_does_not_modify_parents(
    crossover_parents: tuple[np.ndarray, np.ndarray],
) -> None:
    parent_a, parent_b = crossover_parents

    original_a = parent_a.copy()
    original_b = parent_b.copy()

    rng = np.random.default_rng(12345)
    ordered_crossover(parent_a, parent_b, rng)

    np.testing.assert_array_equal(parent_a, original_a)
    np.testing.assert_array_equal(parent_b, original_b)


def test_ordered_crossover_children_do_not_share_memory_with_parents(
    crossover_parents: tuple[np.ndarray, np.ndarray],
) -> None:
    parent_a, parent_b = crossover_parents
    rng = np.random.default_rng(12345)

    child_a, child_b = ordered_crossover(
        parent_a,
        parent_b,
        rng,
    )

    assert not np.shares_memory(child_a, parent_a)
    assert not np.shares_memory(child_a, parent_b)
    assert not np.shares_memory(child_b, parent_a)
    assert not np.shares_memory(child_b, parent_b)


def test_ordered_crossover_accepts_sequence_inputs() -> None:
    parent_a = [0, 1, 2, 3, 4]
    parent_b = (4, 2, 0, 3, 1)
    rng = np.random.default_rng(123)

    child_a, child_b = ordered_crossover(
        parent_a,
        parent_b,
        rng,
    )

    validate_individual(child_a, dimension=5)
    validate_individual(child_b, dimension=5)


def test_ordered_crossover_rejects_different_parent_lengths() -> None:
    parent_a = np.array([0, 1, 2, 3], dtype=np.int64)
    parent_b = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    rng = np.random.default_rng(123)

    with pytest.raises(ValueError, match="misma longitud"):
        ordered_crossover(parent_a, parent_b, rng)


def test_ordered_crossover_rejects_invalid_first_parent() -> None:
    parent_a = np.array([0, 1, 1, 3], dtype=np.int64)
    parent_b = np.array([0, 1, 2, 3], dtype=np.int64)
    rng = np.random.default_rng(123)

    with pytest.raises(
        ValueError,
        match="cada ciudad exactamente una vez",
    ):
        ordered_crossover(parent_a, parent_b, rng)


def test_ordered_crossover_rejects_invalid_second_parent() -> None:
    parent_a = np.array([0, 1, 2, 3], dtype=np.int64)
    parent_b = np.array([0, 1, 1, 3], dtype=np.int64)
    rng = np.random.default_rng(123)

    with pytest.raises(
        ValueError,
        match="cada ciudad exactamente una vez",
    ):
        ordered_crossover(parent_a, parent_b, rng)


def test_ordered_crossover_requires_numpy_generator(
    crossover_parents: tuple[np.ndarray, np.ndarray],
) -> None:
    parent_a, parent_b = crossover_parents

    with pytest.raises(TypeError, match="numpy.random.Generator"):
        ordered_crossover(
            parent_a,
            parent_b,
            rng=None,  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# Mutación por intercambio
# ---------------------------------------------------------------------------


def test_swap_mutation_produces_valid_individual() -> None:
    individual = np.array(
        [0, 1, 2, 3, 4, 5],
        dtype=np.int64,
    )
    rng = np.random.default_rng(12345)

    mutated = swap_mutation(individual, rng)

    validate_individual(mutated, dimension=len(individual))


def test_swap_mutation_changes_exactly_two_positions() -> None:
    individual = np.array(
        [0, 1, 2, 3, 4, 5],
        dtype=np.int64,
    )
    rng = np.random.default_rng(12345)

    mutated = swap_mutation(individual, rng)

    changed_positions = np.flatnonzero(mutated != individual)

    assert len(changed_positions) == 2


def test_swap_mutation_preserves_cities() -> None:
    individual = np.array(
        [4, 1, 5, 0, 3, 2],
        dtype=np.int64,
    )
    rng = np.random.default_rng(12345)

    mutated = swap_mutation(individual, rng)

    np.testing.assert_array_equal(
        np.sort(mutated),
        np.sort(individual),
    )


def test_swap_mutation_is_reproducible() -> None:
    individual = np.array(
        [0, 1, 2, 3, 4, 5],
        dtype=np.int64,
    )

    rng_a = np.random.default_rng(20260701)
    rng_b = np.random.default_rng(20260701)

    mutated_a = swap_mutation(individual, rng_a)
    mutated_b = swap_mutation(individual, rng_b)

    np.testing.assert_array_equal(mutated_a, mutated_b)


def test_swap_mutation_does_not_modify_original_individual() -> None:
    individual = np.array(
        [0, 1, 2, 3, 4, 5],
        dtype=np.int64,
    )
    original = individual.copy()

    rng = np.random.default_rng(12345)
    swap_mutation(individual, rng)

    np.testing.assert_array_equal(individual, original)


def test_swap_mutation_result_does_not_share_memory() -> None:
    individual = np.array(
        [0, 1, 2, 3, 4, 5],
        dtype=np.int64,
    )
    rng = np.random.default_rng(12345)

    mutated = swap_mutation(individual, rng)

    assert not np.shares_memory(mutated, individual)


def test_swap_mutation_returns_int64_array() -> None:
    individual = [0, 1, 2, 3]
    rng = np.random.default_rng(12345)

    mutated = swap_mutation(individual, rng)

    assert mutated.dtype == np.int64


def test_swap_mutation_reverses_two_city_individual() -> None:
    individual = np.array([0, 1], dtype=np.int64)
    rng = np.random.default_rng(12345)

    mutated = swap_mutation(individual, rng)

    expected = np.array([1, 0], dtype=np.int64)
    np.testing.assert_array_equal(mutated, expected)


def test_swap_mutation_rejects_invalid_individual() -> None:
    individual = np.array([0, 1, 1, 3], dtype=np.int64)
    rng = np.random.default_rng(12345)

    with pytest.raises(
        ValueError,
        match="cada ciudad exactamente una vez",
    ):
        swap_mutation(individual, rng)


def test_swap_mutation_requires_numpy_generator() -> None:
    individual = np.array([0, 1, 2, 3], dtype=np.int64)

    with pytest.raises(TypeError, match="numpy.random.Generator"):
        swap_mutation(
            individual,
            rng=None,  # type: ignore[arg-type]
        )