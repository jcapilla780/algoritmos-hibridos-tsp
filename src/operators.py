from __future__ import annotations

from typing import Sequence

import numpy as np
from numpy.typing import NDArray


Individual = NDArray[np.int64]
Population = NDArray[np.int64]
FitnessValues = NDArray[np.float64]


def _require_rng(rng: np.random.Generator) -> None:
    """Comprueba que el generador aleatorio sea válido."""

    if not isinstance(rng, np.random.Generator):
        raise TypeError(
            "rng debe ser una instancia de numpy.random.Generator."
        )


def _as_integer_array(
    values: Sequence[int] | np.ndarray,
    *,
    name: str,
) -> NDArray[np.int64]:
    """
    Convierte una secuencia en un array entero sin aceptar valores fraccionarios.

    Se permiten arrays de tipo flotante únicamente cuando todos sus valores
    representan enteros exactos.
    """

    array = np.asarray(values)

    if not np.issubdtype(array.dtype, np.number):
        raise TypeError(f"{name} debe contener valores numéricos.")

    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contiene valores no finitos.")

    if not np.issubdtype(array.dtype, np.integer):
        if not np.all(np.equal(array, np.floor(array))):
            raise ValueError(f"{name} debe contener únicamente índices enteros.")

    return array.astype(np.int64, copy=False)


def validate_individual(
    individual: Sequence[int] | np.ndarray,
    *,
    dimension: int | None = None,
) -> None:
    """
    Comprueba que un individuo sea una permutación válida.

    Parameters
    ----------
    individual:
        Secuencia con los índices internos de las ciudades.
    dimension:
        Número esperado de ciudades. Si es ``None``, se utiliza la longitud
        del propio individuo.

    Raises
    ------
    TypeError
        Si los datos no son numéricos.
    ValueError
        Si el individuo no es una permutación válida.
    """

    individual_array = _as_integer_array(
        individual,
        name="El individuo",
    )

    if individual_array.ndim != 1:
        raise ValueError("El individuo debe ser un vector unidimensional.")

    inferred_dimension = len(individual_array)

    if dimension is None:
        dimension = inferred_dimension
    elif dimension <= 1:
        raise ValueError("dimension debe ser mayor que 1.")

    if inferred_dimension != dimension:
        raise ValueError(
            f"El individuo debe contener {dimension} ciudades, "
            f"pero contiene {inferred_dimension}."
        )

    if dimension <= 1:
        raise ValueError(
            "Un individuo TSP debe contener al menos dos ciudades."
        )

    if (
        np.any(individual_array < 0)
        or np.any(individual_array >= dimension)
    ):
        raise ValueError(
            f"Los índices del individuo deben estar entre 0 y "
            f"{dimension - 1}."
        )

    if np.unique(individual_array).size != dimension:
        raise ValueError(
            "El individuo debe contener cada ciudad exactamente una vez."
        )


def validate_population(
    population: Sequence[Sequence[int]] | np.ndarray,
    *,
    dimension: int | None = None,
) -> None:
    """
    Comprueba que una población sea una matriz de permutaciones válidas.

    Cada fila representa un individuo y cada columna una posición del
    recorrido.

    Parameters
    ----------
    population:
        Matriz de forma ``(population_size, dimension)``.
    dimension:
        Número esperado de ciudades. Si es ``None``, se infiere a partir del
        número de columnas.

    Raises
    ------
    TypeError
        Si la población no contiene valores numéricos.
    ValueError
        Si la población tiene una forma inválida o contiene individuos que no
        son permutaciones.
    """

    population_array = _as_integer_array(
        population,
        name="La población",
    )

    if population_array.ndim != 2:
        raise ValueError("La población debe ser una matriz bidimensional.")

    population_size, inferred_dimension = population_array.shape

    if population_size < 2:
        raise ValueError(
            "La población debe contener al menos dos individuos."
        )

    if dimension is None:
        dimension = inferred_dimension
    elif dimension <= 1:
        raise ValueError("dimension debe ser mayor que 1.")

    if inferred_dimension != dimension:
        raise ValueError(
            f"Cada individuo debe contener {dimension} ciudades, "
            f"pero la población tiene {inferred_dimension} columnas."
        )

    if dimension <= 1:
        raise ValueError(
            "Los individuos TSP deben contener al menos dos ciudades."
        )

    if (
        np.any(population_array < 0)
        or np.any(population_array >= dimension)
    ):
        raise ValueError(
            f"Todos los índices de la población deben estar entre 0 y "
            f"{dimension - 1}."
        )

    expected = np.arange(dimension, dtype=np.int64)
    sorted_population = np.sort(population_array, axis=1)
    valid_rows = np.all(sorted_population == expected, axis=1)

    if not np.all(valid_rows):
        invalid_indices = np.flatnonzero(~valid_rows)
        invalid_text = ", ".join(str(index) for index in invalid_indices)

        raise ValueError(
            "Todos los individuos deben contener cada ciudad exactamente "
            f"una vez. Individuos inválidos: {invalid_text}."
        )


def tournament_selection_index(
    fitness_values: Sequence[float] | np.ndarray,
    tournament_size: int,
    rng: np.random.Generator,
) -> int:
    """
    Selecciona mediante torneo el índice de un individuo.

    El problema se considera de minimización, por lo que resulta seleccionado
    el participante con menor valor de fitness. Los participantes se muestrean
    sin reemplazo.

    Parameters
    ----------
    fitness_values:
        Valores de fitness de la población. El elemento ``i`` corresponde al
        individuo situado en la posición ``i``.
    tournament_size:
        Número de individuos que participan en el torneo.
    rng:
        Generador aleatorio utilizado para seleccionar los participantes.

    Returns
    -------
    int
        Índice del individuo ganador.

    Raises
    ------
    TypeError
        Si ``rng`` no es un generador de NumPy o ``tournament_size`` no es
        entero.
    ValueError
        Si los valores de fitness o el tamaño del torneo no son válidos.
    """

    _require_rng(rng)

    fitness_array = np.asarray(fitness_values, dtype=np.float64)

    if fitness_array.ndim != 1:
        raise ValueError(
            "fitness_values debe ser un vector unidimensional."
        )

    population_size = len(fitness_array)

    if population_size == 0:
        raise ValueError(
            "fitness_values debe contener al menos un elemento."
        )

    if not np.all(np.isfinite(fitness_array)):
        raise ValueError(
            "fitness_values contiene valores no finitos."
        )

    if isinstance(tournament_size, bool) or not isinstance(
        tournament_size,
        (int, np.integer),
    ):
        raise TypeError("tournament_size debe ser un número entero.")

    tournament_size = int(tournament_size)

    if not 2 <= tournament_size <= population_size:
        raise ValueError(
            "tournament_size debe estar entre 2 y el tamaño de la población."
        )

    participants = rng.choice(
        population_size,
        size=tournament_size,
        replace=False,
    )

    winner_position = int(
        np.argmin(fitness_array[participants])
    )

    return int(participants[winner_position])


def _ordered_child(
    segment_parent: Individual,
    order_parent: Individual,
    start: int,
    end: int,
) -> Individual:
    """
    Construye un descendiente mediante el mecanismo del cruce OX.

    El segmento comprendido entre ``start`` y ``end`` se hereda del primer
    progenitor. Las posiciones restantes se completan respetando el orden
    relativo de aparición de las ciudades en el segundo progenitor.
    """

    dimension = len(segment_parent)
    child = np.full(dimension, -1, dtype=np.int64)

    child[start:end + 1] = segment_parent[start:end + 1]

    inherited = np.zeros(dimension, dtype=bool)
    inherited[child[start:end + 1]] = True

    scanning_positions = np.concatenate(
        (
            np.arange(end + 1, dimension, dtype=np.int64),
            np.arange(0, end + 1, dtype=np.int64),
        )
    )

    filling_positions = np.concatenate(
        (
            np.arange(end + 1, dimension, dtype=np.int64),
            np.arange(0, start, dtype=np.int64),
        )
    )

    ordered_candidates = order_parent[scanning_positions]
    remaining_cities = ordered_candidates[
        ~inherited[ordered_candidates]
    ]

    if len(remaining_cities) != len(filling_positions):
        raise RuntimeError(
            "No se ha podido construir un descendiente válido mediante OX."
        )

    child[filling_positions] = remaining_cities

    return child


def ordered_crossover(
    parent_a: Sequence[int] | np.ndarray,
    parent_b: Sequence[int] | np.ndarray,
    rng: np.random.Generator,
) -> tuple[Individual, Individual]:
    """
    Aplica el cruce ordenado OX a dos permutaciones.

    Se seleccionan aleatoriamente dos posiciones de corte. Cada descendiente
    conserva el segmento situado entre dichas posiciones de uno de los
    progenitores y completa el resto respetando el orden relativo del otro.

    Los progenitores no se modifican.

    Parameters
    ----------
    parent_a:
        Primer progenitor.
    parent_b:
        Segundo progenitor.
    rng:
        Generador aleatorio empleado para seleccionar los puntos de corte.

    Returns
    -------
    tuple[Individual, Individual]
        Dos descendientes válidos.

    Raises
    ------
    TypeError
        Si ``rng`` no es un generador de NumPy.
    ValueError
        Si los progenitores no son permutaciones compatibles.
    """

    _require_rng(rng)

    parent_a_array = _as_integer_array(
        parent_a,
        name="parent_a",
    )
    parent_b_array = _as_integer_array(
        parent_b,
        name="parent_b",
    )

    validate_individual(parent_a_array)

    if parent_b_array.ndim != 1:
        raise ValueError("parent_b debe ser un vector unidimensional.")

    if parent_a_array.shape != parent_b_array.shape:
        raise ValueError(
            "Los dos progenitores deben tener la misma longitud."
        )

    dimension = len(parent_a_array)
    validate_individual(parent_b_array, dimension=dimension)

    if not np.array_equal(
        np.sort(parent_a_array),
        np.sort(parent_b_array),
    ):
        raise ValueError(
            "Los progenitores deben contener el mismo conjunto de ciudades."
        )

    cut_points = np.sort(
        rng.choice(
            dimension,
            size=2,
            replace=False,
        )
    )

    start = int(cut_points[0])
    end = int(cut_points[1])

    child_a = _ordered_child(
        segment_parent=parent_a_array,
        order_parent=parent_b_array,
        start=start,
        end=end,
    )
    child_b = _ordered_child(
        segment_parent=parent_b_array,
        order_parent=parent_a_array,
        start=start,
        end=end,
    )

    return child_a, child_b


def swap_mutation(
    individual: Sequence[int] | np.ndarray,
    rng: np.random.Generator,
) -> Individual:
    """
    Aplica una mutación por intercambio a un individuo.

    Se seleccionan dos posiciones distintas de manera uniforme y se
    intercambian sus ciudades. La función devuelve una copia mutada y no
    modifica el individuo original.

    Parameters
    ----------
    individual:
        Permutación que se desea mutar.
    rng:
        Generador aleatorio empleado para seleccionar las posiciones.

    Returns
    -------
    Individual
        Nueva permutación con exactamente dos posiciones intercambiadas.

    Raises
    ------
    TypeError
        Si ``rng`` no es un generador de NumPy.
    ValueError
        Si el individuo no es una permutación válida.
    """

    _require_rng(rng)

    individual_array = _as_integer_array(
        individual,
        name="El individuo",
    )
    validate_individual(individual_array)

    mutated = individual_array.copy()

    positions = rng.choice(
        len(mutated),
        size=2,
        replace=False,
    )

    first_position = int(positions[0])
    second_position = int(positions[1])

    mutated[first_position], mutated[second_position] = (
        mutated[second_position],
        mutated[first_position],
    )

    return mutated