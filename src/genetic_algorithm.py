from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

from config import GA_CONFIG, GeneticAlgorithmConfig
from src.operators import (
    ordered_crossover,
    swap_mutation,
    tournament_selection_index,
    validate_population,
)
from src.tsp import Route, TSPProblem


Population = NDArray[np.int64]
FitnessValues = NDArray[np.float64]

OffspringImprover = Callable[
    [TSPProblem, Route, np.random.Generator],
    Route,
]


@dataclass(frozen=True, slots=True)
class EvolutionResult:
    """
    Resultado de una ejecución de un algoritmo evolutivo para el TSP.

    Attributes
    ----------
    route:
        Mejor recorrido encontrado.
    length:
        Longitud del mejor recorrido.
    seed:
        Semilla utilizada durante la ejecución.
    generations:
        Número de generaciones completadas.
    evaluations:
        Número total de individuos evaluados.
    elapsed_seconds:
        Tiempo de ejecución medido mediante reloj monotónico.
    best_generation:
        Primera generación en la que se encontró la mejor solución final.
        La población inicial se identifica como generación 0.
    best_history:
        Mejor longitud conocida tras la población inicial y después de cada
        generación.
    generation_best_history:
        Mejor longitud de cada población.
    generation_mean_history:
        Longitud media de cada población.
    generation_worst_history:
        Peor longitud de cada población.
    """

    route: Route
    length: float
    seed: int
    generations: int
    evaluations: int
    elapsed_seconds: float
    best_generation: int
    best_history: tuple[float, ...]
    generation_best_history: tuple[float, ...]
    generation_mean_history: tuple[float, ...]
    generation_worst_history: tuple[float, ...]

    def __post_init__(self) -> None:
        route_array = np.asarray(self.route)

        if route_array.ndim != 1:
            raise ValueError("route debe ser un vector unidimensional.")

        if not np.issubdtype(route_array.dtype, np.integer):
            raise TypeError("route debe contener índices enteros.")

        if not np.isfinite(self.length):
            raise ValueError("length debe ser finito.")

        if isinstance(self.seed, bool) or not isinstance(
            self.seed,
            (int, np.integer),
        ):
            raise TypeError("seed debe ser un número entero.")

        if self.generations < 0:
            raise ValueError("generations no puede ser negativo.")

        if self.evaluations <= 0:
            raise ValueError("evaluations debe ser positivo.")

        if (
            not np.isfinite(self.elapsed_seconds)
            or self.elapsed_seconds < 0.0
        ):
            raise ValueError(
                "elapsed_seconds debe ser finito y no negativo."
            )

        if not 0 <= self.best_generation <= self.generations:
            raise ValueError(
                "best_generation debe estar entre 0 y generations."
            )

        expected_history_length = self.generations + 1

        histories = {
            "best_history": self.best_history,
            "generation_best_history": self.generation_best_history,
            "generation_mean_history": self.generation_mean_history,
            "generation_worst_history": self.generation_worst_history,
        }

        for name, history in histories.items():
            if len(history) != expected_history_length:
                raise ValueError(
                    f"{name} debe contener {expected_history_length} "
                    "elementos: uno para la población inicial y uno por "
                    "generación."
                )

            if not all(np.isfinite(value) for value in history):
                raise ValueError(f"{name} contiene valores no finitos.")

        best_array = np.asarray(
            self.best_history,
            dtype=np.float64,
        )
        generation_best_array = np.asarray(
            self.generation_best_history,
            dtype=np.float64,
        )
        generation_mean_array = np.asarray(
            self.generation_mean_history,
            dtype=np.float64,
        )
        generation_worst_array = np.asarray(
            self.generation_worst_history,
            dtype=np.float64,
        )

        if np.any(np.diff(best_array) > 1e-9):
            raise ValueError(
                "best_history no puede empeorar entre generaciones."
            )

        if np.any(
            generation_best_array
            > generation_mean_array + 1e-9
        ):
            raise ValueError(
                "El mejor valor de una generación no puede superar su media."
            )

        if np.any(
            generation_mean_array
            > generation_worst_array + 1e-9
        ):
            raise ValueError(
                "La media de una generación no puede superar su peor valor."
            )

        if not np.isclose(
            self.length,
            self.best_history[-1],
            rtol=0.0,
            atol=1e-9,
        ):
            raise ValueError(
                "length debe coincidir con el último valor de best_history."
            )

        expected_best_generation = int(np.argmin(best_array))

        if self.best_generation != expected_best_generation:
            raise ValueError(
                "best_generation no coincide con la primera aparición de "
                "la mejor longitud."
            )

        protected_route = np.asarray(
            self.route,
            dtype=np.int64,
        ).copy()
        protected_route.setflags(write=False)

        object.__setattr__(self, "route", protected_route)

    @property
    def initial_best_length(self) -> float:
        """Devuelve la mejor longitud de la población inicial."""

        return float(self.best_history[0])

    @property
    def absolute_improvement(self) -> float:
        """Devuelve la mejora absoluta respecto al mejor individuo inicial."""

        return float(self.initial_best_length - self.length)

    @property
    def relative_improvement(self) -> float:
        """
        Devuelve la mejora porcentual respecto al mejor individuo inicial.
        """

        initial = self.initial_best_length

        if initial == 0.0:
            return 0.0

        return float(
            100.0 * (initial - self.length) / initial
        )


def _validate_seed(seed: int) -> int:
    """Valida y normaliza una semilla aleatoria."""

    if isinstance(seed, bool) or not isinstance(
        seed,
        (int, np.integer),
    ):
        raise TypeError("seed debe ser un número entero.")

    seed = int(seed)

    if seed < 0:
        raise ValueError("seed no puede ser negativo.")

    return seed


def initialize_population(
    problem: TSPProblem,
    population_size: int,
    rng: np.random.Generator,
) -> Population:
    """
    Genera una población de permutaciones aleatorias.

    Cada individuo se genera independientemente. No se fuerza la unicidad de
    toda la población, ya que eliminar duplicados introduciría un coste
    adicional y modificaría la distribución natural del muestreo.

    Parameters
    ----------
    problem:
        Instancia del TSP.
    population_size:
        Número de individuos que se generarán.
    rng:
        Generador aleatorio de NumPy.

    Returns
    -------
    Population
        Matriz de forma ``(population_size, problem.dimension)``.
    """

    if not isinstance(problem, TSPProblem):
        raise TypeError("problem debe ser una instancia de TSPProblem.")

    if isinstance(population_size, bool) or not isinstance(
        population_size,
        (int, np.integer),
    ):
        raise TypeError("population_size debe ser un número entero.")

    population_size = int(population_size)

    if population_size < 2:
        raise ValueError(
            "population_size debe ser al menos 2."
        )

    if not isinstance(rng, np.random.Generator):
        raise TypeError(
            "rng debe ser una instancia de numpy.random.Generator."
        )

    population = np.empty(
        (population_size, problem.dimension),
        dtype=np.int64,
    )

    for index in range(population_size):
        population[index] = problem.random_route(rng)

    return population


def evaluate_population(
    problem: TSPProblem,
    population: Population,
    *,
    validate: bool = True,
) -> FitnessValues:
    """
    Calcula vectorialmente la longitud de todos los individuos.

    El TSP se trata como un problema de minimización, por lo que valores más
    pequeños representan mejores individuos.

    Parameters
    ----------
    problem:
        Instancia del TSP.
    population:
        Matriz cuyos individuos se almacenan por filas.
    validate:
        Si es ``True``, comprueba que toda la población esté formada por
        permutaciones válidas.

    Returns
    -------
    FitnessValues
        Vector de longitudes, una por individuo.
    """

    if not isinstance(problem, TSPProblem):
        raise TypeError("problem debe ser una instancia de TSPProblem.")

    population_array = np.asarray(population)

    if validate:
        validate_population(
            population_array,
            dimension=problem.dimension,
        )

    if population_array.ndim != 2:
        raise ValueError(
            "population debe ser una matriz bidimensional."
        )

    if population_array.shape[1] != problem.dimension:
        raise ValueError(
            "El número de columnas de population debe coincidir con "
            f"la dimensión del problema: {problem.dimension}."
        )

    population_array = population_array.astype(
        np.int64,
        copy=False,
    )

    next_cities = np.roll(
        population_array,
        shift=-1,
        axis=1,
    )

    lengths = problem.distance_matrix[
        population_array,
        next_cities,
    ].sum(
        axis=1,
        dtype=np.float64,
    )

    return np.asarray(lengths, dtype=np.float64)


def _population_statistics(
    fitness_values: FitnessValues,
) -> tuple[float, float, float]:
    """Calcula mejor, media y peor longitud de una población."""

    if fitness_values.ndim != 1 or len(fitness_values) == 0:
        raise ValueError(
            "fitness_values debe ser un vector no vacío."
        )

    if not np.all(np.isfinite(fitness_values)):
        raise ValueError(
            "fitness_values contiene valores no finitos."
        )

    return (
        float(np.min(fitness_values)),
        float(np.mean(fitness_values, dtype=np.float64)),
        float(np.max(fitness_values)),
    )


def _select_elites(
    population: Population,
    fitness_values: FitnessValues,
    elitism_size: int,
) -> Population:
    """
    Copia los mejores individuos de una población.

    Se utiliza ordenación estable para que los empates se resuelvan de forma
    determinista respetando el orden de la población.
    """

    if elitism_size == 0:
        return np.empty(
            (0, population.shape[1]),
            dtype=np.int64,
        )

    elite_indices = np.argsort(
        fitness_values,
        kind="stable",
    )[:elitism_size]

    return population[elite_indices].copy()


def _create_offspring_pair(
    problem: TSPProblem,
    population: Population,
    fitness_values: FitnessValues,
    config: GeneticAlgorithmConfig,
    rng: np.random.Generator,
    offspring_improver: OffspringImprover | None,
    *,
    improve_second_child: bool = True,
) -> tuple[Route, Route]:
    """
    Genera dos descendientes mediante selección, cruce y mutación.

    ``improve_second_child`` evita aplicar una mejora costosa al segundo
    descendiente cuando no existe espacio para insertarlo en la siguiente
    población.
    """

    parent_a_index = tournament_selection_index(
        fitness_values,
        tournament_size=config.tournament_size,
        rng=rng,
    )
    parent_b_index = tournament_selection_index(
        fitness_values,
        tournament_size=config.tournament_size,
        rng=rng,
    )

    parent_a = population[parent_a_index]
    parent_b = population[parent_b_index]

    if rng.random() < config.crossover_probability:
        child_a, child_b = ordered_crossover(
            parent_a,
            parent_b,
            rng,
        )
    else:
        child_a = parent_a.copy()
        child_b = parent_b.copy()

    if rng.random() < config.mutation_probability:
        child_a = swap_mutation(child_a, rng)

    if rng.random() < config.mutation_probability:
        child_b = swap_mutation(child_b, rng)

    if offspring_improver is not None:
        improved_a = offspring_improver(
            problem,
            child_a.copy(),
            rng,
        )
        child_a = np.asarray(
            improved_a,
            dtype=np.int64,
        ).copy()
        problem.validate_route(child_a)

        if improve_second_child:
            improved_b = offspring_improver(
                problem,
                child_b.copy(),
                rng,
            )
            child_b = np.asarray(
                improved_b,
                dtype=np.int64,
            ).copy()
            problem.validate_route(child_b)

    return child_a, child_b


def _build_next_population(
    problem: TSPProblem,
    population: Population,
    fitness_values: FitnessValues,
    config: GeneticAlgorithmConfig,
    rng: np.random.Generator,
    offspring_improver: OffspringImprover | None,
) -> Population:
    """
    Construye una generación completa conservando el elitismo.
    """

    next_population = np.empty_like(population)

    elites = _select_elites(
        population,
        fitness_values,
        config.elitism_size,
    )

    if config.elitism_size > 0:
        next_population[:config.elitism_size] = elites

    insertion_index = config.elitism_size

    while insertion_index < config.population_size:
        second_child_will_be_used = (
            insertion_index + 1 < config.population_size
        )

        child_a, child_b = _create_offspring_pair(
            problem=problem,
            population=population,
            fitness_values=fitness_values,
            config=config,
            rng=rng,
            offspring_improver=offspring_improver,
            improve_second_child=second_child_will_be_used,
        )

        next_population[insertion_index] = child_a
        insertion_index += 1

        if second_child_will_be_used:
            next_population[insertion_index] = child_b
            insertion_index += 1

    return next_population


def run_evolutionary_algorithm(
    problem: TSPProblem,
    *,
    seed: int,
    config: GeneticAlgorithmConfig = GA_CONFIG,
    offspring_improver: OffspringImprover | None = None,
) -> EvolutionResult:
    """
    Ejecuta el ciclo evolutivo común del algoritmo genético y el memético.

    La función ``offspring_improver`` constituye un punto de extensión
    opcional. Cuando se proporciona, se aplica a cada descendiente después del
    cruce y la mutación. El algoritmo genético estándar utiliza ``None``; el
    algoritmo memético podrá utilizar este mecanismo para incorporar 2-opt sin
    duplicar el ciclo evolutivo.

    Parameters
    ----------
    problem:
        Instancia del TSP.
    seed:
        Semilla de la ejecución.
    config:
        Configuración del algoritmo genético.
    offspring_improver:
        Función opcional de mejora de descendientes.

    Returns
    -------
    EvolutionResult
        Resultado completo de la ejecución.
    """

    if not isinstance(problem, TSPProblem):
        raise TypeError("problem debe ser una instancia de TSPProblem.")

    if not isinstance(config, GeneticAlgorithmConfig):
        raise TypeError(
            "config debe ser una instancia de GeneticAlgorithmConfig."
        )

    config.validate()
    seed = _validate_seed(seed)

    if (
        offspring_improver is not None
        and not callable(offspring_improver)
    ):
        raise TypeError(
            "offspring_improver debe ser invocable o None."
        )

    rng = np.random.default_rng(seed)
    start_time = perf_counter()

    population = initialize_population(
        problem,
        population_size=config.population_size,
        rng=rng,
    )
    fitness_values = evaluate_population(
        problem,
        population,
        validate=False,
    )

    evaluations = config.population_size

    initial_best_index = int(np.argmin(fitness_values))
    best_route = population[initial_best_index].copy()
    best_length = float(fitness_values[initial_best_index])

    generation_best, generation_mean, generation_worst = (
        _population_statistics(fitness_values)
    )

    best_history: list[float] = [best_length]
    generation_best_history: list[float] = [generation_best]
    generation_mean_history: list[float] = [generation_mean]
    generation_worst_history: list[float] = [generation_worst]

    for _generation in range(1, config.generations + 1):
        population = _build_next_population(
            problem=problem,
            population=population,
            fitness_values=fitness_values,
            config=config,
            rng=rng,
            offspring_improver=offspring_improver,
        )

        fitness_values = evaluate_population(
            problem,
            population,
            validate=False,
        )
        evaluations += config.population_size

        current_best_index = int(np.argmin(fitness_values))
        current_best_length = float(
            fitness_values[current_best_index]
        )

        if current_best_length < best_length:
            best_length = current_best_length
            best_route = population[current_best_index].copy()

        generation_best, generation_mean, generation_worst = (
            _population_statistics(fitness_values)
        )

        best_history.append(best_length)
        generation_best_history.append(generation_best)
        generation_mean_history.append(generation_mean)
        generation_worst_history.append(generation_worst)

    elapsed_seconds = perf_counter() - start_time

    best_history_tuple = tuple(best_history)
    best_generation = int(
        np.argmin(
            np.asarray(
                best_history_tuple,
                dtype=np.float64,
            )
        )
    )

    return EvolutionResult(
        route=best_route,
        length=best_length,
        seed=seed,
        generations=config.generations,
        evaluations=evaluations,
        elapsed_seconds=elapsed_seconds,
        best_generation=best_generation,
        best_history=best_history_tuple,
        generation_best_history=tuple(generation_best_history),
        generation_mean_history=tuple(generation_mean_history),
        generation_worst_history=tuple(generation_worst_history),
    )


def run_genetic_algorithm(
    problem: TSPProblem,
    *,
    seed: int,
    config: GeneticAlgorithmConfig = GA_CONFIG,
) -> EvolutionResult:
    """
    Ejecuta el algoritmo genético estándar para una instancia TSP.

    Parameters
    ----------
    problem:
        Instancia del TSP.
    seed:
        Semilla que controla toda la aleatoriedad de la ejecución.
    config:
        Configuración del algoritmo.

    Returns
    -------
    EvolutionResult
        Mejor solución y métricas completas de la ejecución.
    """

    return run_evolutionary_algorithm(
        problem=problem,
        seed=seed,
        config=config,
        offspring_improver=None,
    )