from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from config import (
    GA_CONFIG,
    MEMETIC_CONFIGS,
    TWO_OPT_CONFIG,
    GeneticAlgorithmConfig,
    MemeticAlgorithmConfig,
    TwoOptConfig,
)
from src.genetic_algorithm import (
    EvolutionResult,
    run_evolutionary_algorithm,
)
from src.local_search import two_opt_search
from src.tsp import Route, TSPProblem


@dataclass(frozen=True, slots=True)
class MemeticAlgorithmResult:
    """
    Resultado completo de una ejecución del algoritmo memético.

    El atributo ``evolution`` contiene las métricas comunes con el algoritmo
    genético. Los demás atributos cuantifican específicamente la actividad de
    la búsqueda local 2-opt.

    Attributes
    ----------
    evolution:
        Resultado del ciclo evolutivo completo.
    local_search_candidates:
        Número de descendientes considerados para aplicar búsqueda local.
    local_search_applications:
        Número de descendientes sobre los que se ejecutó realmente 2-opt.
    local_search_accepted_moves:
        Número total de movimientos 2-opt aceptados.
    local_search_evaluated_moves:
        Número total de movimientos 2-opt evaluados.
    local_search_absolute_improvement:
        Reducción acumulada de longitud producida por las búsquedas locales.
    local_search_probability:
        Probabilidad configurada de aplicar 2-opt a cada descendiente.
    local_search_max_passes:
        Límite de pasadas empleado en cada búsqueda local.
    first_improvement:
        Estrategia de exploración del vecindario utilizada.
    """

    evolution: EvolutionResult
    local_search_candidates: int
    local_search_applications: int
    local_search_accepted_moves: int
    local_search_evaluated_moves: int
    local_search_absolute_improvement: float
    local_search_probability: float
    local_search_max_passes: int | None
    first_improvement: bool

    def __post_init__(self) -> None:
        if not isinstance(self.evolution, EvolutionResult):
            raise TypeError(
                "evolution debe ser una instancia de EvolutionResult."
            )

        integer_counters = {
            "local_search_candidates": self.local_search_candidates,
            "local_search_applications": self.local_search_applications,
            "local_search_accepted_moves": (
                self.local_search_accepted_moves
            ),
            "local_search_evaluated_moves": (
                self.local_search_evaluated_moves
            ),
        }

        for name, value in integer_counters.items():
            if isinstance(value, bool) or not isinstance(
                value,
                (int, np.integer),
            ):
                raise TypeError(f"{name} debe ser un número entero.")

            if value < 0:
                raise ValueError(f"{name} no puede ser negativo.")

        if (
            self.local_search_applications
            > self.local_search_candidates
        ):
            raise ValueError(
                "local_search_applications no puede superar "
                "local_search_candidates."
            )

        if (
            not np.isfinite(self.local_search_absolute_improvement)
            or self.local_search_absolute_improvement < -1e-9
        ):
            raise ValueError(
                "local_search_absolute_improvement debe ser finito y "
                "no negativo."
            )

        if not (
            0.0
            <= self.local_search_probability
            <= 1.0
        ):
            raise ValueError(
                "local_search_probability debe estar entre 0 y 1."
            )

        if self.local_search_max_passes is not None:
            if (
                isinstance(self.local_search_max_passes, bool)
                or not isinstance(
                    self.local_search_max_passes,
                    (int, np.integer),
                )
            ):
                raise TypeError(
                    "local_search_max_passes debe ser un número entero "
                    "o None."
                )

            if self.local_search_max_passes <= 0:
                raise ValueError(
                    "local_search_max_passes debe ser positivo o None."
                )

        if not isinstance(self.first_improvement, bool):
            raise TypeError("first_improvement debe ser booleano.")

    @property
    def route(self) -> Route:
        """Devuelve la mejor ruta encontrada."""

        return self.evolution.route

    @property
    def length(self) -> float:
        """Devuelve la longitud de la mejor ruta encontrada."""

        return self.evolution.length

    @property
    def seed(self) -> int:
        """Devuelve la semilla de la ejecución."""

        return self.evolution.seed

    @property
    def generations(self) -> int:
        """Devuelve el número de generaciones completadas."""

        return self.evolution.generations

    @property
    def evaluations(self) -> int:
        """Devuelve el número de individuos evaluados por el GA."""

        return self.evolution.evaluations

    @property
    def elapsed_seconds(self) -> float:
        """Devuelve el tiempo total, incluyendo las búsquedas locales."""

        return self.evolution.elapsed_seconds

    @property
    def best_generation(self) -> int:
        """Devuelve la primera generación de la mejor solución."""

        return self.evolution.best_generation

    @property
    def best_history(self) -> tuple[float, ...]:
        """Devuelve la convergencia de la mejor solución global."""

        return self.evolution.best_history

    @property
    def generation_best_history(self) -> tuple[float, ...]:
        """Devuelve la mejor longitud de cada población."""

        return self.evolution.generation_best_history

    @property
    def generation_mean_history(self) -> tuple[float, ...]:
        """Devuelve la longitud media de cada población."""

        return self.evolution.generation_mean_history

    @property
    def generation_worst_history(self) -> tuple[float, ...]:
        """Devuelve la peor longitud de cada población."""

        return self.evolution.generation_worst_history

    @property
    def initial_best_length(self) -> float:
        """Devuelve la mejor longitud de la población inicial."""

        return self.evolution.initial_best_length

    @property
    def absolute_improvement(self) -> float:
        """Devuelve la mejora global del algoritmo evolutivo."""

        return self.evolution.absolute_improvement

    @property
    def relative_improvement(self) -> float:
        """Devuelve la mejora porcentual global."""

        return self.evolution.relative_improvement

    @property
    def local_search_application_rate(self) -> float:
        """
        Devuelve el porcentaje observado de descendientes mejorados con 2-opt.
        """

        if self.local_search_candidates == 0:
            return 0.0

        return float(
            100.0
            * self.local_search_applications
            / self.local_search_candidates
        )

    @property
    def mean_local_search_improvement(self) -> float:
        """
        Devuelve la mejora absoluta media por aplicación de búsqueda local.
        """

        if self.local_search_applications == 0:
            return 0.0

        return float(
            self.local_search_absolute_improvement
            / self.local_search_applications
        )

    @property
    def mean_accepted_moves_per_application(self) -> float:
        """Devuelve los movimientos aceptados medios por aplicación."""

        if self.local_search_applications == 0:
            return 0.0

        return float(
            self.local_search_accepted_moves
            / self.local_search_applications
        )


@dataclass(slots=True)
class _LocalSearchStatistics:
    """
    Acumulador interno de métricas de búsqueda local.

    Es mutable porque la función de mejora lo actualiza durante la ejecución
    del motor evolutivo.
    """

    candidates: int = 0
    applications: int = 0
    accepted_moves: int = 0
    evaluated_moves: int = 0
    absolute_improvement: float = 0.0


def _validate_algorithm_configurations(
    genetic_config: GeneticAlgorithmConfig,
    memetic_config: MemeticAlgorithmConfig,
    two_opt_config: TwoOptConfig,
) -> None:
    """Valida las configuraciones utilizadas por el algoritmo memético."""

    if not isinstance(genetic_config, GeneticAlgorithmConfig):
        raise TypeError(
            "genetic_config debe ser una instancia de "
            "GeneticAlgorithmConfig."
        )

    if not isinstance(memetic_config, MemeticAlgorithmConfig):
        raise TypeError(
            "memetic_config debe ser una instancia de "
            "MemeticAlgorithmConfig."
        )

    if not isinstance(two_opt_config, TwoOptConfig):
        raise TypeError(
            "two_opt_config debe ser una instancia de TwoOptConfig."
        )

    genetic_config.validate()
    memetic_config.validate()
    two_opt_config.validate()


def run_memetic_algorithm(
    problem: TSPProblem,
    *,
    seed: int,
    genetic_config: GeneticAlgorithmConfig = GA_CONFIG,
    memetic_config: MemeticAlgorithmConfig = MEMETIC_CONFIGS[0],
    two_opt_config: TwoOptConfig = TWO_OPT_CONFIG,
    improvement_tolerance: float = 1e-12,
) -> MemeticAlgorithmResult:
    """
    Ejecuta un algoritmo memético basado en GA y búsqueda local 2-opt.

    Cada descendiente se genera mediante selección por torneo, cruce OX y
    mutación swap. Después, con la probabilidad indicada por
    ``memetic_config.local_search_probability``, se mejora mediante 2-opt.

    Parameters
    ----------
    problem:
        Instancia simétrica del TSP.
    seed:
        Semilla que controla toda la aleatoriedad de la ejecución.
    genetic_config:
        Parámetros del componente evolutivo.
    memetic_config:
        Probabilidad y límite de búsqueda local.
    two_opt_config:
        Configuración general de 2-opt. En este contexto se utiliza
        ``first_improvement``; la inicialización no interviene porque la
        búsqueda comienza desde cada descendiente.
    improvement_tolerance:
        Umbral numérico para aceptar movimientos 2-opt mejorantes.

    Returns
    -------
    MemeticAlgorithmResult
        Mejor solución, convergencia y métricas específicas de búsqueda local.
    """

    if not isinstance(problem, TSPProblem):
        raise TypeError("problem debe ser una instancia de TSPProblem.")

    _validate_algorithm_configurations(
        genetic_config,
        memetic_config,
        two_opt_config,
    )

    if not np.isfinite(improvement_tolerance):
        raise ValueError("improvement_tolerance debe ser finito.")

    if improvement_tolerance < 0.0:
        raise ValueError(
            "improvement_tolerance no puede ser negativo."
        )

    statistics = _LocalSearchStatistics()
    probability = memetic_config.local_search_probability

    if probability == 0.0:
        evolution = run_evolutionary_algorithm(
            problem=problem,
            seed=seed,
            config=genetic_config,
            offspring_improver=None,
        )

        return MemeticAlgorithmResult(
            evolution=evolution,
            local_search_candidates=0,
            local_search_applications=0,
            local_search_accepted_moves=0,
            local_search_evaluated_moves=0,
            local_search_absolute_improvement=0.0,
            local_search_probability=probability,
            local_search_max_passes=(
                memetic_config.local_search_max_passes
            ),
            first_improvement=two_opt_config.first_improvement,
        )

    def improve_offspring(
        current_problem: TSPProblem,
        offspring: Route,
        rng: np.random.Generator,
    ) -> Route:
        """Aplica probabilísticamente 2-opt y acumula sus métricas."""

        statistics.candidates += 1

        should_apply = (
            probability == 1.0
            or rng.random() < probability
        )

        if not should_apply:
            return offspring

        local_result = two_opt_search(
            problem=current_problem,
            initial_route=offspring,
            first_improvement=two_opt_config.first_improvement,
            max_passes=memetic_config.local_search_max_passes,
            improvement_tolerance=improvement_tolerance,
        )

        statistics.applications += 1
        statistics.accepted_moves += local_result.accepted_moves
        statistics.evaluated_moves += local_result.evaluated_moves
        statistics.absolute_improvement += (
            local_result.absolute_improvement
        )

        return local_result.route

    evolution = run_evolutionary_algorithm(
        problem=problem,
        seed=seed,
        config=genetic_config,
        offspring_improver=improve_offspring,
    )

    return MemeticAlgorithmResult(
        evolution=evolution,
        local_search_candidates=statistics.candidates,
        local_search_applications=statistics.applications,
        local_search_accepted_moves=statistics.accepted_moves,
        local_search_evaluated_moves=statistics.evaluated_moves,
        local_search_absolute_improvement=max(
            0.0,
            float(statistics.absolute_improvement),
        ),
        local_search_probability=probability,
        local_search_max_passes=(
            memetic_config.local_search_max_passes
        ),
        first_improvement=two_opt_config.first_improvement,
    )