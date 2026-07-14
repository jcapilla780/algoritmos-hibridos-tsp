from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final


# ---------------------------------------------------------------------------
# Rutas del proyecto
# ---------------------------------------------------------------------------

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent

DATA_DIR: Final[Path] = PROJECT_ROOT / "data"
INSTANCES_DIR: Final[Path] = DATA_DIR / "instances"
OPTIMAL_TOURS_DIR: Final[Path] = DATA_DIR / "optimal_tours"

RESULTS_DIR: Final[Path] = PROJECT_ROOT / "results"
RAW_RESULTS_DIR: Final[Path] = RESULTS_DIR / "raw"
PROCESSED_RESULTS_DIR: Final[Path] = RESULTS_DIR / "processed"
TABLES_DIR: Final[Path] = RESULTS_DIR / "tables"
FIGURES_DIR: Final[Path] = RESULTS_DIR / "figures"


# ---------------------------------------------------------------------------
# Instancias TSPLIB
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class TSPInstanceConfig:
    """Configuración de una instancia TSPLIB."""

    name: str
    filename: str
    optimal_tour_length: int

    @property
    def instance_path(self) -> Path:
        return INSTANCES_DIR / self.filename

    @property
    def optimal_tour_path(self) -> Path:
        return OPTIMAL_TOURS_DIR / f"{self.name}.opt.tour"


TSP_INSTANCES: Final[tuple[TSPInstanceConfig, ...]] = (
    TSPInstanceConfig(
        name="berlin52",
        filename="berlin52.tsp",
        optimal_tour_length=7542,
    ),
    TSPInstanceConfig(
        name="eil101",
        filename="eil101.tsp",
        optimal_tour_length=629,
    ),
    TSPInstanceConfig(
        name="kroA100",
        filename="kroA100.tsp",
        optimal_tour_length=21282,
    ),
)


# ---------------------------------------------------------------------------
# Diseño experimental
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    """Parámetros generales de la evaluación experimental."""

    repetitions: int = 15
    base_seed: int = 20260701
    parallel_jobs: int = 1

    def seeds(self) -> tuple[int, ...]:
        return tuple(self.base_seed + i for i in range(self.repetitions))


EXPERIMENT_CONFIG: Final[ExperimentConfig] = ExperimentConfig()


# ---------------------------------------------------------------------------
# Búsqueda local 2-opt
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class TwoOptConfig:
    """Configuración de la búsqueda local 2-opt."""

    initialization: str = "random"
    first_improvement: bool = True
    max_passes: int | None = None

    def validate(self) -> None:
        valid_initializations = {"random", "nearest_neighbor"}

        if self.initialization not in valid_initializations:
            raise ValueError(
                f"Inicialización 2-opt no válida: {self.initialization}. "
                f"Valores permitidos: {sorted(valid_initializations)}."
            )

        if self.max_passes is not None and self.max_passes <= 0:
            raise ValueError("max_passes debe ser positivo o None.")


TWO_OPT_CONFIG: Final[TwoOptConfig] = TwoOptConfig()


# ---------------------------------------------------------------------------
# Algoritmo genético
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class GeneticAlgorithmConfig:
    """Parámetros comunes del algoritmo genético y del memético."""

    population_size: int = 100
    generations: int = 500
    tournament_size: int = 3
    crossover_probability: float = 0.90
    mutation_probability: float = 0.20
    elitism_size: int = 2
    crossover_operator: str = "ordered"
    mutation_operator: str = "swap"

    def validate(self) -> None:
        if self.population_size < 2:
            raise ValueError("population_size debe ser al menos 2.")

        if self.generations <= 0:
            raise ValueError("generations debe ser positivo.")

        if not 2 <= self.tournament_size <= self.population_size:
            raise ValueError(
                "tournament_size debe estar entre 2 y population_size."
            )

        if not 0.0 <= self.crossover_probability <= 1.0:
            raise ValueError(
                "crossover_probability debe estar entre 0 y 1."
            )

        if not 0.0 <= self.mutation_probability <= 1.0:
            raise ValueError(
                "mutation_probability debe estar entre 0 y 1."
            )

        if not 0 <= self.elitism_size < self.population_size:
            raise ValueError(
                "elitism_size debe estar entre 0 y population_size - 1."
            )

        if self.crossover_operator != "ordered":
            raise ValueError(
                "La configuración actual solo admite crossover_operator='ordered'."
            )

        if self.mutation_operator != "swap":
            raise ValueError(
                "La configuración actual solo admite mutation_operator='swap'."
            )


GA_CONFIG: Final[GeneticAlgorithmConfig] = GeneticAlgorithmConfig()


# ---------------------------------------------------------------------------
# Algoritmo memético
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class MemeticAlgorithmConfig:
    """
    Configuración específica del algoritmo memético.

    local_search_probability indica la fracción esperada de descendientes
    sobre los que se aplica 2-opt en cada generación.
    """

    local_search_probability: float
    local_search_max_passes: int | None = 2

    def validate(self) -> None:
        if not 0.0 <= self.local_search_probability <= 1.0:
            raise ValueError(
                "local_search_probability debe estar entre 0 y 1."
            )

        if (
            self.local_search_max_passes is not None
            and self.local_search_max_passes <= 0
        ):
            raise ValueError(
                "local_search_max_passes debe ser positivo o None."
            )


MEMETIC_CONFIGS: Final[tuple[MemeticAlgorithmConfig, ...]] = (
    MemeticAlgorithmConfig(local_search_probability=0.10),
    MemeticAlgorithmConfig(local_search_probability=0.25),
    MemeticAlgorithmConfig(local_search_probability=0.50),
)


# ---------------------------------------------------------------------------
# Configuración de salida
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class ReportingConfig:
    """Opciones para la generación de resultados y figuras."""

    save_convergence_history: bool = True
    figure_dpi: int = 300
    float_precision: int = 4

    def validate(self) -> None:
        if self.figure_dpi <= 0:
            raise ValueError("figure_dpi debe ser positivo.")

        if self.float_precision < 0:
            raise ValueError("float_precision no puede ser negativo.")


REPORTING_CONFIG: Final[ReportingConfig] = ReportingConfig()


# ---------------------------------------------------------------------------
# Validación y creación de directorios
# ---------------------------------------------------------------------------

def validate_configuration() -> None:
    """Comprueba que toda la configuración sea coherente."""

    if EXPERIMENT_CONFIG.repetitions <= 0:
        raise ValueError("repetitions debe ser positivo.")

    if not TSP_INSTANCES:
        raise ValueError("Debe configurarse al menos una instancia TSPLIB.")

    instance_names = [instance.name for instance in TSP_INSTANCES]
    if len(instance_names) != len(set(instance_names)):
        raise ValueError("Los nombres de las instancias deben ser únicos.")

    for instance in TSP_INSTANCES:
        if instance.optimal_tour_length <= 0:
            raise ValueError(
                f"El óptimo de {instance.name} debe ser positivo."
            )

    TWO_OPT_CONFIG.validate()
    GA_CONFIG.validate()

    for memetic_config in MEMETIC_CONFIGS:
        memetic_config.validate()

    REPORTING_CONFIG.validate()


def create_output_directories() -> None:
    """Crea los directorios de salida si todavía no existen."""

    for directory in (
        RAW_RESULTS_DIR,
        PROCESSED_RESULTS_DIR,
        TABLES_DIR,
        FIGURES_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


validate_configuration()
create_output_directories()