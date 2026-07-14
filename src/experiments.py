from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import Any, Final, Literal, Sequence

import numpy as np

from config import (
    EXPERIMENT_CONFIG,
    GA_CONFIG,
    MEMETIC_CONFIGS,
    RAW_RESULTS_DIR,
    TSP_INSTANCES,
    TWO_OPT_CONFIG,
    ExperimentConfig,
    GeneticAlgorithmConfig,
    MemeticAlgorithmConfig,
    TSPInstanceConfig,
    TwoOptConfig,
)
from src.genetic_algorithm import run_genetic_algorithm
from src.local_search import solve_two_opt
from src.memetic_algorithm import run_memetic_algorithm
from src.tsp import (
    TSPProblem,
    calculate_optimality_gap,
    load_optimal_tour,
    load_tsp_problem,
)


AlgorithmName = Literal[
    "two_opt",
    "genetic_algorithm",
    "memetic_algorithm",
]

ConvergenceAxis = Literal[
    "accepted_move",
    "generation",
]

SCHEMA_VERSION: Final[str] = "1.0"
DEFAULT_RAW_RESULTS_FILENAME: Final[str] = "experiment_results.json"


@dataclass(frozen=True, slots=True)
class AlgorithmSpecification:
    """
    Define una variante algorítmica incluida en el diseño experimental.

    Attributes
    ----------
    algorithm:
        Familia general del algoritmo.
    variant:
        Identificador único y estable de la variante.
    display_name:
        Nombre legible para tablas y figuras.
    memetic_config:
        Configuración memética cuando ``algorithm`` es
        ``"memetic_algorithm"``.
    """

    algorithm: AlgorithmName
    variant: str
    display_name: str
    memetic_config: MemeticAlgorithmConfig | None = None

    def __post_init__(self) -> None:
        valid_algorithms = {
            "two_opt",
            "genetic_algorithm",
            "memetic_algorithm",
        }

        if self.algorithm not in valid_algorithms:
            raise ValueError(
                f"Algoritmo no válido: {self.algorithm}."
            )

        if not self.variant.strip():
            raise ValueError("variant no puede estar vacío.")

        if not self.display_name.strip():
            raise ValueError("display_name no puede estar vacío.")

        if self.algorithm == "memetic_algorithm":
            if not isinstance(
                self.memetic_config,
                MemeticAlgorithmConfig,
            ):
                raise ValueError(
                    "Las variantes meméticas deben incluir "
                    "MemeticAlgorithmConfig."
                )

            self.memetic_config.validate()
        elif self.memetic_config is not None:
            raise ValueError(
                "memetic_config sólo puede utilizarse con "
                "algorithm='memetic_algorithm'."
            )


@dataclass(frozen=True, slots=True)
class ExperimentTask:
    """
    Unidad mínima de ejecución experimental.

    Cada tarea corresponde a una combinación única de:

    - instancia;
    - variante algorítmica;
    - semilla.
    """

    instance: TSPInstanceConfig
    algorithm: AlgorithmSpecification
    seed: int

    def __post_init__(self) -> None:
        if not isinstance(self.instance, TSPInstanceConfig):
            raise TypeError(
                "instance debe ser una instancia de TSPInstanceConfig."
            )

        if not isinstance(
            self.algorithm,
            AlgorithmSpecification,
        ):
            raise TypeError(
                "algorithm debe ser una instancia de "
                "AlgorithmSpecification."
            )

        if isinstance(self.seed, bool) or not isinstance(
            self.seed,
            (int, np.integer),
        ):
            raise TypeError("seed debe ser un número entero.")

        if self.seed < 0:
            raise ValueError("seed no puede ser negativo.")

    @property
    def task_id(self) -> str:
        """Devuelve un identificador único y reproducible."""

        return (
            f"{self.instance.name}__"
            f"{self.algorithm.variant}__"
            f"seed_{self.seed}"
        )


@dataclass(frozen=True, slots=True)
class ExperimentRunResult:
    """
    Resultado normalizado de una ejecución experimental.

    Los campos comunes permiten comparar calidad, tiempo y convergencia.
    Las métricas específicas permanecen separadas según la naturaleza de cada
    algoritmo.
    """

    task_id: str
    instance_name: str
    dimension: int
    algorithm: AlgorithmName
    variant: str
    display_name: str
    seed: int

    optimal_length: float
    route_length: float
    optimality_gap_percent: float
    elapsed_seconds: float

    initial_length: float
    absolute_improvement: float
    relative_improvement_percent: float
    best_step: int

    convergence_axis: ConvergenceAxis
    best_history: tuple[float, ...]

    generation_best_history: tuple[float, ...]
    generation_mean_history: tuple[float, ...]
    generation_worst_history: tuple[float, ...]

    objective_evaluations: int | None
    neighborhood_evaluations: int | None
    accepted_local_moves: int | None
    local_search_applications: int | None
    local_search_candidates: int | None
    local_search_absolute_improvement: float | None

    internal_route: tuple[int, ...]
    node_id_route: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.task_id.strip():
            raise ValueError("task_id no puede estar vacío.")

        if not self.instance_name.strip():
            raise ValueError("instance_name no puede estar vacío.")

        if self.dimension <= 1:
            raise ValueError("dimension debe ser mayor que 1.")

        if self.seed < 0:
            raise ValueError("seed no puede ser negativo.")

        finite_non_negative = {
            "optimal_length": self.optimal_length,
            "route_length": self.route_length,
            "optimality_gap_percent": self.optimality_gap_percent,
            "elapsed_seconds": self.elapsed_seconds,
            "initial_length": self.initial_length,
            "absolute_improvement": self.absolute_improvement,
            "relative_improvement_percent": (
                self.relative_improvement_percent
            ),
        }

        for name, value in finite_non_negative.items():
            if not np.isfinite(value) or value < -1e-9:
                raise ValueError(
                    f"{name} debe ser finito y no negativo."
                )

        if self.optimal_length <= 0.0:
            raise ValueError("optimal_length debe ser positivo.")

        if self.best_step < 0:
            raise ValueError("best_step no puede ser negativo.")

        if len(self.best_history) == 0:
            raise ValueError(
                "best_history debe contener al menos un valor."
            )

        if not all(
            np.isfinite(value)
            for value in self.best_history
        ):
            raise ValueError(
                "best_history contiene valores no finitos."
            )

        history_array = np.asarray(
            self.best_history,
            dtype=np.float64,
        )

        if np.any(np.diff(history_array) > 1e-9):
            raise ValueError(
                "best_history no puede empeorar."
            )

        if not np.isclose(
            self.best_history[-1],
            self.route_length,
            rtol=0.0,
            atol=1e-9,
        ):
            raise ValueError(
                "El último valor de best_history debe coincidir con "
                "route_length."
            )

        if len(self.internal_route) != self.dimension:
            raise ValueError(
                "internal_route no coincide con dimension."
            )

        if len(self.node_id_route) != self.dimension:
            raise ValueError(
                "node_id_route no coincide con dimension."
            )

        optional_counters = {
            "objective_evaluations": self.objective_evaluations,
            "neighborhood_evaluations": (
                self.neighborhood_evaluations
            ),
            "accepted_local_moves": self.accepted_local_moves,
            "local_search_applications": (
                self.local_search_applications
            ),
            "local_search_candidates": (
                self.local_search_candidates
            ),
        }

        for name, value in optional_counters.items():
            if value is not None and value < 0:
                raise ValueError(
                    f"{name} no puede ser negativo."
                )

        if (
            self.local_search_absolute_improvement is not None
            and (
                not np.isfinite(
                    self.local_search_absolute_improvement
                )
                or self.local_search_absolute_improvement < -1e-9
            )
        ):
            raise ValueError(
                "local_search_absolute_improvement debe ser finito y "
                "no negativo."
            )

    def to_dict(self) -> dict[str, Any]:
        """Convierte el resultado en una estructura serializable como JSON."""

        return asdict(self)


@dataclass(frozen=True, slots=True)
class ExperimentBatch:
    """
    Colección completa de ejecuciones de un experimento.

    Incluye una instantánea de la configuración para garantizar trazabilidad.
    """

    schema_version: str
    created_at_utc: str
    experiment_config: dict[str, Any]
    genetic_config: dict[str, Any]
    two_opt_config: dict[str, Any]
    memetic_configs: tuple[dict[str, Any], ...]
    results: tuple[ExperimentRunResult, ...]

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(
                f"schema_version debe ser {SCHEMA_VERSION}."
            )

        if len(self.results) == 0:
            raise ValueError(
                "El lote debe contener al menos un resultado."
            )

        task_ids = [result.task_id for result in self.results]

        if len(task_ids) != len(set(task_ids)):
            raise ValueError(
                "El lote contiene identificadores de tarea duplicados."
            )

    def to_dict(self) -> dict[str, Any]:
        """Convierte el lote completo en un diccionario serializable."""

        return {
            "schema_version": self.schema_version,
            "created_at_utc": self.created_at_utc,
            "configuration": {
                "experiment": self.experiment_config,
                "genetic_algorithm": self.genetic_config,
                "two_opt": self.two_opt_config,
                "memetic_algorithms": list(
                    self.memetic_configs
                ),
            },
            "results": [
                result.to_dict()
                for result in self.results
            ],
        }


def build_algorithm_specifications(
    memetic_configs: Sequence[
        MemeticAlgorithmConfig
    ] = MEMETIC_CONFIGS,
) -> tuple[AlgorithmSpecification, ...]:
    """
    Construye las variantes algorítmicas del experimento.

    Returns
    -------
    tuple[AlgorithmSpecification, ...]
        2-opt, GA y una variante memética por cada probabilidad configurada.
    """

    specifications: list[AlgorithmSpecification] = [
        AlgorithmSpecification(
            algorithm="two_opt",
            variant="two_opt",
            display_name="2-opt",
        ),
        AlgorithmSpecification(
            algorithm="genetic_algorithm",
            variant="genetic_algorithm",
            display_name="Algoritmo genético",
        ),
    ]

    seen_probabilities: set[float] = set()

    for config in memetic_configs:
        if not isinstance(config, MemeticAlgorithmConfig):
            raise TypeError(
                "Todos los elementos de memetic_configs deben ser "
                "MemeticAlgorithmConfig."
            )

        config.validate()

        probability = float(
            config.local_search_probability
        )

        if probability in seen_probabilities:
            raise ValueError(
                "Las probabilidades meméticas deben ser únicas."
            )

        seen_probabilities.add(probability)

        probability_percent = int(round(100.0 * probability))

        specifications.append(
            AlgorithmSpecification(
                algorithm="memetic_algorithm",
                variant=(
                    f"memetic_p{probability_percent:02d}"
                ),
                display_name=(
                    "Algoritmo memético "
                    f"(pLS={probability:.2f})"
                ),
                memetic_config=config,
            )
        )

    return tuple(specifications)


def build_experiment_tasks(
    instances: Sequence[TSPInstanceConfig] = TSP_INSTANCES,
    experiment_config: ExperimentConfig = EXPERIMENT_CONFIG,
    algorithm_specifications: Sequence[
        AlgorithmSpecification
    ]
    | None = None,
) -> tuple[ExperimentTask, ...]:
    """
    Construye el diseño factorial completo del experimento.
    """

    if not isinstance(experiment_config, ExperimentConfig):
        raise TypeError(
            "experiment_config debe ser ExperimentConfig."
        )

    if experiment_config.repetitions <= 0:
        raise ValueError(
            "experiment_config.repetitions debe ser positivo."
        )

    if len(instances) == 0:
        raise ValueError(
            "Debe proporcionarse al menos una instancia."
        )

    specifications = (
        tuple(algorithm_specifications)
        if algorithm_specifications is not None
        else build_algorithm_specifications()
    )

    if len(specifications) == 0:
        raise ValueError(
            "Debe proporcionarse al menos un algoritmo."
        )

    tasks = tuple(
        ExperimentTask(
            instance=instance,
            algorithm=specification,
            seed=seed,
        )
        for instance in instances
        for specification in specifications
        for seed in experiment_config.seeds()
    )

    task_ids = [task.task_id for task in tasks]

    if len(task_ids) != len(set(task_ids)):
        raise ValueError(
            "El diseño experimental contiene tareas duplicadas."
        )

    return tasks


def validate_experimental_inputs(
    instances: Sequence[TSPInstanceConfig] = TSP_INSTANCES,
) -> None:
    """
    Valida los archivos TSPLIB y sus óptimos antes de iniciar el experimento.

    Se comprueba que:

    - existen los archivos de instancia;
    - existen los recorridos óptimos;
    - los recorridos óptimos son válidos;
    - su longitud coincide con el óptimo configurado.
    """

    if len(instances) == 0:
        raise ValueError(
            "Debe proporcionarse al menos una instancia."
        )

    for instance_config in instances:
        if not isinstance(
            instance_config,
            TSPInstanceConfig,
        ):
            raise TypeError(
                "instances debe contener TSPInstanceConfig."
            )

        problem = load_tsp_problem(
            instance_config.instance_path
        )
        optimal_route = load_optimal_tour(
            instance_config.optimal_tour_path,
            problem,
        )
        measured_optimal_length = problem.route_length(
            optimal_route,
            validate=False,
        )

        if not np.isclose(
            measured_optimal_length,
            instance_config.optimal_tour_length,
            rtol=0.0,
            atol=1e-9,
        ):
            raise ValueError(
                f"El recorrido óptimo de {instance_config.name} "
                f"tiene longitud {measured_optimal_length}, pero la "
                "configuración indica "
                f"{instance_config.optimal_tour_length}."
            )


def _base_result_data(
    task: ExperimentTask,
    problem: TSPProblem,
    *,
    route: np.ndarray,
    route_length: float,
    elapsed_seconds: float,
    initial_length: float,
    absolute_improvement: float,
    relative_improvement: float,
    best_step: int,
    convergence_axis: ConvergenceAxis,
    best_history: tuple[float, ...],
    generation_best_history: tuple[float, ...] = (),
    generation_mean_history: tuple[float, ...] = (),
    generation_worst_history: tuple[float, ...] = (),
    objective_evaluations: int | None = None,
    neighborhood_evaluations: int | None = None,
    accepted_local_moves: int | None = None,
    local_search_applications: int | None = None,
    local_search_candidates: int | None = None,
    local_search_absolute_improvement: float | None = None,
) -> ExperimentRunResult:
    """Construye un resultado normalizado y valida la ruta final."""

    problem.validate_route(route)

    optimal_length = float(
        task.instance.optimal_tour_length
    )
    gap = calculate_optimality_gap(
        route_length,
        optimal_length,
    )

    internal_route = tuple(
        int(city)
        for city in route
    )
    node_id_route = problem.internal_route_to_node_ids(
        route
    )

    return ExperimentRunResult(
        task_id=task.task_id,
        instance_name=task.instance.name,
        dimension=problem.dimension,
        algorithm=task.algorithm.algorithm,
        variant=task.algorithm.variant,
        display_name=task.algorithm.display_name,
        seed=int(task.seed),
        optimal_length=optimal_length,
        route_length=float(route_length),
        optimality_gap_percent=float(gap),
        elapsed_seconds=float(elapsed_seconds),
        initial_length=float(initial_length),
        absolute_improvement=max(
            0.0,
            float(absolute_improvement),
        ),
        relative_improvement_percent=max(
            0.0,
            float(relative_improvement),
        ),
        best_step=int(best_step),
        convergence_axis=convergence_axis,
        best_history=tuple(
            float(value)
            for value in best_history
        ),
        generation_best_history=tuple(
            float(value)
            for value in generation_best_history
        ),
        generation_mean_history=tuple(
            float(value)
            for value in generation_mean_history
        ),
        generation_worst_history=tuple(
            float(value)
            for value in generation_worst_history
        ),
        objective_evaluations=objective_evaluations,
        neighborhood_evaluations=neighborhood_evaluations,
        accepted_local_moves=accepted_local_moves,
        local_search_applications=local_search_applications,
        local_search_candidates=local_search_candidates,
        local_search_absolute_improvement=(
            local_search_absolute_improvement
        ),
        internal_route=internal_route,
        node_id_route=node_id_route,
    )


def _run_two_opt_task(
    task: ExperimentTask,
    problem: TSPProblem,
    two_opt_config: TwoOptConfig,
) -> ExperimentRunResult:
    """Ejecuta una tarea de búsqueda local 2-opt."""

    rng = np.random.default_rng(task.seed)

    start_time = perf_counter()
    result = solve_two_opt(
        problem=problem,
        rng=rng,
        initialization=two_opt_config.initialization,
        first_improvement=two_opt_config.first_improvement,
        max_passes=two_opt_config.max_passes,
    )
    elapsed_seconds = perf_counter() - start_time

    return _base_result_data(
        task,
        problem,
        route=result.route,
        route_length=result.length,
        elapsed_seconds=elapsed_seconds,
        initial_length=result.initial_length,
        absolute_improvement=result.absolute_improvement,
        relative_improvement=result.relative_improvement,
        best_step=result.accepted_moves,
        convergence_axis="accepted_move",
        best_history=result.convergence_history,
        neighborhood_evaluations=result.evaluated_moves,
        accepted_local_moves=result.accepted_moves,
    )


def _run_genetic_task(
    task: ExperimentTask,
    problem: TSPProblem,
    genetic_config: GeneticAlgorithmConfig,
) -> ExperimentRunResult:
    """Ejecuta una tarea del algoritmo genético."""

    result = run_genetic_algorithm(
        problem=problem,
        seed=task.seed,
        config=genetic_config,
    )

    return _base_result_data(
        task,
        problem,
        route=result.route,
        route_length=result.length,
        elapsed_seconds=result.elapsed_seconds,
        initial_length=result.initial_best_length,
        absolute_improvement=result.absolute_improvement,
        relative_improvement=result.relative_improvement,
        best_step=result.best_generation,
        convergence_axis="generation",
        best_history=result.best_history,
        generation_best_history=(
            result.generation_best_history
        ),
        generation_mean_history=(
            result.generation_mean_history
        ),
        generation_worst_history=(
            result.generation_worst_history
        ),
        objective_evaluations=result.evaluations,
    )


def _run_memetic_task(
    task: ExperimentTask,
    problem: TSPProblem,
    genetic_config: GeneticAlgorithmConfig,
    two_opt_config: TwoOptConfig,
) -> ExperimentRunResult:
    """Ejecuta una tarea del algoritmo memético."""

    memetic_config = task.algorithm.memetic_config

    if memetic_config is None:
        raise RuntimeError(
            "La tarea memética no contiene su configuración."
        )

    result = run_memetic_algorithm(
        problem=problem,
        seed=task.seed,
        genetic_config=genetic_config,
        memetic_config=memetic_config,
        two_opt_config=two_opt_config,
    )

    return _base_result_data(
        task,
        problem,
        route=result.route,
        route_length=result.length,
        elapsed_seconds=result.elapsed_seconds,
        initial_length=result.initial_best_length,
        absolute_improvement=result.absolute_improvement,
        relative_improvement=result.relative_improvement,
        best_step=result.best_generation,
        convergence_axis="generation",
        best_history=result.best_history,
        generation_best_history=(
            result.generation_best_history
        ),
        generation_mean_history=(
            result.generation_mean_history
        ),
        generation_worst_history=(
            result.generation_worst_history
        ),
        objective_evaluations=result.evaluations,
        neighborhood_evaluations=(
            result.local_search_evaluated_moves
        ),
        accepted_local_moves=(
            result.local_search_accepted_moves
        ),
        local_search_applications=(
            result.local_search_applications
        ),
        local_search_candidates=(
            result.local_search_candidates
        ),
        local_search_absolute_improvement=(
            result.local_search_absolute_improvement
        ),
    )


def run_experiment_task(
    task: ExperimentTask,
    genetic_config: GeneticAlgorithmConfig = GA_CONFIG,
    two_opt_config: TwoOptConfig = TWO_OPT_CONFIG,
) -> ExperimentRunResult:
    """
    Ejecuta una única tarea experimental.

    Esta función está definida a nivel de módulo para que pueda serializarse
    correctamente al utilizar procesos independientes en Windows.
    """

    if not isinstance(task, ExperimentTask):
        raise TypeError(
            "task debe ser una instancia de ExperimentTask."
        )

    if not isinstance(
        genetic_config,
        GeneticAlgorithmConfig,
    ):
        raise TypeError(
            "genetic_config debe ser GeneticAlgorithmConfig."
        )

    if not isinstance(two_opt_config, TwoOptConfig):
        raise TypeError(
            "two_opt_config debe ser TwoOptConfig."
        )

    genetic_config.validate()
    two_opt_config.validate()

    problem = load_tsp_problem(
        task.instance.instance_path
    )

    if task.algorithm.algorithm == "two_opt":
        return _run_two_opt_task(
            task,
            problem,
            two_opt_config,
        )

    if task.algorithm.algorithm == "genetic_algorithm":
        return _run_genetic_task(
            task,
            problem,
            genetic_config,
        )

    if task.algorithm.algorithm == "memetic_algorithm":
        return _run_memetic_task(
            task,
            problem,
            genetic_config,
            two_opt_config,
        )

    raise RuntimeError(
        f"Algoritmo no implementado: "
        f"{task.algorithm.algorithm}."
    )


def _resolve_parallel_jobs(parallel_jobs: int) -> int:
    """Convierte la configuración de paralelismo en un número de procesos."""

    if isinstance(parallel_jobs, bool) or not isinstance(
        parallel_jobs,
        (int, np.integer),
    ):
        raise TypeError(
            "parallel_jobs debe ser un número entero."
        )

    parallel_jobs = int(parallel_jobs)

    if parallel_jobs == -1:
        return max(1, os.cpu_count() or 1)

    if parallel_jobs <= 0:
        raise ValueError(
            "parallel_jobs debe ser -1 o un entero positivo."
        )

    return parallel_jobs


def _run_task_with_default_configuration(
    task: ExperimentTask,
) -> ExperimentRunResult:
    """
    Adaptador serializable para ``ProcessPoolExecutor.map``.

    Las configuraciones son constantes de módulo y, por tanto, idénticas en
    todos los procesos.
    """

    return run_experiment_task(
        task,
        genetic_config=GA_CONFIG,
        two_opt_config=TWO_OPT_CONFIG,
    )


def run_experiments(
    *,
    tasks: Sequence[ExperimentTask] | None = None,
    experiment_config: ExperimentConfig = EXPERIMENT_CONFIG,
    validate_inputs: bool = True,
) -> ExperimentBatch:
    """
    Ejecuta el diseño experimental completo.

    Parameters
    ----------
    tasks:
        Tareas explícitas. Si es ``None``, se construye el diseño completo
        definido en ``config.py``.
    experiment_config:
        Configuración general, incluida la política de paralelismo.
    validate_inputs:
        Si es ``True``, valida todos los archivos TSPLIB antes de ejecutar.

    Returns
    -------
    ExperimentBatch
        Resultados completos y configuración utilizada.

    Notes
    -----
    En Windows, cuando se utilice paralelismo, esta función debe invocarse
    desde un script protegido mediante ``if __name__ == "__main__":``.
    """

    if not isinstance(experiment_config, ExperimentConfig):
        raise TypeError(
            "experiment_config debe ser ExperimentConfig."
        )

    selected_tasks = (
        tuple(tasks)
        if tasks is not None
        else build_experiment_tasks(
            experiment_config=experiment_config
        )
    )

    if len(selected_tasks) == 0:
        raise ValueError(
            "Debe ejecutarse al menos una tarea."
        )

    if validate_inputs:
        unique_instances: dict[
            str,
            TSPInstanceConfig,
        ] = {}

        for task in selected_tasks:
            unique_instances[task.instance.name] = (
                task.instance
            )

        validate_experimental_inputs(
            tuple(unique_instances.values())
        )

    max_workers = _resolve_parallel_jobs(
        experiment_config.parallel_jobs
    )

    if max_workers == 1 or len(selected_tasks) == 1:
        results = tuple(
            _run_task_with_default_configuration(task)
            for task in selected_tasks
        )
    else:
        with ProcessPoolExecutor(
            max_workers=max_workers
        ) as executor:
            results = tuple(
                executor.map(
                    _run_task_with_default_configuration,
                    selected_tasks,
                    chunksize=1,
                )
            )

    created_at_utc = datetime.now(
        timezone.utc
    ).isoformat()

    return ExperimentBatch(
        schema_version=SCHEMA_VERSION,
        created_at_utc=created_at_utc,
        experiment_config=asdict(experiment_config),
        genetic_config=asdict(GA_CONFIG),
        two_opt_config=asdict(TWO_OPT_CONFIG),
        memetic_configs=tuple(
            asdict(config)
            for config in MEMETIC_CONFIGS
        ),
        results=results,
    )


def save_experiment_batch(
    batch: ExperimentBatch,
    path: str | Path | None = None,
) -> Path:
    """
    Guarda un lote experimental en JSON mediante escritura atómica.

    La escritura atómica evita dejar un archivo parcial si la operación se
    interrumpe.
    """

    if not isinstance(batch, ExperimentBatch):
        raise TypeError(
            "batch debe ser una instancia de ExperimentBatch."
        )

    output_path = (
        RAW_RESULTS_DIR / DEFAULT_RAW_RESULTS_FILENAME
        if path is None
        else Path(path).expanduser().resolve()
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    payload = batch.to_dict()

    temporary_path: Path | None = None

    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)

            json.dump(
                payload,
                temporary_file,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
            temporary_file.write("\n")
            temporary_file.flush()
            os.fsync(temporary_file.fileno())

        temporary_path.replace(output_path)

    except Exception:
        if (
            temporary_path is not None
            and temporary_path.exists()
        ):
            temporary_path.unlink()

        raise

    return output_path


def load_experiment_batch(
    path: str | Path | None = None,
) -> dict[str, Any]:
    """
    Carga el JSON de resultados crudos.

    La reconstrucción de dataclasses se deja para ``reporting.py``; esta
    función valida únicamente la estructura mínima y la versión del esquema.
    """

    input_path = (
        RAW_RESULTS_DIR / DEFAULT_RAW_RESULTS_FILENAME
        if path is None
        else Path(path).expanduser().resolve()
    )

    if not input_path.is_file():
        raise FileNotFoundError(
            f"No se encuentra el archivo de resultados: "
            f"{input_path}"
        )

    try:
        with input_path.open(
            mode="r",
            encoding="utf-8",
        ) as input_file:
            payload = json.load(input_file)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"El archivo no contiene JSON válido: {input_path}"
        ) from exc

    if not isinstance(payload, dict):
        raise ValueError(
            "El archivo de resultados debe contener un objeto JSON."
        )

    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            "Versión de esquema incompatible. "
            f"Esperada: {SCHEMA_VERSION}; "
            f"encontrada: {payload.get('schema_version')}."
        )

    results = payload.get("results")

    if not isinstance(results, list) or len(results) == 0:
        raise ValueError(
            "El archivo debe contener una lista no vacía de resultados."
        )

    return payload

