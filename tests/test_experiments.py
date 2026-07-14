from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import config
from config import (
    ExperimentConfig,
    GeneticAlgorithmConfig,
    MemeticAlgorithmConfig,
    TSPInstanceConfig,
    TwoOptConfig,
)
from src.experiments import (
    SCHEMA_VERSION,
    AlgorithmSpecification,
    ExperimentBatch,
    ExperimentRunResult,
    ExperimentTask,
    build_algorithm_specifications,
    build_experiment_tasks,
    load_experiment_batch,
    run_experiment_task,
    run_experiments,
    save_experiment_batch,
    validate_experimental_inputs,
)


# ---------------------------------------------------------------------------
# Fixtures y utilidades
# ---------------------------------------------------------------------------


@pytest.fixture
def temporary_tsplib_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[TSPInstanceConfig, Path, Path]:
    """
    Crea una instancia TSPLIB euclídea de cuatro ciudades y su tour óptimo.

    Las ciudades forman un cuadrado unitario. TSPLIB utiliza redondeo entero
    para EDGE_WEIGHT_TYPE=EUC_2D, por lo que tanto los lados como las
    diagonales tienen coste 1 en esta pequeña instancia. Cualquier circuito
    Hamiltoniano tiene, por tanto, longitud 4.
    """

    instances_dir = tmp_path / "instances"
    optimal_tours_dir = tmp_path / "optimal_tours"

    instances_dir.mkdir()
    optimal_tours_dir.mkdir()

    monkeypatch.setattr(
        config,
        "INSTANCES_DIR",
        instances_dir,
    )
    monkeypatch.setattr(
        config,
        "OPTIMAL_TOURS_DIR",
        optimal_tours_dir,
    )

    instance_path = instances_dir / "square4.tsp"
    optimal_tour_path = optimal_tours_dir / "square4.opt.tour"

    instance_path.write_text(
        "\n".join(
            [
                "NAME: square4",
                "TYPE: TSP",
                "COMMENT: Temporary test instance",
                "DIMENSION: 4",
                "EDGE_WEIGHT_TYPE: EUC_2D",
                "NODE_COORD_SECTION:",
                "1 0 0",
                "2 1 0",
                "3 1 1",
                "4 0 1",
                "EOF",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    optimal_tour_path.write_text(
        "\n".join(
            [
                "NAME: square4.opt.tour",
                "TYPE: TOUR",
                "COMMENT: Optimal tour for square4",
                "DIMENSION: 4",
                "TOUR_SECTION:",
                "1",
                "2",
                "3",
                "4",
                "-1",
                "EOF",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    instance_config = TSPInstanceConfig(
        name="square4",
        filename="square4.tsp",
        optimal_tour_length=4,
    )

    return instance_config, instance_path, optimal_tour_path


@pytest.fixture
def small_experiment_config() -> ExperimentConfig:
    """Configuración secuencial y reducida para tests."""

    return ExperimentConfig(
        repetitions=2,
        base_seed=100,
        parallel_jobs=1,
    )


@pytest.fixture
def small_ga_config() -> GeneticAlgorithmConfig:
    """Configuración genética reducida para ejecución rápida."""

    return GeneticAlgorithmConfig(
        population_size=8,
        generations=4,
        tournament_size=3,
        crossover_probability=0.90,
        mutation_probability=0.20,
        elitism_size=2,
        crossover_operator="ordered",
        mutation_operator="swap",
    )


@pytest.fixture
def small_two_opt_config() -> TwoOptConfig:
    """Configuración 2-opt reducida."""

    return TwoOptConfig(
        initialization="random",
        first_improvement=True,
        max_passes=3,
    )


def build_valid_run_result(
    *,
    task_id: str = "square4__two_opt__seed_100",
    seed: int = 100,
) -> ExperimentRunResult:
    """Construye un resultado experimental válido."""

    return ExperimentRunResult(
        task_id=task_id,
        instance_name="square4",
        dimension=4,
        algorithm="two_opt",
        variant="two_opt",
        display_name="2-opt",
        seed=seed,
        optimal_length=4.0,
        route_length=4.0,
        optimality_gap_percent=0.0,
        elapsed_seconds=0.01,
        initial_length=6.0,
        absolute_improvement=2.0,
        relative_improvement_percent=100.0 / 3.0,
        best_step=1,
        convergence_axis="accepted_move",
        best_history=(6.0, 4.0),
        generation_best_history=(),
        generation_mean_history=(),
        generation_worst_history=(),
        objective_evaluations=None,
        neighborhood_evaluations=3,
        accepted_local_moves=1,
        local_search_applications=None,
        local_search_candidates=None,
        local_search_absolute_improvement=None,
        internal_route=(0, 1, 2, 3),
        node_id_route=(1, 2, 3, 4),
    )


def build_valid_batch(
    result: ExperimentRunResult | None = None,
) -> ExperimentBatch:
    """Construye un lote experimental válido."""

    selected_result = (
        result
        if result is not None
        else build_valid_run_result()
    )

    return ExperimentBatch(
        schema_version=SCHEMA_VERSION,
        created_at_utc="2026-07-14T08:00:00+00:00",
        experiment_config={
            "repetitions": 1,
            "base_seed": 100,
            "parallel_jobs": 1,
        },
        genetic_config={
            "population_size": 8,
            "generations": 4,
        },
        two_opt_config={
            "initialization": "random",
            "first_improvement": True,
            "max_passes": 3,
        },
        memetic_configs=(
            {
                "local_search_probability": 0.25,
                "local_search_max_passes": 3,
            },
        ),
        results=(selected_result,),
    )


# ---------------------------------------------------------------------------
# AlgorithmSpecification
# ---------------------------------------------------------------------------


def test_algorithm_specification_accepts_two_opt() -> None:
    specification = AlgorithmSpecification(
        algorithm="two_opt",
        variant="two_opt",
        display_name="2-opt",
    )

    assert specification.algorithm == "two_opt"
    assert specification.memetic_config is None


def test_algorithm_specification_accepts_genetic_algorithm() -> None:
    specification = AlgorithmSpecification(
        algorithm="genetic_algorithm",
        variant="genetic_algorithm",
        display_name="Algoritmo genético",
    )

    assert specification.algorithm == "genetic_algorithm"


def test_algorithm_specification_accepts_memetic_algorithm() -> None:
    memetic_config = MemeticAlgorithmConfig(
        local_search_probability=0.25,
        local_search_max_passes=3,
    )

    specification = AlgorithmSpecification(
        algorithm="memetic_algorithm",
        variant="memetic_p25",
        display_name="Algoritmo memético",
        memetic_config=memetic_config,
    )

    assert specification.memetic_config is memetic_config


def test_algorithm_specification_rejects_unknown_algorithm() -> None:
    with pytest.raises(ValueError, match="Algoritmo no válido"):
        AlgorithmSpecification(
            algorithm="unknown",  # type: ignore[arg-type]
            variant="unknown",
            display_name="Unknown",
        )


@pytest.mark.parametrize(
    ("field", "expected_message"),
    [
        ("variant", "variant"),
        ("display_name", "display_name"),
    ],
)
def test_algorithm_specification_rejects_empty_names(
    field: str,
    expected_message: str,
) -> None:
    arguments = {
        "algorithm": "two_opt",
        "variant": "two_opt",
        "display_name": "2-opt",
    }
    arguments[field] = "   "

    with pytest.raises(ValueError, match=expected_message):
        AlgorithmSpecification(**arguments)  # type: ignore[arg-type]


def test_memetic_specification_requires_memetic_config() -> None:
    with pytest.raises(
        ValueError,
        match="deben incluir",
    ):
        AlgorithmSpecification(
            algorithm="memetic_algorithm",
            variant="memetic",
            display_name="Memético",
        )


def test_non_memetic_specification_rejects_memetic_config() -> None:
    memetic_config = MemeticAlgorithmConfig(
        local_search_probability=0.25,
        local_search_max_passes=3,
    )

    with pytest.raises(
        ValueError,
        match="sólo puede utilizarse",
    ):
        AlgorithmSpecification(
            algorithm="two_opt",
            variant="two_opt",
            display_name="2-opt",
            memetic_config=memetic_config,
        )


# ---------------------------------------------------------------------------
# Construcción de especificaciones y tareas
# ---------------------------------------------------------------------------


def test_build_algorithm_specifications_contains_expected_variants() -> None:
    memetic_configs = (
        MemeticAlgorithmConfig(
            local_search_probability=0.10,
            local_search_max_passes=3,
        ),
        MemeticAlgorithmConfig(
            local_search_probability=0.50,
            local_search_max_passes=3,
        ),
    )

    specifications = build_algorithm_specifications(
        memetic_configs
    )

    assert [item.variant for item in specifications] == [
        "two_opt",
        "genetic_algorithm",
        "memetic_p10",
        "memetic_p50",
    ]

    assert specifications[0].algorithm == "two_opt"
    assert specifications[1].algorithm == "genetic_algorithm"
    assert specifications[2].algorithm == "memetic_algorithm"
    assert specifications[3].algorithm == "memetic_algorithm"


def test_build_algorithm_specifications_rejects_duplicate_probabilities() -> None:
    memetic_configs = (
        MemeticAlgorithmConfig(
            local_search_probability=0.25,
            local_search_max_passes=3,
        ),
        MemeticAlgorithmConfig(
            local_search_probability=0.25,
            local_search_max_passes=5,
        ),
    )

    with pytest.raises(
        ValueError,
        match="probabilidades meméticas deben ser únicas",
    ):
        build_algorithm_specifications(memetic_configs)


def test_build_algorithm_specifications_requires_memetic_configs() -> None:
    with pytest.raises(
        TypeError,
        match="MemeticAlgorithmConfig",
    ):
        build_algorithm_specifications(
            [None],  # type: ignore[list-item]
        )


def test_experiment_task_builds_stable_identifier(
    temporary_tsplib_environment: tuple[
        TSPInstanceConfig,
        Path,
        Path,
    ],
) -> None:
    instance, _, _ = temporary_tsplib_environment

    specification = AlgorithmSpecification(
        algorithm="two_opt",
        variant="two_opt",
        display_name="2-opt",
    )

    task = ExperimentTask(
        instance=instance,
        algorithm=specification,
        seed=123,
    )

    assert task.task_id == "square4__two_opt__seed_123"


@pytest.mark.parametrize("seed", [-1, -100])
def test_experiment_task_rejects_negative_seed(
    temporary_tsplib_environment: tuple[
        TSPInstanceConfig,
        Path,
        Path,
    ],
    seed: int,
) -> None:
    instance, _, _ = temporary_tsplib_environment

    specification = AlgorithmSpecification(
        algorithm="two_opt",
        variant="two_opt",
        display_name="2-opt",
    )

    with pytest.raises(ValueError, match="seed"):
        ExperimentTask(
            instance=instance,
            algorithm=specification,
            seed=seed,
        )


@pytest.mark.parametrize("seed", [1.5, True, "100"])
def test_experiment_task_requires_integer_seed(
    temporary_tsplib_environment: tuple[
        TSPInstanceConfig,
        Path,
        Path,
    ],
    seed: object,
) -> None:
    instance, _, _ = temporary_tsplib_environment

    specification = AlgorithmSpecification(
        algorithm="two_opt",
        variant="two_opt",
        display_name="2-opt",
    )

    with pytest.raises(TypeError, match="seed"):
        ExperimentTask(
            instance=instance,
            algorithm=specification,
            seed=seed,  # type: ignore[arg-type]
        )


def test_build_experiment_tasks_creates_factorial_design(
    temporary_tsplib_environment: tuple[
        TSPInstanceConfig,
        Path,
        Path,
    ],
    small_experiment_config: ExperimentConfig,
) -> None:
    instance, _, _ = temporary_tsplib_environment

    specifications = (
        AlgorithmSpecification(
            algorithm="two_opt",
            variant="two_opt",
            display_name="2-opt",
        ),
        AlgorithmSpecification(
            algorithm="genetic_algorithm",
            variant="genetic_algorithm",
            display_name="GA",
        ),
    )

    tasks = build_experiment_tasks(
        instances=(instance,),
        experiment_config=small_experiment_config,
        algorithm_specifications=specifications,
    )

    assert len(tasks) == 4
    assert {task.seed for task in tasks} == {100, 101}
    assert {task.algorithm.variant for task in tasks} == {
        "two_opt",
        "genetic_algorithm",
    }
    assert len({task.task_id for task in tasks}) == 4


def test_build_experiment_tasks_rejects_empty_instances(
    small_experiment_config: ExperimentConfig,
) -> None:
    with pytest.raises(
        ValueError,
        match="al menos una instancia",
    ):
        build_experiment_tasks(
            instances=(),
            experiment_config=small_experiment_config,
        )


def test_build_experiment_tasks_rejects_empty_algorithms(
    temporary_tsplib_environment: tuple[
        TSPInstanceConfig,
        Path,
        Path,
    ],
    small_experiment_config: ExperimentConfig,
) -> None:
    instance, _, _ = temporary_tsplib_environment

    with pytest.raises(
        ValueError,
        match="al menos un algoritmo",
    ):
        build_experiment_tasks(
            instances=(instance,),
            experiment_config=small_experiment_config,
            algorithm_specifications=(),
        )


# ---------------------------------------------------------------------------
# Validación de entradas TSPLIB
# ---------------------------------------------------------------------------


def test_validate_experimental_inputs_accepts_valid_files(
    temporary_tsplib_environment: tuple[
        TSPInstanceConfig,
        Path,
        Path,
    ],
) -> None:
    instance, _, _ = temporary_tsplib_environment

    validate_experimental_inputs((instance,))


def test_validate_experimental_inputs_detects_wrong_optimum(
    temporary_tsplib_environment: tuple[
        TSPInstanceConfig,
        Path,
        Path,
    ],
) -> None:
    instance, _, _ = temporary_tsplib_environment

    invalid_instance = replace(
        instance,
        optimal_tour_length=5,
    )

    with pytest.raises(
        ValueError,
        match="configuración indica",
    ):
        validate_experimental_inputs((invalid_instance,))


def test_validate_experimental_inputs_detects_missing_instance(
    temporary_tsplib_environment: tuple[
        TSPInstanceConfig,
        Path,
        Path,
    ],
) -> None:
    instance, instance_path, _ = temporary_tsplib_environment
    instance_path.unlink()

    with pytest.raises(FileNotFoundError):
        validate_experimental_inputs((instance,))


def test_validate_experimental_inputs_detects_missing_optimal_tour(
    temporary_tsplib_environment: tuple[
        TSPInstanceConfig,
        Path,
        Path,
    ],
) -> None:
    instance, _, optimal_tour_path = temporary_tsplib_environment
    optimal_tour_path.unlink()

    with pytest.raises(FileNotFoundError):
        validate_experimental_inputs((instance,))


# ---------------------------------------------------------------------------
# ExperimentRunResult y ExperimentBatch
# ---------------------------------------------------------------------------


def test_experiment_run_result_accepts_valid_data() -> None:
    result = build_valid_run_result()

    assert result.route_length == pytest.approx(4.0)
    assert result.optimality_gap_percent == pytest.approx(0.0)
    assert result.internal_route == (0, 1, 2, 3)
    assert result.node_id_route == (1, 2, 3, 4)


def test_experiment_run_result_to_dict_is_serializable() -> None:
    result = build_valid_run_result()

    payload = result.to_dict()
    serialized = json.dumps(payload)

    assert isinstance(payload, dict)
    assert isinstance(serialized, str)
    assert payload["task_id"] == result.task_id


def test_experiment_run_result_rejects_worsening_history() -> None:
    result = build_valid_run_result()

    with pytest.raises(ValueError, match="no puede empeorar"):
        replace(
            result,
            route_length=6.0,
            best_history=(4.0, 6.0),
        )


def test_experiment_run_result_requires_final_history_value() -> None:
    result = build_valid_run_result()

    with pytest.raises(
        ValueError,
        match="último valor",
    ):
        replace(
            result,
            route_length=4.0,
            best_history=(6.0, 5.0),
        )


def test_experiment_run_result_rejects_wrong_route_dimension() -> None:
    result = build_valid_run_result()

    with pytest.raises(
        ValueError,
        match="internal_route",
    ):
        replace(
            result,
            internal_route=(0, 1, 2),
        )


def test_experiment_batch_accepts_valid_data() -> None:
    batch = build_valid_batch()

    assert batch.schema_version == SCHEMA_VERSION
    assert len(batch.results) == 1


def test_experiment_batch_rejects_wrong_schema() -> None:
    batch = build_valid_batch()

    with pytest.raises(ValueError, match="schema_version"):
        replace(
            batch,
            schema_version="0.0",
        )


def test_experiment_batch_rejects_empty_results() -> None:
    batch = build_valid_batch()

    with pytest.raises(
        ValueError,
        match="al menos un resultado",
    ):
        replace(
            batch,
            results=(),
        )


def test_experiment_batch_rejects_duplicate_task_ids() -> None:
    result = build_valid_run_result()

    with pytest.raises(
        ValueError,
        match="duplicados",
    ):
        ExperimentBatch(
            schema_version=SCHEMA_VERSION,
            created_at_utc="2026-07-14T08:00:00+00:00",
            experiment_config={},
            genetic_config={},
            two_opt_config={},
            memetic_configs=(),
            results=(result, result),
        )


def test_experiment_batch_to_dict_has_expected_structure() -> None:
    batch = build_valid_batch()

    payload = batch.to_dict()

    assert payload["schema_version"] == SCHEMA_VERSION
    assert "configuration" in payload
    assert "experiment" in payload["configuration"]
    assert "genetic_algorithm" in payload["configuration"]
    assert "two_opt" in payload["configuration"]
    assert "memetic_algorithms" in payload["configuration"]
    assert len(payload["results"]) == 1


# ---------------------------------------------------------------------------
# Ejecución de tareas individuales
# ---------------------------------------------------------------------------


def test_run_two_opt_task_returns_normalized_result(
    temporary_tsplib_environment: tuple[
        TSPInstanceConfig,
        Path,
        Path,
    ],
    small_ga_config: GeneticAlgorithmConfig,
    small_two_opt_config: TwoOptConfig,
) -> None:
    instance, _, _ = temporary_tsplib_environment

    task = ExperimentTask(
        instance=instance,
        algorithm=AlgorithmSpecification(
            algorithm="two_opt",
            variant="two_opt",
            display_name="2-opt",
        ),
        seed=123,
    )

    result = run_experiment_task(
        task,
        genetic_config=small_ga_config,
        two_opt_config=small_two_opt_config,
    )

    assert result.algorithm == "two_opt"
    assert result.route_length >= result.optimal_length
    assert result.optimality_gap_percent >= 0.0
    assert result.convergence_axis == "accepted_move"
    assert result.objective_evaluations is None
    assert result.neighborhood_evaluations is not None
    assert result.accepted_local_moves is not None
    assert len(result.internal_route) == 4
    assert len(result.node_id_route) == 4


def test_run_genetic_task_returns_normalized_result(
    temporary_tsplib_environment: tuple[
        TSPInstanceConfig,
        Path,
        Path,
    ],
    small_ga_config: GeneticAlgorithmConfig,
    small_two_opt_config: TwoOptConfig,
) -> None:
    instance, _, _ = temporary_tsplib_environment

    task = ExperimentTask(
        instance=instance,
        algorithm=AlgorithmSpecification(
            algorithm="genetic_algorithm",
            variant="genetic_algorithm",
            display_name="Algoritmo genético",
        ),
        seed=123,
    )

    result = run_experiment_task(
        task,
        genetic_config=small_ga_config,
        two_opt_config=small_two_opt_config,
    )

    assert result.algorithm == "genetic_algorithm"
    assert result.convergence_axis == "generation"
    assert result.objective_evaluations == (
        small_ga_config.population_size
        * (small_ga_config.generations + 1)
    )
    assert result.neighborhood_evaluations is None
    assert result.local_search_applications is None
    assert len(result.best_history) == (
        small_ga_config.generations + 1
    )


def test_run_memetic_task_returns_normalized_result(
    temporary_tsplib_environment: tuple[
        TSPInstanceConfig,
        Path,
        Path,
    ],
    small_ga_config: GeneticAlgorithmConfig,
    small_two_opt_config: TwoOptConfig,
) -> None:
    instance, _, _ = temporary_tsplib_environment

    memetic_config = MemeticAlgorithmConfig(
        local_search_probability=1.0,
        local_search_max_passes=2,
    )

    task = ExperimentTask(
        instance=instance,
        algorithm=AlgorithmSpecification(
            algorithm="memetic_algorithm",
            variant="memetic_p100",
            display_name="Algoritmo memético",
            memetic_config=memetic_config,
        ),
        seed=123,
    )

    result = run_experiment_task(
        task,
        genetic_config=small_ga_config,
        two_opt_config=small_two_opt_config,
    )

    expected_candidates = (
        small_ga_config.generations
        * (
            small_ga_config.population_size
            - small_ga_config.elitism_size
        )
    )

    assert result.algorithm == "memetic_algorithm"
    assert result.convergence_axis == "generation"
    assert result.objective_evaluations is not None
    assert result.neighborhood_evaluations is not None
    assert result.local_search_candidates == expected_candidates
    assert result.local_search_applications == expected_candidates
    assert result.local_search_absolute_improvement is not None


def test_run_experiment_task_is_reproducible(
    temporary_tsplib_environment: tuple[
        TSPInstanceConfig,
        Path,
        Path,
    ],
    small_ga_config: GeneticAlgorithmConfig,
    small_two_opt_config: TwoOptConfig,
) -> None:
    instance, _, _ = temporary_tsplib_environment

    task = ExperimentTask(
        instance=instance,
        algorithm=AlgorithmSpecification(
            algorithm="genetic_algorithm",
            variant="genetic_algorithm",
            display_name="GA",
        ),
        seed=123,
    )

    result_a = run_experiment_task(
        task,
        genetic_config=small_ga_config,
        two_opt_config=small_two_opt_config,
    )
    result_b = run_experiment_task(
        task,
        genetic_config=small_ga_config,
        two_opt_config=small_two_opt_config,
    )

    assert result_a.route_length == pytest.approx(
        result_b.route_length
    )
    assert result_a.best_history == pytest.approx(
        result_b.best_history
    )
    assert result_a.internal_route == result_b.internal_route
    assert result_a.node_id_route == result_b.node_id_route


# ---------------------------------------------------------------------------
# Ejecución secuencial del lote
# ---------------------------------------------------------------------------


def test_run_experiments_executes_sequential_batch(
    temporary_tsplib_environment: tuple[
        TSPInstanceConfig,
        Path,
        Path,
    ],
) -> None:
    instance, _, _ = temporary_tsplib_environment

    task = ExperimentTask(
        instance=instance,
        algorithm=AlgorithmSpecification(
            algorithm="two_opt",
            variant="two_opt",
            display_name="2-opt",
        ),
        seed=123,
    )

    experiment_config = ExperimentConfig(
        repetitions=1,
        base_seed=123,
        parallel_jobs=1,
    )

    batch = run_experiments(
        tasks=(task,),
        experiment_config=experiment_config,
        validate_inputs=True,
    )

    assert isinstance(batch, ExperimentBatch)
    assert len(batch.results) == 1
    assert batch.results[0].task_id == task.task_id
    assert batch.schema_version == SCHEMA_VERSION


def test_run_experiments_can_skip_input_validation(
    temporary_tsplib_environment: tuple[
        TSPInstanceConfig,
        Path,
        Path,
    ],
) -> None:
    instance, _, optimal_tour_path = temporary_tsplib_environment

    task = ExperimentTask(
        instance=instance,
        algorithm=AlgorithmSpecification(
            algorithm="two_opt",
            variant="two_opt",
            display_name="2-opt",
        ),
        seed=123,
    )

    optimal_tour_path.unlink()

    experiment_config = ExperimentConfig(
        repetitions=1,
        base_seed=123,
        parallel_jobs=1,
    )

    batch = run_experiments(
        tasks=(task,),
        experiment_config=experiment_config,
        validate_inputs=False,
    )

    assert len(batch.results) == 1


def test_run_experiments_rejects_empty_tasks() -> None:
    experiment_config = ExperimentConfig(
        repetitions=1,
        base_seed=123,
        parallel_jobs=1,
    )

    with pytest.raises(
        ValueError,
        match="al menos una tarea",
    ):
        run_experiments(
            tasks=(),
            experiment_config=experiment_config,
        )


@pytest.mark.parametrize("parallel_jobs", [0, -2])
def test_run_experiments_rejects_invalid_parallel_jobs(
    temporary_tsplib_environment: tuple[
        TSPInstanceConfig,
        Path,
        Path,
    ],
    parallel_jobs: int,
) -> None:
    instance, _, _ = temporary_tsplib_environment

    task = ExperimentTask(
        instance=instance,
        algorithm=AlgorithmSpecification(
            algorithm="two_opt",
            variant="two_opt",
            display_name="2-opt",
        ),
        seed=123,
    )

    experiment_config = ExperimentConfig(
        repetitions=1,
        base_seed=123,
        parallel_jobs=parallel_jobs,
    )

    with pytest.raises(ValueError, match="parallel_jobs"):
        run_experiments(
            tasks=(task,),
            experiment_config=experiment_config,
        )


# ---------------------------------------------------------------------------
# Persistencia JSON
# ---------------------------------------------------------------------------


def test_save_experiment_batch_creates_json_file(
    tmp_path: Path,
) -> None:
    batch = build_valid_batch()
    output_path = tmp_path / "results" / "batch.json"

    saved_path = save_experiment_batch(
        batch,
        output_path,
    )

    assert saved_path == output_path.resolve()
    assert saved_path.is_file()

    payload = json.loads(
        saved_path.read_text(encoding="utf-8")
    )

    assert payload["schema_version"] == SCHEMA_VERSION
    assert len(payload["results"]) == 1


def test_save_experiment_batch_overwrites_atomically(
    tmp_path: Path,
) -> None:
    first_batch = build_valid_batch()

    second_result = build_valid_run_result(
        task_id="square4__two_opt__seed_101",
        seed=101,
    )
    second_batch = build_valid_batch(second_result)

    output_path = tmp_path / "batch.json"

    save_experiment_batch(first_batch, output_path)
    save_experiment_batch(second_batch, output_path)

    payload = json.loads(
        output_path.read_text(encoding="utf-8")
    )

    assert payload["results"][0]["seed"] == 101
    assert (
        payload["results"][0]["task_id"]
        == "square4__two_opt__seed_101"
    )


def test_save_experiment_batch_requires_batch_instance(
    tmp_path: Path,
) -> None:
    with pytest.raises(TypeError, match="ExperimentBatch"):
        save_experiment_batch(
            None,  # type: ignore[arg-type]
            tmp_path / "batch.json",
        )


def test_load_experiment_batch_reads_saved_file(
    tmp_path: Path,
) -> None:
    batch = build_valid_batch()
    output_path = tmp_path / "batch.json"

    save_experiment_batch(batch, output_path)
    payload = load_experiment_batch(output_path)

    assert payload["schema_version"] == SCHEMA_VERSION
    assert len(payload["results"]) == 1
    assert (
        payload["results"][0]["task_id"]
        == batch.results[0].task_id
    )


def test_load_experiment_batch_rejects_missing_file(
    tmp_path: Path,
) -> None:
    with pytest.raises(FileNotFoundError):
        load_experiment_batch(
            tmp_path / "missing.json"
        )


def test_load_experiment_batch_rejects_invalid_json(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "invalid.json"
    input_path.write_text(
        "{invalid json",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="JSON válido",
    ):
        load_experiment_batch(input_path)


def test_load_experiment_batch_rejects_wrong_schema(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "wrong_schema.json"
    input_path.write_text(
        json.dumps(
            {
                "schema_version": "0.0",
                "results": [{"task_id": "test"}],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="Versión de esquema incompatible",
    ):
        load_experiment_batch(input_path)


@pytest.mark.parametrize(
    "results",
    [
        None,
        {},
        [],
    ],
)
def test_load_experiment_batch_requires_non_empty_results(
    tmp_path: Path,
    results: object,
) -> None:
    input_path = tmp_path / "empty_results.json"
    input_path.write_text(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "results": results,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="lista no vacía",
    ):
        load_experiment_batch(input_path)

