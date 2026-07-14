from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from typing import Sequence

from config import (
    EXPERIMENT_CONFIG,
    RAW_RESULTS_DIR,
    TSP_INSTANCES,
    ExperimentConfig,
    TSPInstanceConfig,
)
from src.experiments import (
    DEFAULT_RAW_RESULTS_FILENAME,
    AlgorithmSpecification,
    ExperimentTask,
    build_algorithm_specifications,
    build_experiment_tasks,
    run_experiments,
    save_experiment_batch,
)


def _build_parser() -> argparse.ArgumentParser:
    """Construye el analizador de argumentos de línea de comandos."""

    available_instances = ", ".join(
        instance.name
        for instance in TSP_INSTANCES
    )
    available_variants = ", ".join(
        specification.variant
        for specification in build_algorithm_specifications()
    )

    parser = argparse.ArgumentParser(
        description=(
            "Ejecuta el diseño experimental del TSP y guarda los "
            "resultados crudos en formato JSON."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--instances",
        nargs="+",
        metavar="INSTANCE",
        help=(
            "Instancias que se ejecutarán. Valores disponibles: "
            f"{available_instances}. Si se omite, se ejecutan todas."
        ),
    )

    parser.add_argument(
        "--variants",
        nargs="+",
        metavar="VARIANT",
        help=(
            "Variantes algorítmicas que se ejecutarán. "
            f"Valores disponibles: {available_variants}. "
            "Si se omite, se ejecutan todas."
        ),
    )

    parser.add_argument(
        "--repetitions",
        type=int,
        default=EXPERIMENT_CONFIG.repetitions,
        help="Número de ejecuciones independientes por combinación.",
    )

    parser.add_argument(
        "--base-seed",
        type=int,
        default=EXPERIMENT_CONFIG.base_seed,
        help="Primera semilla del experimento.",
    )

    parser.add_argument(
        "--parallel-jobs",
        type=int,
        default=EXPERIMENT_CONFIG.parallel_jobs,
        help=(
            "Número de procesos paralelos. Utiliza -1 para emplear "
            "todos los núcleos disponibles."
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=RAW_RESULTS_DIR / DEFAULT_RAW_RESULTS_FILENAME,
        help="Archivo JSON en el que se guardarán los resultados.",
    )

    parser.add_argument(
        "--skip-validation",
        action="store_true",
        help=(
            "Omite la validación previa de las instancias y los tours "
            "óptimos. No se recomienda para la ejecución definitiva."
        ),
    )

    parser.add_argument(
        "--yes",
        action="store_true",
        help="Inicia la ejecución sin solicitar confirmación.",
    )

    return parser


def _validate_cli_arguments(
    arguments: argparse.Namespace,
    parser: argparse.ArgumentParser,
) -> None:
    """Valida los argumentos que no cubre directamente argparse."""

    if arguments.repetitions <= 0:
        parser.error("--repetitions debe ser positivo.")

    if arguments.base_seed < 0:
        parser.error("--base-seed no puede ser negativo.")

    if (
        arguments.parallel_jobs != -1
        and arguments.parallel_jobs <= 0
    ):
        parser.error(
            "--parallel-jobs debe ser -1 o un entero positivo."
        )


def _select_instances(
    requested_names: Sequence[str] | None,
    parser: argparse.ArgumentParser,
) -> tuple[TSPInstanceConfig, ...]:
    """Selecciona y valida las instancias solicitadas."""

    if requested_names is None:
        return tuple(TSP_INSTANCES)

    instance_by_name = {
        instance.name: instance
        for instance in TSP_INSTANCES
    }

    duplicated_names = sorted(
        {
            name
            for name in requested_names
            if requested_names.count(name) > 1
        }
    )

    if duplicated_names:
        parser.error(
            "Se han indicado instancias duplicadas: "
            f"{duplicated_names}."
        )

    unknown_names = sorted(
        set(requested_names) - set(instance_by_name)
    )

    if unknown_names:
        parser.error(
            "Instancias desconocidas: "
            f"{unknown_names}. "
            "Valores permitidos: "
            f"{sorted(instance_by_name)}."
        )

    return tuple(
        instance_by_name[name]
        for name in requested_names
    )


def _select_algorithm_specifications(
    requested_variants: Sequence[str] | None,
    parser: argparse.ArgumentParser,
) -> tuple[AlgorithmSpecification, ...]:
    """Selecciona y valida las variantes algorítmicas solicitadas."""

    all_specifications = build_algorithm_specifications()

    if requested_variants is None:
        return all_specifications

    specification_by_variant = {
        specification.variant: specification
        for specification in all_specifications
    }

    duplicated_variants = sorted(
        {
            variant
            for variant in requested_variants
            if requested_variants.count(variant) > 1
        }
    )

    if duplicated_variants:
        parser.error(
            "Se han indicado variantes duplicadas: "
            f"{duplicated_variants}."
        )

    unknown_variants = sorted(
        set(requested_variants)
        - set(specification_by_variant)
    )

    if unknown_variants:
        parser.error(
            "Variantes desconocidas: "
            f"{unknown_variants}. "
            "Valores permitidos: "
            f"{sorted(specification_by_variant)}."
        )

    return tuple(
        specification_by_variant[variant]
        for variant in requested_variants
    )


def _build_experiment_config(
    arguments: argparse.Namespace,
) -> ExperimentConfig:
    """Construye la configuración general solicitada por el usuario."""

    return replace(
        EXPERIMENT_CONFIG,
        repetitions=arguments.repetitions,
        base_seed=arguments.base_seed,
        parallel_jobs=arguments.parallel_jobs,
    )


def _print_experiment_plan(
    *,
    tasks: Sequence[ExperimentTask],
    instances: Sequence[TSPInstanceConfig],
    specifications: Sequence[AlgorithmSpecification],
    experiment_config: ExperimentConfig,
    output_path: Path,
    validate_inputs: bool,
) -> None:
    """Muestra un resumen legible del experimento antes de iniciarlo."""

    print()
    print("=" * 72)
    print("DISEÑO EXPERIMENTAL")
    print("=" * 72)

    print(
        "Instancias: "
        + ", ".join(
            instance.name
            for instance in instances
        )
    )
    print(
        "Variantes: "
        + ", ".join(
            specification.variant
            for specification in specifications
        )
    )
    print(
        f"Repeticiones por combinación: "
        f"{experiment_config.repetitions}"
    )
    print(
        f"Semillas: "
        f"{experiment_config.base_seed}–"
        f"{experiment_config.base_seed + experiment_config.repetitions - 1}"
    )

    parallel_description = (
        "todos los núcleos disponibles"
        if experiment_config.parallel_jobs == -1
        else str(experiment_config.parallel_jobs)
    )

    print(f"Procesos paralelos: {parallel_description}")
    print(
        "Validación previa de TSPLIB: "
        f"{'sí' if validate_inputs else 'no'}"
    )
    print(f"Número total de ejecuciones: {len(tasks)}")
    print(f"Archivo de salida: {output_path}")
    print("=" * 72)
    print()


def _request_confirmation() -> bool:
    """Solicita confirmación explícita antes de iniciar el experimento."""

    try:
        response = input(
            "¿Iniciar el experimento? [s/N]: "
        )
    except EOFError:
        return False

    normalized = response.strip().lower()

    return normalized in {
        "s",
        "si",
        "sí",
        "y",
        "yes",
    }


def _format_elapsed_time(seconds: float) -> str:
    """Formatea una duración en una representación legible."""

    if seconds < 60.0:
        return f"{seconds:.2f} segundos"

    total_seconds = int(round(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, remaining_seconds = divmod(remainder, 60)

    components: list[str] = []

    if hours:
        components.append(
            f"{hours} hora"
            if hours == 1
            else f"{hours} horas"
        )

    if minutes:
        components.append(
            f"{minutes} minuto"
            if minutes == 1
            else f"{minutes} minutos"
        )

    if remaining_seconds or not components:
        components.append(
            f"{remaining_seconds} segundo"
            if remaining_seconds == 1
            else f"{remaining_seconds} segundos"
        )

    return ", ".join(components)


def main(
    argv: Sequence[str] | None = None,
) -> int:
    """
    Ejecuta el flujo completo del experimento.

    Returns
    -------
    int
        Código de salida del proceso:

        - 0: ejecución completada;
        - 1: error durante la ejecución;
        - 130: cancelación mediante teclado.
    """

    parser = _build_parser()
    arguments = parser.parse_args(argv)

    _validate_cli_arguments(
        arguments,
        parser,
    )

    instances = _select_instances(
        arguments.instances,
        parser,
    )
    specifications = _select_algorithm_specifications(
        arguments.variants,
        parser,
    )
    experiment_config = _build_experiment_config(
        arguments
    )

    tasks = build_experiment_tasks(
        instances=instances,
        experiment_config=experiment_config,
        algorithm_specifications=specifications,
    )

    output_path = (
        arguments.output
        .expanduser()
        .resolve()
    )
    validate_inputs = not arguments.skip_validation

    _print_experiment_plan(
        tasks=tasks,
        instances=instances,
        specifications=specifications,
        experiment_config=experiment_config,
        output_path=output_path,
        validate_inputs=validate_inputs,
    )

    if not arguments.yes and not _request_confirmation():
        print("Ejecución cancelada.")
        return 0

    print("Ejecutando experimentos...")

    start_time = perf_counter()

    try:
        batch = run_experiments(
            tasks=tasks,
            experiment_config=experiment_config,
            validate_inputs=validate_inputs,
        )

        saved_path = save_experiment_batch(
            batch,
            output_path,
        )

    except KeyboardInterrupt:
        print(
            "\nEjecución interrumpida por el usuario.",
            file=sys.stderr,
        )
        return 130

    except Exception as exc:
        print(
            "\nNo se ha podido completar el experimento.",
            file=sys.stderr,
        )
        print(
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 1

    elapsed_seconds = perf_counter() - start_time

    print()
    print("=" * 72)
    print("EXPERIMENTO COMPLETADO")
    print("=" * 72)
    print(f"Ejecuciones completadas: {len(batch.results)}")
    print(
        "Tiempo total: "
        f"{_format_elapsed_time(elapsed_seconds)}"
    )
    print(f"Resultados guardados en: {saved_path}")
    print("=" * 72)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

