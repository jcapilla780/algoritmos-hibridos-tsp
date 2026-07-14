from __future__ import annotations

import argparse
import sys
from pathlib import Path
from time import perf_counter
from typing import Sequence

from config import (
    RAW_RESULTS_DIR,
    REPORTING_CONFIG,
    ReportingConfig,
)
from src.experiments import (
    DEFAULT_RAW_RESULTS_FILENAME,
)
from src.statistics import (
    STATISTICAL_CONFIG,
    StatisticalAnalysisConfig,
    StatisticalArtifacts,
    generate_statistical_artifacts,
)


def _build_parser() -> argparse.ArgumentParser:
    """Construye el analizador de argumentos."""

    parser = argparse.ArgumentParser(
        description=(
            "Genera el análisis estadístico de los experimentos "
            "del TSP."
        ),
        formatter_class=(
            argparse.ArgumentDefaultsHelpFormatter
        ),
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=(
            RAW_RESULTS_DIR
            / DEFAULT_RAW_RESULTS_FILENAME
        ),
        help=(
            "Archivo JSON con los resultados crudos "
            "del experimento."
        ),
    )

    parser.add_argument(
        "--alpha",
        type=float,
        default=STATISTICAL_CONFIG.alpha,
        help=(
            "Nivel de significación de los contrastes."
        ),
    )

    parser.add_argument(
        "--confidence-level",
        type=float,
        default=(
            STATISTICAL_CONFIG.confidence_level
        ),
        help=(
            "Nivel de confianza de los intervalos "
            "para la media."
        ),
    )

    parser.add_argument(
        "--optimality-tolerance",
        type=float,
        default=(
            STATISTICAL_CONFIG.optimality_tolerance
        ),
        help=(
            "Tolerancia para considerar que una ejecución "
            "ha alcanzado el óptimo."
        ),
    )

    parser.add_argument(
        "--float-precision",
        type=int,
        default=(
            REPORTING_CONFIG.float_precision
        ),
        help=(
            "Número de decimales utilizados en CSV "
            "y Markdown."
        ),
    )

    return parser


def _validate_arguments(
    arguments: argparse.Namespace,
    parser: argparse.ArgumentParser,
) -> None:
    """Valida los argumentos recibidos."""

    if not 0.0 < arguments.alpha < 1.0:
        parser.error(
            "--alpha debe estar estrictamente "
            "entre 0 y 1."
        )

    if not (
        0.0
        < arguments.confidence_level
        < 1.0
    ):
        parser.error(
            "--confidence-level debe estar estrictamente "
            "entre 0 y 1."
        )

    if arguments.optimality_tolerance < 0.0:
        parser.error(
            "--optimality-tolerance no puede ser negativo."
        )

    if arguments.float_precision < 0:
        parser.error(
            "--float-precision no puede ser negativo."
        )


def _build_statistical_config(
    arguments: argparse.Namespace,
) -> StatisticalAnalysisConfig:
    """Construye la configuración estadística solicitada."""

    return StatisticalAnalysisConfig(
        alpha=arguments.alpha,
        confidence_level=(
            arguments.confidence_level
        ),
        optimality_tolerance=(
            arguments.optimality_tolerance
        ),
    )


def _build_reporting_config(
    arguments: argparse.Namespace,
) -> ReportingConfig:
    """Construye la configuración de formato."""

    return ReportingConfig(
        save_convergence_history=(
            REPORTING_CONFIG.save_convergence_history
        ),
        figure_dpi=(
            REPORTING_CONFIG.figure_dpi
        ),
        float_precision=(
            arguments.float_precision
        ),
    )


def _format_elapsed_time(
    seconds: float,
) -> str:
    """Formatea una duración de forma legible."""

    if seconds < 60.0:
        return f"{seconds:.2f} segundos"

    total_seconds = int(round(seconds))
    hours, remainder = divmod(
        total_seconds,
        3600,
    )
    minutes, remaining_seconds = divmod(
        remainder,
        60,
    )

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


def _print_artifacts(
    artifacts: StatisticalArtifacts,
) -> None:
    """Muestra los archivos generados."""

    print()
    print("=" * 72)
    print("ARTEFACTOS ESTADÍSTICOS")
    print("=" * 72)

    paths = (
        artifacts.descriptive_statistics_csv,
        artifacts.normality_tests_csv,
        artifacts.friedman_tests_csv,
        artifacts.wilcoxon_tests_csv,
        artifacts.rankings_csv,
        artifacts.correlations_csv,
        artifacts.statistical_results_json,
        artifacts.statistical_summary_markdown,
    )

    for path in paths:
        print(f"- {path}")


def main(
    argv: Sequence[str] | None = None,
) -> int:
    """
    Ejecuta el análisis estadístico completo.

    Returns
    -------
    int
        Código de salida:

        - 0: análisis completado;
        - 1: error;
        - 130: interrupción por teclado.
    """

    parser = _build_parser()
    arguments = parser.parse_args(argv)

    _validate_arguments(
        arguments,
        parser,
    )

    input_path = (
        arguments.input
        .expanduser()
        .resolve()
    )

    statistical_config = (
        _build_statistical_config(
            arguments
        )
    )
    reporting_config = (
        _build_reporting_config(
            arguments
        )
    )

    print()
    print("=" * 72)
    print("ANÁLISIS ESTADÍSTICO DEL EXPERIMENTO")
    print("=" * 72)
    print(f"Archivo de entrada: {input_path}")
    print(
        f"Nivel de significación: "
        f"{statistical_config.alpha}"
    )
    print(
        f"Nivel de confianza: "
        f"{100.0 * statistical_config.confidence_level:.1f}%"
    )
    print(
        f"Precisión numérica: "
        f"{reporting_config.float_precision} decimales"
    )
    print("=" * 72)
    print()

    start_time = perf_counter()

    try:
        artifacts = (
            generate_statistical_artifacts(
                raw_results_path=input_path,
                statistical_config=(
                    statistical_config
                ),
                reporting_config=(
                    reporting_config
                ),
            )
        )

    except KeyboardInterrupt:
        print(
            "\nAnálisis interrumpido por el usuario.",
            file=sys.stderr,
        )
        return 130

    except Exception as exc:
        print(
            "\nNo se ha podido completar "
            "el análisis estadístico.",
            file=sys.stderr,
        )
        print(
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 1

    elapsed_seconds = (
        perf_counter() - start_time
    )

    _print_artifacts(artifacts)

    print()
    print("=" * 72)
    print("ANÁLISIS ESTADÍSTICO COMPLETADO")
    print("=" * 72)
    print(
        "Tiempo total: "
        f"{_format_elapsed_time(elapsed_seconds)}"
    )
    print("=" * 72)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
