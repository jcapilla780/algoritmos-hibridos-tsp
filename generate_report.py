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
from src.experiments import DEFAULT_RAW_RESULTS_FILENAME
from src.reporting import (
    ReportingArtifacts,
    generate_reporting_artifacts,
)


def _build_parser() -> argparse.ArgumentParser:
    """Construye el analizador de argumentos de línea de comandos."""

    parser = argparse.ArgumentParser(
        description=(
            "Genera tablas, resúmenes estadísticos y figuras a partir "
            "de los resultados crudos del experimento TSP."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=(
            RAW_RESULTS_DIR
            / DEFAULT_RAW_RESULTS_FILENAME
        ),
        help=(
            "Archivo JSON con los resultados crudos del experimento."
        ),
    )

    parser.add_argument(
        "--figure-dpi",
        type=int,
        default=REPORTING_CONFIG.figure_dpi,
        help="Resolución de las figuras PNG.",
    )

    parser.add_argument(
        "--float-precision",
        type=int,
        default=REPORTING_CONFIG.float_precision,
        help=(
            "Número de decimales utilizados en los CSV y las tablas "
            "Markdown."
        ),
    )

    return parser


def _validate_arguments(
    arguments: argparse.Namespace,
    parser: argparse.ArgumentParser,
) -> None:
    """Valida los argumentos recibidos desde la línea de comandos."""

    if arguments.figure_dpi <= 0:
        parser.error("--figure-dpi debe ser positivo.")

    if arguments.float_precision < 0:
        parser.error(
            "--float-precision no puede ser negativo."
        )


def _build_reporting_config(
    arguments: argparse.Namespace,
) -> ReportingConfig:
    """Construye la configuración solicitada para el informe."""

    return ReportingConfig(
        save_convergence_history=(
            REPORTING_CONFIG.save_convergence_history
        ),
        figure_dpi=arguments.figure_dpi,
        float_precision=arguments.float_precision,
    )


def _format_elapsed_time(seconds: float) -> str:
    """Convierte una duración en una representación legible."""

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


def _print_generated_artifacts(
    artifacts: ReportingArtifacts,
) -> None:
    """Muestra las rutas de los artefactos generados."""

    print()
    print("=" * 72)
    print("TABLAS Y DATOS PROCESADOS")
    print("=" * 72)

    table_paths = (
        artifacts.individual_results_csv,
        artifacts.summary_by_instance_csv,
        artifacts.global_summary_csv,
        artifacts.ranking_csv,
        artifacts.convergence_csv,
        artifacts.summary_by_instance_markdown,
        artifacts.global_summary_markdown,
        artifacts.ranking_markdown,
    )

    for path in table_paths:
        print(f"- {path}")

    print()
    print("=" * 72)
    print("FIGURAS")
    print("=" * 72)

    if artifacts.figure_paths:
        for path in artifacts.figure_paths:
            print(f"- {path}")
    else:
        print("- No se ha generado ninguna figura.")


def main(
    argv: Sequence[str] | None = None,
) -> int:
    """
    Genera todos los artefactos de reporting.

    Returns
    -------
    int
        Código de salida:

        - 0: generación completada;
        - 1: error durante la generación;
        - 130: interrupción mediante teclado.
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

    reporting_config = _build_reporting_config(
        arguments
    )

    print()
    print("=" * 72)
    print("GENERACIÓN DEL INFORME EXPERIMENTAL")
    print("=" * 72)
    print(f"Archivo de entrada: {input_path}")
    print(
        f"Resolución de figuras: "
        f"{reporting_config.figure_dpi} dpi"
    )
    print(
        f"Precisión numérica: "
        f"{reporting_config.float_precision} decimales"
    )
    print("=" * 72)
    print()

    start_time = perf_counter()

    try:
        artifacts = generate_reporting_artifacts(
            raw_results_path=input_path,
            reporting_config=reporting_config,
        )

    except KeyboardInterrupt:
        print(
            "\nGeneración interrumpida por el usuario.",
            file=sys.stderr,
        )
        return 130

    except Exception as exc:
        print(
            "\nNo se ha podido generar el informe.",
            file=sys.stderr,
        )
        print(
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 1

    elapsed_seconds = perf_counter() - start_time

    _print_generated_artifacts(artifacts)

    print()
    print("=" * 72)
    print("INFORME GENERADO CORRECTAMENTE")
    print("=" * 72)
    print(
        "Tiempo total: "
        f"{_format_elapsed_time(elapsed_seconds)}"
    )
    print(
        f"Número de figuras generadas: "
        f"{len(artifacts.figure_paths)}"
    )
    print("=" * 72)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

