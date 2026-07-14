from __future__ import annotations

import csv
import math
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Final, Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import (
    FIGURES_DIR,
    PROCESSED_RESULTS_DIR,
    REPORTING_CONFIG,
    TABLES_DIR,
    ReportingConfig,
)
from src.experiments import (
    DEFAULT_RAW_RESULTS_FILENAME,
    RAW_RESULTS_DIR,
    SCHEMA_VERSION,
    load_experiment_batch,
)


INDIVIDUAL_RESULTS_FILENAME: Final[str] = "individual_results.csv"
SUMMARY_BY_INSTANCE_FILENAME: Final[str] = "summary_by_instance.csv"
GLOBAL_SUMMARY_FILENAME: Final[str] = "global_summary.csv"
RANKING_FILENAME: Final[str] = "ranking_by_instance.csv"
CONVERGENCE_FILENAME: Final[str] = "convergence_summary.csv"

SUMMARY_BY_INSTANCE_MARKDOWN: Final[str] = "summary_by_instance.md"
GLOBAL_SUMMARY_MARKDOWN: Final[str] = "global_summary.md"
RANKING_MARKDOWN: Final[str] = "ranking_by_instance.md"

FIGURE_FORMATS: Final[tuple[str, ...]] = (
    "png",
    "svg",
    "pdf",
)


@dataclass(frozen=True, slots=True)
class ReportingArtifacts:
    """
    Rutas de todos los artefactos generados por el módulo de reporting.
    """

    individual_results_csv: Path
    summary_by_instance_csv: Path
    global_summary_csv: Path
    ranking_csv: Path
    convergence_csv: Path

    summary_by_instance_markdown: Path
    global_summary_markdown: Path
    ranking_markdown: Path

    figure_paths: tuple[Path, ...]

    def __post_init__(self) -> None:
        paths = (
            self.individual_results_csv,
            self.summary_by_instance_csv,
            self.global_summary_csv,
            self.ranking_csv,
            self.convergence_csv,
            self.summary_by_instance_markdown,
            self.global_summary_markdown,
            self.ranking_markdown,
            *self.figure_paths,
        )

        if len(paths) != len(set(paths)):
            raise ValueError(
                "ReportingArtifacts contiene rutas duplicadas."
            )


def _validate_reporting_config(
    reporting_config: ReportingConfig,
) -> None:
    """Valida la configuración utilizada para generar informes."""

    if not isinstance(reporting_config, ReportingConfig):
        raise TypeError(
            "reporting_config debe ser una instancia de ReportingConfig."
        )

    reporting_config.validate()


def _ensure_output_directories() -> None:
    """Crea los directorios de salida necesarios."""

    for directory in (
        PROCESSED_RESULTS_DIR,
        TABLES_DIR,
        FIGURES_DIR,
    ):
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )


def _require_columns(
    dataframe: pd.DataFrame,
    required_columns: Iterable[str],
) -> None:
    """Comprueba que un DataFrame contenga todas las columnas requeridas."""

    missing_columns = sorted(
        set(required_columns) - set(dataframe.columns)
    )

    if missing_columns:
        raise ValueError(
            "Faltan columnas obligatorias en los resultados: "
            f"{missing_columns}."
        )


def _atomic_write_text(
    path: Path,
    text: str,
) -> Path:
    """Escribe texto mediante sustitución atómica del archivo de destino."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path: Path | None = None

    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
            newline="",
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            temporary_file.write(text)

            if not text.endswith("\n"):
                temporary_file.write("\n")

            temporary_file.flush()
            os.fsync(temporary_file.fileno())

        temporary_path.replace(path)

    except Exception:
        if (
            temporary_path is not None
            and temporary_path.exists()
        ):
            temporary_path.unlink()

        raise

    return path


def _atomic_write_dataframe_csv(
    dataframe: pd.DataFrame,
    path: Path,
    *,
    float_precision: int,
) -> Path:
    """Guarda un DataFrame en CSV mediante escritura atómica."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path: Path | None = None

    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
            newline="",
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)

            dataframe.to_csv(
                temporary_file,
                index=False,
                float_format=f"%.{float_precision}f",
                quoting=csv.QUOTE_MINIMAL,
            )

            temporary_file.flush()
            os.fsync(temporary_file.fileno())

        temporary_path.replace(path)

    except Exception:
        if (
            temporary_path is not None
            and temporary_path.exists()
        ):
            temporary_path.unlink()

        raise

    return path


def _format_markdown_value(
    value: object,
    *,
    float_precision: int,
) -> str:
    """Convierte un valor escalar en una representación Markdown segura."""

    if pd.isna(value):
        return ""

    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return ""

        return f"{float(value):.{float_precision}f}"

    text = str(value)
    return text.replace("|", r"\|").replace("\n", " ")


def dataframe_to_markdown(
    dataframe: pd.DataFrame,
    *,
    float_precision: int = 4,
) -> str:
    """
    Convierte un DataFrame en una tabla Markdown sin depender de ``tabulate``.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError(
            "dataframe debe ser una instancia de pandas.DataFrame."
        )

    if float_precision < 0:
        raise ValueError(
            "float_precision no puede ser negativo."
        )

    columns = [str(column) for column in dataframe.columns]

    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"

    rows = [
        "| "
        + " | ".join(
            _format_markdown_value(
                value,
                float_precision=float_precision,
            )
            for value in row
        )
        + " |"
        for row in dataframe.itertuples(
            index=False,
            name=None,
        )
    ]

    return "\n".join(
        [
            header,
            separator,
            *rows,
        ]
    )


def results_to_dataframe(
    payload: dict[str, Any],
) -> pd.DataFrame:
    """
    Convierte el contenido del JSON experimental en un DataFrame plano.

    Las rutas y los historiales se conservan en columnas de tipo objeto para
    su posterior utilización en las curvas de convergencia.
    """

    if not isinstance(payload, dict):
        raise TypeError("payload debe ser un diccionario.")

    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            "Versión de esquema incompatible. "
            f"Esperada: {SCHEMA_VERSION}."
        )

    results = payload.get("results")

    if not isinstance(results, list) or len(results) == 0:
        raise ValueError(
            "payload debe contener una lista no vacía de resultados."
        )

    dataframe = pd.DataFrame(results)

    required_columns = {
        "task_id",
        "instance_name",
        "dimension",
        "algorithm",
        "variant",
        "display_name",
        "seed",
        "optimal_length",
        "route_length",
        "optimality_gap_percent",
        "elapsed_seconds",
        "initial_length",
        "absolute_improvement",
        "relative_improvement_percent",
        "best_step",
        "convergence_axis",
        "best_history",
        "generation_best_history",
        "generation_mean_history",
        "generation_worst_history",
        "objective_evaluations",
        "neighborhood_evaluations",
        "accepted_local_moves",
        "local_search_applications",
        "local_search_candidates",
        "local_search_absolute_improvement",
        "internal_route",
        "node_id_route",
    }

    _require_columns(
        dataframe,
        required_columns,
    )

    numeric_columns = (
        "dimension",
        "seed",
        "optimal_length",
        "route_length",
        "optimality_gap_percent",
        "elapsed_seconds",
        "initial_length",
        "absolute_improvement",
        "relative_improvement_percent",
        "best_step",
        "objective_evaluations",
        "neighborhood_evaluations",
        "accepted_local_moves",
        "local_search_applications",
        "local_search_candidates",
        "local_search_absolute_improvement",
    )

    for column in numeric_columns:
        dataframe[column] = pd.to_numeric(
            dataframe[column],
            errors="coerce",
        )

    mandatory_finite_columns = (
        "dimension",
        "seed",
        "optimal_length",
        "route_length",
        "optimality_gap_percent",
        "elapsed_seconds",
        "initial_length",
        "absolute_improvement",
        "relative_improvement_percent",
        "best_step",
    )

    for column in mandatory_finite_columns:
        values = dataframe[column].to_numpy(
            dtype=np.float64,
        )

        if not np.all(np.isfinite(values)):
            raise ValueError(
                f"La columna {column} contiene valores no finitos."
            )

    if dataframe["task_id"].duplicated().any():
        duplicated = dataframe.loc[
            dataframe["task_id"].duplicated(),
            "task_id",
        ].tolist()

        raise ValueError(
            "Se han encontrado task_id duplicados: "
            f"{duplicated}."
        )

    dataframe = dataframe.sort_values(
        by=[
            "instance_name",
            "variant",
            "seed",
        ],
        kind="stable",
    ).reset_index(drop=True)

    return dataframe


def _sample_standard_deviation(
    series: pd.Series,
) -> float:
    """
    Calcula la desviación típica muestral.

    Devuelve cero cuando sólo existe una observación.
    """

    if len(series) <= 1:
        return 0.0

    return float(series.std(ddof=1))


def _success_rate(
    gaps: pd.Series,
    *,
    tolerance: float = 1e-9,
) -> float:
    """Calcula el porcentaje de ejecuciones que alcanzan el óptimo."""

    return float(
        100.0
        * np.mean(
            gaps.to_numpy(dtype=np.float64)
            <= tolerance
        )
    )


def build_summary_by_instance(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """
    Resume los resultados por instancia y variante algorítmica.

    La estabilidad se representa mediante desviación típica y rango
    intercuartílico del error porcentual.
    """

    required_columns = {
        "instance_name",
        "dimension",
        "variant",
        "display_name",
        "algorithm",
        "optimality_gap_percent",
        "route_length",
        "elapsed_seconds",
        "best_step",
    }
    _require_columns(dataframe, required_columns)

    rows: list[dict[str, object]] = []

    grouped = dataframe.groupby(
        [
            "instance_name",
            "dimension",
            "algorithm",
            "variant",
            "display_name",
        ],
        sort=False,
        dropna=False,
    )

    for (
        instance_name,
        dimension,
        algorithm,
        variant,
        display_name,
    ), group in grouped:
        gaps = group["optimality_gap_percent"]
        lengths = group["route_length"]
        times = group["elapsed_seconds"]
        best_steps = group["best_step"]

        q1_gap = float(gaps.quantile(0.25))
        q3_gap = float(gaps.quantile(0.75))

        rows.append(
            {
                "instance": instance_name,
                "dimension": int(dimension),
                "algorithm": algorithm,
                "variant": variant,
                "display_name": display_name,
                "runs": int(len(group)),
                "mean_gap_percent": float(gaps.mean()),
                "median_gap_percent": float(gaps.median()),
                "std_gap_percent": _sample_standard_deviation(gaps),
                "min_gap_percent": float(gaps.min()),
                "q1_gap_percent": q1_gap,
                "q3_gap_percent": q3_gap,
                "iqr_gap_percent": q3_gap - q1_gap,
                "max_gap_percent": float(gaps.max()),
                "success_rate_percent": _success_rate(gaps),
                "mean_route_length": float(lengths.mean()),
                "best_route_length": float(lengths.min()),
                "mean_time_seconds": float(times.mean()),
                "median_time_seconds": float(times.median()),
                "std_time_seconds": _sample_standard_deviation(times),
                "mean_best_step": float(best_steps.mean()),
            }
        )

    summary = pd.DataFrame(rows)

    return summary.sort_values(
        by=[
            "instance",
            "mean_gap_percent",
            "mean_time_seconds",
            "variant",
        ],
        kind="stable",
    ).reset_index(drop=True)


def build_global_summary(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """
    Construye un resumen global por variante.

    El error medio se calcula sobre todas las ejecuciones. Además se incluye
    el promedio de los errores medios por instancia para evitar que una
    instancia con más repeticiones pudiera dominar el resultado.
    """

    instance_summary = build_summary_by_instance(dataframe)
    rows: list[dict[str, object]] = []

    grouped_runs = dataframe.groupby(
        [
            "algorithm",
            "variant",
            "display_name",
        ],
        sort=False,
        dropna=False,
    )

    for (
        algorithm,
        variant,
        display_name,
    ), group in grouped_runs:
        variant_instances = instance_summary[
            instance_summary["variant"] == variant
        ]

        gaps = group["optimality_gap_percent"]
        times = group["elapsed_seconds"]

        rows.append(
            {
                "algorithm": algorithm,
                "variant": variant,
                "display_name": display_name,
                "instances": int(
                    group["instance_name"].nunique()
                ),
                "runs": int(len(group)),
                "mean_gap_percent": float(gaps.mean()),
                "median_gap_percent": float(gaps.median()),
                "std_gap_percent": _sample_standard_deviation(gaps),
                "mean_instance_gap_percent": float(
                    variant_instances["mean_gap_percent"].mean()
                ),
                "mean_success_rate_percent": float(
                    variant_instances[
                        "success_rate_percent"
                    ].mean()
                ),
                "mean_time_seconds": float(times.mean()),
                "median_time_seconds": float(times.median()),
                "std_time_seconds": _sample_standard_deviation(times),
                "total_time_seconds": float(times.sum()),
            }
        )

    summary = pd.DataFrame(rows)

    return summary.sort_values(
        by=[
            "mean_instance_gap_percent",
            "mean_time_seconds",
            "variant",
        ],
        kind="stable",
    ).reset_index(drop=True)


def build_ranking_by_instance(
    summary_by_instance: pd.DataFrame,
) -> pd.DataFrame:
    """
    Asigna un ranking por instancia.

    El criterio principal es el error medio. Los desempates se resuelven por
    menor desviación típica y menor tiempo medio.
    """

    required_columns = {
        "instance",
        "dimension",
        "variant",
        "display_name",
        "mean_gap_percent",
        "std_gap_percent",
        "mean_time_seconds",
        "success_rate_percent",
    }
    _require_columns(
        summary_by_instance,
        required_columns,
    )

    ranked_groups: list[pd.DataFrame] = []

    for _, group in summary_by_instance.groupby(
        "instance",
        sort=False,
    ):
        ranked = group.sort_values(
            by=[
                "mean_gap_percent",
                "std_gap_percent",
                "mean_time_seconds",
                "variant",
            ],
            kind="stable",
        ).copy()

        ranked.insert(
            0,
            "rank",
            np.arange(
                1,
                len(ranked) + 1,
                dtype=np.int64,
            ),
        )

        ranked_groups.append(ranked)

    ranking = pd.concat(
        ranked_groups,
        ignore_index=True,
    )

    selected_columns = [
        "instance",
        "dimension",
        "rank",
        "variant",
        "display_name",
        "mean_gap_percent",
        "std_gap_percent",
        "success_rate_percent",
        "mean_time_seconds",
    ]

    return ranking[selected_columns]


def _coerce_history(
    value: object,
) -> tuple[float, ...]:
    """Convierte una historia serializada en una tupla numérica válida."""

    if not isinstance(value, (list, tuple, np.ndarray)):
        raise ValueError(
            "Cada historial debe ser una secuencia."
        )

    history = tuple(float(item) for item in value)

    if len(history) == 0:
        raise ValueError(
            "Los historiales no pueden estar vacíos."
        )

    if not np.all(
        np.isfinite(
            np.asarray(history, dtype=np.float64)
        )
    ):
        raise ValueError(
            "El historial contiene valores no finitos."
        )

    return history


def _pad_history_with_last_value(
    history: Sequence[float],
    target_length: int,
) -> np.ndarray:
    """
    Extiende un historial conservando su último valor.

    Esta estrategia representa que, tras la última mejora observada, la mejor
    solución conocida permanece constante.
    """

    if target_length < len(history):
        raise ValueError(
            "target_length no puede ser menor que el historial."
        )

    padded = np.empty(
        target_length,
        dtype=np.float64,
    )
    padded[:len(history)] = history

    if len(history) < target_length:
        padded[len(history):] = history[-1]

    return padded


def build_convergence_summary(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """
    Agrega las curvas de convergencia por instancia y variante.

    Para historiales con diferente longitud, como ocurre en 2-opt, cada serie
    se prolonga con su último valor hasta la longitud máxima observada.
    """

    required_columns = {
        "instance_name",
        "variant",
        "display_name",
        "algorithm",
        "convergence_axis",
        "best_history",
        "optimal_length",
    }
    _require_columns(dataframe, required_columns)

    rows: list[dict[str, object]] = []

    grouped = dataframe.groupby(
        [
            "instance_name",
            "algorithm",
            "variant",
            "display_name",
            "convergence_axis",
        ],
        sort=False,
        dropna=False,
    )

    for (
        instance_name,
        algorithm,
        variant,
        display_name,
        convergence_axis,
    ), group in grouped:
        histories = [
            _coerce_history(value)
            for value in group["best_history"]
        ]

        maximum_length = max(
            len(history)
            for history in histories
        )

        history_matrix = np.vstack(
            [
                _pad_history_with_last_value(
                    history,
                    maximum_length,
                )
                for history in histories
            ]
        )

        optimal_lengths = group[
            "optimal_length"
        ].to_numpy(dtype=np.float64)

        if not np.allclose(
            optimal_lengths,
            optimal_lengths[0],
            rtol=0.0,
            atol=1e-9,
        ):
            raise ValueError(
                f"La instancia {instance_name} contiene óptimos "
                "inconsistentes."
            )

        optimal_length = float(optimal_lengths[0])

        gap_matrix = (
            100.0
            * (history_matrix - optimal_length)
            / optimal_length
        )
        gap_matrix = np.maximum(
            gap_matrix,
            0.0,
        )

        for step in range(maximum_length):
            length_values = history_matrix[:, step]
            gap_values = gap_matrix[:, step]

            rows.append(
                {
                    "instance": instance_name,
                    "algorithm": algorithm,
                    "variant": variant,
                    "display_name": display_name,
                    "convergence_axis": convergence_axis,
                    "step": step,
                    "runs": len(histories),
                    "mean_length": float(
                        np.mean(length_values)
                    ),
                    "std_length": float(
                        np.std(
                            length_values,
                            ddof=1,
                        )
                        if len(length_values) > 1
                        else 0.0
                    ),
                    "mean_gap_percent": float(
                        np.mean(gap_values)
                    ),
                    "std_gap_percent": float(
                        np.std(
                            gap_values,
                            ddof=1,
                        )
                        if len(gap_values) > 1
                        else 0.0
                    ),
                    "min_gap_percent": float(
                        np.min(gap_values)
                    ),
                    "max_gap_percent": float(
                        np.max(gap_values)
                    ),
                }
            )

    return pd.DataFrame(rows).sort_values(
        by=[
            "instance",
            "variant",
            "step",
        ],
        kind="stable",
    ).reset_index(drop=True)


def _save_figure(
    figure: plt.Figure,
    base_path: Path,
    *,
    reporting_config: ReportingConfig,
) -> tuple[Path, ...]:
    """Guarda una figura en todos los formatos configurados."""

    output_paths: list[Path] = []

    for extension in FIGURE_FORMATS:
        output_path = base_path.with_suffix(
            f".{extension}"
        )

        figure.savefig(
            output_path,
            dpi=reporting_config.figure_dpi,
            bbox_inches="tight",
        )
        output_paths.append(output_path)

    plt.close(figure)

    return tuple(output_paths)


def create_gap_boxplots(
    dataframe: pd.DataFrame,
    *,
    reporting_config: ReportingConfig = REPORTING_CONFIG,
) -> tuple[Path, ...]:
    """
    Genera un boxplot del error para cada instancia.
    """

    _validate_reporting_config(reporting_config)
    _ensure_output_directories()

    required_columns = {
        "instance_name",
        "display_name",
        "variant",
        "optimality_gap_percent",
    }
    _require_columns(dataframe, required_columns)

    output_paths: list[Path] = []

    for instance_name, group in dataframe.groupby(
        "instance_name",
        sort=False,
    ):
        variants = (
            group[
                [
                    "variant",
                    "display_name",
                ]
            ]
            .drop_duplicates()
            .sort_values(
                by="variant",
                kind="stable",
            )
        )

        data = [
            group.loc[
                group["variant"] == variant,
                "optimality_gap_percent",
            ].to_numpy(dtype=np.float64)
            for variant in variants["variant"]
        ]

        labels = variants[
            "display_name"
        ].tolist()

        figure, axis = plt.subplots(
            figsize=(10, 6)
        )

        axis.boxplot(
            data,
            tick_labels=labels,
            showmeans=True,
        )
        axis.set_title(
            f"Distribución del error respecto al óptimo — {instance_name}"
        )
        axis.set_xlabel("Algoritmo")
        axis.set_ylabel("Error respecto al óptimo (%)")
        axis.grid(
            axis="y",
            alpha=0.3,
        )
        axis.tick_params(
            axis="x",
            rotation=20,
        )

        figure.tight_layout()

        output_paths.extend(
            _save_figure(
                figure,
                FIGURES_DIR
                / f"gap_boxplot_{instance_name}",
                reporting_config=reporting_config,
            )
        )

    return tuple(output_paths)


def create_runtime_figures(
    summary_by_instance: pd.DataFrame,
    *,
    reporting_config: ReportingConfig = REPORTING_CONFIG,
) -> tuple[Path, ...]:
    """
    Genera gráficos de tiempo medio de ejecución por instancia.
    """

    _validate_reporting_config(reporting_config)
    _ensure_output_directories()

    required_columns = {
        "instance",
        "variant",
        "display_name",
        "mean_time_seconds",
        "std_time_seconds",
    }
    _require_columns(
        summary_by_instance,
        required_columns,
    )

    output_paths: list[Path] = []

    for instance_name, group in summary_by_instance.groupby(
        "instance",
        sort=False,
    ):
        ordered = group.sort_values(
            by="variant",
            kind="stable",
        )

        x_positions = np.arange(
            len(ordered),
            dtype=np.int64,
        )

        means = ordered[
            "mean_time_seconds"
        ].to_numpy(dtype=np.float64)

        standard_deviations = ordered[
            "std_time_seconds"
        ].to_numpy(dtype=np.float64)

        figure, axis = plt.subplots(
            figsize=(10, 6)
        )

        axis.bar(
            x_positions,
            means,
            yerr=standard_deviations,
            capsize=4,
        )

        axis.set_xticks(
            x_positions,
            ordered["display_name"].tolist(),
            rotation=20,
        )
        axis.set_title(
            f"Tiempo medio de ejecución — {instance_name}"
        )
        axis.set_xlabel("Algoritmo")
        axis.set_ylabel("Tiempo medio (s)")
        axis.grid(
            axis="y",
            alpha=0.3,
        )

        if np.all(means > 0.0):
            ratio = float(
                np.max(means) / np.min(means)
            )

            if ratio >= 100.0:
                axis.set_yscale("log")
                axis.set_ylabel(
                    "Tiempo medio (s, escala logarítmica)"
                )

        figure.tight_layout()

        output_paths.extend(
            _save_figure(
                figure,
                FIGURES_DIR
                / f"runtime_{instance_name}",
                reporting_config=reporting_config,
            )
        )

    return tuple(output_paths)


def create_quality_time_scatter(
    summary_by_instance: pd.DataFrame,
    *,
    reporting_config: ReportingConfig = REPORTING_CONFIG,
) -> tuple[Path, ...]:
    """
    Genera diagramas calidad-tiempo para cada instancia.
    """

    _validate_reporting_config(reporting_config)
    _ensure_output_directories()

    required_columns = {
        "instance",
        "display_name",
        "mean_gap_percent",
        "mean_time_seconds",
    }
    _require_columns(
        summary_by_instance,
        required_columns,
    )

    output_paths: list[Path] = []

    for instance_name, group in summary_by_instance.groupby(
        "instance",
        sort=False,
    ):
        figure, axis = plt.subplots(
            figsize=(9, 6)
        )

        x_values = group[
            "mean_time_seconds"
        ].to_numpy(dtype=np.float64)
        y_values = group[
            "mean_gap_percent"
        ].to_numpy(dtype=np.float64)

        axis.scatter(
            x_values,
            y_values,
            s=70,
        )

        for x_value, y_value, label in zip(
            x_values,
            y_values,
            group["display_name"],
            strict=True,
        ):
            axis.annotate(
                str(label),
                xy=(x_value, y_value),
                xytext=(5, 5),
                textcoords="offset points",
            )

        axis.set_title(
            f"Compromiso entre calidad y tiempo — {instance_name}"
        )
        axis.set_xlabel("Tiempo medio (s)")
        axis.set_ylabel("Error medio respecto al óptimo (%)")
        axis.grid(alpha=0.3)

        if np.all(x_values > 0.0):
            ratio = float(
                np.max(x_values) / np.min(x_values)
            )

            if ratio >= 100.0:
                axis.set_xscale("log")
                axis.set_xlabel(
                    "Tiempo medio (s, escala logarítmica)"
                )

        figure.tight_layout()

        output_paths.extend(
            _save_figure(
                figure,
                FIGURES_DIR
                / f"quality_time_{instance_name}",
                reporting_config=reporting_config,
            )
        )

    return tuple(output_paths)


def create_convergence_figures(
    convergence_summary: pd.DataFrame,
    *,
    reporting_config: ReportingConfig = REPORTING_CONFIG,
) -> tuple[Path, ...]:
    """
    Genera curvas medias de convergencia por instancia.

    Se crean figuras separadas para los algoritmos generacionales y para
    2-opt, porque sus ejes representan magnitudes distintas.
    """

    _validate_reporting_config(reporting_config)
    _ensure_output_directories()

    required_columns = {
        "instance",
        "variant",
        "display_name",
        "convergence_axis",
        "step",
        "mean_gap_percent",
        "std_gap_percent",
    }
    _require_columns(
        convergence_summary,
        required_columns,
    )

    output_paths: list[Path] = []

    grouped_axes = convergence_summary.groupby(
        [
            "instance",
            "convergence_axis",
        ],
        sort=False,
    )

    for (
        instance_name,
        convergence_axis,
    ), axis_group in grouped_axes:
        figure, axis = plt.subplots(
            figsize=(10, 6)
        )

        for _, variant_group in axis_group.groupby(
            "variant",
            sort=False,
        ):
            ordered = variant_group.sort_values(
                by="step",
                kind="stable",
            )

            steps = ordered[
                "step"
            ].to_numpy(dtype=np.int64)

            means = ordered[
                "mean_gap_percent"
            ].to_numpy(dtype=np.float64)

            standard_deviations = ordered[
                "std_gap_percent"
            ].to_numpy(dtype=np.float64)

            label = str(
                ordered["display_name"].iloc[0]
            )

            line = axis.plot(
                steps,
                means,
                label=label,
            )[0]

            lower_bound = np.maximum(
                0.0,
                means - standard_deviations,
            )
            upper_bound = (
                means + standard_deviations
            )

            axis.fill_between(
                steps,
                lower_bound,
                upper_bound,
                alpha=0.15,
                color=line.get_color(),
            )

        if convergence_axis == "generation":
            x_label = "Generación"
            suffix = "generations"
        else:
            x_label = "Movimiento 2-opt aceptado"
            suffix = "accepted_moves"

        axis.set_title(
            f"Convergencia media — {instance_name}"
        )
        axis.set_xlabel(x_label)
        axis.set_ylabel(
            "Error medio respecto al óptimo (%)"
        )
        axis.grid(alpha=0.3)
        axis.legend()
        axis.set_ylim(bottom=0.0)

        figure.tight_layout()

        output_paths.extend(
            _save_figure(
                figure,
                FIGURES_DIR
                / (
                    f"convergence_"
                    f"{instance_name}_{suffix}"
                ),
                reporting_config=reporting_config,
            )
        )

    return tuple(output_paths)


def _prepare_individual_results_for_export(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """
    Prepara una versión compacta de las ejecuciones individuales.

    Las rutas y los historiales completos se excluyen porque permanecen en el
    JSON crudo y dificultarían el uso del CSV.
    """

    excluded_columns = {
        "best_history",
        "generation_best_history",
        "generation_mean_history",
        "generation_worst_history",
        "internal_route",
        "node_id_route",
    }

    selected_columns = [
        column
        for column in dataframe.columns
        if column not in excluded_columns
    ]

    return dataframe[selected_columns].copy()


def generate_reporting_artifacts(
    *,
    raw_results_path: str | Path | None = None,
    reporting_config: ReportingConfig = REPORTING_CONFIG,
) -> ReportingArtifacts:
    """
    Genera todas las tablas y figuras del experimento.

    Parameters
    ----------
    raw_results_path:
        Ruta al JSON crudo. Si es ``None``, se utiliza el archivo por defecto
        de ``results/raw``.
    reporting_config:
        Configuración de precisión y resolución de figuras.

    Returns
    -------
    ReportingArtifacts
        Rutas de todos los archivos creados.
    """

    _validate_reporting_config(reporting_config)
    _ensure_output_directories()

    input_path = (
        RAW_RESULTS_DIR
        / DEFAULT_RAW_RESULTS_FILENAME
        if raw_results_path is None
        else Path(raw_results_path).expanduser().resolve()
    )

    payload = load_experiment_batch(input_path)
    dataframe = results_to_dataframe(payload)

    summary_by_instance = build_summary_by_instance(
        dataframe
    )
    global_summary = build_global_summary(
        dataframe
    )
    ranking = build_ranking_by_instance(
        summary_by_instance
    )
    convergence_summary = build_convergence_summary(
        dataframe
    )
    individual_results = (
        _prepare_individual_results_for_export(
            dataframe
        )
    )

    individual_results_csv = (
        PROCESSED_RESULTS_DIR
        / INDIVIDUAL_RESULTS_FILENAME
    )
    convergence_csv = (
        PROCESSED_RESULTS_DIR
        / CONVERGENCE_FILENAME
    )

    summary_by_instance_csv = (
        TABLES_DIR
        / SUMMARY_BY_INSTANCE_FILENAME
    )
    global_summary_csv = (
        TABLES_DIR
        / GLOBAL_SUMMARY_FILENAME
    )
    ranking_csv = (
        TABLES_DIR
        / RANKING_FILENAME
    )

    summary_by_instance_markdown = (
        TABLES_DIR
        / SUMMARY_BY_INSTANCE_MARKDOWN
    )
    global_summary_markdown = (
        TABLES_DIR
        / GLOBAL_SUMMARY_MARKDOWN
    )
    ranking_markdown = (
        TABLES_DIR
        / RANKING_MARKDOWN
    )

    _atomic_write_dataframe_csv(
        individual_results,
        individual_results_csv,
        float_precision=reporting_config.float_precision,
    )
    _atomic_write_dataframe_csv(
        convergence_summary,
        convergence_csv,
        float_precision=reporting_config.float_precision,
    )
    _atomic_write_dataframe_csv(
        summary_by_instance,
        summary_by_instance_csv,
        float_precision=reporting_config.float_precision,
    )
    _atomic_write_dataframe_csv(
        global_summary,
        global_summary_csv,
        float_precision=reporting_config.float_precision,
    )
    _atomic_write_dataframe_csv(
        ranking,
        ranking_csv,
        float_precision=reporting_config.float_precision,
    )

    _atomic_write_text(
        summary_by_instance_markdown,
        dataframe_to_markdown(
            summary_by_instance,
            float_precision=reporting_config.float_precision,
        ),
    )
    _atomic_write_text(
        global_summary_markdown,
        dataframe_to_markdown(
            global_summary,
            float_precision=reporting_config.float_precision,
        ),
    )
    _atomic_write_text(
        ranking_markdown,
        dataframe_to_markdown(
            ranking,
            float_precision=reporting_config.float_precision,
        ),
    )

    figure_paths = (
        *create_gap_boxplots(
            dataframe,
            reporting_config=reporting_config,
        ),
        *create_runtime_figures(
            summary_by_instance,
            reporting_config=reporting_config,
        ),
        *create_quality_time_scatter(
            summary_by_instance,
            reporting_config=reporting_config,
        ),
        *create_convergence_figures(
            convergence_summary,
            reporting_config=reporting_config,
        ),
    )

    return ReportingArtifacts(
        individual_results_csv=individual_results_csv,
        summary_by_instance_csv=summary_by_instance_csv,
        global_summary_csv=global_summary_csv,
        ranking_csv=ranking_csv,
        convergence_csv=convergence_csv,
        summary_by_instance_markdown=(
            summary_by_instance_markdown
        ),
        global_summary_markdown=global_summary_markdown,
        ranking_markdown=ranking_markdown,
        figure_paths=tuple(figure_paths),
    )