from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Final, Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from config import (
    RAW_RESULTS_DIR,
    REPORTING_CONFIG,
    RESULTS_DIR,
    TABLES_DIR,
    ReportingConfig,
)
from src.experiments import (
    DEFAULT_RAW_RESULTS_FILENAME,
    SCHEMA_VERSION,
    load_experiment_batch,
)
from src.reporting import (
    dataframe_to_markdown,
    results_to_dataframe,
)


STATISTICS_DIR: Final[Path] = RESULTS_DIR / "statistics"

STATISTICAL_RESULTS_FILENAME: Final[str] = (
    "statistical_results.json"
)
STATISTICAL_SUMMARY_FILENAME: Final[str] = (
    "statistical_summary.md"
)

DESCRIPTIVE_FILENAME: Final[str] = (
    "descriptive_statistics.csv"
)
NORMALITY_FILENAME: Final[str] = "normality_tests.csv"
FRIEDMAN_FILENAME: Final[str] = "friedman_tests.csv"
WILCOXON_FILENAME: Final[str] = "wilcoxon_tests.csv"
RANKING_FILENAME: Final[str] = "statistical_rankings.csv"
CORRELATIONS_FILENAME: Final[str] = "correlations.csv"

STATISTICS_SCHEMA_VERSION: Final[str] = "1.0"


@dataclass(frozen=True, slots=True)
class StatisticalAnalysisConfig:
    """
    Configuración del análisis estadístico.

    Attributes
    ----------
    alpha:
        Nivel de significación utilizado en los contrastes.
    confidence_level:
        Nivel de confianza de los intervalos para la media.
    optimality_tolerance:
        Tolerancia utilizada para considerar que se alcanzó el óptimo.
    """

    alpha: float = 0.05
    confidence_level: float = 0.95
    optimality_tolerance: float = 1e-9

    def validate(self) -> None:
        """Comprueba que la configuración sea válida."""

        if not np.isfinite(self.alpha):
            raise ValueError("alpha debe ser finito.")

        if not 0.0 < self.alpha < 1.0:
            raise ValueError(
                "alpha debe estar estrictamente entre 0 y 1."
            )

        if not np.isfinite(self.confidence_level):
            raise ValueError(
                "confidence_level debe ser finito."
            )

        if not 0.0 < self.confidence_level < 1.0:
            raise ValueError(
                "confidence_level debe estar estrictamente "
                "entre 0 y 1."
            )

        if not np.isfinite(self.optimality_tolerance):
            raise ValueError(
                "optimality_tolerance debe ser finito."
            )

        if self.optimality_tolerance < 0.0:
            raise ValueError(
                "optimality_tolerance no puede ser negativo."
            )


STATISTICAL_CONFIG: Final[StatisticalAnalysisConfig] = (
    StatisticalAnalysisConfig()
)


@dataclass(frozen=True, slots=True)
class StatisticalArtifacts:
    """
    Rutas de los artefactos generados por el análisis estadístico.
    """

    descriptive_statistics_csv: Path
    normality_tests_csv: Path
    friedman_tests_csv: Path
    wilcoxon_tests_csv: Path
    rankings_csv: Path
    correlations_csv: Path
    statistical_results_json: Path
    statistical_summary_markdown: Path

    def __post_init__(self) -> None:
        paths = (
            self.descriptive_statistics_csv,
            self.normality_tests_csv,
            self.friedman_tests_csv,
            self.wilcoxon_tests_csv,
            self.rankings_csv,
            self.correlations_csv,
            self.statistical_results_json,
            self.statistical_summary_markdown,
        )

        if len(paths) != len(set(paths)):
            raise ValueError(
                "StatisticalArtifacts contiene rutas duplicadas."
            )


def _require_columns(
    dataframe: pd.DataFrame,
    required_columns: Iterable[str],
) -> None:
    """Comprueba que estén presentes todas las columnas necesarias."""

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError(
            "dataframe debe ser una instancia de pandas.DataFrame."
        )

    missing = sorted(
        set(required_columns) - set(dataframe.columns)
    )

    if missing:
        raise ValueError(
            f"Faltan columnas necesarias: {missing}."
        )


def _ensure_output_directories() -> None:
    """Crea los directorios utilizados por el análisis."""

    for directory in (
        STATISTICS_DIR,
        RAW_RESULTS_DIR,
        TABLES_DIR,
    ):
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )


def _atomic_write_text(
    path: Path,
    text: str,
) -> Path:
    """Escribe un archivo de texto mediante sustitución atómica."""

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


def _atomic_write_dataframe(
    dataframe: pd.DataFrame,
    path: Path,
    *,
    float_precision: int,
) -> Path:
    """Escribe un DataFrame en CSV mediante sustitución atómica."""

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


def _to_json_compatible(value: Any) -> Any:
    """
    Convierte recursivamente valores NumPy, pandas y NaN a JSON válido.
    """

    if isinstance(value, dict):
        return {
            str(key): _to_json_compatible(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            _to_json_compatible(item)
            for item in value
        ]

    if isinstance(value, np.ndarray):
        return [
            _to_json_compatible(item)
            for item in value.tolist()
        ]

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating, float)):
        numeric_value = float(value)

        if not np.isfinite(numeric_value):
            return None

        return numeric_value

    if isinstance(value, pd.Timestamp):
        return value.isoformat()

    if value is pd.NA:
        return None

    return value


def _atomic_write_json(
    path: Path,
    payload: dict[str, Any],
) -> Path:
    """Guarda un objeto JSON mediante sustitución atómica."""

    compatible_payload = _to_json_compatible(payload)

    text = json.dumps(
        compatible_payload,
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    )

    return _atomic_write_text(path, text)


def _sample_standard_deviation(
    values: Sequence[float],
) -> float:
    """Calcula la desviación típica muestral."""

    array = np.asarray(
        values,
        dtype=np.float64,
    )

    if len(array) <= 1:
        return 0.0

    return float(np.std(array, ddof=1))


def _confidence_interval_mean(
    values: Sequence[float],
    *,
    confidence_level: float,
) -> tuple[float, float]:
    """
    Calcula un intervalo de confianza bilateral para la media.

    Se utiliza la distribución t de Student porque la varianza
    poblacional es desconocida.
    """

    array = np.asarray(
        values,
        dtype=np.float64,
    )

    if array.ndim != 1 or len(array) == 0:
        raise ValueError(
            "values debe ser un vector no vacío."
        )

    if not np.all(np.isfinite(array)):
        raise ValueError(
            "values contiene valores no finitos."
        )

    mean = float(np.mean(array))

    if len(array) == 1:
        return mean, mean

    standard_error = float(
        stats.sem(array, ddof=1)
    )
    probability = (
        0.5 + confidence_level / 2.0
    )
    critical_value = float(
        stats.t.ppf(
            probability,
            df=len(array) - 1,
        )
    )
    margin = critical_value * standard_error

    return mean - margin, mean + margin


def build_descriptive_statistics(
    dataframe: pd.DataFrame,
    *,
    statistical_config: StatisticalAnalysisConfig = (
        STATISTICAL_CONFIG
    ),
) -> pd.DataFrame:
    """
    Calcula estadísticos descriptivos por instancia y variante.
    """

    statistical_config.validate()

    required_columns = {
        "instance_name",
        "dimension",
        "algorithm",
        "variant",
        "display_name",
        "optimality_gap_percent",
        "route_length",
        "elapsed_seconds",
        "best_step",
    }
    _require_columns(dataframe, required_columns)

    rows: list[dict[str, Any]] = []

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
        gaps = group[
            "optimality_gap_percent"
        ].to_numpy(dtype=np.float64)
        route_lengths = group[
            "route_length"
        ].to_numpy(dtype=np.float64)
        elapsed_times = group[
            "elapsed_seconds"
        ].to_numpy(dtype=np.float64)
        best_steps = group[
            "best_step"
        ].to_numpy(dtype=np.float64)

        mean_gap = float(np.mean(gaps))
        std_gap = _sample_standard_deviation(gaps)

        confidence_lower, confidence_upper = (
            _confidence_interval_mean(
                gaps,
                confidence_level=(
                    statistical_config.confidence_level
                ),
            )
        )

        q1 = float(np.quantile(gaps, 0.25))
        q3 = float(np.quantile(gaps, 0.75))

        coefficient_of_variation = (
            100.0 * std_gap / mean_gap
            if abs(mean_gap) > 1e-12
            else 0.0
        )

        success_rate = float(
            100.0
            * np.mean(
                gaps
                <= statistical_config.optimality_tolerance
            )
        )

        rows.append(
            {
                "instance": instance_name,
                "dimension": int(dimension),
                "algorithm": algorithm,
                "variant": variant,
                "display_name": display_name,
                "runs": int(len(group)),
                "mean_gap_percent": mean_gap,
                "median_gap_percent": float(
                    np.median(gaps)
                ),
                "std_gap_percent": std_gap,
                "variance_gap": float(
                    np.var(gaps, ddof=1)
                    if len(gaps) > 1
                    else 0.0
                ),
                "min_gap_percent": float(
                    np.min(gaps)
                ),
                "q1_gap_percent": q1,
                "q3_gap_percent": q3,
                "iqr_gap_percent": q3 - q1,
                "max_gap_percent": float(
                    np.max(gaps)
                ),
                "coefficient_variation_percent": (
                    coefficient_of_variation
                ),
                "confidence_level": (
                    statistical_config.confidence_level
                ),
                "mean_gap_ci_lower": confidence_lower,
                "mean_gap_ci_upper": confidence_upper,
                "success_rate_percent": success_rate,
                "mean_route_length": float(
                    np.mean(route_lengths)
                ),
                "best_route_length": float(
                    np.min(route_lengths)
                ),
                "mean_time_seconds": float(
                    np.mean(elapsed_times)
                ),
                "median_time_seconds": float(
                    np.median(elapsed_times)
                ),
                "std_time_seconds": (
                    _sample_standard_deviation(
                        elapsed_times
                    )
                ),
                "mean_best_step": float(
                    np.mean(best_steps)
                ),
            }
        )

    return pd.DataFrame(rows).sort_values(
        by=[
            "instance",
            "mean_gap_percent",
            "mean_time_seconds",
            "variant",
        ],
        kind="stable",
    ).reset_index(drop=True)


def build_normality_tests(
    dataframe: pd.DataFrame,
    *,
    statistical_config: StatisticalAnalysisConfig = (
        STATISTICAL_CONFIG
    ),
) -> pd.DataFrame:
    """
    Aplica Shapiro-Wilk al error de cada instancia y variante.

    Shapiro-Wilk requiere al menos tres observaciones. Cuando no se
    alcanza ese tamaño, el contraste se marca como no disponible.
    """

    statistical_config.validate()

    required_columns = {
        "instance_name",
        "algorithm",
        "variant",
        "display_name",
        "optimality_gap_percent",
    }
    _require_columns(dataframe, required_columns)

    rows: list[dict[str, Any]] = []

    grouped = dataframe.groupby(
        [
            "instance_name",
            "algorithm",
            "variant",
            "display_name",
        ],
        sort=False,
        dropna=False,
    )

    for (
        instance_name,
        algorithm,
        variant,
        display_name,
    ), group in grouped:
        values = group[
            "optimality_gap_percent"
        ].to_numpy(dtype=np.float64)

        if len(values) < 3:
            statistic = np.nan
            p_value = np.nan
            normality_rejected: bool | None = None
            status = "insufficient_sample"
        elif np.allclose(
            values,
            values[0],
            rtol=0.0,
            atol=1e-12,
        ):
            statistic = 1.0
            p_value = 1.0
            normality_rejected = False
            status = "constant_sample"
        else:
            result = stats.shapiro(values)
            statistic = float(result.statistic)
            p_value = float(result.pvalue)
            normality_rejected = (
                p_value < statistical_config.alpha
            )
            status = "computed"

        rows.append(
            {
                "instance": instance_name,
                "algorithm": algorithm,
                "variant": variant,
                "display_name": display_name,
                "runs": int(len(values)),
                "test": "Shapiro-Wilk",
                "statistic": statistic,
                "p_value": p_value,
                "alpha": statistical_config.alpha,
                "normality_rejected": (
                    normality_rejected
                ),
                "status": status,
            }
        )

    return pd.DataFrame(rows).sort_values(
        by=[
            "instance",
            "variant",
        ],
        kind="stable",
    ).reset_index(drop=True)


def _paired_gap_matrix(
    dataframe: pd.DataFrame,
    instance_name: str,
) -> pd.DataFrame:
    """
    Construye una matriz semilla × variante de errores pareados.
    """

    instance_data = dataframe[
        dataframe["instance_name"] == instance_name
    ]

    matrix = instance_data.pivot_table(
        index="seed",
        columns="variant",
        values="optimality_gap_percent",
        aggfunc="first",
    )

    return matrix.sort_index(
        axis=0
    ).sort_index(
        axis=1
    )


def build_friedman_tests(
    dataframe: pd.DataFrame,
    *,
    statistical_config: StatisticalAnalysisConfig = (
        STATISTICAL_CONFIG
    ),
) -> pd.DataFrame:
    """
    Compara simultáneamente todas las variantes mediante Friedman.

    También calcula W de Kendall como tamaño del efecto global.
    """

    statistical_config.validate()

    required_columns = {
        "instance_name",
        "seed",
        "variant",
        "optimality_gap_percent",
    }
    _require_columns(dataframe, required_columns)

    rows: list[dict[str, Any]] = []

    for instance_name in dataframe[
        "instance_name"
    ].drop_duplicates():
        matrix = _paired_gap_matrix(
            dataframe,
            str(instance_name),
        ).dropna(axis=0, how="any")

        number_of_runs = int(matrix.shape[0])
        number_of_algorithms = int(matrix.shape[1])

        if (
            number_of_runs < 2
            or number_of_algorithms < 3
        ):
            rows.append(
                {
                    "instance": instance_name,
                    "runs": number_of_runs,
                    "algorithms": number_of_algorithms,
                    "test": "Friedman",
                    "statistic": np.nan,
                    "p_value": np.nan,
                    "alpha": statistical_config.alpha,
                    "significant": None,
                    "kendall_w": np.nan,
                    "status": "insufficient_sample",
                }
            )
            continue

        samples = [
            matrix[column].to_numpy(
                dtype=np.float64
            )
            for column in matrix.columns
        ]

        try:
            result = stats.friedmanchisquare(
                *samples
            )
            statistic = float(result.statistic)
            p_value = float(result.pvalue)
            status = "computed"
        except ValueError:
            statistic = 0.0
            p_value = 1.0
            status = "identical_samples"

        denominator = (
            number_of_runs
            * (number_of_algorithms - 1)
        )
        kendall_w = (
            statistic / denominator
            if denominator > 0
            else np.nan
        )

        rows.append(
            {
                "instance": instance_name,
                "runs": number_of_runs,
                "algorithms": number_of_algorithms,
                "test": "Friedman",
                "statistic": statistic,
                "p_value": p_value,
                "alpha": statistical_config.alpha,
                "significant": (
                    p_value < statistical_config.alpha
                ),
                "kendall_w": kendall_w,
                "status": status,
            }
        )

    return pd.DataFrame(rows).sort_values(
        by="instance",
        kind="stable",
    ).reset_index(drop=True)


def _rank_biserial_correlation(
    differences: Sequence[float],
) -> float:
    """
    Calcula la correlación biserial por rangos para datos pareados.

    Se define sobre ``primera_variante - segunda_variante``:

    - valor positivo: la primera variante tiende a tener mayor error;
    - valor negativo: la primera variante tiende a tener menor error.
    """

    difference_array = np.asarray(
        differences,
        dtype=np.float64,
    )

    non_zero = difference_array[
        np.abs(difference_array) > 1e-12
    ]

    if len(non_zero) == 0:
        return 0.0

    ranks = stats.rankdata(
        np.abs(non_zero),
        method="average",
    )

    positive_sum = float(
        np.sum(ranks[non_zero > 0.0])
    )
    negative_sum = float(
        np.sum(ranks[non_zero < 0.0])
    )

    denominator = positive_sum + negative_sum

    if denominator == 0.0:
        return 0.0

    return (
        positive_sum - negative_sum
    ) / denominator


def _effect_magnitude(
    effect_size: float,
) -> str:
    """Clasifica la magnitud absoluta del tamaño del efecto."""

    absolute_effect = abs(effect_size)

    if absolute_effect < 0.147:
        return "negligible"

    if absolute_effect < 0.330:
        return "small"

    if absolute_effect < 0.474:
        return "medium"

    return "large"


def _holm_adjustment(
    p_values: Sequence[float],
) -> np.ndarray:
    """
    Ajusta valores p mediante el procedimiento secuencial de Holm.
    """

    values = np.asarray(
        p_values,
        dtype=np.float64,
    )

    if values.ndim != 1:
        raise ValueError(
            "p_values debe ser un vector."
        )

    adjusted = np.full(
        len(values),
        np.nan,
        dtype=np.float64,
    )

    valid_indices = np.flatnonzero(
        np.isfinite(values)
    )

    if len(valid_indices) == 0:
        return adjusted

    valid_values = values[valid_indices]
    order = np.argsort(
        valid_values,
        kind="stable",
    )

    ordered_values = valid_values[order]
    number_of_tests = len(ordered_values)

    ordered_adjusted = np.empty(
        number_of_tests,
        dtype=np.float64,
    )

    running_maximum = 0.0

    for position, p_value in enumerate(
        ordered_values
    ):
        multiplier = number_of_tests - position
        candidate = min(
            1.0,
            multiplier * float(p_value),
        )
        running_maximum = max(
            running_maximum,
            candidate,
        )
        ordered_adjusted[position] = (
            running_maximum
        )

    reverse_order = np.empty_like(order)
    reverse_order[order] = np.arange(
        number_of_tests
    )

    adjusted_valid = ordered_adjusted[
        reverse_order
    ]
    adjusted[valid_indices] = adjusted_valid

    return adjusted


def build_wilcoxon_tests(
    dataframe: pd.DataFrame,
    *,
    statistical_config: StatisticalAnalysisConfig = (
        STATISTICAL_CONFIG
    ),
) -> pd.DataFrame:
    """
    Realiza comparaciones pareadas Wilcoxon entre todas las variantes.

    La corrección de Holm se aplica por separado dentro de cada
    instancia.
    """

    statistical_config.validate()

    required_columns = {
        "instance_name",
        "seed",
        "variant",
        "display_name",
        "optimality_gap_percent",
    }
    _require_columns(dataframe, required_columns)

    display_names = (
        dataframe[
            [
                "variant",
                "display_name",
            ]
        ]
        .drop_duplicates(
            subset="variant"
        )
        .set_index("variant")[
            "display_name"
        ]
        .to_dict()
    )

    all_rows: list[dict[str, Any]] = []

    for instance_name in dataframe[
        "instance_name"
    ].drop_duplicates():
        matrix = _paired_gap_matrix(
            dataframe,
            str(instance_name),
        )

        instance_rows: list[dict[str, Any]] = []

        for first_variant, second_variant in combinations(
            matrix.columns,
            2,
        ):
            paired = matrix[
                [
                    first_variant,
                    second_variant,
                ]
            ].dropna()

            first_values = paired[
                first_variant
            ].to_numpy(dtype=np.float64)
            second_values = paired[
                second_variant
            ].to_numpy(dtype=np.float64)

            differences = (
                first_values - second_values
            )

            if len(differences) == 0:
                statistic = np.nan
                p_value = np.nan
                status = "insufficient_sample"
                effect_size = np.nan
            elif np.allclose(
                differences,
                0.0,
                rtol=0.0,
                atol=1e-12,
            ):
                statistic = 0.0
                p_value = 1.0
                status = "identical_samples"
                effect_size = 0.0
            else:
                result = stats.wilcoxon(
                    first_values,
                    second_values,
                    zero_method="wilcox",
                    correction=False,
                    alternative="two-sided",
                    method="auto",
                )
                statistic = float(
                    result.statistic
                )
                p_value = float(
                    result.pvalue
                )
                status = "computed"
                effect_size = (
                    _rank_biserial_correlation(
                        differences
                    )
                )

            median_difference = (
                float(np.median(differences))
                if len(differences) > 0
                else np.nan
            )

            if not np.isfinite(
                median_difference
            ) or abs(
                median_difference
            ) <= 1e-12:
                better_variant: str | None = None
            elif median_difference < 0.0:
                better_variant = str(
                    first_variant
                )
            else:
                better_variant = str(
                    second_variant
                )

            instance_rows.append(
                {
                    "instance": instance_name,
                    "first_variant": first_variant,
                    "first_display_name": (
                        display_names[
                            first_variant
                        ]
                    ),
                    "second_variant": second_variant,
                    "second_display_name": (
                        display_names[
                            second_variant
                        ]
                    ),
                    "paired_runs": int(
                        len(differences)
                    ),
                    "test": "Wilcoxon signed-rank",
                    "statistic": statistic,
                    "p_value_raw": p_value,
                    "median_difference_first_minus_second": (
                        median_difference
                    ),
                    "better_variant": better_variant,
                    "rank_biserial_first_minus_second": (
                        effect_size
                    ),
                    "effect_magnitude": (
                        _effect_magnitude(
                            effect_size
                        )
                        if np.isfinite(
                            effect_size
                        )
                        else None
                    ),
                    "status": status,
                }
            )

        raw_p_values = [
            float(row["p_value_raw"])
            for row in instance_rows
        ]

        adjusted_p_values = (
            _holm_adjustment(raw_p_values)
        )

        for row, adjusted_p_value in zip(
            instance_rows,
            adjusted_p_values,
            strict=True,
        ):
            row["p_value_holm"] = (
                adjusted_p_value
            )
            row["alpha"] = (
                statistical_config.alpha
            )
            row["significant_after_holm"] = (
                bool(
                    adjusted_p_value
                    < statistical_config.alpha
                )
                if np.isfinite(
                    adjusted_p_value
                )
                else None
            )

        all_rows.extend(instance_rows)

    columns = [
        "instance",
        "first_variant",
        "first_display_name",
        "second_variant",
        "second_display_name",
        "paired_runs",
        "test",
        "statistic",
        "p_value_raw",
        "p_value_holm",
        "alpha",
        "significant_after_holm",
        "median_difference_first_minus_second",
        "better_variant",
        "rank_biserial_first_minus_second",
        "effect_magnitude",
        "status",
    ]

    return pd.DataFrame(
        all_rows,
        columns=columns,
    ).sort_values(
        by=[
            "instance",
            "p_value_holm",
            "first_variant",
            "second_variant",
        ],
        kind="stable",
        na_position="last",
    ).reset_index(drop=True)


def build_statistical_rankings(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calcula rankings medios basados en cada par instancia-semilla.

    El menor error recibe rango 1. Los empates reciben el rango medio.
    """

    required_columns = {
        "instance_name",
        "seed",
        "variant",
        "display_name",
        "optimality_gap_percent",
    }
    _require_columns(dataframe, required_columns)

    ranked = dataframe[
        [
            "instance_name",
            "seed",
            "variant",
            "display_name",
            "optimality_gap_percent",
        ]
    ].copy()

    ranked["rank"] = ranked.groupby(
        [
            "instance_name",
            "seed",
        ],
        sort=False,
    )["optimality_gap_percent"].rank(
        method="average",
        ascending=True,
    )

    instance_rankings = (
        ranked.groupby(
            [
                "instance_name",
                "variant",
                "display_name",
            ],
            sort=False,
            dropna=False,
        )["rank"]
        .agg(
            runs="count",
            mean_rank="mean",
            median_rank="median",
            std_rank=lambda series: (
                float(series.std(ddof=1))
                if len(series) > 1
                else 0.0
            ),
            best_rank="min",
            worst_rank="max",
        )
        .reset_index()
        .rename(
            columns={
                "instance_name": "scope_value",
            }
        )
    )

    instance_rankings.insert(
        0,
        "scope",
        "instance",
    )

    global_rankings = (
        ranked.groupby(
            [
                "variant",
                "display_name",
            ],
            sort=False,
            dropna=False,
        )["rank"]
        .agg(
            runs="count",
            mean_rank="mean",
            median_rank="median",
            std_rank=lambda series: (
                float(series.std(ddof=1))
                if len(series) > 1
                else 0.0
            ),
            best_rank="min",
            worst_rank="max",
        )
        .reset_index()
    )

    global_rankings.insert(
        0,
        "scope",
        "global",
    )
    global_rankings.insert(
        1,
        "scope_value",
        "all_instances",
    )

    combined = pd.concat(
        [
            instance_rankings,
            global_rankings,
        ],
        ignore_index=True,
    )

    return combined.sort_values(
        by=[
            "scope",
            "scope_value",
            "mean_rank",
            "variant",
        ],
        kind="stable",
    ).reset_index(drop=True)


def _safe_correlation(
    first_values: Sequence[float],
    second_values: Sequence[float],
    *,
    method: str,
) -> tuple[float, float, str]:
    """Calcula una correlación evitando errores por muestras constantes."""

    first = np.asarray(
        first_values,
        dtype=np.float64,
    )
    second = np.asarray(
        second_values,
        dtype=np.float64,
    )

    if len(first) < 3:
        return np.nan, np.nan, "insufficient_sample"

    if (
        np.allclose(
            first,
            first[0],
            rtol=0.0,
            atol=1e-12,
        )
        or np.allclose(
            second,
            second[0],
            rtol=0.0,
            atol=1e-12,
        )
    ):
        return np.nan, np.nan, "constant_sample"

    if method == "pearson":
        result = stats.pearsonr(
            first,
            second,
        )
    elif method == "spearman":
        result = stats.spearmanr(
            first,
            second,
        )
    else:
        raise ValueError(
            f"Método de correlación no válido: {method}."
        )

    return (
        float(result.statistic),
        float(result.pvalue),
        "computed",
    )


def build_correlations(
    dataframe: pd.DataFrame,
    *,
    statistical_config: StatisticalAnalysisConfig = (
        STATISTICAL_CONFIG
    ),
) -> pd.DataFrame:
    """
    Estudia la relación entre tiempo de ejecución y error final.

    Se calculan Pearson y Spearman por instancia y variante, y también
    globalmente por variante.
    """

    statistical_config.validate()

    required_columns = {
        "instance_name",
        "variant",
        "display_name",
        "elapsed_seconds",
        "optimality_gap_percent",
    }
    _require_columns(dataframe, required_columns)

    rows: list[dict[str, Any]] = []

    group_definitions: list[
        tuple[str, tuple[str, ...]]
    ] = [
        (
            "instance",
            (
                "instance_name",
                "variant",
                "display_name",
            ),
        ),
        (
            "global",
            (
                "variant",
                "display_name",
            ),
        ),
    ]

    for scope, group_columns in group_definitions:
        grouped = dataframe.groupby(
            list(group_columns),
            sort=False,
            dropna=False,
        )

        for group_key, group in grouped:
            if not isinstance(
                group_key,
                tuple,
            ):
                group_key = (group_key,)

            if scope == "instance":
                (
                    instance_name,
                    variant,
                    display_name,
                ) = group_key
                scope_value = instance_name
            else:
                (
                    variant,
                    display_name,
                ) = group_key
                scope_value = "all_instances"

            elapsed_times = group[
                "elapsed_seconds"
            ].to_numpy(dtype=np.float64)
            gaps = group[
                "optimality_gap_percent"
            ].to_numpy(dtype=np.float64)

            for method in (
                "pearson",
                "spearman",
            ):
                coefficient, p_value, status = (
                    _safe_correlation(
                        elapsed_times,
                        gaps,
                        method=method,
                    )
                )

                rows.append(
                    {
                        "scope": scope,
                        "scope_value": scope_value,
                        "variant": variant,
                        "display_name": display_name,
                        "runs": int(len(group)),
                        "method": method,
                        "coefficient": coefficient,
                        "p_value": p_value,
                        "alpha": (
                            statistical_config.alpha
                        ),
                        "significant": (
                            bool(
                                p_value
                                < statistical_config.alpha
                            )
                            if np.isfinite(
                                p_value
                            )
                            else None
                        ),
                        "status": status,
                    }
                )

    return pd.DataFrame(rows).sort_values(
        by=[
            "scope",
            "scope_value",
            "variant",
            "method",
        ],
        kind="stable",
    ).reset_index(drop=True)


def _build_statistical_summary_markdown(
    *,
    descriptive: pd.DataFrame,
    friedman: pd.DataFrame,
    wilcoxon: pd.DataFrame,
    rankings: pd.DataFrame,
    reporting_config: ReportingConfig,
    statistical_config: StatisticalAnalysisConfig,
) -> str:
    """Construye un informe Markdown compacto para la memoria."""

    global_rankings = rankings[
        rankings["scope"] == "global"
    ][
        [
            "variant",
            "display_name",
            "runs",
            "mean_rank",
            "median_rank",
            "std_rank",
        ]
    ].sort_values(
        by="mean_rank",
        kind="stable",
    )

    significant_wilcoxon = wilcoxon[
        wilcoxon[
            "significant_after_holm"
        ].fillna(False)
    ][
        [
            "instance",
            "first_display_name",
            "second_display_name",
            "p_value_raw",
            "p_value_holm",
            "better_variant",
            "rank_biserial_first_minus_second",
            "effect_magnitude",
        ]
    ]

    compact_descriptive = descriptive[
        [
            "instance",
            "display_name",
            "runs",
            "mean_gap_percent",
            "std_gap_percent",
            "mean_gap_ci_lower",
            "mean_gap_ci_upper",
            "success_rate_percent",
            "mean_time_seconds",
        ]
    ]

    compact_friedman = friedman[
        [
            "instance",
            "runs",
            "algorithms",
            "statistic",
            "p_value",
            "significant",
            "kendall_w",
        ]
    ]

    sections = [
        "# Resumen del análisis estadístico",
        "",
        (
            f"Nivel de significación: "
            f"`α = {statistical_config.alpha}`."
        ),
        (
            f"Nivel de confianza: "
            f"`{100.0 * statistical_config.confidence_level:.1f}%`."
        ),
        (
            "Las comparaciones entre algoritmos se realizan de forma "
            "pareada por instancia y semilla."
        ),
        "",
        "## Estadísticos descriptivos",
        "",
        dataframe_to_markdown(
            compact_descriptive,
            float_precision=(
                reporting_config.float_precision
            ),
        ),
        "",
        "## Contraste global de Friedman",
        "",
        dataframe_to_markdown(
            compact_friedman,
            float_precision=(
                reporting_config.float_precision
            ),
        ),
        "",
        "## Ranking medio global",
        "",
        dataframe_to_markdown(
            global_rankings,
            float_precision=(
                reporting_config.float_precision
            ),
        ),
        "",
        (
            "## Comparaciones Wilcoxon significativas "
            "tras la corrección de Holm"
        ),
        "",
    ]

    if len(significant_wilcoxon) == 0:
        sections.append(
            "No se detectaron diferencias significativas "
            "tras la corrección de Holm."
        )
    else:
        sections.append(
            dataframe_to_markdown(
                significant_wilcoxon,
                float_precision=(
                    reporting_config.float_precision
                ),
            )
        )

    sections.extend(
        [
            "",
            "## Interpretación de los tamaños del efecto",
            "",
            (
                "La correlación biserial por rangos se calcula sobre "
                "`primera variante - segunda variante`. Un valor "
                "negativo favorece a la primera variante y un valor "
                "positivo favorece a la segunda, dado que un error "
                "menor es mejor."
            ),
        ]
    )

    return "\n".join(sections)


def generate_statistical_artifacts(
    *,
    raw_results_path: str | Path | None = None,
    statistical_config: StatisticalAnalysisConfig = (
        STATISTICAL_CONFIG
    ),
    reporting_config: ReportingConfig = REPORTING_CONFIG,
) -> StatisticalArtifacts:
    """
    Ejecuta el análisis estadístico completo y guarda sus artefactos.
    """

    if not isinstance(
        statistical_config,
        StatisticalAnalysisConfig,
    ):
        raise TypeError(
            "statistical_config debe ser "
            "StatisticalAnalysisConfig."
        )

    if not isinstance(
        reporting_config,
        ReportingConfig,
    ):
        raise TypeError(
            "reporting_config debe ser ReportingConfig."
        )

    statistical_config.validate()
    reporting_config.validate()
    _ensure_output_directories()

    input_path = (
        RAW_RESULTS_DIR
        / DEFAULT_RAW_RESULTS_FILENAME
        if raw_results_path is None
        else Path(
            raw_results_path
        ).expanduser().resolve()
    )

    payload = load_experiment_batch(
        input_path
    )

    if payload.get(
        "schema_version"
    ) != SCHEMA_VERSION:
        raise ValueError(
            "Versión incompatible del archivo experimental."
        )

    dataframe = results_to_dataframe(
        payload
    )

    descriptive = build_descriptive_statistics(
        dataframe,
        statistical_config=statistical_config,
    )
    normality = build_normality_tests(
        dataframe,
        statistical_config=statistical_config,
    )
    friedman = build_friedman_tests(
        dataframe,
        statistical_config=statistical_config,
    )
    wilcoxon = build_wilcoxon_tests(
        dataframe,
        statistical_config=statistical_config,
    )
    rankings = build_statistical_rankings(
        dataframe
    )
    correlations = build_correlations(
        dataframe,
        statistical_config=statistical_config,
    )

    descriptive_path = (
        STATISTICS_DIR
        / DESCRIPTIVE_FILENAME
    )
    normality_path = (
        STATISTICS_DIR
        / NORMALITY_FILENAME
    )
    friedman_path = (
        STATISTICS_DIR
        / FRIEDMAN_FILENAME
    )
    wilcoxon_path = (
        STATISTICS_DIR
        / WILCOXON_FILENAME
    )
    rankings_path = (
        STATISTICS_DIR
        / RANKING_FILENAME
    )
    correlations_path = (
        STATISTICS_DIR
        / CORRELATIONS_FILENAME
    )
    json_path = (
        RAW_RESULTS_DIR
        / STATISTICAL_RESULTS_FILENAME
    )
    markdown_path = (
        TABLES_DIR
        / STATISTICAL_SUMMARY_FILENAME
    )

    float_precision = (
        reporting_config.float_precision
    )

    for table, output_path in (
        (
            descriptive,
            descriptive_path,
        ),
        (
            normality,
            normality_path,
        ),
        (
            friedman,
            friedman_path,
        ),
        (
            wilcoxon,
            wilcoxon_path,
        ),
        (
            rankings,
            rankings_path,
        ),
        (
            correlations,
            correlations_path,
        ),
    ):
        _atomic_write_dataframe(
            table,
            output_path,
            float_precision=float_precision,
        )

    statistical_payload = {
        "schema_version": (
            STATISTICS_SCHEMA_VERSION
        ),
        "source_schema_version": (
            payload["schema_version"]
        ),
        "source_created_at_utc": (
            payload.get("created_at_utc")
        ),
        "source_results_path": str(
            input_path
        ),
        "configuration": {
            "statistical_analysis": asdict(
                statistical_config
            ),
            "reporting": asdict(
                reporting_config
            ),
        },
        "results": {
            "descriptive_statistics": (
                descriptive.to_dict(
                    orient="records"
                )
            ),
            "normality_tests": (
                normality.to_dict(
                    orient="records"
                )
            ),
            "friedman_tests": (
                friedman.to_dict(
                    orient="records"
                )
            ),
            "wilcoxon_tests": (
                wilcoxon.to_dict(
                    orient="records"
                )
            ),
            "rankings": (
                rankings.to_dict(
                    orient="records"
                )
            ),
            "correlations": (
                correlations.to_dict(
                    orient="records"
                )
            ),
        },
    }

    _atomic_write_json(
        json_path,
        statistical_payload,
    )

    markdown = (
        _build_statistical_summary_markdown(
            descriptive=descriptive,
            friedman=friedman,
            wilcoxon=wilcoxon,
            rankings=rankings,
            reporting_config=reporting_config,
            statistical_config=statistical_config,
        )
    )

    _atomic_write_text(
        markdown_path,
        markdown,
    )

    return StatisticalArtifacts(
        descriptive_statistics_csv=(
            descriptive_path
        ),
        normality_tests_csv=normality_path,
        friedman_tests_csv=friedman_path,
        wilcoxon_tests_csv=wilcoxon_path,
        rankings_csv=rankings_path,
        correlations_csv=correlations_path,
        statistical_results_json=json_path,
        statistical_summary_markdown=(
            markdown_path
        ),
    )
