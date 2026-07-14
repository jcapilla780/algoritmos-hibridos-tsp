from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

import src.reporting as reporting
from config import ReportingConfig
from src.experiments import SCHEMA_VERSION, save_experiment_batch
from src.reporting import (
    ReportingArtifacts,
    build_convergence_summary,
    build_global_summary,
    build_ranking_by_instance,
    build_summary_by_instance,
    create_convergence_figures,
    create_gap_boxplots,
    create_quality_time_scatter,
    create_runtime_figures,
    dataframe_to_markdown,
    generate_reporting_artifacts,
    results_to_dataframe,
)


# ---------------------------------------------------------------------------
# Fixtures y datos auxiliares
# ---------------------------------------------------------------------------


def build_run(
    *,
    task_id: str,
    instance_name: str,
    dimension: int,
    algorithm: str,
    variant: str,
    display_name: str,
    seed: int,
    optimal_length: float,
    route_length: float,
    elapsed_seconds: float,
    initial_length: float,
    best_step: int,
    convergence_axis: str,
    best_history: list[float],
    generation_best_history: list[float] | None = None,
    generation_mean_history: list[float] | None = None,
    generation_worst_history: list[float] | None = None,
    objective_evaluations: int | None = None,
    neighborhood_evaluations: int | None = None,
    accepted_local_moves: int | None = None,
    local_search_applications: int | None = None,
    local_search_candidates: int | None = None,
    local_search_absolute_improvement: float | None = None,
) -> dict[str, Any]:
    """Construye una ejecución serializada compatible con experiments.py."""

    gap = 100.0 * (
        route_length - optimal_length
    ) / optimal_length

    absolute_improvement = initial_length - route_length

    relative_improvement = (
        100.0 * absolute_improvement / initial_length
        if initial_length != 0.0
        else 0.0
    )

    internal_route = list(range(dimension))
    node_id_route = list(range(1, dimension + 1))

    return {
        "task_id": task_id,
        "instance_name": instance_name,
        "dimension": dimension,
        "algorithm": algorithm,
        "variant": variant,
        "display_name": display_name,
        "seed": seed,
        "optimal_length": optimal_length,
        "route_length": route_length,
        "optimality_gap_percent": max(0.0, gap),
        "elapsed_seconds": elapsed_seconds,
        "initial_length": initial_length,
        "absolute_improvement": max(
            0.0,
            absolute_improvement,
        ),
        "relative_improvement_percent": max(
            0.0,
            relative_improvement,
        ),
        "best_step": best_step,
        "convergence_axis": convergence_axis,
        "best_history": best_history,
        "generation_best_history": (
            generation_best_history or []
        ),
        "generation_mean_history": (
            generation_mean_history or []
        ),
        "generation_worst_history": (
            generation_worst_history or []
        ),
        "objective_evaluations": objective_evaluations,
        "neighborhood_evaluations": neighborhood_evaluations,
        "accepted_local_moves": accepted_local_moves,
        "local_search_applications": local_search_applications,
        "local_search_candidates": local_search_candidates,
        "local_search_absolute_improvement": (
            local_search_absolute_improvement
        ),
        "internal_route": internal_route,
        "node_id_route": node_id_route,
    }


@pytest.fixture
def sample_payload() -> dict[str, Any]:
    """
    Resultados sintéticos de dos instancias, tres variantes y dos semillas.

    Los valores están elegidos para que los rankings y estadísticos puedan
    comprobarse manualmente.
    """

    results = [
        # berlin52 - 2-opt
        build_run(
            task_id="berlin52__two_opt__seed_100",
            instance_name="berlin52",
            dimension=4,
            algorithm="two_opt",
            variant="two_opt",
            display_name="2-opt",
            seed=100,
            optimal_length=100.0,
            route_length=110.0,
            elapsed_seconds=0.10,
            initial_length=140.0,
            best_step=2,
            convergence_axis="accepted_move",
            best_history=[140.0, 120.0, 110.0],
            neighborhood_evaluations=20,
            accepted_local_moves=2,
        ),
        build_run(
            task_id="berlin52__two_opt__seed_101",
            instance_name="berlin52",
            dimension=4,
            algorithm="two_opt",
            variant="two_opt",
            display_name="2-opt",
            seed=101,
            optimal_length=100.0,
            route_length=120.0,
            elapsed_seconds=0.20,
            initial_length=150.0,
            best_step=1,
            convergence_axis="accepted_move",
            best_history=[150.0, 120.0],
            neighborhood_evaluations=15,
            accepted_local_moves=1,
        ),
        # berlin52 - GA
        build_run(
            task_id="berlin52__genetic_algorithm__seed_100",
            instance_name="berlin52",
            dimension=4,
            algorithm="genetic_algorithm",
            variant="genetic_algorithm",
            display_name="Algoritmo genético",
            seed=100,
            optimal_length=100.0,
            route_length=105.0,
            elapsed_seconds=1.00,
            initial_length=130.0,
            best_step=2,
            convergence_axis="generation",
            best_history=[130.0, 115.0, 105.0],
            generation_best_history=[130.0, 115.0, 105.0],
            generation_mean_history=[140.0, 125.0, 115.0],
            generation_worst_history=[150.0, 135.0, 125.0],
            objective_evaluations=30,
        ),
        build_run(
            task_id="berlin52__genetic_algorithm__seed_101",
            instance_name="berlin52",
            dimension=4,
            algorithm="genetic_algorithm",
            variant="genetic_algorithm",
            display_name="Algoritmo genético",
            seed=101,
            optimal_length=100.0,
            route_length=115.0,
            elapsed_seconds=1.20,
            initial_length=135.0,
            best_step=2,
            convergence_axis="generation",
            best_history=[135.0, 125.0, 115.0],
            generation_best_history=[135.0, 125.0, 115.0],
            generation_mean_history=[145.0, 135.0, 125.0],
            generation_worst_history=[155.0, 145.0, 135.0],
            objective_evaluations=30,
        ),
        # berlin52 - MA
        build_run(
            task_id="berlin52__memetic_p50__seed_100",
            instance_name="berlin52",
            dimension=4,
            algorithm="memetic_algorithm",
            variant="memetic_p50",
            display_name="Algoritmo memético (pLS=0.50)",
            seed=100,
            optimal_length=100.0,
            route_length=100.0,
            elapsed_seconds=2.00,
            initial_length=130.0,
            best_step=1,
            convergence_axis="generation",
            best_history=[130.0, 100.0, 100.0],
            generation_best_history=[130.0, 100.0, 100.0],
            generation_mean_history=[140.0, 110.0, 105.0],
            generation_worst_history=[150.0, 120.0, 110.0],
            objective_evaluations=30,
            neighborhood_evaluations=50,
            accepted_local_moves=8,
            local_search_applications=10,
            local_search_candidates=20,
            local_search_absolute_improvement=40.0,
        ),
        build_run(
            task_id="berlin52__memetic_p50__seed_101",
            instance_name="berlin52",
            dimension=4,
            algorithm="memetic_algorithm",
            variant="memetic_p50",
            display_name="Algoritmo memético (pLS=0.50)",
            seed=101,
            optimal_length=100.0,
            route_length=100.0,
            elapsed_seconds=2.20,
            initial_length=132.0,
            best_step=1,
            convergence_axis="generation",
            best_history=[132.0, 100.0, 100.0],
            generation_best_history=[132.0, 100.0, 100.0],
            generation_mean_history=[142.0, 111.0, 105.0],
            generation_worst_history=[152.0, 121.0, 110.0],
            objective_evaluations=30,
            neighborhood_evaluations=55,
            accepted_local_moves=9,
            local_search_applications=11,
            local_search_candidates=20,
            local_search_absolute_improvement=42.0,
        ),
        # eil101 - 2-opt
        build_run(
            task_id="eil101__two_opt__seed_100",
            instance_name="eil101",
            dimension=5,
            algorithm="two_opt",
            variant="two_opt",
            display_name="2-opt",
            seed=100,
            optimal_length=200.0,
            route_length=230.0,
            elapsed_seconds=0.30,
            initial_length=280.0,
            best_step=2,
            convergence_axis="accepted_move",
            best_history=[280.0, 250.0, 230.0],
            neighborhood_evaluations=30,
            accepted_local_moves=2,
        ),
        build_run(
            task_id="eil101__two_opt__seed_101",
            instance_name="eil101",
            dimension=5,
            algorithm="two_opt",
            variant="two_opt",
            display_name="2-opt",
            seed=101,
            optimal_length=200.0,
            route_length=250.0,
            elapsed_seconds=0.40,
            initial_length=300.0,
            best_step=1,
            convergence_axis="accepted_move",
            best_history=[300.0, 250.0],
            neighborhood_evaluations=25,
            accepted_local_moves=1,
        ),
        # eil101 - GA
        build_run(
            task_id="eil101__genetic_algorithm__seed_100",
            instance_name="eil101",
            dimension=5,
            algorithm="genetic_algorithm",
            variant="genetic_algorithm",
            display_name="Algoritmo genético",
            seed=100,
            optimal_length=200.0,
            route_length=220.0,
            elapsed_seconds=1.50,
            initial_length=270.0,
            best_step=2,
            convergence_axis="generation",
            best_history=[270.0, 240.0, 220.0],
            generation_best_history=[270.0, 240.0, 220.0],
            generation_mean_history=[285.0, 255.0, 235.0],
            generation_worst_history=[300.0, 270.0, 250.0],
            objective_evaluations=30,
        ),
        build_run(
            task_id="eil101__genetic_algorithm__seed_101",
            instance_name="eil101",
            dimension=5,
            algorithm="genetic_algorithm",
            variant="genetic_algorithm",
            display_name="Algoritmo genético",
            seed=101,
            optimal_length=200.0,
            route_length=240.0,
            elapsed_seconds=1.70,
            initial_length=275.0,
            best_step=2,
            convergence_axis="generation",
            best_history=[275.0, 250.0, 240.0],
            generation_best_history=[275.0, 250.0, 240.0],
            generation_mean_history=[290.0, 265.0, 250.0],
            generation_worst_history=[305.0, 280.0, 260.0],
            objective_evaluations=30,
        ),
        # eil101 - MA
        build_run(
            task_id="eil101__memetic_p50__seed_100",
            instance_name="eil101",
            dimension=5,
            algorithm="memetic_algorithm",
            variant="memetic_p50",
            display_name="Algoritmo memético (pLS=0.50)",
            seed=100,
            optimal_length=200.0,
            route_length=200.0,
            elapsed_seconds=2.50,
            initial_length=270.0,
            best_step=1,
            convergence_axis="generation",
            best_history=[270.0, 200.0, 200.0],
            generation_best_history=[270.0, 200.0, 200.0],
            generation_mean_history=[285.0, 215.0, 210.0],
            generation_worst_history=[300.0, 230.0, 220.0],
            objective_evaluations=30,
            neighborhood_evaluations=60,
            accepted_local_moves=10,
            local_search_applications=10,
            local_search_candidates=20,
            local_search_absolute_improvement=65.0,
        ),
        build_run(
            task_id="eil101__memetic_p50__seed_101",
            instance_name="eil101",
            dimension=5,
            algorithm="memetic_algorithm",
            variant="memetic_p50",
            display_name="Algoritmo memético (pLS=0.50)",
            seed=101,
            optimal_length=200.0,
            route_length=210.0,
            elapsed_seconds=2.70,
            initial_length=275.0,
            best_step=1,
            convergence_axis="generation",
            best_history=[275.0, 210.0, 210.0],
            generation_best_history=[275.0, 210.0, 210.0],
            generation_mean_history=[290.0, 225.0, 220.0],
            generation_worst_history=[305.0, 240.0, 230.0],
            objective_evaluations=30,
            neighborhood_evaluations=65,
            accepted_local_moves=11,
            local_search_applications=11,
            local_search_candidates=20,
            local_search_absolute_improvement=68.0,
        ),
    ]

    return {
        "schema_version": SCHEMA_VERSION,
        "created_at_utc": "2026-07-14T08:00:00+00:00",
        "configuration": {
            "experiment": {
                "repetitions": 2,
                "base_seed": 100,
                "parallel_jobs": 1,
            },
            "genetic_algorithm": {
                "population_size": 10,
                "generations": 2,
            },
            "two_opt": {
                "initialization": "random",
                "first_improvement": True,
                "max_passes": None,
            },
            "memetic_algorithms": [
                {
                    "local_search_probability": 0.50,
                    "local_search_max_passes": 5,
                }
            ],
        },
        "results": results,
    }


@pytest.fixture
def sample_dataframe(
    sample_payload: dict[str, Any],
) -> pd.DataFrame:
    return results_to_dataframe(sample_payload)


@pytest.fixture
def temporary_reporting_directories(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, Path, Path]:
    """Redirige todos los artefactos a carpetas temporales."""

    processed_dir = tmp_path / "processed"
    tables_dir = tmp_path / "tables"
    figures_dir = tmp_path / "figures"

    monkeypatch.setattr(
        reporting,
        "PROCESSED_RESULTS_DIR",
        processed_dir,
    )
    monkeypatch.setattr(
        reporting,
        "TABLES_DIR",
        tables_dir,
    )
    monkeypatch.setattr(
        reporting,
        "FIGURES_DIR",
        figures_dir,
    )

    return processed_dir, tables_dir, figures_dir


@pytest.fixture
def reporting_config() -> ReportingConfig:
    return ReportingConfig(
        save_convergence_history=True,
        figure_dpi=80,
        float_precision=3,
    )


# ---------------------------------------------------------------------------
# Conversión a DataFrame
# ---------------------------------------------------------------------------


def test_results_to_dataframe_returns_expected_shape(
    sample_payload: dict[str, Any],
) -> None:
    dataframe = results_to_dataframe(sample_payload)

    assert len(dataframe) == 12
    assert dataframe["instance_name"].nunique() == 2
    assert dataframe["variant"].nunique() == 3


def test_results_to_dataframe_sorts_rows(
    sample_payload: dict[str, Any],
) -> None:
    reversed_payload = {
        **sample_payload,
        "results": list(
            reversed(sample_payload["results"])
        ),
    }

    dataframe = results_to_dataframe(reversed_payload)

    sorted_copy = dataframe.sort_values(
        by=["instance_name", "variant", "seed"],
        kind="stable",
    ).reset_index(drop=True)

    pd.testing.assert_frame_equal(
        dataframe,
        sorted_copy,
    )


def test_results_to_dataframe_converts_numeric_columns(
    sample_payload: dict[str, Any],
) -> None:
    payload = {
        **sample_payload,
        "results": [
            {
                **result,
                "seed": str(result["seed"]),
                "route_length": str(result["route_length"]),
            }
            for result in sample_payload["results"]
        ],
    }

    dataframe = results_to_dataframe(payload)

    assert pd.api.types.is_numeric_dtype(
        dataframe["seed"]
    )
    assert pd.api.types.is_numeric_dtype(
        dataframe["route_length"]
    )


def test_results_to_dataframe_rejects_wrong_schema(
    sample_payload: dict[str, Any],
) -> None:
    payload = {
        **sample_payload,
        "schema_version": "0.0",
    }

    with pytest.raises(
        ValueError,
        match="Versión de esquema incompatible",
    ):
        results_to_dataframe(payload)


@pytest.mark.parametrize(
    "results",
    [
        None,
        {},
        [],
    ],
)
def test_results_to_dataframe_requires_non_empty_results(
    sample_payload: dict[str, Any],
    results: object,
) -> None:
    payload = {
        **sample_payload,
        "results": results,
    }

    with pytest.raises(
        ValueError,
        match="lista no vacía",
    ):
        results_to_dataframe(payload)


def test_results_to_dataframe_rejects_missing_column(
    sample_payload: dict[str, Any],
) -> None:
    result = dict(sample_payload["results"][0])
    result.pop("route_length")

    payload = {
        **sample_payload,
        "results": [
            result,
            *sample_payload["results"][1:],
        ],
    }

    with pytest.raises(
        ValueError,
        match="route_length",
    ):
        results_to_dataframe(payload)


def test_results_to_dataframe_rejects_duplicate_task_ids(
    sample_payload: dict[str, Any],
) -> None:
    duplicated = [
        dict(result)
        for result in sample_payload["results"]
    ]
    duplicated[1]["task_id"] = duplicated[0]["task_id"]

    payload = {
        **sample_payload,
        "results": duplicated,
    }

    with pytest.raises(
        ValueError,
        match="task_id duplicados",
    ):
        results_to_dataframe(payload)


def test_results_to_dataframe_rejects_non_finite_mandatory_value(
    sample_payload: dict[str, Any],
) -> None:
    results = [
        dict(result)
        for result in sample_payload["results"]
    ]
    results[0]["elapsed_seconds"] = np.inf

    payload = {
        **sample_payload,
        "results": results,
    }

    with pytest.raises(
        ValueError,
        match="elapsed_seconds",
    ):
        results_to_dataframe(payload)


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------


def test_dataframe_to_markdown_generates_table() -> None:
    dataframe = pd.DataFrame(
        {
            "algorithm": ["GA", "MA"],
            "gap": [1.23456, 0.0],
        }
    )

    markdown = dataframe_to_markdown(
        dataframe,
        float_precision=2,
    )

    assert "| algorithm | gap |" in markdown
    assert "| --- | --- |" in markdown
    assert "| GA | 1.23 |" in markdown
    assert "| MA | 0.00 |" in markdown


def test_dataframe_to_markdown_escapes_pipes_and_newlines() -> None:
    dataframe = pd.DataFrame(
        {
            "text": [
                "A|B",
                "linea 1\nlinea 2",
            ]
        }
    )

    markdown = dataframe_to_markdown(dataframe)

    assert r"A\|B" in markdown
    assert "linea 1 linea 2" in markdown


def test_dataframe_to_markdown_handles_missing_values() -> None:
    dataframe = pd.DataFrame(
        {
            "value": [1.0, np.nan],
        }
    )

    markdown = dataframe_to_markdown(dataframe)

    assert "| 1.0000 |" in markdown
    assert "|  |" in markdown


def test_dataframe_to_markdown_requires_dataframe() -> None:
    with pytest.raises(TypeError, match="DataFrame"):
        dataframe_to_markdown(
            None  # type: ignore[arg-type]
        )


def test_dataframe_to_markdown_rejects_negative_precision() -> None:
    dataframe = pd.DataFrame({"value": [1.0]})

    with pytest.raises(ValueError, match="float_precision"):
        dataframe_to_markdown(
            dataframe,
            float_precision=-1,
        )


# ---------------------------------------------------------------------------
# Resumen por instancia
# ---------------------------------------------------------------------------


def test_build_summary_by_instance_creates_expected_rows(
    sample_dataframe: pd.DataFrame,
) -> None:
    summary = build_summary_by_instance(
        sample_dataframe
    )

    assert len(summary) == 6
    assert summary["instance"].nunique() == 2
    assert summary["variant"].nunique() == 3


def test_summary_by_instance_calculates_gap_statistics(
    sample_dataframe: pd.DataFrame,
) -> None:
    summary = build_summary_by_instance(
        sample_dataframe
    )

    row = summary[
        (summary["instance"] == "berlin52")
        & (summary["variant"] == "two_opt")
    ].iloc[0]

    assert row["runs"] == 2
    assert row["mean_gap_percent"] == pytest.approx(15.0)
    assert row["median_gap_percent"] == pytest.approx(15.0)
    assert row["min_gap_percent"] == pytest.approx(10.0)
    assert row["max_gap_percent"] == pytest.approx(20.0)
    assert row["std_gap_percent"] == pytest.approx(
        np.std([10.0, 20.0], ddof=1)
    )
    assert row["q1_gap_percent"] == pytest.approx(12.5)
    assert row["q3_gap_percent"] == pytest.approx(17.5)
    assert row["iqr_gap_percent"] == pytest.approx(5.0)


def test_summary_by_instance_calculates_success_rate(
    sample_dataframe: pd.DataFrame,
) -> None:
    summary = build_summary_by_instance(
        sample_dataframe
    )

    berlin_memetic = summary[
        (summary["instance"] == "berlin52")
        & (summary["variant"] == "memetic_p50")
    ].iloc[0]

    eil_memetic = summary[
        (summary["instance"] == "eil101")
        & (summary["variant"] == "memetic_p50")
    ].iloc[0]

    assert (
        berlin_memetic["success_rate_percent"]
        == pytest.approx(100.0)
    )
    assert (
        eil_memetic["success_rate_percent"]
        == pytest.approx(50.0)
    )


def test_summary_by_instance_calculates_runtime_statistics(
    sample_dataframe: pd.DataFrame,
) -> None:
    summary = build_summary_by_instance(
        sample_dataframe
    )

    row = summary[
        (summary["instance"] == "berlin52")
        & (summary["variant"] == "genetic_algorithm")
    ].iloc[0]

    assert row["mean_time_seconds"] == pytest.approx(1.10)
    assert row["median_time_seconds"] == pytest.approx(1.10)
    assert row["std_time_seconds"] == pytest.approx(
        np.std([1.0, 1.2], ddof=1)
    )


def test_summary_by_instance_sorts_best_quality_first(
    sample_dataframe: pd.DataFrame,
) -> None:
    summary = build_summary_by_instance(
        sample_dataframe
    )

    berlin_rows = summary[
        summary["instance"] == "berlin52"
    ]

    assert (
        berlin_rows.iloc[0]["variant"]
        == "memetic_p50"
    )


def test_summary_by_instance_uses_zero_std_for_single_run(
    sample_dataframe: pd.DataFrame,
) -> None:
    single_run = sample_dataframe.iloc[[0]].copy()

    summary = build_summary_by_instance(single_run)

    assert summary.iloc[0]["std_gap_percent"] == pytest.approx(0.0)
    assert summary.iloc[0]["std_time_seconds"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Resumen global y ranking
# ---------------------------------------------------------------------------


def test_build_global_summary_creates_one_row_per_variant(
    sample_dataframe: pd.DataFrame,
) -> None:
    summary = build_global_summary(sample_dataframe)

    assert len(summary) == 3
    assert set(summary["variant"]) == {
        "two_opt",
        "genetic_algorithm",
        "memetic_p50",
    }


def test_global_summary_calculates_instance_balanced_gap(
    sample_dataframe: pd.DataFrame,
) -> None:
    summary = build_global_summary(sample_dataframe)

    two_opt = summary[
        summary["variant"] == "two_opt"
    ].iloc[0]

    # berlin52: 15 %, eil101: 20 %
    assert (
        two_opt["mean_instance_gap_percent"]
        == pytest.approx(17.5)
    )


def test_global_summary_calculates_total_time(
    sample_dataframe: pd.DataFrame,
) -> None:
    summary = build_global_summary(sample_dataframe)

    genetic = summary[
        summary["variant"] == "genetic_algorithm"
    ].iloc[0]

    assert genetic["total_time_seconds"] == pytest.approx(
        1.0 + 1.2 + 1.5 + 1.7
    )


def test_global_summary_sorts_best_variant_first(
    sample_dataframe: pd.DataFrame,
) -> None:
    summary = build_global_summary(sample_dataframe)

    assert summary.iloc[0]["variant"] == "memetic_p50"


def test_build_ranking_by_instance_assigns_expected_ranks(
    sample_dataframe: pd.DataFrame,
) -> None:
    summary = build_summary_by_instance(
        sample_dataframe
    )
    ranking = build_ranking_by_instance(summary)

    for instance_name in ("berlin52", "eil101"):
        instance_ranking = ranking[
            ranking["instance"] == instance_name
        ]

        assert instance_ranking["rank"].tolist() == [1, 2, 3]
        assert (
            instance_ranking.iloc[0]["variant"]
            == "memetic_p50"
        )


def test_ranking_contains_only_selected_columns(
    sample_dataframe: pd.DataFrame,
) -> None:
    summary = build_summary_by_instance(
        sample_dataframe
    )
    ranking = build_ranking_by_instance(summary)

    assert list(ranking.columns) == [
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


# ---------------------------------------------------------------------------
# Convergencia
# ---------------------------------------------------------------------------


def test_build_convergence_summary_creates_expected_groups(
    sample_dataframe: pd.DataFrame,
) -> None:
    convergence = build_convergence_summary(
        sample_dataframe
    )

    assert set(convergence["convergence_axis"]) == {
        "accepted_move",
        "generation",
    }

    assert set(convergence["variant"]) == {
        "two_opt",
        "genetic_algorithm",
        "memetic_p50",
    }


def test_convergence_summary_pads_short_histories(
    sample_dataframe: pd.DataFrame,
) -> None:
    convergence = build_convergence_summary(
        sample_dataframe
    )

    berlin_two_opt = convergence[
        (convergence["instance"] == "berlin52")
        & (convergence["variant"] == "two_opt")
    ].sort_values("step")

    assert berlin_two_opt["step"].tolist() == [0, 1, 2]

    # Segunda ejecución: [150, 120] se prolonga como [150, 120, 120].
    # En el paso 2 la media es (110 + 120) / 2 = 115.
    assert (
        berlin_two_opt.iloc[2]["mean_length"]
        == pytest.approx(115.0)
    )
    assert (
        berlin_two_opt.iloc[2]["mean_gap_percent"]
        == pytest.approx(15.0)
    )


def test_convergence_summary_calculates_standard_deviation(
    sample_dataframe: pd.DataFrame,
) -> None:
    convergence = build_convergence_summary(
        sample_dataframe
    )

    berlin_ga_step_zero = convergence[
        (convergence["instance"] == "berlin52")
        & (convergence["variant"] == "genetic_algorithm")
        & (convergence["step"] == 0)
    ].iloc[0]

    expected_gaps = [30.0, 35.0]

    assert (
        berlin_ga_step_zero["std_gap_percent"]
        == pytest.approx(
            np.std(expected_gaps, ddof=1)
        )
    )


def test_convergence_summary_rejects_invalid_history(
    sample_dataframe: pd.DataFrame,
) -> None:
    invalid = sample_dataframe.copy()
    invalid.at[0, "best_history"] = "invalid"

    with pytest.raises(
        ValueError,
        match="secuencia",
    ):
        build_convergence_summary(invalid)


def test_convergence_summary_rejects_empty_history(
    sample_dataframe: pd.DataFrame,
) -> None:
    invalid = sample_dataframe.copy()
    invalid.at[0, "best_history"] = []

    with pytest.raises(
        ValueError,
        match="vacíos",
    ):
        build_convergence_summary(invalid)


def test_convergence_summary_rejects_inconsistent_optima(
    sample_dataframe: pd.DataFrame,
) -> None:
    invalid = sample_dataframe.copy()

    mask = (
        (invalid["instance_name"] == "berlin52")
        & (invalid["variant"] == "two_opt")
    )
    selected_indices = invalid.index[mask].tolist()
    invalid.at[selected_indices[0], "optimal_length"] = 101.0

    with pytest.raises(
        ValueError,
        match="óptimos inconsistentes",
    ):
        build_convergence_summary(invalid)


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------


def assert_figure_files(
    paths: tuple[Path, ...],
) -> None:
    """Comprueba que las figuras existen y no están vacías."""

    assert len(paths) > 0

    for path in paths:
        assert path.is_file()
        assert path.stat().st_size > 0
        assert path.suffix in {".png", ".svg", ".pdf"}


def test_create_gap_boxplots_generates_all_formats(
    sample_dataframe: pd.DataFrame,
    temporary_reporting_directories: tuple[
        Path,
        Path,
        Path,
    ],
    reporting_config: ReportingConfig,
) -> None:
    paths = create_gap_boxplots(
        sample_dataframe,
        reporting_config=reporting_config,
    )

    # Dos instancias × tres formatos.
    assert len(paths) == 6
    assert_figure_files(paths)


def test_create_runtime_figures_generates_all_formats(
    sample_dataframe: pd.DataFrame,
    temporary_reporting_directories: tuple[
        Path,
        Path,
        Path,
    ],
    reporting_config: ReportingConfig,
) -> None:
    summary = build_summary_by_instance(
        sample_dataframe
    )

    paths = create_runtime_figures(
        summary,
        reporting_config=reporting_config,
    )

    assert len(paths) == 6
    assert_figure_files(paths)


def test_create_quality_time_scatter_generates_all_formats(
    sample_dataframe: pd.DataFrame,
    temporary_reporting_directories: tuple[
        Path,
        Path,
        Path,
    ],
    reporting_config: ReportingConfig,
) -> None:
    summary = build_summary_by_instance(
        sample_dataframe
    )

    paths = create_quality_time_scatter(
        summary,
        reporting_config=reporting_config,
    )

    assert len(paths) == 6
    assert_figure_files(paths)


def test_create_convergence_figures_separates_axes(
    sample_dataframe: pd.DataFrame,
    temporary_reporting_directories: tuple[
        Path,
        Path,
        Path,
    ],
    reporting_config: ReportingConfig,
) -> None:
    convergence = build_convergence_summary(
        sample_dataframe
    )

    paths = create_convergence_figures(
        convergence,
        reporting_config=reporting_config,
    )

    # Dos instancias × dos tipos de eje × tres formatos.
    assert len(paths) == 12
    assert_figure_files(paths)

    names = {path.stem for path in paths}

    assert "convergence_berlin52_generations" in names
    assert "convergence_berlin52_accepted_moves" in names
    assert "convergence_eil101_generations" in names
    assert "convergence_eil101_accepted_moves" in names


def test_figure_functions_require_reporting_config(
    sample_dataframe: pd.DataFrame,
) -> None:
    with pytest.raises(
        TypeError,
        match="ReportingConfig",
    ):
        create_gap_boxplots(
            sample_dataframe,
            reporting_config=None,  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# ReportingArtifacts
# ---------------------------------------------------------------------------


def test_reporting_artifacts_accepts_unique_paths(
    tmp_path: Path,
) -> None:
    artifacts = ReportingArtifacts(
        individual_results_csv=tmp_path / "individual.csv",
        summary_by_instance_csv=tmp_path / "summary.csv",
        global_summary_csv=tmp_path / "global.csv",
        ranking_csv=tmp_path / "ranking.csv",
        convergence_csv=tmp_path / "convergence.csv",
        summary_by_instance_markdown=tmp_path / "summary.md",
        global_summary_markdown=tmp_path / "global.md",
        ranking_markdown=tmp_path / "ranking.md",
        figure_paths=(
            tmp_path / "figure.png",
        ),
    )

    assert (
        artifacts.individual_results_csv.name
        == "individual.csv"
    )


def test_reporting_artifacts_rejects_duplicate_paths(
    tmp_path: Path,
) -> None:
    duplicated = tmp_path / "duplicated.csv"

    with pytest.raises(
        ValueError,
        match="rutas duplicadas",
    ):
        ReportingArtifacts(
            individual_results_csv=duplicated,
            summary_by_instance_csv=duplicated,
            global_summary_csv=tmp_path / "global.csv",
            ranking_csv=tmp_path / "ranking.csv",
            convergence_csv=tmp_path / "convergence.csv",
            summary_by_instance_markdown=tmp_path / "summary.md",
            global_summary_markdown=tmp_path / "global.md",
            ranking_markdown=tmp_path / "ranking.md",
            figure_paths=(),
        )


# ---------------------------------------------------------------------------
# Generación completa de artefactos
# ---------------------------------------------------------------------------


def test_generate_reporting_artifacts_creates_all_outputs(
    sample_payload: dict[str, Any],
    tmp_path: Path,
    temporary_reporting_directories: tuple[
        Path,
        Path,
        Path,
    ],
    reporting_config: ReportingConfig,
) -> None:
    raw_path = tmp_path / "raw" / "experiment_results.json"
    raw_path.parent.mkdir(parents=True)

    raw_path.write_text(
        json.dumps(
            sample_payload,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    artifacts = generate_reporting_artifacts(
        raw_results_path=raw_path,
        reporting_config=reporting_config,
    )

    expected_files = (
        artifacts.individual_results_csv,
        artifacts.summary_by_instance_csv,
        artifacts.global_summary_csv,
        artifacts.ranking_csv,
        artifacts.convergence_csv,
        artifacts.summary_by_instance_markdown,
        artifacts.global_summary_markdown,
        artifacts.ranking_markdown,
        *artifacts.figure_paths,
    )

    for path in expected_files:
        assert path.is_file()
        assert path.stat().st_size > 0

    assert len(artifacts.figure_paths) == 30


def test_generate_reporting_artifacts_exports_expected_tables(
    sample_payload: dict[str, Any],
    tmp_path: Path,
    temporary_reporting_directories: tuple[
        Path,
        Path,
        Path,
    ],
    reporting_config: ReportingConfig,
) -> None:
    raw_path = tmp_path / "raw_results.json"
    raw_path.write_text(
        json.dumps(sample_payload),
        encoding="utf-8",
    )

    artifacts = generate_reporting_artifacts(
        raw_results_path=raw_path,
        reporting_config=reporting_config,
    )

    individual = pd.read_csv(
        artifacts.individual_results_csv
    )
    summary = pd.read_csv(
        artifacts.summary_by_instance_csv
    )
    global_summary = pd.read_csv(
        artifacts.global_summary_csv
    )
    ranking = pd.read_csv(
        artifacts.ranking_csv
    )
    convergence = pd.read_csv(
        artifacts.convergence_csv
    )

    assert len(individual) == 12
    assert len(summary) == 6
    assert len(global_summary) == 3
    assert len(ranking) == 6
    assert len(convergence) > 0

    assert "best_history" not in individual.columns
    assert "internal_route" not in individual.columns
    assert "node_id_route" not in individual.columns


def test_generate_reporting_artifacts_writes_markdown_tables(
    sample_payload: dict[str, Any],
    tmp_path: Path,
    temporary_reporting_directories: tuple[
        Path,
        Path,
        Path,
    ],
    reporting_config: ReportingConfig,
) -> None:
    raw_path = tmp_path / "raw_results.json"
    raw_path.write_text(
        json.dumps(sample_payload),
        encoding="utf-8",
    )

    artifacts = generate_reporting_artifacts(
        raw_results_path=raw_path,
        reporting_config=reporting_config,
    )

    summary_text = (
        artifacts.summary_by_instance_markdown.read_text(
            encoding="utf-8"
        )
    )
    global_text = (
        artifacts.global_summary_markdown.read_text(
            encoding="utf-8"
        )
    )
    ranking_text = (
        artifacts.ranking_markdown.read_text(
            encoding="utf-8"
        )
    )

    assert "| instance |" in summary_text
    assert "| algorithm |" in global_text
    assert "| instance | dimension | rank |" in ranking_text


def test_generate_reporting_artifacts_requires_existing_json(
    tmp_path: Path,
    temporary_reporting_directories: tuple[
        Path,
        Path,
        Path,
    ],
    reporting_config: ReportingConfig,
) -> None:
    with pytest.raises(FileNotFoundError):
        generate_reporting_artifacts(
            raw_results_path=tmp_path / "missing.json",
            reporting_config=reporting_config,
        )


def test_generate_reporting_artifacts_requires_valid_config(
    sample_payload: dict[str, Any],
    tmp_path: Path,
    temporary_reporting_directories: tuple[
        Path,
        Path,
        Path,
    ],
) -> None:
    raw_path = tmp_path / "raw_results.json"
    raw_path.write_text(
        json.dumps(sample_payload),
        encoding="utf-8",
    )

    with pytest.raises(
        TypeError,
        match="ReportingConfig",
    ):
        generate_reporting_artifacts(
            raw_results_path=raw_path,
            reporting_config=None,  # type: ignore[arg-type]
        )

