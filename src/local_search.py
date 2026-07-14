from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Sequence

import numpy as np

from src.tsp import Route, TSPProblem


@dataclass(frozen=True, slots=True)
class TwoOptResult:
    """
    Resultado de una ejecución de búsqueda local 2-opt.

    Attributes
    ----------
    route:
        Mejor recorrido obtenido, representado mediante índices internos.
    initial_length:
        Longitud del recorrido antes de comenzar la búsqueda local.
    length:
        Longitud del recorrido final.
    passes:
        Número de exploraciones del vecindario realizadas.
    accepted_moves:
        Número de movimientos 2-opt aceptados.
    evaluated_moves:
        Número total de movimientos candidatos evaluados.
    convergence_history:
        Longitud inicial seguida de la longitud obtenida después de cada
        movimiento aceptado.
    """

    route: Route
    initial_length: float
    length: float
    passes: int
    accepted_moves: int
    evaluated_moves: int
    convergence_history: tuple[float, ...]

    def __post_init__(self) -> None:
        if self.route.ndim != 1:
            raise ValueError("route debe ser un vector unidimensional.")

        if not np.issubdtype(self.route.dtype, np.integer):
            raise TypeError("route debe contener índices enteros.")

        if not np.isfinite(self.initial_length):
            raise ValueError("initial_length debe ser finito.")

        if not np.isfinite(self.length):
            raise ValueError("length debe ser finito.")

        if self.passes < 0:
            raise ValueError("passes no puede ser negativo.")

        if self.accepted_moves < 0:
            raise ValueError("accepted_moves no puede ser negativo.")

        if self.evaluated_moves < 0:
            raise ValueError("evaluated_moves no puede ser negativo.")

        if len(self.convergence_history) != self.accepted_moves + 1:
            raise ValueError(
                "convergence_history debe contener la longitud inicial y una "
                "entrada adicional por cada movimiento aceptado."
            )

        if not all(
            np.isfinite(value)
            for value in self.convergence_history
        ):
            raise ValueError(
                "convergence_history contiene valores no finitos."
            )

        if not np.isclose(
            self.convergence_history[0],
            self.initial_length,
            rtol=0.0,
            atol=1e-9,
        ):
            raise ValueError(
                "El primer valor de convergence_history debe coincidir con "
                "initial_length."
            )

        if not np.isclose(
            self.convergence_history[-1],
            self.length,
            rtol=0.0,
            atol=1e-9,
        ):
            raise ValueError(
                "El último valor de convergence_history debe coincidir con "
                "length."
            )

        history = np.asarray(
            self.convergence_history,
            dtype=np.float64,
        )

        if np.any(np.diff(history) > 1e-9):
            raise ValueError(
                "convergence_history no puede contener incrementos de longitud."
            )

        # La dataclass es inmutable, pero un ndarray seguiría siendo modificable.
        # Se desactiva la escritura para proteger el resultado experimental.
        self.route.setflags(write=False)

    @property
    def absolute_improvement(self) -> float:
        """Devuelve la reducción absoluta de longitud obtenida."""

        return float(self.initial_length - self.length)

    @property
    def relative_improvement(self) -> float:
        """Devuelve la mejora porcentual respecto a la longitud inicial."""

        if self.initial_length == 0.0:
            return 0.0

        return float(
            100.0
            * (self.initial_length - self.length)
            / self.initial_length
        )


def _validate_move_indices(
    dimension: int,
    start: int,
    end: int,
) -> None:
    """Valida los índices que delimitan un movimiento 2-opt."""

    if isinstance(start, bool) or not isinstance(
        start,
        (int, np.integer),
    ):
        raise TypeError("start debe ser un número entero.")

    if isinstance(end, bool) or not isinstance(
        end,
        (int, np.integer),
    ):
        raise TypeError("end debe ser un número entero.")

    start = int(start)
    end = int(end)

    if not 0 <= start < dimension:
        raise ValueError(
            f"start debe estar entre 0 y {dimension - 1}."
        )

    if not 0 <= end < dimension:
        raise ValueError(
            f"end debe estar entre 0 y {dimension - 1}."
        )

    if start >= end:
        raise ValueError("Debe cumplirse start < end.")

    segment_length = end - start + 1

    if segment_length > dimension - 2:
        raise ValueError(
            "Un movimiento 2-opt debe invertir entre 2 y "
            "dimension - 2 ciudades."
        )


def _iter_two_opt_moves(
    dimension: int,
) -> Iterator[tuple[int, int]]:
    """
    Genera todos los movimientos 2-opt no redundantes.

    El movimiento invierte el segmento cerrado ``[start, end]``. Se excluyen
    segmentos de longitud uno, así como inversiones de ``dimension - 1`` o de
    todas las ciudades, porque no modifican el circuito en un TSP simétrico.
    """

    if dimension < 4:
        return

    maximum_segment_length = dimension - 2

    for start in range(dimension - 1):
        maximum_end = min(
            dimension - 1,
            start + maximum_segment_length - 1,
        )

        for end in range(start + 1, maximum_end + 1):
            yield start, end


def _two_opt_delta_unchecked(
    problem: TSPProblem,
    route: Route,
    start: int,
    end: int,
) -> float:
    """
    Calcula en tiempo constante el cambio producido por un movimiento 2-opt.

    El segmento ``route[start:end + 1]`` se invierte. Para un TSP simétrico,
    las aristas internas conservan su coste, por lo que únicamente es
    necesario evaluar las dos aristas eliminadas y las dos añadidas.
    """

    previous_city = int(route[start - 1])
    first_city = int(route[start])
    last_city = int(route[end])
    next_city = int(route[(end + 1) % problem.dimension])

    removed_cost = (
        problem.distance_matrix[previous_city, first_city]
        + problem.distance_matrix[last_city, next_city]
    )
    added_cost = (
        problem.distance_matrix[previous_city, last_city]
        + problem.distance_matrix[first_city, next_city]
    )

    return float(added_cost - removed_cost)


def two_opt_delta(
    problem: TSPProblem,
    route: Sequence[int] | np.ndarray,
    start: int,
    end: int,
    *,
    validate: bool = True,
) -> float:
    """
    Calcula la variación de longitud de un movimiento 2-opt.

    Un valor negativo indica que el movimiento mejora la ruta.

    Parameters
    ----------
    problem:
        Instancia simétrica del TSP.
    route:
        Recorrido sobre el que se evalúa el movimiento.
    start:
        Primera posición del segmento que se invertirá.
    end:
        Última posición del segmento que se invertirá.
    validate:
        Si es ``True``, valida la ruta y los índices antes del cálculo.

    Returns
    -------
    float
        Diferencia ``longitud_nueva - longitud_actual``.
    """

    if not isinstance(problem, TSPProblem):
        raise TypeError("problem debe ser una instancia de TSPProblem.")

    route_array = np.asarray(route, dtype=np.int64)

    if validate:
        problem.validate_route(route_array)
        _validate_move_indices(
            problem.dimension,
            start,
            end,
        )

    return _two_opt_delta_unchecked(
        problem,
        route_array,
        int(start),
        int(end),
    )


def apply_two_opt_move(
    route: Sequence[int] | np.ndarray,
    start: int,
    end: int,
    *,
    validate: bool = True,
) -> Route:
    """
    Aplica un movimiento 2-opt sin modificar la ruta original.

    Parameters
    ----------
    route:
        Recorrido que se desea modificar.
    start:
        Primera posición del segmento que se invertirá.
    end:
        Última posición del segmento que se invertirá.
    validate:
        Si es ``True``, valida la dimensionalidad, los valores y los índices.

    Returns
    -------
    Route
        Nueva ruta con el segmento ``[start, end]`` invertido.
    """

    route_array = np.asarray(route)

    if validate:
        if route_array.ndim != 1:
            raise ValueError("La ruta debe ser un vector unidimensional.")

        if not np.issubdtype(route_array.dtype, np.number):
            raise TypeError("La ruta debe contener valores numéricos.")

        if not np.all(np.isfinite(route_array)):
            raise ValueError("La ruta contiene valores no finitos.")

        if not np.issubdtype(route_array.dtype, np.integer):
            if not np.all(
                np.equal(route_array, np.floor(route_array))
            ):
                raise ValueError(
                    "La ruta debe contener únicamente índices enteros."
                )

        dimension = len(route_array)

        if dimension < 4:
            raise ValueError(
                "Un movimiento 2-opt requiere al menos cuatro ciudades."
            )

        _validate_move_indices(dimension, start, end)

    result = route_array.astype(np.int64, copy=True)
    result[int(start):int(end) + 1] = result[
        int(start):int(end) + 1
    ][::-1]

    return result


def two_opt_search(
    problem: TSPProblem,
    initial_route: Sequence[int] | np.ndarray,
    *,
    first_improvement: bool = True,
    max_passes: int | None = None,
    improvement_tolerance: float = 1e-12,
) -> TwoOptResult:
    """
    Mejora una ruta mediante búsqueda local 2-opt.

    En la estrategia ``first_improvement`` se acepta el primer movimiento
    mejorante encontrado y se reinicia la exploración del vecindario. En
    ``best_improvement`` se evalúa el vecindario completo y se aplica el mejor
    movimiento disponible.

    Parameters
    ----------
    problem:
        Instancia simétrica del TSP.
    initial_route:
        Ruta inicial válida.
    first_improvement:
        Si es ``True``, utiliza first improvement. Si es ``False``, utiliza
        best improvement.
    max_passes:
        Número máximo de exploraciones del vecindario. ``None`` permite
        continuar hasta alcanzar un óptimo local 2-opt.
    improvement_tolerance:
        Umbral numérico. Un movimiento sólo se considera mejorante cuando su
        delta es menor que ``-improvement_tolerance``.

    Returns
    -------
    TwoOptResult
        Resultado completo de la búsqueda local.
    """

    if not isinstance(problem, TSPProblem):
        raise TypeError("problem debe ser una instancia de TSPProblem.")

    if not isinstance(first_improvement, bool):
        raise TypeError("first_improvement debe ser booleano.")

    if max_passes is not None:
        if isinstance(max_passes, bool) or not isinstance(
            max_passes,
            (int, np.integer),
        ):
            raise TypeError("max_passes debe ser un número entero o None.")

        if max_passes <= 0:
            raise ValueError("max_passes debe ser positivo o None.")

        max_passes = int(max_passes)

    if not np.isfinite(improvement_tolerance):
        raise ValueError("improvement_tolerance debe ser finito.")

    if improvement_tolerance < 0.0:
        raise ValueError(
            "improvement_tolerance no puede ser negativo."
        )

    route = np.asarray(initial_route, dtype=np.int64).copy()
    problem.validate_route(route)

    initial_length = problem.route_length(
        route,
        validate=False,
    )
    current_length = initial_length

    convergence_history: list[float] = [initial_length]
    passes = 0
    accepted_moves = 0
    evaluated_moves = 0

    # En instancias con menos de cuatro ciudades no existe ningún movimiento
    # 2-opt no redundante.
    if problem.dimension < 4:
        return TwoOptResult(
            route=route,
            initial_length=initial_length,
            length=initial_length,
            passes=0,
            accepted_moves=0,
            evaluated_moves=0,
            convergence_history=(initial_length,),
        )

    while max_passes is None or passes < max_passes:
        passes += 1

        selected_move: tuple[int, int] | None = None
        selected_delta = 0.0

        for start, end in _iter_two_opt_moves(problem.dimension):
            delta = _two_opt_delta_unchecked(
                problem,
                route,
                start,
                end,
            )
            evaluated_moves += 1

            if delta >= -improvement_tolerance:
                continue

            if first_improvement:
                selected_move = (start, end)
                selected_delta = delta
                break

            if (
                selected_move is None
                or delta < selected_delta
            ):
                selected_move = (start, end)
                selected_delta = delta

        if selected_move is None:
            break

        start, end = selected_move
        route[start:end + 1] = route[start:end + 1][::-1]

        current_length += selected_delta
        accepted_moves += 1
        convergence_history.append(float(current_length))

    # Se recalcula al final para eliminar cualquier acumulación de error
    # numérico producida por las actualizaciones mediante deltas.
    final_length = problem.route_length(
        route,
        validate=False,
    )

    convergence_history[-1] = final_length

    return TwoOptResult(
        route=route,
        initial_length=initial_length,
        length=final_length,
        passes=passes,
        accepted_moves=accepted_moves,
        evaluated_moves=evaluated_moves,
        convergence_history=tuple(convergence_history),
    )


def solve_two_opt(
    problem: TSPProblem,
    rng: np.random.Generator,
    *,
    initialization: str = "random",
    first_improvement: bool = True,
    max_passes: int | None = None,
    nearest_neighbor_start_city: int = 0,
    improvement_tolerance: float = 1e-12,
) -> TwoOptResult:
    """
    Construye una solución inicial y la mejora mediante 2-opt.

    Parameters
    ----------
    problem:
        Instancia simétrica del TSP.
    rng:
        Generador aleatorio utilizado cuando la inicialización es aleatoria.
    initialization:
        Estrategia de inicialización. Valores admitidos: ``"random"`` y
        ``"nearest_neighbor"``.
    first_improvement:
        Estrategia de exploración del vecindario.
    max_passes:
        Número máximo de exploraciones del vecindario.
    nearest_neighbor_start_city:
        Ciudad inicial utilizada por la heurística del vecino más cercano.
    improvement_tolerance:
        Umbral numérico para aceptar mejoras.

    Returns
    -------
    TwoOptResult
        Resultado completo de la búsqueda local.
    """

    if not isinstance(problem, TSPProblem):
        raise TypeError("problem debe ser una instancia de TSPProblem.")

    if not isinstance(rng, np.random.Generator):
        raise TypeError(
            "rng debe ser una instancia de numpy.random.Generator."
        )

    valid_initializations = {
        "random",
        "nearest_neighbor",
    }

    if initialization not in valid_initializations:
        raise ValueError(
            f"Inicialización no válida: {initialization}. "
            f"Valores permitidos: {sorted(valid_initializations)}."
        )

    if initialization == "random":
        initial_route = problem.random_route(rng)
    else:
        initial_route = problem.nearest_neighbor_route(
            start_city=nearest_neighbor_start_city,
        )

    return two_opt_search(
        problem=problem,
        initial_route=initial_route,
        first_improvement=first_improvement,
        max_passes=max_passes,
        improvement_tolerance=improvement_tolerance,
    )