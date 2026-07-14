from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import tsplib95


Route = np.ndarray


@dataclass(frozen=True, slots=True)
class TSPProblem:
    """
    Representación interna de una instancia simétrica del TSP.

    Las rutas utilizan índices consecutivos entre 0 y n_cities - 1,
    independientemente de los identificadores originales de TSPLIB.
    """

    name: str
    dimension: int
    node_ids: tuple[int, ...]
    distance_matrix: np.ndarray
    source_path: Path

    def __post_init__(self) -> None:
        if self.dimension <= 1:
            raise ValueError("Una instancia TSP debe contener al menos dos ciudades.")

        if len(self.node_ids) != self.dimension:
            raise ValueError(
                "El número de identificadores de nodo no coincide con la dimensión."
            )

        expected_shape = (self.dimension, self.dimension)
        if self.distance_matrix.shape != expected_shape:
            raise ValueError(
                "La matriz de distancias debe tener forma "
                f"{expected_shape}, pero tiene {self.distance_matrix.shape}."
            )

        if not np.all(np.isfinite(self.distance_matrix)):
            raise ValueError("La matriz de distancias contiene valores no finitos.")

        if np.any(self.distance_matrix < 0):
            raise ValueError("La matriz de distancias contiene valores negativos.")

        if not np.allclose(np.diag(self.distance_matrix), 0.0):
            raise ValueError("La diagonal de la matriz de distancias debe ser cero.")

        if not np.allclose(
            self.distance_matrix,
            self.distance_matrix.T,
            rtol=0.0,
            atol=1e-12,
        ):
            raise ValueError(
                "La implementación experimental requiere instancias TSP simétricas."
            )

        # Evita modificaciones accidentales durante los experimentos.
        self.distance_matrix.setflags(write=False)

    @property
    def indices(self) -> np.ndarray:
        """Devuelve los índices internos de todas las ciudades."""

        return np.arange(self.dimension, dtype=np.int64)

    @property
    def id_to_index(self) -> dict[int, int]:
        """Relaciona cada identificador TSPLIB con su índice interno."""

        return {
            node_id: index
            for index, node_id in enumerate(self.node_ids)
        }

    def validate_route(self, route: Sequence[int] | np.ndarray) -> None:
        """
        Comprueba que una ruta sea una permutación válida de todas las ciudades.

        La ciudad inicial no debe repetirse al final. El cierre del ciclo se
        incorpora automáticamente al calcular la longitud.
        """

        route_array = np.asarray(route)

        if route_array.ndim != 1:
            raise ValueError("La ruta debe ser un vector unidimensional.")

        if len(route_array) != self.dimension:
            raise ValueError(
                f"La ruta debe contener {self.dimension} ciudades, "
                f"pero contiene {len(route_array)}."
            )

        if not np.issubdtype(route_array.dtype, np.integer):
            if not np.all(np.equal(route_array, np.floor(route_array))):
                raise ValueError("Los índices de la ruta deben ser enteros.")
            route_array = route_array.astype(np.int64)

        if np.any(route_array < 0) or np.any(route_array >= self.dimension):
            raise ValueError(
                f"Todos los índices deben estar entre 0 y {self.dimension - 1}."
            )

        if np.unique(route_array).size != self.dimension:
            raise ValueError(
                "La ruta debe contener cada ciudad exactamente una vez."
            )

    def route_length(
        self,
        route: Sequence[int] | np.ndarray,
        *,
        validate: bool = True,
    ) -> float:
        """
        Calcula la longitud total de un circuito Hamiltoniano.

        El recorrido se cierra automáticamente conectando la última ciudad
        con la primera.
        """

        route_array = np.asarray(route, dtype=np.int64)

        if validate:
            self.validate_route(route_array)

        next_cities = np.roll(route_array, -1)
        return float(
            self.distance_matrix[route_array, next_cities].sum(
                dtype=np.float64
            )
        )

    def random_route(self, rng: np.random.Generator) -> Route:
        """Genera una permutación aleatoria válida."""

        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng debe ser una instancia de numpy.random.Generator.")

        return rng.permutation(self.dimension).astype(np.int64, copy=False)

    def nearest_neighbor_route(
        self,
        start_city: int = 0,
    ) -> Route:
        """
        Construye una ruta mediante la heurística del vecino más cercano.

        En caso de empate se elige el índice interno más pequeño, por lo que
        el resultado es determinista para una ciudad inicial dada.
        """

        if not 0 <= start_city < self.dimension:
            raise ValueError(
                f"start_city debe estar entre 0 y {self.dimension - 1}."
            )

        route = np.empty(self.dimension, dtype=np.int64)
        unvisited = np.ones(self.dimension, dtype=bool)

        current = start_city
        route[0] = current
        unvisited[current] = False

        for position in range(1, self.dimension):
            candidate_indices = np.flatnonzero(unvisited)
            candidate_distances = self.distance_matrix[
                current,
                candidate_indices,
            ]

            # np.argmin devuelve la primera posición en caso de empate.
            selected_position = int(np.argmin(candidate_distances))
            current = int(candidate_indices[selected_position])

            route[position] = current
            unvisited[current] = False

        return route

    def internal_route_to_node_ids(
        self,
        route: Sequence[int] | np.ndarray,
    ) -> tuple[int, ...]:
        """Convierte una ruta interna a identificadores originales de TSPLIB."""

        route_array = np.asarray(route, dtype=np.int64)
        self.validate_route(route_array)

        return tuple(self.node_ids[index] for index in route_array)

    def node_ids_to_internal_route(
        self,
        node_route: Iterable[int],
    ) -> Route:
        """Convierte identificadores TSPLIB en una ruta interna."""

        node_sequence = tuple(int(node_id) for node_id in node_route)
        mapping = self.id_to_index

        try:
            route = np.fromiter(
                (mapping[node_id] for node_id in node_sequence),
                dtype=np.int64,
                count=len(node_sequence),
            )
        except KeyError as exc:
            raise ValueError(
                f"El identificador {exc.args[0]} no pertenece a la instancia."
            ) from exc

        self.validate_route(route)
        return route


def _build_distance_matrix(
    problem: tsplib95.models.StandardProblem,
    node_ids: tuple[int, ...],
) -> np.ndarray:
    """
    Construye la matriz empleando ``get_weight`` de tsplib95.

    De esta manera se respetan las reglas de redondeo y los tipos de distancia
    definidos por TSPLIB, en lugar de recalcular distancias euclídeas manualmente.
    """

    dimension = len(node_ids)
    matrix = np.empty((dimension, dimension), dtype=np.float64)

    for i, source_id in enumerate(node_ids):
        for j in range(i, dimension):
            target_id = node_ids[j]

            if i == j:
                weight = 0.0
            else:
                weight = float(problem.get_weight(source_id, target_id))

            matrix[i, j] = weight
            matrix[j, i] = weight

    return matrix


def load_tsp_problem(path: str | Path) -> TSPProblem:
    """
    Carga una instancia simétrica de TSPLIB.

    Parameters
    ----------
    path:
        Ruta al archivo ``.tsp``.

    Returns
    -------
    TSPProblem
        Instancia preparada para los algoritmos experimentales.
    """

    instance_path = Path(path).expanduser().resolve()

    if not instance_path.is_file():
        raise FileNotFoundError(
            f"No se encuentra el archivo de instancia: {instance_path}"
        )

    try:
        problem = tsplib95.load(str(instance_path))
    except Exception as exc:
        raise ValueError(
            f"No se ha podido leer la instancia TSPLIB: {instance_path}"
        ) from exc

    if problem.dimension is None:
        raise ValueError("La instancia no declara su dimensión.")

    dimension = int(problem.dimension)
    node_ids = tuple(int(node_id) for node_id in problem.get_nodes())

    if len(node_ids) != dimension:
        raise ValueError(
            "El número de nodos leído no coincide con la dimensión declarada: "
            f"{len(node_ids)} frente a {dimension}."
        )

    distance_matrix = _build_distance_matrix(problem, node_ids)

    return TSPProblem(
        name=str(problem.name or instance_path.stem),
        dimension=dimension,
        node_ids=node_ids,
        distance_matrix=distance_matrix,
        source_path=instance_path,
    )


def load_optimal_tour(
    path: str | Path,
    problem: TSPProblem,
) -> Route:
    """
    Carga un recorrido ``.opt.tour`` y lo convierte a índices internos.

    Algunos archivos pueden repetir al final la ciudad inicial. Esa repetición
    se elimina antes de validar la permutación.
    """

    tour_path = Path(path).expanduser().resolve()

    if not tour_path.is_file():
        raise FileNotFoundError(
            f"No se encuentra el archivo de recorrido óptimo: {tour_path}"
        )

    try:
        tour_problem = tsplib95.load(str(tour_path))
    except Exception as exc:
        raise ValueError(
            f"No se ha podido leer el recorrido TSPLIB: {tour_path}"
        ) from exc

    tours = list(tour_problem.tours or [])

    if len(tours) != 1:
        raise ValueError(
            "El archivo debe contener exactamente un recorrido, "
            f"pero contiene {len(tours)}."
        )

    node_route = [int(node_id) for node_id in tours[0]]

    if (
        len(node_route) == problem.dimension + 1
        and node_route[0] == node_route[-1]
    ):
        node_route.pop()

    return problem.node_ids_to_internal_route(node_route)


def calculate_optimality_gap(
    route_length: float,
    optimal_length: float,
) -> float:
    """
    Calcula el error porcentual respecto al óptimo conocido.

    gap (%) = 100 * (longitud - óptimo) / óptimo
    """

    if not np.isfinite(route_length):
        raise ValueError("route_length debe ser un valor finito.")

    if not np.isfinite(optimal_length) or optimal_length <= 0:
        raise ValueError("optimal_length debe ser finito y positivo.")

    gap = 100.0 * (route_length - optimal_length) / optimal_length

    # Se toleran desviaciones numéricas diminutas, pero no resultados
    # sustancialmente mejores que un óptimo certificado.
    if gap < -1e-9:
        raise ValueError(
            "La longitud indicada es menor que el óptimo conocido. "
            "Comprueba la métrica, el archivo TSPLIB y el valor de referencia."
        )

    return max(0.0, float(gap))