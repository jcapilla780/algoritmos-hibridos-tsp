# Metaheurísticos híbridos para el Travelling Salesman Problem

Proyecto desarrollado para la asignatura **Resolución de problemas con metaheurísticos** del **Máster Universitario en Investigación en Inteligencia Artificial (UIMP)**.

El objetivo del trabajo es implementar y evaluar una estrategia híbrida para el **Travelling Salesman Problem (TSP)**, comparando el rendimiento de:

- Búsqueda local **2-opt**.
- Algoritmo Genético (GA).
- Algoritmo Memético (GA + 2-opt).

La evaluación experimental se realiza utilizando instancias oficiales de **TSPLIB** y analiza la calidad de las soluciones, el tiempo de ejecución, la estabilidad, la convergencia y la significación estadística de los resultados.

---

# Características

- Implementación completamente en Python.
- Arquitectura modular y reutilizable.
- Código tipado y documentado.
- Diseño reproducible mediante semillas.
- Framework para ejecución automática de experimentos.
- Generación automática de tablas y figuras.
- Análisis estadístico mediante pruebas no paramétricas.
- Más de un centenar de pruebas unitarias.

---

# Estructura del proyecto

```

experimento_tsp/
├── data/
│   ├── instances/
│   └── optimal_tours/
├── src/
│    ├── __init__.py
│   ├── tsp.py
│   ├── operators.py
│   ├── local_search.py
│   ├── genetic_algorithm.py
│   ├── memetic_algorithm.py
│   ├── experiments.py
│   ├── reporting.py
│   └── statistics.py
├── tests/
├── results/
├── config.py
├── run_experiments.py
├── generate_report.py
├── generate_statistics.py
└── README.md

````

---

# Algoritmos implementados

## 2-opt

Búsqueda local basada en intercambios de aristas.

## Algoritmo Genético

Características principales:

- selección por torneo;
- cruce Ordered Crossover (OX);
- mutación Swap;
- elitismo;
- población de tamaño fijo.

## Algoritmo Memético

Extiende el algoritmo genético incorporando una búsqueda local 2-opt sobre una fracción de los descendientes.

Se estudian tres configuraciones diferentes de intensidad de búsqueda local.

---

# Instancias utilizadas

Instancias oficiales de TSPLIB:

- berlin52
- eil101
- kroA100

---

# Métricas evaluadas

Para cada algoritmo se registran automáticamente:

- longitud de la ruta;
- error porcentual respecto al óptimo;
- tiempo de ejecución;
- mejora obtenida;
- convergencia;
- estabilidad entre ejecuciones.

---

# Análisis estadístico

El proyecto incorpora un análisis estadístico completo de los resultados experimentales mediante:

- estadísticos descriptivos;
- intervalos de confianza;
- test de normalidad de Shapiro-Wilk;
- test de Friedman;
- comparaciones pareadas mediante Wilcoxon;
- corrección de Holm;
- tamaño del efecto mediante correlación biserial por rangos;
- rankings medios de los algoritmos.

---

# Instalación

Crear un entorno virtual:

```bash
python -m venv myvenv
````

Activarlo:

**Windows**

```bash
myvenv\Scripts\activate
```

**Linux / macOS**

```bash
source myvenv/bin/activate
```

Instalar las dependencias:

```bash
pip install -r requirements.txt
```

---

# Ejecución de experimentos

Ejecutar el conjunto completo de experimentos:

```bash
python run_experiments.py --yes
```

---

# Generación de tablas y figuras

```bash
python generate_report.py
```

---

# Generación del análisis estadístico

```bash
python generate_statistics.py
```

---

# Pruebas unitarias

Ejecutar todos los tests:

```bash
pytest -v
```

---

# Reproducibilidad

Todos los experimentos son completamente reproducibles mediante semillas pseudoaleatorias configurables desde `config.py`.

---

# Autor

Trabajo realizado por **Javier Manuel Capilla Romerosa**.

---

# Licencia

Proyecto desarrollado exclusivamente con fines docentes y de investigación.


