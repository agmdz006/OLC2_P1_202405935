# GhostPredict — Proyecto 1 (OLC2 · Escuela de Vacaciones, diciembre 2026)

Sistema de aprendizaje supervisado (clasificación binaria) para estimar el riesgo de que Pac-Man pierda al menos una vida durante las próximas diez transiciones (`t+1` a `t+10`) a partir de un estado observado `(partida_id, turno)` en un entorno simulado 2D.

---

## 1. Requisitos

* **Python 3.10+** (probado en Python 3.12)
* Dependencias fijadas en `requirements.txt` (`numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, `joblib`, `streamlit`, `fpdf2`).
* Funciona 100% de manera local sin GPU ni APIs externas.

---

## 2. Estructura de carpetas

```text
Proyecto1/
├── app.py                   # Aplicación web interactiva en Streamlit (5 vistas)
├── requirements.txt         # Dependencias fijadas
├── README.md                # Guía de instalación y ejecución
├── data/
│   ├── raw/                 # Copia intacta de los 6 archivos originales (CSV + JSON)
│   └── processed/           # Datos integrados y con ingeniería de características
├── src/
│   ├── auditoria.py         # Auditoría inicial de calidad en los CSV crudos
│   ├── laberinto.py         # Carga de mapas, validación de paredes '#', Manhattan y BFS
│   ├── limpieza.py          # Limpieza, normalización y reporte Antes vs. Después
│   ├── integracion.py       # Aplanamiento de fantasmas/eventos y unión sin fuga
│   ├── caracteristicas.py   # Partición agrupada 70/15/15 e ingeniería de características
│   ├── eda_seleccion.py     # EDA sobre entrenamiento y ranking cuantitativo de variables
│   ├── modelos.py           # 3 clasificadores, 4 etapas, GroupKFold y persistencia
│   └── reportes.py          # Gráfica de laberinto 15x13, matriz de confusión y PDF
├── models/
│   └── modelo_final.joblib  # Pipeline ganador entrenado + umbral + metadatos
├── reports/
│   ├── resultados_experimentos.csv
│   └── reporte_evaluacion.pdf
├── tests/
│   └── test_basico.py       # Pruebas de validación de mapa, partición e inferencia
└── docs/
    ├── Manual_Tecnico.md    # Decisiones técnicas, tablas y análisis de métricas
    └── Manual_Usuario.md    # Flujo de uso de la aplicación e interpretación
```

---

## 3. Instalación

Ubicado dentro de la carpeta `Proyecto1/`:

```bash
# 1. Crear entorno virtual
python3 -m venv .venv

# 2. Activar el entorno virtual (Linux / macOS)
source .venv/bin/activate

# 3. Instalar dependencias fijadas
pip install -r requirements.txt
```

---

## 4. Comandos de ejecución (Pipeline completo)

Primero hay que asegurarnos de tener la copia original de los 6 archivos (`games.csv`, `game_metadata.csv`, `pacman_states.csv`, `ghost_states.csv`, `game_events.csv`, `maze_layouts.json`) dentro de `Proyecto1/data/raw/` y el entorno `.venv` activado:

```bash
# 1. Auditoría inicial de calidad en los datos crudos
python3 src/auditoria.py

# 2. Prueba de carga de mapas, validación de paredes y BFS
python3 src/laberinto.py

# 3. Limpieza de los 5 CSV y reporte Antes vs. Después
python3 src/limpieza.py

# 4. Integración de las 6 fuentes sin producto cartesiano ni fuga futura
python3 src/integracion.py

# 5. Partición agrupada (70/15/15 por partida) e ingeniería de características
python3 src/caracteristicas.py

# 6. Análisis exploratorio (EDA) y ranking cuantitativo de variables en entrenamiento
python3 src/eda_seleccion.py

# 7. Entrenamiento de los 3 modelos, 4 etapas, GroupKFold y guardado en models/modelo_final.joblib
python3 src/modelos.py

# 8. Ejecutar pruebas automáticas de validación, partición, persistencia e inferencia
python3 tests/test_basico.py
```

---

## 5. Persistencia e inferencia (Aplicación interactiva)

El modelo ganador y todas sus transformaciones (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`, orden de columnas y umbral óptimo) quedan guardados en `models/modelo_final.joblib`. La aplicación realiza predicciones **sin reentrenar**.

Para lanzar la interfaz gráfica en Streamlit:

```bash
streamlit run app.py
```

Al abrir el navegador tendremos disponibles las 5 vistas:
1. **Datos:** Carga, validación de archivos, integración y resumen Antes/Después.
2. **Exploración (EDA):** Gráficas dinámicas, correlaciones e importancia de variables sobre entrenamiento.
3. **Entrenamiento:** Selección de modelo, hiperparámetros, ejecución en vivo y guardado opcional.
4. **Evaluación:** Métricas en Validación y Prueba, matriz de confusión, tabla de 4 etapas y descarga en `.CSV` / `.PDF`.
5. **Predicción:** Laberinto interactivo `15x13`, validación estricta contra paredes `#`, probabilidad estimada y clase predicha.

---

## 6. Documentación adicional

* [Manual Técnico](docs/Manual_Tecnico.md)
* [Manual de Usuario](docs/Manual_Usuario.md)
