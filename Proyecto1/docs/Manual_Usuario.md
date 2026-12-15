# Manual de Usuario — GhostPredict

Bienvenido a **GhostPredict**, una aplicación interactiva en Streamlit para auditar datos de partidas simuladas de Pac-Man, explorar patrones, entrenar clasificadores y estimar el riesgo de perder una vida en los próximos 10 turnos.

---

## 1. Cómo iniciar la aplicación

1. Abre una terminal dentro de la carpeta `Proyecto1/`.
2. Activa tu entorno virtual:
   ```bash
   source .venv/bin/activate
   ```
3. Ejecuta la aplicación:
   ```bash
   streamlit run app.py
   ```
4. Se abrirá automáticamente en tu navegador en `http://localhost:8501`.

---

## 2. Recorrido por las 5 vistas de la aplicación

### Vista 1: Datos
Permite verificar que los 6 archivos originales (`games.csv`, `game_metadata.csv`, `pacman_states.csv`, `ghost_states.csv`, `game_events.csv`, `maze_layouts.json`) estén presentes en la carpeta indicada, ejecutar la limpieza e integración y revisar:
* Tabla **Antes vs. Después** por archivo (duplicados eliminados, errores anulados y claves repetidas = `0`).
* Resumen de trazabilidad de la integración.
* Vista previa de los estados integrados.

> *[Espacio para captura de pantalla de la Vista 1 — Datos]*

---

### Vista 2: Exploración (EDA)
Muestra estadísticas y gráficas calculadas dinámicamente sobre el conjunto de entrenamiento (`70%` de las partidas):
* Distribución de la variable objetivo (`0 = Sobrevive`, `1 = Pierde vida`).
* Tasa de pérdida de vida (%) por `estrategia` o `mapa_id`.
* Histogramas comparativos por clase para variables numéricas (ej. `dist_bfs_amenaza_min`, `tiempo_poder`).
* Matriz de correlaciones y botón para calcular el ranking cuantitativo de importancia de variables.

> *[Espacio para captura de pantalla de la Vista 2 — Exploración]*

---

### Vista 3: Entrenamiento
Permite elegir entre los 3 clasificadores supervisados (**Regresión Logística**, **Árbol de Decisión** y **Random Forest**), ajustar sus hiperparámetros y umbral de decisión, entrenar en vivo viendo la barra de progreso y tiempo transcurrido, y opcionalmente guardar el modelo recién entrenado como el modelo activo (`models/modelo_final.joblib`).

> *[Espacio para captura de pantalla de la Vista 3 — Entrenamiento]*

---

### Vista 4: Evaluación
Carga automáticamente el modelo activo (`models/modelo_final.joblib`) y la tabla de experimentos (`reports/resultados_experimentos.csv`) para mostrar:
* Tarjetas con `Accuracy`, `Precision`, `Recall`, `F1-Score` y `ROC-AUC` en Prueba (Test).
* Matrices de confusión de Validación y Prueba.
* Análisis de % de error por mapa y por estrategia.
* Tabla comparativa de las 4 etapas y los 3 modelos.
* Botones para descargar los resultados en **`.CSV`** y el reporte completo en **`.PDF`**.

> *[Espacio para captura de pantalla de la Vista 4 — Evaluación]*

---

### Vista 5: Predicción (Laberinto interactivo)
Esta vista utiliza el modelo guardado en disco **sin necesidad de reentrenar**:
1. Selecciona el mapa (`M01` a `M05`) y configura `estrategia`, `prob_mov_fantasma` y `agresividad`.
2. Ajusta las coordenadas `(X, Y)` y dirección de Pac-Man, así como `vidas`, `tiempo_poder`, `comida_restante`, `pildoras_restantes`, `puntuacion`, `dist_comida` y `dist_pildora`.
3. Configura las coordenadas `(X, Y)`, dirección y estado (`normal` o `vulnerable`) de los 4 fantasmas (`Blinky`, `Pinky`, `Inky`, `Clyde`). Los fantasmas pueden compartir la misma casilla.
4. Observa cómo el tablero `15x13` de la izquierda se actualiza en vivo (los fantasmas vulnerables se pintan en azul).
5. Presiona **"Estimar riesgo de perder una vida"**.

> *[Espacio para captura de pantalla de la Vista 5 — Predicción]*

---

## 3. Cómo interpretar el resultado de riesgo

* **Clase `1 — Pierde una vida` (alerta roja):** La probabilidad estimada superó el umbral activo (`0.50`). Indica un escenario de alto riesgo durante los próximos 10 turnos.
* **Clase `0 — Sin pérdida de vida` (verde):** La probabilidad quedó por debajo del umbral activo.
* **Importante:** La probabilidad estimada refleja patrones aprendidos del simulador educativo y **no garantiza el resultado futuro**, ya que las transiciones siguientes incluyen comportamiento estocástico.

---

## 4. Solución de errores comunes

| Mensaje o problema | Causa | Cómo resolverlo |
| :--- | :--- | :--- |
| *"Pac-Man / Fantasma en (x, y) está sobre una pared '#'"* | La coordenada elegida cae en un bloque azul oscuro (pared) del mapa. | Cambia `X` o `Y` a una celda oscura con puntito `.` (por ejemplo `(1, 1)` siempre es pasillo). |
| *"Si comida_restante es 0, dist_comida debe ser -1"* | Incoherencia entre cantidad de recurso restante y su distancia. | Si pones `comida_restante = 0` (o `pildoras_restantes = 0`), coloca `-1` en su distancia correspondiente (y viceversa). |
| *"No se encontró `models/modelo_final.joblib`"* | Aún no se ha ejecutado el script de entrenamiento. | Ejecuta `python3 src/modelos.py` en la terminal dentro de `Proyecto1/`. |
| *"Error de carga: faltan los siguientes archivos"* | La ruta ingresada en la Vista 1 no contiene los 6 archivos originales. | Verifica que `Proyecto1/data/raw/` contenga los 5 `.csv` y `maze_layouts.json`. |
