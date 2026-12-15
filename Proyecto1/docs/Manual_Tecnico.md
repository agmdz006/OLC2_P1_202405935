# Manual Técnico — GhostPredict

**Curso:** Organización de Lenguajes y Compiladores 2 (OLC2)  
**Proyecto:** Proyecto 1 — Aprendizaje Supervisado (Clasificación Binaria)  
**Semilla global de reproducibilidad:** `42`

---

## 1. Definición del problema y unidad de predicción

GhostPredict estima la probabilidad de que Pac-Man pierda al menos una vida durante las diez transiciones posteriores (`t+1` a `t+10` inclusive) a partir de un estado observado del laberinto.

* **Unidad de predicción:** Una observación de una partida identificada por la clave compuesta `(partida_id, turno)`.
* **Variable objetivo (`pierde_vida`):** `1` si ocurre al menos una muerte en `(t, t+10]`; `0` en caso contrario. Esta etiqueta se conserva intacta y nunca se modifica ni se usa para derivar entradas.
* **Alcance y limitaciones:** Los datos son sintéticos y provienen de un simulador 2D educativo con estrategias programadas (`aleatorio`, `recolector`, `evasivo`, `hibrido`); el modelo representa ese simulador y no jugadores humanos ni el videojuego comercial.

---

## 2. Integración de fuentes y trazabilidad (Sección A.1)

Se conservaron intactas las 6 fuentes originales en `data/raw/`. Antes de integrar, se eliminaron duplicados exactos, se normalizaron las identidades de los personajes y se verificó que las claves primarias quedaran con **`0` duplicados** en los 5 CSV.

### Estrategia para evitar producto cartesiano y fuga temporal
1. **Tabla base (`pacman_states.csv`):** 1 fila por `(partida_id, turno)`.
2. **Aplanamiento de `ghost_states.csv`:** Las 4 filas por turno (`Blinky`, `Pinky`, `Inky`, `Clyde`) se filtraron individualmente, se renombraron con su prefijo (`blinky_x`, `blinky_y`, `blinky_dir`, `blinky_estado`, etc.) y se unieron horizontalmente por `(partida_id, turno)`.
3. **Agregación causal de `game_events.csv`:** Se construyó la línea de tiempo ordenada por `(partida_id, turno)` y se calcularon conteos acumulados (`cumsum`) únicamente de eventos ya ocurridos (`turno_evento <= turno`), sin multiplicar filas ni mirar eventos futuros.
4. **Unión de `games.csv` y `game_metadata.csv`:** Como tienen cardinalidad `1:1` por `partida_id`, se unieron con `LEFT JOIN` sobre `partida_id`. Se excluyeron de inmediato las 4 columnas futuras de `games.csv` (`turnos_finales`, `puntuacion_final`, `vidas_finales`, `resultado_final`).

### Resumen de trazabilidad
| Métrica de integración | Resultado |
| :--- | :---: |
| Estados crudos en `pacman_states.csv` | `142,381` |
| Estados descartados por duplicado exacto | `4,147` |
| Estados integrados conservados | `138,234` |
| Partidas únicas | `1,530` |
| Claves `(partida_id, turno)` duplicadas al final | `0` |
| Estados sin correspondencia en `ghost_states`, `games` o `game_metadata` | `0` |
| Columnas futuras excluidas | `turnos_finales`, `puntuacion_final`, `vidas_finales`, `resultado_final` |

---

## 3. Auditoría, limpieza y validación (Sección A.2)

### Errores detectados y estrategia justificada
* **Duplicados exactos:** Eliminados antes de cualquier unión para no sesgar conteos ni duplicar estados en Train/Val/Test.
* **Formatos mixtos rescatados (determinísticos):**
  * Textos con espacios/mayúsculas (`" RECOLECTOR "`, `" AZUL"`, `" o "`, `" PACMAN "`): normalizados con `.strip()` y `.lower()`/`.upper()`.
  * Faltas de ortografía en `estado_fantasma` (`"nomral"`, `"vulnreable"`): corregidas a `"normal"` y `"vulnerable"`.
  * Números con unidades pegadas (`"0 turnos"`, `"6 bloques"`, `"3 bloques"`, `"10 pts"`): se removió la unidad textual y se convirtió a `float`.
  * `poder_activo` mezclado (`"Sí"`, `"No"`, `"0"`, `"1"`): unificado a `1.0` y `0.0`.
* **Valores imposibles y coordenadas contra paredes `#`:**
  * `prob_mov_fantasma = 1.5` (dominio `{0.5, 0.7, 0.9}`), `volumen = 180` (máx `100`), `pacman_x = 999` (máx `14`), `ghost_y = -3` (mín `0`), `vidas = -5` (rango `1–3`), `puntuacion = 99999999`, `comida_restante = -15` (rango `0` a comida máxima del mapa: `81–83`), y coordenadas `(x, y)` que caen sobre una pared `#` de `maze_layouts.json`.
  * **Decisión:** Se marcaron como `np.nan` en lugar de eliminar la observación completa o imputar con estadísticas globales. ¿Por qué? Para conservar la mayor cantidad de estados válidos sin modificar etiquetas ni introducir fuga de información; la imputación estadística (`SimpleImputer`) se ajusta **únicamente** dentro del conjunto de entrenamiento.
  * **Rescate determinístico en `movimientos_validos = 8`:** Cuando las coordenadas `(pacman_x, pacman_y)` eran válidas en el mapa, se recalculó el número exacto de vecinos transitables (`1–4`) sin usar información de otras filas.
* **Valores especiales conservados:** El valor `-1` en `dist_comida` y `dist_pildora` **no** se trató como error, ya que indica ausencia de comida o píldoras en el tablero.

### Reporte Antes vs. Después por fuente
| Archivo | Filas antes | Duplicados quitados | Filas después | Nulos antes | Errores anulados/corregidos | Nulos después | Claves repetidas |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `games.csv` | 1,575 | 45 | 1,530 | 40 | 45 | 83 | 0 |
| `game_metadata.csv` | 1,575 | 45 | 1,530 | 62 | 30 | 91 | 0 |
| `pacman_states.csv` | 142,381 | 4,147 | 138,234 | 13,085 | 7,462 | 18,570 | 0 |
| `ghost_states.csv` | 569,524 | 16,588 | 552,936 | 6,846 | 4,976 | 11,611 | 0 |
| `game_events.csv` | 40,393 | 1,176 | 39,217 | 0 | 0 | 0 | 0 |

---

## 4. Partición agrupada y prevención de fuga de información

Para evitar que estados consecutivos de una misma partida aparecieran simultáneamente en entrenamiento y evaluación, se dividió por **partidas completas (`partida_id`)** con proporción **70% / 15% / 15%** y semilla `42`:

| Conjunto | Partidas | Estados (filas) | Traslape de partidas con otros conjuntos |
| :--- | :---: | :---: | :---: |
| Entrenamiento (Train) | 1,071 | 97,062 | 0 |
| Validación (Val) | 229 | 20,664 | 0 |
| Prueba interna (Test) | 230 | 20,508 | 0 |
| **Total** | **1,530** | **138,234** | **0** |

**Reglas anti-fuga aplicadas:**
1. El EDA y la selección de características se ejecutaron exclusivamente sobre `Train`.
2. Todas las transformaciones (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) viven dentro de un `Pipeline` de Scikit-learn ajustado (`.fit()`) únicamente en `Train` (y dentro de cada fold de `GroupKFold`).
3. No se aplicó sobremuestreo a Validación ni Prueba.
4. `Test` se mantuvo reservado y se evaluó una sola vez sin reajustar hiperparámetros ni umbral.

---

## 5. Análisis Exploratorio de Datos (EDA sobre Entrenamiento)

* **Distribución de la variable objetivo (`pierde_vida`):**
  * Clase `0` (Sobrevive): `65,805` estados (**`67.8%`**).
  * Clase `1` (Pierde vida): `31,257` estados (**`32.2%`**).
  * *Conclusión:* Existe un desbalance moderado (~2:1). Un clasificador base que predice siempre `0` obtiene `67.8%` de Accuracy pero `0.00` de F1, por lo que `F1-Score` y `ROC-AUC` son más informativos que Accuracy por sí sola.
* **Riesgo por mapa:** `M04` presenta la mayor tasa de pérdida de vida (`39.43%`), seguido de `M01` (`32.59%`), `M02` (`31.10%`), `M05` (`30.26%`) y `M03` (`29.61%`).
* **Riesgo por estrategia:** `recolector` es la más riesgosa (`39.03%`), seguida de `aleatorio` (`35.34%`), `evasivo` (`30.58%`) e `hibrido` (`26.39%`).
* **Comparación de promedios por clase (`0` vs `1`):**
  * `dist_bfs_min`: `7.781` (sobrevive) vs **`4.011`** (muere).
  * `amenazas_cercanas_bfs`: `0.219` (sobrevive) vs **`0.947`** (muere).
  * `tiempo_poder`: `1.381` (sobrevive) vs **`0.113`** (muere).
  * `volumen` (`50.019` vs `49.888`) y `ruido_aleatorio` (`0.492` vs `0.487`) son prácticamente idénticos en ambas clases, confirmando ausencia de señal predictiva.

---

## 6. Ingeniería y selección de características (Secciones B.2 y B.3)

### Ingeniería de características (reutilizada exactamente igual en inferencia)
1. **Distancias Manhattan vs. BFS:** Se implementó distancia Manhattan (`|x1-x2| + |y1-y2|`) y camino mínimo real mediante BFS (cola FIFO `deque` respetando paredes `#`) entre Pac-Man y cada uno de los 4 fantasmas. En Train, `dist_man_min` promedia `5.20` frente a `dist_bfs_min` de `6.57` (Manhattan subestima el camino real en `1.37` pasos promedio).
2. **Características nuevas justificadas:**
   * `dist_bfs_amenaza_min` y `dist_man_amenaza_min`: distancia mínima **solo hacia fantasmas en estado `normal`**. Cuando todos los fantasmas están `vulnerable` (sin amenaza activa), se asigna el valor centinela documentado **`99.0`**.
   * `amenazas_cercanas_bfs`: número de fantasmas `normal` a distancia BFS `<= 4`.
   * `num_fantasmas_vulnerables`: cantidad de fantasmas vulnerables (`0–4`).
   * `prop_comida_restante`: `comida_restante / comida_maxima_del_mapa` (`0.0–1.0`).
   * `dist_comida_segura` y `dist_pildora_segura`: reemplazan `-1` por **`99.0`** para que modelos lineales no interpreten `-1` como "recurso muy cercano".
   * `ratio_bfs_manhattan_min`: `dist_bfs_min / (dist_man_min + 1)` para medir la protección ofrecida por paredes intermedias.

### Comparación experimental Manhattan vs. BFS (Validación, Random Forest)
| Representación | F1 (Val) | ROC-AUC (Val) |
| :--- | :---: | :---: |
| Solo Manhattan | 0.7218 | 0.9065 |
| **Solo BFS (rodeando paredes)** | **0.7285** | **0.9071** |
| Manhattan + BFS + Extras | 0.7254 | 0.9057 |

BFS supera a Manhattan al capturar la geometría real de los pasillos y paredes del laberinto.

### Selección de características (evidencia cuantitativa + criterio técnico)
Se evaluó correlación de Pearson e importancia en un Random Forest de diagnóstico en `Train`:
* **Variables descartadas y justificación:**
  * *Fuga futura:* `turnos_finales`, `puntuacion_final`, `vidas_finales`, `resultado_final`.
  * *Identificadores / semillas (solo metadatos):* `partida_id`, `turno`, `semilla_simulacion`, `codigo_sesion`.
  * *Ruido sintético (`game_metadata.csv`):* `tema_visual`, `volumen`, `resolucion`, `control`, `ruido_aleatorio`, `idioma` (importancias `< 0.0022` y correlación `~0.00`).
  * *Constantes / sin varianza:* `vidas_iniciales` (siempre `3`, importancia `0.00000`).
  * *No disponibles en la interfaz de estado único:* `ev_*_acum` (además redundantes con `vidas`, `puntuacion` y `comida_restante`).
* **Variables conservadas:** Todas las variables observables del estado actual de Pac-Man, los 4 fantasmas, configuración observable de la partida y las nuevas características de ingeniería (todas 100% calculables desde la interfaz de predicción).

---

## 7. Experimentación, ajuste con `GroupKFold` y análisis de métricas (Sección C)

### Comparativa de los 3 modelos en las 4 etapas (Validación, particiones constantes)
| Etapa | Modelo | Accuracy | Precision | Recall | F1 | ROC-AUC | Tiempo (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `0_base_dummy` | Dummy (Mayoritaria) | 0.6774 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.00 |
| `1_basico` | Regresión Logística | 0.8167 | 0.7373 | 0.6709 | 0.7025 | 0.8881 | 4.43 |
| `1_basico` | Árbol de Decisión | 0.8157 | 0.7208 | 0.6997 | 0.7101 | 0.8825 | 2.42 |
| `1_basico` | Random Forest | 0.8238 | 0.7578 | 0.6670 | 0.7095 | 0.8971 | 3.65 |
| `2_limpieza` | Regresión Logística | 0.8268 | 0.7635 | 0.6712 | 0.7144 | 0.8996 | 2.14 |
| `2_limpieza` | Árbol de Decisión | 0.8172 | 0.7270 | 0.6938 | 0.7100 | 0.8820 | 2.14 |
| `2_limpieza` | Random Forest | 0.8298 | 0.7626 | 0.6857 | 0.7221 | 0.9040 | 3.06 |
| `3_seleccion` | Regresión Logística | 0.8273 | 0.7624 | 0.6752 | 0.7161 | 0.8994 | 1.49 |
| `3_seleccion` | Árbol de Decisión | 0.8159 | 0.7215 | 0.6991 | 0.7101 | 0.8830 | 1.67 |
| `3_seleccion` | Random Forest | 0.8316 | 0.7698 | 0.6818 | 0.7232 | 0.9053 | 2.58 |
| **`4_ingenieria_ajuste`** | **Regresión Logística** | **0.8185** | **0.6808** | **0.8233** | **0.7453** | **0.9021** | **5.90** |
| `4_ingenieria_ajuste` | Árbol de Decisión | 0.8179 | 0.7456 | 0.6610 | 0.7008 | 0.8879 | 2.20 |
| `4_ingenieria_ajuste` | Random Forest | 0.8310 | 0.7701 | 0.6788 | 0.7216 | 0.9036 | 4.69 |

### Ajuste de hiperparámetros (`GroupKFold` con 3 folds en Train)
* **Regresión Logística:** `C=0.1, cw=None` (CV F1 `0.7187`), `C=1.0, cw=None` (CV F1 `0.7194`), **`C=1.0, cw=balanced` (CV F1 `0.7369`, CV AUC `0.8968`)**.
* **Árbol de Decisión:** `depth=8, leaf=20, nodes=80` (CV F1 `0.6963`), **`depth=12, leaf=15, nodes=200` (CV F1 `0.7038`, CV AUC `0.8821`)**, `depth=16, leaf=10, nodes=350` (CV F1 `0.7027`).
* **Random Forest:** `n=60, depth=10, nodes=150` (CV F1 `0.7013`), `n=80, depth=14, nodes=350` (CV F1 `0.7165`), **`n=100, depth=18, nodes=600` (CV F1 `0.7242`, CV AUC `0.9011`)**.

### Elección del modelo ganador, umbral y evaluación final en Prueba (Test)
* **Modelo ganador:** `Regresión Logística (C=1.0, class_weight="balanced")` con **umbral óptimo `0.50`** seleccionado en Validación por maximizar el `F1-Score` (`0.7453`) y ofrecer el mejor equilibrio entre detectar riesgos reales (`Recall = 82.33%`) y falsas alarmas.
* **Interpretación de errores:** Un **Falso Negativo (FN)** significa no advertir un peligro real en el que Pac-Man sí pierde vida; un **Falso Positivo (FP)** significa dar una alerta preventiva cuando Pac-Man logra escapar. Priorizar `F1` con `class_weight="balanced"` reduce drásticamente los FN (`1,177` FN frente a `5,540` TP en Test).

| Conjunto | Accuracy | Precision | Recall | F1 | ROC-AUC | TN | FP | FN | TP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Validación | 0.8185 | 0.6808 | 0.8233 | 0.7453 | 0.9021 | 11,425 | 2,573 | 1,178 | 5,488 |
| **Prueba (Test)** | **0.7966** | **0.6491** | **0.8248** | **0.7265** | **0.8882** | **10,796** | **2,995** | **1,177** | **5,540** |

### Análisis de errores en Prueba (Test) y limitaciones
* **% Error por mapa:** `M02` (`13.65%`), `M01` (`20.88%`), `M03` (`21.90%`), `M04` (`22.00%`), `M05` (`22.88%`).
* **% Error por estrategia:** `evasivo` (`16.04%`), `hibrido` (`17.63%`), `aleatorio` (`20.53%`), `recolector` (`28.82%`).
* **Interpretación y limitaciones:** La estrategia `recolector` presenta mayor tasa de error porque prioriza comida incluso cerca de amenazas, generando desenlaces más estocásticos en una ventana de 10 turnos. Además, las decisiones futuras de Pac-Man y la aleatoriedad del movimiento fantasma (`prob_mov_fantasma`) introducen incertidumbre irreducible; por ello la salida debe interpretarse como una estimación probabilística y nunca como certeza absoluta.
