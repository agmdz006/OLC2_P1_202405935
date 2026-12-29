# Manual Técnico — AgroMind

**Curso:** Organización de Lenguajes y Compiladores 2 (OLC2)  
**Proyecto:** Proyecto 2 — Optimización de riego mediante Aprendizaje por Refuerzo  
**Modalidad:** Individual · Escuela de Vacaciones, diciembre 2026

---

## 1. Enfoque general y arquitectura del proyecto

Para mantener el código limpio, fácil de depurar y totalmente verificable, organicé **AgroMind** separando cada responsabilidad en su propio módulo dentro de `Proyecto2/src/`:

1. **`src/entorno.py` (El mundo simulado):** Implementa la clase `Entorno_Parcela`. Maneja el contador de días (`1` a `90`), la generación independiente de los 90 climas, las ecuaciones diarias en su orden exacto, el bono terminal y la discretización del estado continuo a la tupla `(F, H_nivel, C, S_nivel)`.
2. **`src/agentes.py` (La toma de decisiones):** Contiene las tres estrategias de referencia (`AgenteAleatorio`, `AgenteReigoFijo`, `AgenteRiegoUmbral`) y una clase base común (`AgenteRLBase`) de la que heredan `AgenteQLearning` y `AgenteSARSA`. Agrupar lo común en `AgenteRLBase` evitó duplicar la tabla Q, la selección `ε-greedy`, el decaimiento de `ε` y la persistencia en JSON, dejando en cada subclase únicamente su ecuación de actualización.
3. **`src/experimentos.py` (El protocolo experimental):** Ejecuta el entrenamiento sin pausas artificiales, la selección de hiperparámetros en Validación, la evaluación final en Prueba sobre los 5 agentes y la exportación de todos los archivos `.json` y `.csv`.
4. **`src/visualizacion.py` (Gráficas y parcela 2D):** Dibuja una representación estilo bloques en 2D donde el cielo, la tierra, las hojas y la altura de las plantas responden dinámicamente al clima, humedad, salud y crecimiento acumulado `G`. También genera las curvas de aprendizaje y la comparativa de barras.
5. **`app.py` (Interfaz web en Streamlit):** Conecta todos los módulos anteriores en 3 pestañas interactivas (*Simulación del Cultivo*, *Entrenamiento* y *Evaluación Comparativa*) permitiendo cargar tablas Q ya entrenadas sin volver a entrenar.
6. **`tests/test_agromind.py` (Verificación):** Pruebas automáticas que validan cada ejemplo oficial del enunciado y comprueban que evaluar no modifica la tabla Q.

---

## 2. Reglas del entorno y modelo matemático implementado

Cada temporada (episodio) comienza en el **día 1** con valores fijos:
* Humedad `H = 50`, Salud `S = 80`, Crecimiento `G = 0.0`, Agua aplicada `W = 0 mm`, Recompensa acumulada `0.0`.
* La temporada concluye cuando termina el **día 90** o antes si la salud llega a **`S = 0`** (muerte del cultivo). Nunca se construye un día 91 ni se permite actuar después de terminar.

### Generación del clima (reproducibilidad)
Al iniciar cada temporada, el entorno crea un generador propio `random.Random(semilla)` completamente separado del generador de exploración del agente, y muestrea 90 climas con:
```python
generador_clima.choices([0, 1, 2, 3], weights=[45, 30, 15, 10], k=90)
```
* `0 — Soleado (45%)`: lluvia `P = 0 mm`, evaporación `E = 8`.
* `1 — Nublado (30%)`: lluvia `P = 0 mm`, evaporación `E = 5`.
* `2 — Lluvia ligera (15%)`: lluvia `P = 5 mm`, evaporación `E = 3`.
* `3 — Lluvia fuerte (10%)`: lluvia `P = 10 mm`, evaporación `E = 2`.

El agente únicamente observa el clima del día actual (`climas[dia - 1]`); nunca tiene acceso a climas futuros ni a la semilla.

### Acciones y orden estricto de actualización diaria
Las acciones disponibles son `a ∈ {0, 1, 2, 3}`, equivalentes a un riego `I(a) = 5 * a` (`0, 5, 10 o 15 mm`). En cada día se ejecutan exactamente estos pasos en orden:

1. **Humedad:** `H_nueva = clip(H + (I + P) - E, 0, 100)` (con `k = 1` punto por mm).
2. **Salud:** Según el intervalo de `H_nueva`:
   * `45–75` (Óptima): `ΔS = +3`, `R_H = +5`
   * `30–44` o `76–85` (Aceptable): `ΔS = +1`, `R_H = +2`
   * `20–29` o `86–95` (Inadecuada): `ΔS = -3`, `R_H = -3`
   * `0–19` o `96–100` (Crítica): `ΔS = -6`, `R_H = -8`  
   Luego `S_nueva = clip(S + ΔS, 0, 100)`.
3. **Crecimiento acumulado `G` (por orden de prioridad):**
   * Prioridad 1: si `S_nueva == 0` -> `ΔG = 0.0` (una planta muerta no crece).
   * Prioridad 2: si `45 <= H_nueva <= 75` y `S_nueva >= 70` -> `ΔG = 2.0`.
   * Prioridad 3: si `30 <= H_nueva <= 85` y `S_nueva >= 40` -> `ΔG = 1.0`.
   * Prioridad 4: cualquier otro caso con `S_nueva > 0` -> `ΔG = 0.2`.  
   El máximo teórico en 90 días es `G = 180.0`.
4. **Consumo de agua:** `W_nueva = W + I` (acumula solo el riego aplicado; la lluvia es gratuita).
5. **Recompensa diaria:** `R_diaria = R_H + R_S - (I / 5)`, donde `R_S` vale `+2` si `S_nueva > S_anterior`, `0` si son iguales (incluso si ya estaba en `100` y siguió en `100` tras el `clip`), y `-2` si bajó.
6. **Condición terminal y bono `B` (sumado una sola vez al final):**
   * Si `S_nueva == 0` (incluso en el día 90): termina por muerte y `B = -30`.
   * Si `dia == 90` y `S_nueva > 0`: termina completando la temporada y `B = 20 + 0.5 * G_final`.
   * En cualquier otro caso: `B = 0` y el día avanza a `dia + 1`.

---

## 3. Representación discreta del estado y tabla Q

Aunque el simulador conserva `H` y `S` exactos (`0..100`), para que un agente tabular pueda aprender en pocos miles de episodios sin explotar el tamaño de la tabla, el estado se discretiza en una tupla ordenada `(F, H_nivel, C, S_nivel)`:

| Componente | Códigos | Rangos |
| :--- | :---: | :--- |
| **Fase `F`** | `0, 1, 2` | `0`: días 1–30 · `1`: días 31–60 · `2`: días 61–90 |
| **Humedad `H_nivel`** | `0, 1, 2, 3, 4` | `0`: 0–29 · `1`: 30–44 · `2`: 45–75 · `3`: 76–85 · `4`: 86–100 |
| **Clima `C`** | `0, 1, 2, 3` | `0`: Soleado · `1`: Nublado · `2`: Lluvia ligera · `3`: Lluvia fuerte |
| **Salud `S_nivel`** | `0, 1, 2, 3` | `0`: 1–24 · `1`: 25–49 · `2`: 50–69 · `3`: 70–100 *(0 es terminal)* |

Esto produce exactamente `3 × 5 × 4 × 4 = 240` estados. Con 4 acciones por estado, la tabla Q es un arreglo de NumPy de forma `(3, 5, 4, 4, 4)` con **`960` valores** inicializados en `0.0`.

---

## 4. Agentes implementados y reglas de aprendizaje

### Estrategias de referencia (*baselines*)
No entrenan ni usan tabla Q; sirven como punto de comparación honesto:
* **Aleatorio:** elige una de las 4 acciones con igual probabilidad. Durante la evaluación utiliza un generador independiente inicializado con `semilla_climatica + 300,000`.
* **Riego fijo:** aplica siempre `5 mm` (acción `1`), sin importar la humedad ni el clima.
* **Riego por umbral:** regla reactiva simple: si la humedad exacta `H < 45` riega `10 mm` (acción `2`); de lo contrario no riega (`0 mm`).

### Q-Learning y SARSA (implementación manual)
Ambos agentes usan política **`ε-greedy`** en entrenamiento (con probabilidad `ε` exploran al azar; con `1 - ε` explotan la acción con mayor valor Q resolviendo empates al azar) y decaimiento multiplicativo `ε_nuevo = max(ε_min, ε * decaimiento)` al cierre de cada episodio.

* **Q-Learning (*off-policy*):** Actualiza hacia el **mejor valor Q posible** del siguiente estado `s'`, sin importar qué acción exploratoria tome después:
  $$Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma \max_{a'} Q(s', a') - Q(s, a) \right]$$
* **SARSA (*on-policy*):** Primero elige la siguiente acción `a'` usando su propia política `ε-greedy`, actualiza con **`Q(s', a')`** y ejecuta exactamente esa misma acción `a'` en el día siguiente:
  $$Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma Q(s', a') - Q(s, a) \right]$$
* **Pasos terminales:** Cuando el episodio termina (por muerte o por completar el día 90), ambos algoritmos eliminan el término futuro y actualizan con objetivo `r`.
* **Evaluación:** Se desactiva la exploración (`ε = 0`), la tabla Q se mantiene congelada sin modificaciones y cualquier empate entre valores Q máximos se resuelve eligiendo el **menor código de acción** (`np.argmax`).

---

## 5. Pruebas de verificación

Antes de confiar en los resultados de entrenamiento, creé `tests/test_agromind.py` para validar automáticamente todas las pruebas numéricas del enunciado:

| Prueba | Qué verifica | Resultado |
| :--- | :--- | :---: |
| **Prueba 1 (pág. 11)** | Ejemplo oficial de 3 días (`Soleado a=0`, `Nublado a=2`, `Lluvia ligera a=0`): `H=42,47,49`; `S=81,84,87`; `G=1,3,5`; `W=0,10,10`; `R_acum=4,9,16` y discretización `(0,2,0,3) -> (0,1,1,3)`. | **OK** |
| **Prueba 2 (pág. 19)** | Interacción de 1 paso (`H=54, S=86, G=4, W=20`, Nublado, `a=2`): `H=59, S=89, G=6, W=30, R=5, R_acum=15, dia=4`. | **OK** |
| **Prueba 3 (pág. 15)** | Actualizaciones manuales: Q-Learning (`2.87`), SARSA con `a'=2` (`2.68`) y paso terminal con `r=-40` (`-2.20`). | **OK** |
| **Prueba 4 (Persistencia)** | Carga de `models/q_learning_final.json` sin reentrenar, verificando que `q_table` queda intacta tras simular la temporada `200,000` (`R=483.5, G=175.0`). | **OK** |

---

## 6. Protocolo experimental, hiperparámetros y resultados

### Semillas y conjuntos independientes
* **Entrenamiento:** `2,500` episodios por configuración (semillas climáticas `0` a `2,499`, semilla del agente `42`).
* **Validación:** `100` temporadas fijas (`100,000` a `100,099`) usadas únicamente para comparar hiperparámetros y elegir la mejor configuración de cada algoritmo.
* **Prueba final:** `100` temporadas independientes (`200,000` a `200,099`) evaluadas una sola vez sobre los 5 agentes sin reentrenar ni reajustar.

### Configuraciones probadas (3 por algoritmo)
1. **`C1_base` (recomendada en el enunciado):** `alpha = 0.10`, `gamma = 0.95`, `epsilon_inicial = 1.0`, `epsilon_min = 0.05`, `decaimiento = 0.995`.
2. **`C2_rapido` (aprendizaje más ágil y exploración gradual):** `alpha = 0.20`, `gamma = 0.95`, `epsilon_inicial = 1.0`, `epsilon_min = 0.05`, `decaimiento = 0.997`.
3. **`C3_largo_plazo` (tasa conservadora y mayor peso al futuro):** `alpha = 0.05`, `gamma = 0.98`, `epsilon_inicial = 1.0`, `epsilon_min = 0.02`, `decaimiento = 0.996`.

### Resultados en Validación (`100,000` a `100,099`)
| Algoritmo | Configuración | Recompensa prom. | Crecimiento prom. | Agua prom. (mm) | Supervivencia (%) | Días óptimos prom. |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Q-Learning | `C1_base` | 475.61 | 172.73 | 368.00 | 100.0% | 82.91 |
| **Q-Learning** | **`C2_rapido` (Elegida)** | **479.84** | **174.01** | **369.25** | **100.0%** | **84.18** |
| Q-Learning | `C3_largo_plazo` | 400.59 | 152.25 | 369.55 | 100.0% | 64.15 |
| **SARSA** | **`C1_base` (Elegida)** | **479.13** | **173.81** | **368.65** | **100.0%** | **83.98** |
| SARSA | `C2_rapido` | 437.76 | 163.01 | 373.35 | 100.0% | 74.47 |
| SARSA | `C3_largo_plazo` | 465.89 | 170.78 | 378.95 | 100.0% | 81.18 |

**Justificación de la selección:** En Q-Learning, `C2_rapido` aprovechó mejor los 2,500 episodios con `alpha = 0.20` para converger más rápido en los 240 estados (`479.84`), mientras que `alpha = 0.05` (`C3_largo_plazo`) aprendió demasiado lento para ese número de episodios. En SARSA, al ser *on-policy* y sensible a las acciones exploratorias durante el entrenamiento, una tasa más estable (`C1_base`, `alpha = 0.10`) evitó oscilaciones y alcanzó el mejor desempeño (`479.13`).

### Resultados en Prueba Final (`200,000` a `200,099`) — Los 5 Agentes
| Agente | Recompensa prom. | Crecimiento prom. (máx 180) | Salud final prom. | Agua prom. (mm) | Supervivencia (%) | Días óptimos (de 90) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Aleatorio | -185.47 | 22.83 | 0.00 | 249.45 | 0.0% | 7.60 |
| Riego fijo (`5 mm`) | -18.47 | 72.65 | 19.28 | 319.95 | 28.0% | 27.16 |
| Riego por umbral (`H < 45`) | 378.30 | 143.32 | 100.00 | 361.90 | 100.0% | 53.32 |
| **Q-Learning (`C2_rapido`)** | **477.56** | **173.47** | **99.88** | **370.95** | **100.0%** | **83.65** |
| **SARSA (`C1_base`)** | **476.74** | **173.32** | **99.78** | **370.75** | **100.0%** | **83.54** |

### Gráficas de aprendizaje y comparación

![Curvas de aprendizaje Q-Learning](../reports/curva_q_learning.png)

![Curvas de aprendizaje SARSA](../reports/curva_sarsa.png)

![Comparativa de los 5 agentes en Prueba Final](../reports/comparativa_5_agentes.png)

---

## 7. Interpretación de compromisos y conclusiones

1. **Por qué los baselines simples fallan o se quedan cortos:**
   * *Aleatorio* (`0%` supervivencia) y *Riego fijo* (`28%` supervivencia) muestran que no adaptar el riego al clima lleva al cultivo a secarse en rachas soleadas o saturarse con lluvias. Además, *Aleatorio* parece "gastar menos agua" (`249.45 mm`), pero únicamente porque el cultivo muere muy temprano y la temporada se corta antes de tiempo.
   * *Riego por umbral* logra sobrevivir el `100%` de las temporadas (`378.30` de recompensa), pero es puramente reactivo: solo riega cuando `H` ya cayó por debajo de `45` (es decir, **después** de haber perdido un día óptimo) y no distingue si hoy hace sol (`-8`) o llueve (`+5/-3`), quedándose en `53.32` días óptimos.
2. **Qué aprendieron Q-Learning y SARSA:**
   * Al observar simultáneamente el **clima del día** y el **nivel de humedad**, ambos agentes aprendieron a anticiparse a la evaporación de los días soleados y a aprovechar gratis la lluvia ligera y fuerte sin regar de más.
   * Esto les permitió subir de `53.32` a **`~83.6` días óptimos de 90** y alcanzar **`173.47` puntos de crecimiento (96.4% del máximo teórico)**, superando en casi **`+100` puntos de recompensa** al mejor baseline.
3. **Compromiso agua vs. crecimiento:**
   * Comparados con *Riego por umbral*, Q-Learning y SARSA utilizaron apenas **`~9 mm` adicionales** de agua en toda la temporada (`370.95 mm` vs `361.90 mm`, menos de dos riegos bajos extra en 90 días), pero a cambio ganaron **+30 puntos de crecimiento** y **+30 días en humedad óptima**.
4. **Q-Learning vs. SARSA:**
   * Con los hiperparámetros bien calibrados en Validación, ambos algoritmos generalizaron de forma muy sólida y prácticamente empatada en Prueba (`477.56` vs `476.74`), confirmando que la discretización de 240 estados y la tabla Q de 960 valores son suficientes para aprender una política de riego altamente efectiva y estable.
