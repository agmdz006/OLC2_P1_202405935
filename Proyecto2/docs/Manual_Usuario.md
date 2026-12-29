# Manual de Usuario — AgroMind

Bienvenido a **AgroMind**, una aplicación interactiva en Streamlit para entrenar, comparar y visualizar en tiempo real agentes de aprendizaje por refuerzo que controlan el riego de un cultivo virtual de papa durante temporadas de 90 días.

---

## 1. Instalación y arranque de la aplicación

1. Abre una terminal y entra a la carpeta `Proyecto2/`.
2. Si es la primera vez que lo ejecutas, crea el entorno virtual e instala las librerías:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. *(Opcional si todavía no existen los archivos en `models/`)* Ejecuta una sola vez el entrenamiento base:
   ```bash
   python3 src/experimentos.py
   ```
4. Inicia la aplicación web:
   ```bash
   streamlit run app.py
   ```
5. Tu navegador abrirá automáticamente la interfaz en `http://localhost:8501`.

---

## 2. Cómo usar las 3 pestañas de AgroMind

### Pestaña 1: Simulación del Cultivo (Día a día o Temporada completa)

Esta vista te permite observar cómo decide cualquiera de los **5 agentes** en modo evaluación (**`ε = 0`**, sin explorar y sin modificar las tablas Q guardadas).

1. **Selecciona el agente** en el menú superior:
   * `Q-Learning (guardado)` o `SARSA (guardado)` (cargan directo desde `models/*.json` sin reentrenar).
   * `Riego por umbral`, `Riego fijo` o `Aleatorio` (estrategias de referencia).
2. **Elige una semilla climática** (por defecto `200000`, que corresponde a la primera temporada del conjunto de Prueba). Usar la misma semilla con distintos agentes garantiza que todos enfrenten exactamente los mismos 90 climas.
3. **Usa los botones de control:**
   * **`Siguiente día`:** Avanza un solo día para inspeccionar paso a paso la acción de riego elegida, el clima, el cambio en humedad/salud/crecimiento y la recompensa diaria.
   * **`Temporada completa`:** Ejecuta automáticamente hasta el día 90 o hasta que el cultivo muera (`Salud = 0`).
   * **`Reiniciar temporada`:** Vuelve al Día `1 / 90` con `H = 50%`, `S = 80%`, `G = 0.0` y `Agua = 0 mm`.
4. **Cómo leer la parcela visual estilo bloques:**
   * **Cielo:** Azul con sol (Soleado), nubes blancas (Nublado) o gotas de lluvia (Lluvia ligera / fuerte).
   * **Tierra:** Café claro cuando está seca, café medio en rango óptimo (`45–75%`) y café muy oscuro si está saturada. Cuando el agente aplica riego aparece una franja azul de agua sobre la superficie.
   * **Plantas y papas:** La altura de las plantas refleja el **crecimiento acumulado `G` (`0` a `180`)**, el color de las hojas indica la **salud `S`** (verde vibrante si está sana, amarillenta si baja de 40 y café marchita si muere), y conforme crece `G` aparecen papas bajo tierra.
5. **Trazabilidad diaria:** Debajo de la parcela aparece la tabla día por día con estado, clima, acción, humedad, salud, crecimiento, agua, recompensa diaria y bono terminal. Puedes bajarla en cualquier momento con **`Descargar trazabilidad diaria (.CSV)`**.

> *[Espacio sugerido para captura de pantalla de la Pestaña 1 — Simulación del Cultivo]*

---

### Pestaña 2: Entrenamiento (sin animación)

Si quieres experimentar con tus propios hiperparámetros sin editar código:

1. Elige el algoritmo (**`Q-Learning`** o **`SARSA`**), la cantidad de episodios (recomendado mínimo `2,000`), la semilla del agente y los hiperparámetros (`alpha`, `gamma`, `epsilon mínimo` y `decaimiento`).
2. Haz clic en **`Iniciar entrenamiento ahora`**. El entrenamiento corre a máxima velocidad sin pausas artificiales y muestra una barra de progreso.
3. Al finalizar verás:
   * El tiempo total de entrenamiento.
   * Las métricas promedio obtenidas en las **100 temporadas de Validación** (`100,000` a `100,099`).
   * La **curva de aprendizaje** suavizada (promedio móvil de 50 episodios).
4. Opcionalmente puedes presionar **`Guardar esta tabla Q en models/`** para reemplazar el agente guardado, o **`Descargar entrenamiento por episodio (.CSV)`** para guardar el registro completo.

> *[Espacio sugerido para captura de pantalla de la Pestaña 2 — Entrenamiento]*

---

### Pestaña 3: Evaluación Comparativa (5 Agentes)

Esta pestaña permite verificar la reproducibilidad del protocolo común **sin volver a entrenar**:

1. Haz clic en **`Cargar tablas Q guardadas y evaluar los 5 agentes en Prueba (100 temporadas)`**.
2. La aplicación lee `models/q_learning_final.json` y `models/sarsa_final.json`, evalúa a los **5 agentes** sobre exactamente las mismas semillas de Prueba (`200,000` a `200,099`) y presenta:
   * **Tabla comparativa de los 5 agentes** (Recompensa promedio, Crecimiento, Salud, Agua en mm, % Supervivencia y Días óptimos).
   * **Gráfica de 4 paneles** comparando el desempeño visual de los 5 agentes.
   * **Tabla de selección en Validación** (las 3 configuraciones de Q-Learning y 3 de SARSA).
   * **Curvas de aprendizaje** de ambos algoritmos.
3. Usa **`Descargar tabla comparativa (.CSV)`** para exportar el resumen final.

> *[Espacio sugerido para captura de pantalla de la Pestaña 3 — Evaluación Comparativa]*

---

## 3. Solución de problemas frecuentes

| Mensaje o situación | Causa | Cómo solucionarlo |
| :--- | :--- | :--- |
| *"No existe `models/q_learning_final.json`"* | Aún no se han entrenado y guardado las tablas Q iniciales. | Ejecuta `python3 src/experimentos.py` dentro de `Proyecto2/` (tarda ~8 segundos) y recarga la página. |
| `ModuleNotFoundError` al correr `streamlit run app.py` | No está activado el entorno virtual `.venv` de `Proyecto2/`. | Ejecuta `source .venv/bin/activate` dentro de `Proyecto2/` y vuelve a lanzar `streamlit run app.py`. |
| El botón `Siguiente día` ya no avanza | La temporada llegó al día 90 o el cultivo murió (`Salud = 0`). | Presiona **`Reiniciar temporada`** o cambia la semilla climática para empezar una temporada nueva. |
| Quiero volver a los modelos ganadores originales tras probar en la Pestaña 2 | Se sobrescribió un JSON en `models/` con una prueba manual. | Vuelve a correr `python3 src/experimentos.py` para regenerar las configuraciones ganadoras (`C2_rapido` y `C1_base`). |
