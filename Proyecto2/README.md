# AgroMind — Proyecto 2 (OLC2 · Escuela de Vacaciones, diciembre 2026)

**AgroMind** es una aplicación local de **Aprendizaje por Refuerzo (Reinforcement Learning)** orientada a optimizar el riego diario de un cultivo virtual de papa durante temporadas de hasta **90 días**.

A diferencia de un proyecto tradicional de aprendizaje supervisado donde se parte de un archivo CSV con respuestas ya etiquetadas, en este proyecto construí un **simulador matemático determinista** del cultivo y programé **manualmente** dos algoritmos tabulares clásicos (**Q-Learning** y **SARSA**) para que aprendan por sí mismos —mediante prueba, error y recompensas— cuándo y cuánto regar (`0, 5, 10 o 15 mm`), buscando el mejor equilibrio entre crecimiento, salud, supervivencia y ahorro de agua.

---

## Requisitos del entorno

* **Python 3.10 o superior** (desarrollado y probado en Python 3.12).
* Funciona **100% de manera local** sin GPU, sin hardware externo, sin Minecraft y sin APIs ni servicios de pago.
* Librerías fijadas en `requirements.txt`: `numpy`, `pandas`, `matplotlib`, `seaborn`, `streamlit` y `fpdf2`.
* No se utilizan librerías externas de RL (`Stable-Baselines3`, `RLlib`, etc.): tanto la política `ε-greedy` como las ecuaciones de actualización y el manejo de pasos terminales fueron escritos manualmente.

---

## Estructura de carpetas

```text
Proyecto2/
├── app.py                        # Aplicación interactiva en Streamlit (3 pestañas)
├── requirements.txt              # Dependencias fijadas del entorno virtual
├── README.md                     # Guía general del proyecto
├── src/
│   ├── entorno.py                # Simulador de 90 días, clima reproducible y discretización (240 estados)
│   ├── agentes.py                # 3 baselines + Q-Learning y SARSA manuales + guardado/carga JSON
│   ├── experimentos.py           # Entrenamiento (3 configs x 2 agentes), validación y prueba final
│   └── visualizacion.py          # Parcela 2D estilo bloques, curvas de aprendizaje y comparativa final
├── models/
│   ├── q_learning_final.json     # Tabla Q persistida (960 valores) + hiperparámetros de Q-Learning
│   └── sarsa_final.json          # Tabla Q persistida (960 valores) + hiperparámetros de SARSA
├── reports/
│   ├── entrenamiento_episodios.csv
│   ├── evaluacion_validacion.csv
│   ├── evaluacion_prueba_resumen.csv
│   ├── evaluacion_prueba_detalle.csv
│   ├── trazabilidad_diaria_ejemplo.csv
│   ├── curva_q_learning.png
│   ├── curva_sarsa.png
│   └── comparativa_5_agentes.png
├── tests/
│   └── test_agromind.py          # Pruebas automáticas de las páginas 11, 15, 19 y persistencia JSON
└── docs/
    ├── Manual_Tecnico.md         # Diseño, ecuaciones, experimentos, análisis y conclusiones
    └── Manual_Usuario.md         # Instalación, uso paso a paso de la app y solución de errores
```

---

## Instalación paso a paso

Abre una terminal y ubícate dentro de la carpeta `Proyecto2/`:

```bash
# 1. Crear un entorno virtual aislado para el Proyecto 2
python3 -m venv .venv

# 2. Activar el entorno virtual (Linux / macOS)
source .venv/bin/activate

# 3. Instalar exactamente las dependencias fijadas
pip install -r requirements.txt
```

---

## Cómo ejecutar el flujo completo

Con el entorno `.venv` activado dentro de `Proyecto2/`:

```bash
# 1. Verificar el simulador con el ejemplo oficial de 3 días (página 11 del enunciado)
python3 src/entorno.py

# 2. Verificar las actualizaciones numéricas de Q-Learning y SARSA (página 15 del enunciado)
python3 src/agentes.py

# 3. Entrenar las 3 configuraciones de Q-Learning y SARSA (2,500 episodios c/u),
#    seleccionar en Validación (100,000..100,099), evaluar los 5 agentes en Prueba (200,000..200,099)
#    y guardar las tablas Q en models/ junto con todos los reportes CSV en reports/
python3 src/experimentos.py

# 4. Generar las gráficas PNG de curvas de aprendizaje y comparativa de los 5 agentes
python3 src/visualizacion.py

# 5. Ejecutar la batería de pruebas automáticas
python3 tests/test_agromind.py

# 6. Iniciar la aplicación interactiva en el navegador
streamlit run app.py
```

---

## Documentación detallada

* [Manual Técnico](docs/Manual_Tecnico.md): arquitectura, reglas matemáticas, discretización, experimentos, comparativa de los 5 agentes y análisis de compromisos.
* [Manual de Usuario](docs/Manual_Usuario.md): cómo usar cada pestaña de la aplicación, simular día a día o por temporada completa, interpretar indicadores y resolver errores comunes.
