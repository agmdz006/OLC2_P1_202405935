import os
import sys
import time
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# Rutas automáticas del proyecto
CARPETA_PROYECTO = os.path.dirname(os.path.abspath(__file__))
CARPETA_SRC = os.path.join(CARPETA_PROYECTO, "src")
RUTA_RAW_DEFECTO = os.path.join(CARPETA_PROYECTO, "data", "raw")
RUTA_JSON_MAPAS = os.path.join(RUTA_RAW_DEFECTO, "maze_layouts.json")

if CARPETA_SRC not in sys.path:
    sys.path.insert(0, CARPETA_SRC)

from src.laberinto import (
    cargar_mapas,
    precalcular_distancias_bfs,
    es_celda_transitable,
    contar_vecinos_validos,
    obtener_distancia_bfs,
)
from src.integracion import ejecutar_integracion
from src.caracteristicas import dividir_por_partidas, agregar_caracteristicas
from src.eda_seleccion import (
    resumen_eda_entrenamiento,
    evaluar_importancia_variables,
    grafica_balance_clases,
    grafica_riesgo_por_categoria,
    grafica_correlaciones,
    grafica_histograma_por_clase,
)
from src.modelos import (
    COLS_ING_NUM,
    COLS_ING_CAT,
    SEMILLA,
    RUTA_FEATURES,
    RUTA_MODELO_FINAL,
    RUTA_REPORTE_EXP,
    preparar_X,
    construir_pipeline,
    calcular_metricas,
)
from src.reportes import dibujar_laberinto, grafica_matriz_confusion, generar_reporte_pdf


# Configuración general de la página
st.set_page_config(page_title="GhostPredict · OLC2", layout="wide")
st.title("GhostPredict — Predicción de Riesgo en Laberinto Pac-Man")
st.caption("Aprendizaje Supervisado · Clasificación Binaria (ventana t+1 a t+10)")


# --- FUNCIONES CON CACHÉ PARA QUE LA APP SEA RÁPIDA ---

@st.cache_resource
def obtener_mapas_y_bfs():
    mapas = cargar_mapas(RUTA_JSON_MAPAS)
    tabla_bfs = precalcular_distancias_bfs(mapas)
    return mapas, tabla_bfs


@st.cache_data
def cargar_dataset_features():
    df = pd.read_csv(RUTA_FEATURES)
    df_train, df_val, df_test, info_split = dividir_por_partidas(df, semilla=SEMILLA)
    return df, df_train, df_val, df_test, info_split


def cargar_paquete_modelo():
    if os.path.exists(RUTA_MODELO_FINAL):
        return joblib.load(RUTA_MODELO_FINAL)
    return None


mapas, tabla_bfs = obtener_mapas_y_bfs()

# Creamos las 5 vistas obligatorias (Sección D.1)
tab_datos, tab_eda, tab_train, tab_eval, tab_pred = st.tabs([
    "1. Datos",
    "2. Exploración (EDA)",
    "3. Entrenamiento",
    "4. Evaluación",
    "5. Predicción",
])


# =====================================================================
# VISTA 1: DATOS (Carga, validación de estructura, integración y limpieza)
# =====================================================================
with tab_datos:
    st.header("Carga, Auditoría, Integración y Limpieza")
    ruta_carpeta = st.text_input("Carpeta con los 6 archivos originales (CSV + JSON):", value=RUTA_RAW_DEFECTO)

    archivos_esperados = [
        "games.csv", "game_metadata.csv", "pacman_states.csv",
        "ghost_states.csv", "game_events.csv", "maze_layouts.json",
    ]

    if st.button("Validar y ejecutar limpieza + integración"):
        faltantes = [a for a in archivos_esperados if not os.path.exists(os.path.join(ruta_carpeta, a))]
        if len(faltantes) > 0:
            st.error(f"Error de carga: faltan los siguientes archivos en la carpeta -> {faltantes}")
        else:
            with st.spinner("Limpiando e integrando las 6 fuentes..."):
                df_int, info_int, rep_limp = ejecutar_integracion(ruta_raw=ruta_carpeta, guardar_csv=True)
                st.session_state["rep_limp"] = rep_limp
                st.session_state["info_int"] = info_int
                st.session_state["muestra_int"] = df_int.head(20)
            st.success("Carga, limpieza e integración completadas correctamente.")

    if "rep_limp" in st.session_state:
        st.subheader("Resumen Antes vs. Después por fuente (Sección A.2)")
        st.dataframe(st.session_state["rep_limp"])

        st.subheader("Trazabilidad de Integración (Sección A.1)")
        st.json(st.session_state["info_int"])

        st.subheader("Vista previa de estados integrados (primeras 20 filas)")
        st.dataframe(st.session_state["muestra_int"])
    elif os.path.exists(RUTA_FEATURES):
        st.info("Ya existe un dataset procesado listo para usar. Puedes presionar el botón de arriba si deseas re-ejecutar la carga y limpieza en vivo.")


# =====================================================================
# VISTA 2: EXPLORACIÓN (EDA calculado sobre entrenamiento)
# =====================================================================
with tab_eda:
    st.header("Análisis Exploratorio de Datos (sobre Entrenamiento)")
    if not os.path.exists(RUTA_FEATURES):
        st.warning("Primero ejecuta `python3 src/caracteristicas.py` para generar el dataset con características.")
    else:
        _, df_train, _, _, info_split = cargar_dataset_features()
        res_eda = resumen_eda_entrenamiento(df_train)

        c1, c2, c3 = st.columns(3)
        c1.metric("Partidas en Train (70%)", info_split["partidas_train"])
        c2.metric("Estados en Train", f"{info_split['filas_train']:,}")
        c3.metric("Traslape entre conjuntos", info_split["traslape_train_val"] + info_split["traslape_train_test"])

        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("Distribución de pierde_vida")
            fig1 = grafica_balance_clases(df_train)
            st.pyplot(fig1)
            plt.close(fig1)
        with col_b:
            cat_sel = st.selectbox("Analizar tasa de riesgo (%) por:", ["estrategia", "mapa_id"])
            fig2 = grafica_riesgo_por_categoria(df_train, columna=cat_sel)
            st.pyplot(fig2)
            plt.close(fig2)

        st.subheader("Histograma por clase (0 vs 1)")
        var_hist = st.selectbox(
            "Selecciona una variable numérica:",
            ["dist_bfs_amenaza_min", "dist_bfs_min", "dist_man_min", "amenazas_cercanas_bfs", "tiempo_poder", "prop_comida_restante"],
        )
        fig3 = grafica_histograma_por_clase(df_train, columna=var_hist)
        st.pyplot(fig3)
        plt.close(fig3)

        st.subheader("Matriz de Correlaciones (Train)")
        fig4 = grafica_correlaciones(df_train)
        st.pyplot(fig4)
        plt.close(fig4)

        st.subheader("Medidas Descriptivas y Comparación por Clase")
        st.dataframe(res_eda["descriptivas"])
        st.dataframe(res_eda["comparacion_clases"])

        if st.button("Calcular ranking cuantitativo de importancia de variables (B.3)"):
            with st.spinner("Calculando importancia en Train..."):
                df_rank = evaluar_importancia_variables(df_train)
            st.dataframe(df_rank)


# =====================================================================
# VISTA 3: ENTRENAMIENTO (Configuración y ejecución interactiva)
# =====================================================================
with tab_train:
    st.header("Entrenamiento Interactivo de Modelos")
    if not os.path.exists(RUTA_FEATURES):
        st.warning("Primero genera `estados_con_caracteristicas.csv` ejecutando `src/caracteristicas.py`.")
    else:
        _, df_train, df_val, df_test, info_split = cargar_dataset_features()

        modelo_elegido = st.selectbox(
            "Elige el clasificador:",
            ["Regresión Logística", "Árbol de Decisión", "Random Forest"],
        )

        col1, col2, col3 = st.columns(3)
        if modelo_elegido == "Regresión Logística":
            c_val = col1.selectbox("Regularización C:", [0.1, 1.0, 10.0], index=1)
            cw_str = col2.selectbox("Ponderación de clases:", ["balanced", "None"])
            cw = None if cw_str == "None" else "balanced"
            umbral_ent = col3.slider("Umbral de decisión:", 0.20, 0.80, 0.50, 0.05)
            clf_obj = LogisticRegression(C=c_val, class_weight=cw, max_iter=500, random_state=SEMILLA)
            escalar_flag = True
            desc_cfg = f"C={c_val}, cw={cw_str}"

        elif modelo_elegido == "Árbol de Decisión":
            depth_val = col1.slider("max_depth:", 4, 20, 12)
            leaf_val = col2.slider("min_samples_leaf:", 5, 50, 15)
            nodes_val = col3.slider("max_leaf_nodes:", 30, 400, 200)
            umbral_ent = st.slider("Umbral de decisión:", 0.20, 0.80, 0.50, 0.05)
            clf_obj = DecisionTreeClassifier(
                max_depth=depth_val, min_samples_leaf=leaf_val,
                max_leaf_nodes=nodes_val, random_state=SEMILLA,
            )
            escalar_flag = False
            desc_cfg = f"depth={depth_val}, leaf={leaf_val}, nodes={nodes_val}"

        else:
            n_est = col1.slider("n_estimators:", 20, 150, 80, 10)
            depth_val = col2.slider("max_depth:", 6, 20, 14)
            nodes_val = col3.slider("max_leaf_nodes:", 50, 600, 350, 50)
            umbral_ent = st.slider("Umbral de decisión:", 0.20, 0.80, 0.50, 0.05)
            clf_obj = RandomForestClassifier(
                n_estimators=n_est, max_depth=depth_val,
                max_leaf_nodes=nodes_val, random_state=SEMILLA, n_jobs=-1,
            )
            escalar_flag = False
            desc_cfg = f"n={n_est}, depth={depth_val}, nodes={nodes_val}"

        if st.button("Entrenar modelo ahora"):
            barra = st.progress(10, text="Preparando variables sin fuga...")
            X_tr = preparar_X(df_train, COLS_ING_NUM, COLS_ING_CAT)
            y_tr = df_train["pierde_vida"].astype(int).values
            X_va = preparar_X(df_val, COLS_ING_NUM, COLS_ING_CAT)
            y_va = df_val["pierde_vida"].astype(int).values

            barra.progress(40, text=f"Entrenando {modelo_elegido} (semilla={SEMILLA})...")
            t0 = time.time()
            pipe = construir_pipeline(clf_obj, COLS_ING_NUM, COLS_ING_CAT, escalar=escalar_flag)
            pipe.fit(X_tr, y_tr)
            duracion = round(time.time() - t0, 2)

            barra.progress(85, text="Evaluando en Validación...")
            probas_va = pipe.predict_proba(X_va)[:, 1]
            m_val = calcular_metricas(y_va, probas_va, umbral=umbral_ent)
            barra.progress(100, text="¡Entrenamiento finalizado!")

            st.success(f"{modelo_elegido} ({desc_cfg}) entrenado en {duracion}s | Semilla: {SEMILLA}")
            st.json(m_val)

            # Guardamos en sesión por si el usuario quiere activarlo como modelo principal
            st.session_state["modelo_reciente"] = {
                "pipeline": pipe,
                "nombre_modelo": modelo_elegido,
                "configuracion": desc_cfg,
                "umbral": umbral_ent,
                "metricas_val": m_val,
            }

        if "modelo_reciente" in st.session_state:
            if st.button("Guardar este modelo como modelo activo (models/modelo_final.joblib)"):
                rec = st.session_state["modelo_reciente"]
                X_te = preparar_X(df_test, COLS_ING_NUM, COLS_ING_CAT)
                y_te = df_test["pierde_vida"].astype(int).values
                probas_te = rec["pipeline"].predict_proba(X_te)[:, 1]
                m_test = calcular_metricas(y_te, probas_te, umbral=rec["umbral"])

                df_err = df_test[["mapa_id", "estrategia", "pierde_vida"]].copy()
                df_err["err"] = ((probas_te >= rec["umbral"]).astype(int) != df_err["pierde_vida"]).astype(int)

                paquete_nuevo = {
                    "pipeline": rec["pipeline"],
                    "nombre_modelo": rec["nombre_modelo"],
                    "configuracion": rec["configuracion"],
                    "umbral": rec["umbral"],
                    "cols_num": COLS_ING_NUM,
                    "cols_cat": COLS_ING_CAT,
                    "semilla": SEMILLA,
                    "metricas_val": rec["metricas_val"],
                    "metricas_test": m_test,
                    "errores_por_mapa_pct": df_err.groupby("mapa_id")["err"].mean().mul(100).round(2).to_dict(),
                    "errores_por_estrategia_pct": df_err.groupby("estrategia")["err"].mean().mul(100).round(2).to_dict(),
                    "info_split": info_split,
                }
                joblib.dump(paquete_nuevo, RUTA_MODELO_FINAL)
                st.success(f"Modelo activo actualizado en {RUTA_MODELO_FINAL}")


# =====================================================================
# VISTA 4: EVALUACIÓN (Métricas, Matriz, 4 Experimentos y Export CSV/PDF)
# =====================================================================
with tab_eval:
    st.header("Evaluación, Comparativa de Experimentos y Exportación")
    paquete = cargar_paquete_modelo()

    if paquete is None or not os.path.exists(RUTA_REPORTE_EXP):
        st.warning("Primero ejecuta `python3 src/modelos.py` para generar el modelo ganador y los experimentos.")
    else:
        df_exp = pd.read_csv(RUTA_REPORTE_EXP)

        st.subheader(f"Modelo Activo: {paquete['nombre_modelo']} ({paquete['configuracion']})")
        st.write(f"**Semilla:** `{paquete['semilla']}` · **Umbral óptimo:** `{paquete['umbral']}`")

        m_test = paquete["metricas_test"]
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Accuracy (Test)", f"{m_test['accuracy']:.4f}")
        k2.metric("Precision (Test)", f"{m_test['precision']:.4f}")
        k3.metric("Recall (Test)", f"{m_test['recall']:.4f}")
        k4.metric("F1-Score (Test)", f"{m_test['f1']:.4f}")
        k5.metric("ROC-AUC (Test)", f"{m_test['roc_auc']:.4f}")

        col_m1, col_m2 = st.columns(2)
        with col_m1:
            fig_cm_val = grafica_matriz_confusion(paquete["metricas_val"], "Matriz de Confusión (Validación)")
            st.pyplot(fig_cm_val)
            plt.close(fig_cm_val)
        with col_m2:
            fig_cm_test = grafica_matriz_confusion(paquete["metricas_test"], "Matriz de Confusión (Prueba)")
            st.pyplot(fig_cm_test)
            plt.close(fig_cm_test)

        st.subheader("Análisis de Errores en Prueba (%)")
        ce1, ce2 = st.columns(2)
        ce1.write("**% Error por Mapa:**")
        ce1.json(paquete["errores_por_mapa_pct"])
        ce2.write("**% Error por Estrategia:**")
        ce2.json(paquete["errores_por_estrategia_pct"])

        st.subheader("Tabla Comparativa: 3 Modelos x 4 Etapas (Validación)")
        st.dataframe(df_exp)

        # Botones de exportación CSV y PDF
        col_d1, col_d2 = st.columns(2)
        csv_bytes = df_exp.to_csv(index=False).encode("utf-8")
        col_d1.download_button(
            label="Descargar tabla de experimentos (.CSV)",
            data=csv_bytes,
            file_name="resultados_experimentos.csv",
            mime="text/csv",
        )

        pdf_bytes = generar_reporte_pdf(paquete, df_exp)
        col_d2.download_button(
            label="Descargar reporte de evaluación (.PDF)",
            data=pdf_bytes,
            file_name="reporte_evaluacion_ghostpredict.pdf",
            mime="application/pdf",
        )


# =====================================================================
# VISTA 5: PREDICCIÓN (Laberinto interactivo y estimación sin reentrenar)
# =====================================================================
with tab_pred:
    st.header("Predicción Interactiva sobre Estado del Laberinto")
    paquete = cargar_paquete_modelo()

    if paquete is None:
        st.warning("No se encontró `models/modelo_final.joblib`. Ejecuta primero `python3 src/modelos.py`.")
    else:
        col_mapa, col_ctrl = st.columns([1.15, 1.0])

        with col_ctrl:
            st.subheader("1. Configuración del Mapa y Partida")
            mapa_sel = st.selectbox("Mapa:", ["M01", "M02", "M03", "M04", "M05"])
            comida_max = mapas[mapa_sel]["comida_maxima"]

            p1, p2, p3 = st.columns(3)
            estrategia = p1.selectbox("Estrategia:", ["hibrido", "evasivo", "recolector", "aleatorio"])
            prob_mov = p2.selectbox("Prob. mov. fantasma:", [0.5, 0.7, 0.9], index=1)
            agresividad = p3.selectbox("Agresividad:", [0.55, 0.75, 0.95], index=1)

            st.subheader("2. Posición de Pac-Man y Variables Actuales")
            pm1, pm2, pm3 = st.columns(3)
            pac_x = pm1.number_input("Pac-Man X (0-14):", min_value=0, max_value=14, value=1)
            pac_y = pm2.number_input("Pac-Man Y (0-12):", min_value=0, max_value=12, value=1)
            pac_dir = pm3.selectbox("Dirección Pac-Man:", ["E", "O", "N", "S"])

            v1, v2, v3, v4 = st.columns(4)
            vidas = v1.number_input("Vidas (1-3):", min_value=1, max_value=3, value=3)
            tiempo_poder = v2.number_input("Tiempo poder (0-13):", min_value=0, max_value=13, value=0)
            comida_rest = v3.number_input(f"Comida (0-{comida_max}):", min_value=0, max_value=comida_max, value=50)
            pildoras_rest = v4.number_input("Píldoras (0-4):", min_value=0, max_value=4, value=3)

            d1, d2, d3 = st.columns(3)
            puntuacion = d1.number_input("Puntuación:", min_value=0, max_value=10000, value=200)
            dist_comida = d2.number_input("Dist. comida (-1 si 0):", min_value=-1, max_value=50, value=1)
            dist_pildora = d3.number_input("Dist. píldora (-1 si 0):", min_value=-1, max_value=50, value=5)

            st.subheader("3. Posiciones y Estado de los 4 Fantasmas")
            pos_iniciales = {
                "Blinky": (13, 11),
                "Pinky": (13, 1),
                "Inky": (1, 11),
                "Clyde": (7, 7),
            }
            pos_fantasmas = {}
            dir_fantasmas = {}
            est_fantasmas = {}

            for fant in ["Blinky", "Pinky", "Inky", "Clyde"]:
                fc1, fc2, fc3, fc4 = st.columns([1, 1, 1, 1.3])
                x_def, y_def = pos_iniciales[fant]
                gx = fc1.number_input(f"{fant} X:", 0, 14, x_def, key=f"{fant}_x")
                gy = fc2.number_input(f"{fant} Y:", 0, 12, y_def, key=f"{fant}_y")
                gdir = fc3.selectbox(f"{fant} Dir:", ["N", "S", "O", "E"], key=f"{fant}_dir")
                gest = fc4.selectbox(f"{fant} Estado:", ["normal", "vulnerable"], key=f"{fant}_est")
                pos_fantasmas[fant] = (int(gx), int(gy))
                dir_fantasmas[fant] = gdir
                est_fantasmas[fant] = gest

        # Dibujamos el laberinto actualizado a la izquierda
        with col_mapa:
            fig_lab = dibujar_laberinto(mapas, mapa_sel, (int(pac_x), int(pac_y)), pos_fantasmas, est_fantasmas)
            st.pyplot(fig_lab)
            plt.close(fig_lab)

            st.write(f"**Modelo activo:** `{paquete['nombre_modelo']} ({paquete['configuracion']})` · **Umbral:** `{paquete['umbral']}`")

            if st.button("Estimar riesgo de perder una vida", type="primary"):
                # --- VALIDACIONES ESTRICTAS DEL ESTADO ---
                errores = []
                if not es_celda_transitable(mapas, mapa_sel, pac_x, pac_y):
                    errores.append(f"Pac-Man en ({pac_x}, {pac_y}) está sobre una pared '#' del mapa {mapa_sel}.")

                for fant, (gx, gy) in pos_fantasmas.items():
                    if not es_celda_transitable(mapas, mapa_sel, gx, gy):
                        errores.append(f"{fant} en ({gx}, {gy}) está sobre una pared '#' del mapa {mapa_sel}.")

                if comida_rest == 0 and dist_comida != -1:
                    errores.append("Si comida_restante es 0, dist_comida debe ser -1.")
                if comida_rest > 0 and dist_comida == -1:
                    errores.append("Si todavía queda comida (> 0), dist_comida no puede ser -1.")
                if pildoras_rest == 0 and dist_pildora != -1:
                    errores.append("Si pildoras_restantes es 0, dist_pildora debe ser -1.")
                if pildoras_rest > 0 and dist_pildora == -1:
                    errores.append("Si todavía quedan píldoras (> 0), dist_pildora no puede ser -1.")

                if len(errores) > 0:
                    for err in errores:
                        st.error(err)
                    st.warning("Corrige los errores anteriores. No se genera predicción para estados inválidos.")
                else:
                    # Calculamos variables derivadas directamente del laberinto
                    mov_val = contar_vecinos_validos(mapas, mapa_sel, pac_x, pac_y)
                    poder_act = 1.0 if tiempo_poder > 0 else 0.0

                    dists_bfs_4 = [
                        obtener_distancia_bfs(tabla_bfs, mapa_sel, pac_x, pac_y, gx, gy)
                        for gx, gy in pos_fantasmas.values()
                    ]
                    dist_min_reg = float(min(dists_bfs_4))
                    fant_cercanos = float(sum(1 for d in dists_bfs_4 if d <= 4))

                    # Armamos la fila única con exactamente los mismos nombres de columna del entrenamiento
                    fila_estado = pd.DataFrame([{
                        "mapa_id": mapa_sel,
                        "pacman_x": float(pac_x),
                        "pacman_y": float(pac_y),
                        "direccion": pac_dir,
                        "vidas": float(vidas),
                        "puntuacion": float(puntuacion),
                        "comida_restante": float(comida_rest),
                        "pildoras_restantes": float(pildoras_rest),
                        "tiempo_poder": float(tiempo_poder),
                        "dist_comida": float(dist_comida),
                        "dist_pildora": float(dist_pildora),
                        "movimientos_validos": float(mov_val),
                        "dist_min_registrada": dist_min_reg,
                        "fantasmas_cercanos": fant_cercanos,
                        "poder_activo": poder_act,
                        "blinky_x": float(pos_fantasmas["Blinky"][0]),
                        "blinky_y": float(pos_fantasmas["Blinky"][1]),
                        "blinky_dir": dir_fantasmas["Blinky"],
                        "blinky_estado": est_fantasmas["Blinky"],
                        "pinky_x": float(pos_fantasmas["Pinky"][0]),
                        "pinky_y": float(pos_fantasmas["Pinky"][1]),
                        "pinky_dir": dir_fantasmas["Pinky"],
                        "pinky_estado": est_fantasmas["Pinky"],
                        "inky_x": float(pos_fantasmas["Inky"][0]),
                        "inky_y": float(pos_fantasmas["Inky"][1]),
                        "inky_dir": dir_fantasmas["Inky"],
                        "inky_estado": est_fantasmas["Inky"],
                        "clyde_x": float(pos_fantasmas["Clyde"][0]),
                        "clyde_y": float(pos_fantasmas["Clyde"][1]),
                        "clyde_dir": dir_fantasmas["Clyde"],
                        "clyde_estado": est_fantasmas["Clyde"],
                        "estrategia": estrategia,
                        "prob_mov_fantasma": float(prob_mov),
                        "agresividad": float(agresividad),
                    }])

                    # Reutilizamos EXACTAMENTE la misma ingeniería de características que en entrenamiento
                    fila_con_features = agregar_caracteristicas(fila_estado, mapas, tabla_bfs)
                    X_pred = preparar_X(fila_con_features, paquete["cols_num"], paquete["cols_cat"])

                    # Inferencia usando el pipeline guardado (sin reentrenar)
                    proba = float(paquete["pipeline"].predict_proba(X_pred)[0, 1])
                    umbral = float(paquete["umbral"])
                    clase = 1 if proba >= umbral else 0

                    if clase == 1:
                        st.error(f"Clase predicha: **1 — Pierde una vida** | Probabilidad estimada: **{proba*100:.1f}%** (Umbral: {umbral:.2f})")
                    else:
                        st.success(f"Clase predicha: **0 — Sin pérdida de vida** | Probabilidad estimada: **{proba*100:.1f}%** (Umbral: {umbral:.2f})")

                    st.info("Aviso: esta probabilidad estima el riesgo según los patrones del simulador educativo y no garantiza el resultado futuro.")