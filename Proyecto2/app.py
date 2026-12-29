import os
import sys
import time
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

# Configuro las rutas del proyecto para que las importaciones 'from src....' funcionen siempre
CARPETA_PROYECTO = os.path.dirname(os.path.abspath(__file__))
CARPETA_SRC = os.path.join(CARPETA_PROYECTO, "src")
CARPETA_MODELS = os.path.join(CARPETA_PROYECTO, "models")
CARPETA_REPORTS = os.path.join(CARPETA_PROYECTO, "reports")

if CARPETA_PROYECTO not in sys.path:
    sys.path.insert(0, CARPETA_PROYECTO)
if CARPETA_SRC not in sys.path:
    sys.path.insert(0, CARPETA_SRC)

from src.entorno import Entorno_Parcela, TABLA_CLIMA, NOMBRE_ACCIONES, calcular_fase
from src.agentes import (
    AgenteAleatorio,
    AgenteReigoFijo,
    AgenteRiegoUmbral,
    AgenteQLearning,
    AgenteSARSA,
    cargar_agente_desde_json,
)
from src.experimentos import (
    SEMILLAS_VALIDACION,
    SEMILLAS_PRUEBA,
    OFFSET_BASELINE_ALEATORIO,
    entrenar_agente,
    evaluar_agente_en_semilla,
)
from src.visualizacion import (
    dibujar_parcela_bloques,
    grafica_curvas_aprendizaje,
    grafica_comparativa_agentes,
)

st.set_page_config(page_title="AgroMind · RL OLC2", layout="wide")
st.title("AgroMind — Optimización de Riego con Aprendizaje por Refuerzo")
st.caption("Entorno simulado de 90 días · Q-Learning y SARSA tabulares (240 estados × 4 acciones)")


def construir_agente_por_nombre(nombre_sel, semilla_clima):
    """
    Construyo o cargo desde disco el agente que el usuario eligió en el selector.
    Para Q-Learning y SARSA cargo sus tablas Q guardadas sin volver a entrenar.
    """
    if nombre_sel == "Q-Learning (guardado)":
        ruta = os.path.join(CARPETA_MODELS, "q_learning_final.json")
        if not os.path.exists(ruta):
            return None, "No existe models/q_learning_final.json. Corre primero src/experimentos.py."
        ag, _ = cargar_agente_desde_json(ruta)
        return ag, None

    if nombre_sel == "SARSA (guardado)":
        ruta = os.path.join(CARPETA_MODELS, "sarsa_final.json")
        if not os.path.exists(ruta):
            return None, "No existe models/sarsa_final.json. Corre primero src/experimentos.py."
        ag, _ = cargar_agente_desde_json(ruta)
        return ag, None

    if nombre_sel == "Riego por umbral":
        return AgenteRiegoUmbral(), None

    if nombre_sel == "Riego fijo":
        return AgenteReigoFijo(), None

    # Baseline aleatorio con semilla independiente = semilla_climatica + 300,000
    return AgenteAleatorio(semilla=semilla_clima + OFFSET_BASELINE_ALEATORIO), None


def iniciar_estado_simulacion(nombre_agente, semilla_clima):
    """Inicializo una temporada limpia en st.session_state para avanzar día a día."""
    agente, error = construir_agente_por_nombre(nombre_agente, semilla_clima)
    if error is not None:
        st.error(error)
        return False

    env = Entorno_Parcela()
    estado = env.reiniciar(semilla=int(semilla_clima))

    st.session_state["sim_env"] = env
    st.session_state["sim_estado"] = estado
    st.session_state["sim_agente"] = agente
    st.session_state["sim_nombre_agente"] = nombre_agente
    st.session_state["sim_semilla"] = int(semilla_clima)
    st.session_state["sim_historial"] = []
    st.session_state["sim_ultimo_paso"] = None
    return True


def ejecutar_un_paso_simulacion():
    """Avanza exactamente 1 día en modo evaluación (ε = 0, sin actualizar la tabla Q)."""
    env = st.session_state["sim_env"]
    if env.terminado:
        return

    agente = st.session_state["sim_agente"]
    estado = st.session_state["sim_estado"]

    accion = agente.elegir_accion(estado, humedad_exacta=env.humedad, en_evaluacion=True)
    estado_sig, _, _, info_paso = env.ejecutar_dia(accion)

    st.session_state["sim_estado"] = estado_sig
    st.session_state["sim_ultimo_paso"] = info_paso
    st.session_state["sim_historial"].append(info_paso)


tab_sim, tab_train, tab_eval = st.tabs([
    "1. Simulación del Cultivo",
    "2. Entrenamiento (sin animación)",
    "3. Evaluación Comparativa (5 Agentes)",
])


# =====================================================================
# PESTAÑA 1: SIMULACIÓN INTERACTIVA (DÍA A DÍA O TEMPORADA COMPLETA)
# =====================================================================
with tab_sim:
    st.header("Simulación de Temporada — Vista de Evaluación (ε = 0, sin actualizar Q)")

    c_sel1, c_sel2 = st.columns([2, 1])
    agente_sel = c_sel1.selectbox(
        "Elige el agente a simular:",
        ["Q-Learning (guardado)", "SARSA (guardado)", "Riego por umbral", "Riego fijo", "Aleatorio"],
    )
    semilla_sim = c_sel2.number_input("Semilla climática:", min_value=0, max_value=999999, value=200000, step=1)

    # Si es la primera vez o el usuario cambió agente/semilla, inicializo la temporada
    necesita_inicio = (
        "sim_env" not in st.session_state
        or st.session_state.get("sim_nombre_agente") != agente_sel
        or st.session_state.get("sim_semilla") != int(semilla_sim)
    )
    if necesita_inicio:
        iniciar_estado_simulacion(agente_sel, int(semilla_sim))

    # Controles obligatorios de la maqueta (Figura 4, página 18)
    b1, b2, b3 = st.columns(3)
    if b1.button("Siguiente día", type="primary"):
        if "sim_env" in st.session_state:
            ejecutar_un_paso_simulacion()

    if b2.button("Temporada completa"):
        if "sim_env" in st.session_state:
            while not st.session_state["sim_env"].terminado:
                ejecutar_un_paso_simulacion()

    if b3.button("Reiniciar temporada"):
        iniciar_estado_simulacion(agente_sel, int(semilla_sim))

    if "sim_env" in st.session_state:
        env = st.session_state["sim_env"]
        ultimo = st.session_state["sim_ultimo_paso"]

        col_izq, col_der = st.columns([1.3, 1.0])

        with col_izq:
            clima_mostrar = ultimo["clima_codigo"] if (env.terminado and ultimo) else env.clima_actual()
            riego_mostrar = ultimo["riego_mm"] if ultimo else 0
            fig_parc = dibujar_parcela_bloques(
                humedad=env.humedad,
                salud=env.salud,
                crecimiento=env.crecimiento,
                clima_codigo=clima_mostrar,
                dia=env.dia,
                ultimo_riego=riego_mostrar,
            )
            st.pyplot(fig_parc)
            plt.close(fig_parc)

        with col_der:
            st.subheader(f"Día {env.dia} / 90 — Fase {calcular_fase(env.dia)}")

            # Barras de progreso de los 3 indicadores principales
            st.write(f"**Humedad:** {env.humedad}%")
            st.progress(env.humedad / 100.0)

            st.write(f"**Salud:** {env.salud}%")
            st.progress(env.salud / 100.0)

            pct_crec = min(100.0, (100.0 * env.crecimiento) / 180.0)
            st.write(f"**Crecimiento:** {env.crecimiento:.1f} / 180 ({pct_crec:.1f}%)")
            st.progress(pct_crec / 100.0)

            st.markdown("---")
            clima_txt = TABLA_CLIMA[clima_mostrar]["nombre"]
            st.write(f"**Clima del día:** {clima_txt}")
            st.write(f"**Agua acumulada:** {env.agua} mm · **Días óptimos (45-75):** {env.dias_optimos}")
            st.write(f"**Recompensa acumulada:** {env.recompensa_acumulada:.2f}")

            if ultimo is not None:
                st.write(f"**Última acción (Día {ultimo['dia']}):** {NOMBRE_ACCIONES[ultimo['accion']]}")
                st.write(f"**Recompensa del paso:** {ultimo['recompensa']:+.2f} (diaria: {ultimo['r_diaria']:+.2f}, bono: {ultimo['bono']:+.2f})")

            if env.terminado:
                if env.motivo_fin == "dia_90_completado":
                    st.success("Temporada completada con éxito: el cultivo sobrevivió hasta el día 90.")
                else:
                    st.error(f"Episodio terminado por muerte del cultivo en el día {env.dia} (Salud = 0).")
            else:
                st.info(f"Estado discreto actual (F, H, C, S): `{st.session_state['sim_estado']}`")

        # Trazabilidad diaria y exportación CSV (Reporte 3 obligatorio)
        if len(st.session_state["sim_historial"]) > 0:
            st.subheader("Trazabilidad diaria de la temporada")
            df_traza = pd.DataFrame(st.session_state["sim_historial"])
            st.dataframe(df_traza)

            csv_traza = df_traza.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Descargar trazabilidad diaria (.CSV)",
                data=csv_traza,
                file_name=f"trazabilidad_{agente_sel.split()[0].lower()}_semilla_{semilla_sim}.csv",
                mime="text/csv",
            )


# =====================================================================
# PESTAÑA 2: ENTRENAMIENTO INTERACTIVO (SIN ANIMACIÓN)
# =====================================================================
with tab_train:
    st.header("Entrenamiento de Agentes RL (sin pausas artificiales)")

    c1, c2, c3 = st.columns(3)
    alg_ent = c1.selectbox("Algoritmo:", ["Q-Learning", "SARSA"])
    num_ep = c2.number_input("Episodios (mín. 2,000):", min_value=500, max_value=10000, value=2500, step=500)
    semilla_ag = c3.number_input("Semilla del agente:", min_value=0, max_value=99999, value=42, step=1)

    h1, h2, h3, h4 = st.columns(4)
    alpha_val = h1.slider("Tasa de aprendizaje (alpha):", 0.01, 0.50, 0.10, 0.01)
    gamma_val = h2.slider("Factor de descuento (gamma):", 0.80, 0.99, 0.95, 0.01)
    eps_min_val = h3.slider("Epsilon mínimo:", 0.01, 0.20, 0.05, 0.01)
    dec_val = h4.slider("Decaimiento por episodio:", 0.980, 0.999, 0.995, 0.001, format="%.3f")

    if st.button("Iniciar entrenamiento ahora", type="primary"):
        barra = st.progress(10, text=f"Entrenando {alg_ent} por {num_ep} episodios...")
        t0 = time.time()

        if alg_ent == "Q-Learning":
            ag_nuevo = AgenteQLearning(
                alpha=alpha_val, gamma=gamma_val,
                epsilon_inicial=1.0, epsilon_min=eps_min_val,
                decaimiento=dec_val, semilla_agente=int(semilla_ag),
            )
        else:
            ag_nuevo = AgenteSARSA(
                alpha=alpha_val, gamma=gamma_val,
                epsilon_inicial=1.0, epsilon_min=eps_min_val,
                decaimiento=dec_val, semilla_agente=int(semilla_ag),
            )

        hist = entrenar_agente(ag_nuevo, num_episodios=int(num_ep), nombre_config="custom_ui")
        barra.progress(75, text="Evaluando en las 100 temporadas de Validación (100,000..100,099)...")
        prom_val, _ = evaluar_agente_en_semilla(ag_nuevo, SEMILLAS_VALIDACION)
        duracion = round(time.time() - t0, 2)
        barra.progress(100, text="¡Entrenamiento y validación finalizados!")

        df_hist_ui = pd.DataFrame(hist)
        st.session_state["ent_agente"] = ag_nuevo
        st.session_state["ent_df"] = df_hist_ui
        st.session_state["ent_val"] = prom_val
        st.success(f"{alg_ent} entrenado ({num_ep} episodios) en {duracion}s.")

    if "ent_df" in st.session_state:
        st.subheader("Métricas en Validación (100,000..100,099)")
        st.json(st.session_state["ent_val"])

        fig_c = grafica_curvas_aprendizaje(st.session_state["ent_df"], algoritmo=st.session_state["ent_agente"].algoritmo)
        st.pyplot(fig_c)
        plt.close(fig_c)

        col_g1, col_g2 = st.columns(2)
        if col_g1.button("Guardar esta tabla Q en models/"):
            ag_g = st.session_state["ent_agente"]
            archivo_dest = "q_learning_final.json" if ag_g.algoritmo == "Q-Learning" else "sarsa_final.json"
            ruta_dest = os.path.join(CARPETA_MODELS, archivo_dest)
            ag_g.guardar_json(ruta_dest, metadatos_extra={"origen": "interfaz_streamlit"})
            st.success(f"Tabla Q guardada en {ruta_dest}")

        csv_ep = st.session_state["ent_df"].to_csv(index=False).encode("utf-8")
        col_g2.download_button(
            label="Descargar entrenamiento por episodio (.CSV)",
            data=csv_ep,
            file_name="entrenamiento_episodios_ui.csv",
            mime="text/csv",
        )


# =====================================================================
# PESTAÑA 3: EVALUACIÓN COMPARATIVA DE LOS 5 AGENTES (SIN REENTRENAR)
# =====================================================================
with tab_eval:
    st.header("Evaluación Comparativa — Protocolo Común (Prueba: 200,000..200,099)")

    ruta_ql = os.path.join(CARPETA_MODELS, "q_learning_final.json")
    ruta_sarsa = os.path.join(CARPETA_MODELS, "sarsa_final.json")
    ruta_val_csv = os.path.join(CARPETA_REPORTS, "evaluacion_validacion.csv")
    ruta_ent_csv = os.path.join(CARPETA_REPORTS, "entrenamiento_episodios.csv")

    if st.button("Cargar tablas Q guardadas y evaluar los 5 agentes en Prueba (100 temporadas)"):
        if not (os.path.exists(ruta_ql) and os.path.exists(ruta_sarsa)):
            st.error("Faltan las tablas Q en models/. Ejecuta primero `python3 src/experimentos.py`.")
        else:
            with st.spinner("Evaluando los 5 agentes en las mismas 100 temporadas (200,000..200,099)..."):
                ag_ql, _ = cargar_agente_desde_json(ruta_ql)
                ag_sarsa, _ = cargar_agente_desde_json(ruta_sarsa)

                lista_5 = [
                    AgenteAleatorio(),
                    AgenteReigoFijo(),
                    AgenteRiegoUmbral(),
                    ag_ql,
                    ag_sarsa,
                ]
                resumenes = []
                detalles = []
                for ag in lista_5:
                    p, d = evaluar_agente_en_semilla(ag, SEMILLAS_PRUEBA)
                    resumenes.append(p)
                    detalles.append(d)

                st.session_state["eval_resumen"] = pd.DataFrame(resumenes)
                st.session_state["eval_detalle"] = pd.concat(detalles, ignore_index=True)
            st.success("Evaluación final completada sin modificar ninguna tabla Q.")

    # Si no se ha corrido en vivo aún, cargo el resumen guardado en reports/ si existe
    df_res_mostrar = st.session_state.get("eval_resumen")
    if df_res_mostrar is None:
        ruta_res = os.path.join(CARPETA_REPORTS, "evaluacion_prueba_resumen.csv")
        if os.path.exists(ruta_res):
            df_res_mostrar = pd.read_csv(ruta_res)

    if df_res_mostrar is not None:
        st.subheader("Tabla comparativa de los 5 agentes (Prueba Final)")
        st.dataframe(df_res_mostrar)

        fig_comp = grafica_comparativa_agentes(df_res_mostrar)
        st.pyplot(fig_comp)
        plt.close(fig_comp)

        csv_comp = df_res_mostrar.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Descargar tabla comparativa (.CSV)",
            data=csv_comp,
            file_name="evaluacion_prueba_resumen.csv",
            mime="text/csv",
        )

    if os.path.exists(ruta_val_csv):
        st.subheader("Selección de hiperparámetros en Validación (3 configs × 2 algoritmos)")
        st.dataframe(pd.read_csv(ruta_val_csv))

    if os.path.exists(ruta_ent_csv):
        st.subheader("Curvas de aprendizaje (Entrenamiento)")
        df_ent_all = pd.read_csv(ruta_ent_csv)
        col_c1, col_c2 = st.columns(2)
        with col_c1:
            fig_ql = grafica_curvas_aprendizaje(df_ent_all, "Q-Learning")
            st.pyplot(fig_ql)
            plt.close(fig_ql)
        with col_c2:
            fig_sa = grafica_curvas_aprendizaje(df_ent_all, "SARSA")
            st.pyplot(fig_sa)
            plt.close(fig_sa)