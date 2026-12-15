import os
import sys
import pandas as pd

# Rutas automáticas basadas en la ubicación real de este archivo
CARPETA_SRC = os.path.dirname(os.path.abspath(__file__))
CARPETA_PROYECTO = os.path.dirname(CARPETA_SRC)
RUTA_RAW_DEFECTO = os.path.join(CARPETA_PROYECTO, "data", "raw")
RUTA_PROCESSED_DEFECTO = os.path.join(CARPETA_PROYECTO, "data", "processed", "estados_integrados.csv")

if CARPETA_SRC not in sys.path:
    sys.path.insert(0, CARPETA_SRC)

from limpieza import ejecutar_limpieza_completa

# Columnas de games.csv que solo se conocen al TERMINAR la partida (prohibidas por fuga de información)
COLUMNAS_FUTURAS_PROHIBIDAS = [
    "turnos_finales",
    "puntuacion_final",
    "vidas_finales",
    "resultado_final",
]


def aplanar_fantasmas(df_ghost):
    """
    Convierte las 4 filas por estado de ghost_states.csv en 1 sola fila por (partida_id, turno).
    En lugar de un pivot complejo, filtramos cada fantasma, renombramos sus columnas y los unimos lado a lado.
    """
    nombres_fantasmas = ["Blinky", "Pinky", "Inky", "Clyde"]
    tabla_aplanada = None

    for nombre in nombres_fantasmas:
        prefijo = nombre.lower()  # 'blinky', 'pinky', 'inky', 'clyde'

        # 1. Filtramos únicamente las filas de este fantasma
        sub = df_ghost[df_ghost["fantasma"] == nombre].copy()

        # 2. Seleccionamos sus datos y los renombramos con su prefijo
        sub = sub[["partida_id", "turno", "ghost_x", "ghost_y", "direccion_fantasma", "estado_fantasma"]]
        sub = sub.rename(columns={
            "ghost_x": f"{prefijo}_x",
            "ghost_y": f"{prefijo}_y",
            "direccion_fantasma": f"{prefijo}_dir",
            "estado_fantasma": f"{prefijo}_estado",
        })

        # 3. Lo pegamos horizontalmente por (partida_id, turno)
        if tabla_aplanada is None:
            tabla_aplanada = sub
        else:
            tabla_aplanada = pd.merge(
                tabla_aplanada,
                sub,
                on=["partida_id", "turno"],
                how="outer",
            )

    return tabla_aplanada


def resumir_eventos_hasta_t(df_events, df_pacman):
    """
    Para cada estado (partida_id, turno), cuenta cuántos eventos de cada tipo
    han ocurrido desde el inicio de esa partida HASTA ese turno inclusive (turno_evento <= turno).
    Nunca mira turnos futuros ni multiplica filas.
    """
    df_ev = df_events.copy()

    # 1. Creamos columnas indicadoras (1 si fue ese tipo de evento, 0 si no)
    df_ev["ev_comida"] = (df_ev["evento"] == "comida").astype(int)
    df_ev["ev_poder"] = (df_ev["evento"] == "poder").astype(int)
    df_ev["ev_fantasma"] = (df_ev["evento"] == "fantasma_comido").astype(int)
    df_ev["ev_muerte"] = (df_ev["evento"] == "muerte").astype(int)

    cols_conteo = ["ev_comida", "ev_poder", "ev_fantasma", "ev_muerte"]

    # 2. Sumamos por (partida_id, turno_evento) por si ocurrieron 2 eventos en el mismo turno
    eventos_por_turno = df_ev.groupby(["partida_id", "turno_evento"], as_index=False)[cols_conteo].sum()
    eventos_por_turno = eventos_por_turno.rename(columns={"turno_evento": "turno"})

    # 3. Armamos una línea de tiempo completa por partida uniendo los turnos de Pac-Man y los de eventos
    turnos_pac = df_pacman[["partida_id", "turno"]]
    turnos_ev = eventos_por_turno[["partida_id", "turno"]]

    linea_tiempo = pd.concat([turnos_pac, turnos_ev], ignore_index=True).drop_duplicates()
    linea_tiempo = linea_tiempo.sort_values(["partida_id", "turno"]).reset_index(drop=True)

    # 4. Pegamos los conteos de cada turno; donde no hubo evento ponemos 0
    linea_tiempo = pd.merge(linea_tiempo, eventos_por_turno, on=["partida_id", "turno"], how="left")
    linea_tiempo[cols_conteo] = linea_tiempo[cols_conteo].fillna(0)

    # 5. Suma acumulada (.cumsum) dentro de cada partida en orden de turno (solo acumula pasado <= t)
    linea_tiempo["ev_comida_acum"] = linea_tiempo.groupby("partida_id")["ev_comida"].cumsum().astype(int)
    linea_tiempo["ev_poder_acum"] = linea_tiempo.groupby("partida_id")["ev_poder"].cumsum().astype(int)
    linea_tiempo["ev_fantasma_acum"] = linea_tiempo.groupby("partida_id")["ev_fantasma"].cumsum().astype(int)
    linea_tiempo["ev_muerte_acum"] = linea_tiempo.groupby("partida_id")["ev_muerte"].cumsum().astype(int)

    cols_resultado = [
        "partida_id", "turno",
        "ev_comida_acum", "ev_poder_acum", "ev_fantasma_acum", "ev_muerte_acum",
    ]
    return linea_tiempo[cols_resultado]


def ejecutar_integracion(ruta_raw=None, ruta_salida=None, guardar_csv=True):
    """
    Ejecuta la limpieza de las 6 fuentes, valida correspondencias de llaves,
    integra todo en una sola tabla con 1 fila por (partida_id, turno) y la guarda en data/processed/.
    """
    if ruta_raw is None:
        ruta_raw = RUTA_RAW_DEFECTO
    if ruta_salida is None:
        ruta_salida = RUTA_PROCESSED_DEFECTO

    tablas, reporte_limpieza = ejecutar_limpieza_completa(ruta_raw)

    df_games = tablas["games"]
    df_meta = tablas["metadata"]
    df_pac = tablas["pacman"]
    df_ghost = tablas["ghosts"]
    df_events = tablas["events"]

    # 1. Aplanar fantasmas y resumir eventos históricos hasta t
    df_ghost_plano = aplanar_fantasmas(df_ghost)
    df_events_acum = resumir_eventos_hasta_t(df_events, df_pac)

    # 2. Verificar uniones sin correspondencia (requisito de trazabilidad A.1)
    claves_pac = set(zip(df_pac["partida_id"], df_pac["turno"]))
    claves_ghost = set(zip(df_ghost_plano["partida_id"], df_ghost_plano["turno"]))

    estados_sin_fantasmas = len(claves_pac - claves_ghost)
    fantasmas_sin_pacman = len(claves_ghost - claves_pac)

    estados_sin_games = int((~df_pac["partida_id"].isin(set(df_games["partida_id"]))).sum())
    estados_sin_meta = int((~df_pac["partida_id"].isin(set(df_meta["partida_id"]))).sum())

    # 3. Preparar games.csv quitando las columnas del futuro y mapa_id (ya está en df_pac)
    cols_quitar_games = COLUMNAS_FUTURAS_PROHIBIDAS + ["mapa_id"]
    df_games_observable = df_games.drop(columns=cols_quitar_games)

    # 4. Unir todo sobre nuestra tabla base df_pac usando LEFT JOIN
    df_integrado = pd.merge(df_pac, df_ghost_plano, on=["partida_id", "turno"], how="left")
    df_integrado = pd.merge(df_integrado, df_events_acum, on=["partida_id", "turno"], how="left")
    df_integrado = pd.merge(df_integrado, df_games_observable, on="partida_id", how="left")
    df_integrado = pd.merge(df_integrado, df_meta, on="partida_id", how="left")

    # Ordenamos por partida y turno para que sea fácil de inspeccionar
    df_integrado = df_integrado.sort_values(["partida_id", "turno"]).reset_index(drop=True)

    # Extraemos del reporte de limpieza cuántos estados crudos venían en pacman_states.csv
    fila_rep_pac = reporte_limpieza[reporte_limpieza["archivo"] == "pacman_states.csv"].iloc[0]

    resumen_integracion = {
        "estados_crudos_pacman": int(fila_rep_pac["filas_antes"]),
        "estados_descartados_duplicados": int(fila_rep_pac["duplicados_quitados"]),
        "estados_integrados_conservados": len(df_integrado),
        "partidas_unicas": int(df_integrado["partida_id"].nunique()),
        "columnas_finales": len(df_integrado.columns),
        "claves_duplicadas_finales": int(df_integrado.duplicated(subset=["partida_id", "turno"]).sum()),
        "estados_sin_fantasmas": estados_sin_fantasmas,
        "fantasmas_sin_pacman": fantasmas_sin_pacman,
        "estados_sin_games": estados_sin_games,
        "estados_sin_metadata": estados_sin_meta,
        "columnas_futuras_excluidas": COLUMNAS_FUTURAS_PROHIBIDAS,
    }

    if guardar_csv:
        os.makedirs(os.path.dirname(ruta_salida), exist_ok=True)
        df_integrado.to_csv(ruta_salida, index=False)

    return df_integrado, resumen_integracion, reporte_limpieza


if __name__ == "__main__":
    print("Integrando las 6 fuentes de datos...")
    df_final, info_int, _ = ejecutar_integracion()

    print("\n=== RESUMEN DE INTEGRACIÓN Y TRAZABILIDAD (SECCIÓN A.1) ===")
    for llave, valor in info_int.items():
        print(f"  - {llave}: {valor}")

    print(f"\nArchivo guardado exitosamente en: {RUTA_PROCESSED_DEFECTO}")
    print(f"Primeras columnas: {list(df_final.columns[:12])}")
    print(f"Últimas columnas:  {list(df_final.columns[-12:])}")