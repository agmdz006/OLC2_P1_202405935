import os
import sys
import numpy as np
import pandas as pd

# Calculamos automáticamente dónde está Proyecto1/src y Proyecto1/data/raw
CARPETA_SRC = os.path.dirname(os.path.abspath(__file__))
CARPETA_PROYECTO = os.path.dirname(CARPETA_SRC)
RUTA_RAW_DEFECTO = os.path.join(CARPETA_PROYECTO, "data", "raw")

# Agregamos Proyecto1/src a las rutas de búsqueda de Python
if CARPETA_SRC not in sys.path:
    sys.path.insert(0, CARPETA_SRC)

from laberinto import cargar_mapas, es_celda_transitable, contar_vecinos_validos  
    
    
    
    
def limpiar_games(df):
    '''Limpiamos games.csv contenido como: duplicados, espacios en tecto y rangos numéricos'''
    filas_antes = len(df)
    nulos_antes = int(df.isnull().sum().sum())
    duplicados = int(df.duplicated().sum())
    
    
    df = df.drop_duplicates().reset_index(drop=True).copy()
    
    #1. Normalizamos columnas de texto
    df["mapa_id"] = df["mapa_id"].astype("string").str.strip().str.upper()
    df["estrategia"] = df["estrategia"].astype("string").str.strip().str.lower()
    df["resultado_final"] = df["resultado_final"].astype("string").str.strip().str.lower()


    #2 Convertimos a decimal las columnas donde podríamos marcar errores con np.nan 
    df["prob_mov_fantasma"] = pd.to_numeric(df["prob_mov_fantasma"], errors="coerce").astype(float)
    df["agresividad"] = pd.to_numeric(df["agresividad"], errors="coerce").astype(float)
    df["puntuacion_final"] = pd.to_numeric(df["puntuacion_final"], errors="coerce").astype(float)

    invalidos = 0
    
    mask_prob = df["prob_mov_fantasma"].notna() & ~df["prob_mov_fantasma"].isin([0.5, 0.7, 0.9])
    invalidos += int(mask_prob.sum())
    df.loc[mask_prob, "prob_mov_fantasma"] = np.nan

    # agresividad solo permite 0.55, 0.75 o 0.95
    mask_agre = df["agresividad"].notna() & ~df["agresividad"].isin([0.55, 0.75, 0.95])
    invalidos += int(mask_agre.sum())
    df.loc[mask_agre, "agresividad"] = np.nan

    # puntuacion_final: atrapar el valor centinela 99999999 o negativos
    mask_punt = df["puntuacion_final"].notna() & ((df["puntuacion_final"] < 0) | (df["puntuacion_final"] > 10000))
    invalidos += int(mask_punt.sum())
    df.loc[mask_punt, "puntuacion_final"] = np.nan

    # Verificar que la clave primaria (partida_id) haya quedado única
    claves_repetidas = int(df.duplicated(subset=["partida_id"]).sum())

    resumen = {
        "archivo": "games.csv",
        "filas_antes": filas_antes,
        "duplicados_quitados": duplicados,
        "filas_despues": len(df),
        "nulos_antes": nulos_antes,
        "errores_anulados": invalidos,
        "nulos_despues": int(df.isnull().sum().sum()),
        "claves_repetidas": claves_repetidas,
    }
    return df, resumen


def limpiar_metadata(df):
    """Limpia game_metadata.csv: duplicados, tema_visual y volumen fuera de 0..100."""
    filas_antes = len(df)
    nulos_antes = int(df.isnull().sum().sum())
    duplicados = int(df.duplicated().sum())

    df = df.drop_duplicates().reset_index(drop=True).copy()

    # 1. Normalizar textos
    for col in ["tema_visual", "resolucion", "control", "idioma"]:
        df[col] = df[col].astype("string").str.strip().str.lower()

    # 2. Validar volumen (0 a 100; atrapa el 180)
    df["volumen"] = pd.to_numeric(df["volumen"], errors="coerce").astype(float)
    mask_vol = df["volumen"].notna() & ((df["volumen"] < 0) | (df["volumen"] > 100))
    invalidos = int(mask_vol.sum())
    df.loc[mask_vol, "volumen"] = np.nan

    claves_repetidas = int(df.duplicated(subset=["partida_id"]).sum())

    resumen = {
        "archivo": "game_metadata.csv",
        "filas_antes": filas_antes,
        "duplicados_quitados": duplicados,
        "filas_despues": len(df),
        "nulos_antes": nulos_antes,
        "errores_anulados": invalidos,
        "nulos_despues": int(df.isnull().sum().sum()),
        "claves_repetidas": claves_repetidas,
    }
    return df, resumen


def limpiar_pacman_states(df, mapas, mapa_por_partida):
    """Limpia pacman_states.csv: textos en números, rangos y validación contra paredes '#'."""
    filas_antes = len(df)
    nulos_antes = int(df.isnull().sum().sum())
    duplicados = int(df.duplicated().sum())

    df = df.drop_duplicates().reset_index(drop=True).copy()

    # 1. Normalizar mapa_id y dirección
    df["mapa_id"] = df["mapa_id"].astype("string").str.strip().str.upper()
    df["direccion"] = df["direccion"].astype("string").str.strip().str.upper()

    # Verificar coherencia de mapa_id contra games.csv
    mapa_esperado = df["partida_id"].map(mapa_por_partida)
    discrepancias_mapa = int((df["mapa_id"] != mapa_esperado).sum())
    if discrepancias_mapa > 0:
        df["mapa_id"] = mapa_esperado

    # 2. Rescatar números que traían palabras pegadas ('0 turnos', '6 bloques', 'Sí'/'No')
    col_tp = df["tiempo_poder"].astype("string").str.lower()
    col_tp = col_tp.str.replace("turnos", "", regex=False).str.replace("turno", "", regex=False).str.strip()
    df["tiempo_poder"] = pd.to_numeric(col_tp, errors="coerce").astype(float)

    for col in ["dist_pildora", "dist_min_registrada"]:
        texto = df[col].astype("string").str.lower()
        texto = texto.str.replace("bloques", "", regex=False).str.replace("bloque", "", regex=False).str.strip()
        df[col] = pd.to_numeric(texto, errors="coerce").astype(float)

    col_pa = df["poder_activo"].astype("string").str.strip().str.lower()
    col_pa = col_pa.replace({"sí": "1", "si": "1", "no": "0"})
    df["poder_activo"] = pd.to_numeric(col_pa, errors="coerce").astype(float)

    # Pasar columnas numéricas a float para poder asignar np.nan sin conflicto de tipos
    cols_num = [
        "pacman_x", "pacman_y", "vidas", "puntuacion", "comida_restante",
        "pildoras_restantes", "dist_comida", "movimientos_validos", "fantasmas_cercanos"
    ]
    for col in cols_num:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)

    invalidos = 0

    # Dirección fuera de N, S, O, E
    mask_dir = df["direccion"].notna() & ~df["direccion"].isin(["N", "S", "O", "E"])
    invalidos += int(mask_dir.sum())
    df.loc[mask_dir, "direccion"] = pd.NA

    # 3. Validar rangos numéricos según DICCIONARIO.md
    reglas_rango = [
        ("vidas", 1, 3),               # Atrapa vidas = -5
        ("puntuacion", 0, 10000),      # Atrapa puntuacion = 99999999
        ("pildoras_restantes", 0, 4),
        ("tiempo_poder", 0, 13),
        ("dist_comida", -1, 195),      # IMPORTANTE: -1 sí es válido (no queda comida)
        ("dist_pildora", -1, 195),     # IMPORTANTE: -1 sí es válido (no quedan píldoras)
        ("dist_min_registrada", 0, 195),
        ("fantasmas_cercanos", 0, 4),
        ("poder_activo", 0, 1),
        ("pacman_x", 0, 14),           # Atrapa pacman_x = 999
        ("pacman_y", 0, 12),
    ]

    for col, minimo, maximo in reglas_rango:
        mask = df[col].notna() & ((df[col] < minimo) | (df[col] > maximo))
        invalidos += int(mask.sum())
        df.loc[mask, col] = np.nan

    # Validar comida_restante contra el máximo real de su mapa (0 a 81..83; atrapa -15)
    comida_max_mapa = {mid: info["comida_maxima"] for mid, info in mapas.items()}
    limite_comida = df["mapa_id"].map(comida_max_mapa)
    mask_comida = df["comida_restante"].notna() & ((df["comida_restante"] < 0) | (df["comida_restante"] > limite_comida))
    invalidos += int(mask_comida.sum())
    df.loc[mask_comida, "comida_restante"] = np.nan

    # 4. Validar que (pacman_x, pacman_y) no caiga encima de una pared '#'
    caidas_en_pared = []
    for mid, px, py in zip(df["mapa_id"], df["pacman_x"], df["pacman_y"]):
        if not pd.isna(px) and not pd.isna(py):
            valida = es_celda_transitable(mapas, mid, px, py)
            caidas_en_pared.append(not valida)
        else:
            caidas_en_pared.append(False)

    mask_pared = pd.Series(caidas_en_pared)
    invalidos += int(mask_pared.sum())
    df.loc[mask_pared, ["pacman_x", "pacman_y"]] = np.nan

    # 5. Validar movimientos_validos (1 a 4; atrapa el 8)
    # Si era inválido pero conocemos la celda válida de Pac-Man, recalculamos el dato exacto del mapa
    mask_mov = df["movimientos_validos"].notna() & ((df["movimientos_validos"] < 1) | (df["movimientos_validos"] > 4))
    invalidos += int(mask_mov.sum())
    for idx in df.index[mask_mov]:
        mid = df.loc[idx, "mapa_id"]
        px = df.loc[idx, "pacman_x"]
        py = df.loc[idx, "pacman_y"]
        vecinos_reales = contar_vecinos_validos(mapas, mid, px, py)
        if vecinos_reales is not None:
            df.loc[idx, "movimientos_validos"] = float(vecinos_reales)
        else:
            df.loc[idx, "movimientos_validos"] = np.nan

    claves_repetidas = int(df.duplicated(subset=["partida_id", "turno"]).sum())

    resumen = {
        "archivo": "pacman_states.csv",
        "filas_antes": filas_antes,
        "duplicados_quitados": duplicados,
        "filas_despues": len(df),
        "nulos_antes": nulos_antes,
        "errores_anulados": invalidos,
        "nulos_despues": int(df.isnull().sum().sum()),
        "claves_repetidas": claves_repetidas,
    }
    return df, resumen


def limpiar_ghost_states(df, mapas, mapa_por_partida):
    """Limpia ghost_states.csv: nombres, errores de ortografía ('nomral') y coordenadas."""
    filas_antes = len(df)
    nulos_antes = int(df.isnull().sum().sum())
    duplicados = int(df.duplicated().sum())

    df = df.drop_duplicates().reset_index(drop=True).copy()

    # 1. Normalizar textos y corregir errores de ortografía detectados en auditoría
    df["fantasma"] = df["fantasma"].astype("string").str.strip().str.capitalize()
    df["direccion_fantasma"] = df["direccion_fantasma"].astype("string").str.strip().str.upper()

    est = df["estado_fantasma"].astype("string").str.strip().str.lower()
    est = est.replace({"nomral": "normal", "vulnreable": "vulnerable"})
    df["estado_fantasma"] = est

    df["ghost_x"] = pd.to_numeric(df["ghost_x"], errors="coerce").astype(float)
    df["ghost_y"] = pd.to_numeric(df["ghost_y"], errors="coerce").astype(float)

    invalidos = 0

    mask_dir = df["direccion_fantasma"].notna() & ~df["direccion_fantasma"].isin(["N", "S", "O", "E"])
    invalidos += int(mask_dir.sum())
    df.loc[mask_dir, "direccion_fantasma"] = pd.NA

    mask_est = df["estado_fantasma"].notna() & ~df["estado_fantasma"].isin(["normal", "vulnerable"])
    invalidos += int(mask_est.sum())
    df.loc[mask_est, "estado_fantasma"] = pd.NA

    # 2. Validar rangos de coordenadas (atrapa ghost_y = -3)
    mask_gx = df["ghost_x"].notna() & ((df["ghost_x"] < 0) | (df["ghost_x"] > 14))
    invalidos += int(mask_gx.sum())
    df.loc[mask_gx, "ghost_x"] = np.nan

    mask_gy = df["ghost_y"].notna() & ((df["ghost_y"] < 0) | (df["ghost_y"] > 12))
    invalidos += int(mask_gy.sum())
    df.loc[mask_gy, "ghost_y"] = np.nan

    # 3. Validar que el fantasma no esté parado sobre una pared '#'
    caidas_en_pared = []
    for pid, gx, gy in zip(df["partida_id"], df["ghost_x"], df["ghost_y"]):
        if not pd.isna(gx) and not pd.isna(gy):
            mid = mapa_por_partida.get(pid)
            valida = es_celda_transitable(mapas, mid, gx, gy)
            caidas_en_pared.append(not valida)
        else:
            caidas_en_pared.append(False)

    mask_pared = pd.Series(caidas_en_pared)
    invalidos += int(mask_pared.sum())
    df.loc[mask_pared, ["ghost_x", "ghost_y"]] = np.nan

    claves_repetidas = int(df.duplicated(subset=["partida_id", "turno", "fantasma"]).sum())

    resumen = {
        "archivo": "ghost_states.csv",
        "filas_antes": filas_antes,
        "duplicados_quitados": duplicados,
        "filas_despues": len(df),
        "nulos_antes": nulos_antes,
        "errores_anulados": invalidos,
        "nulos_despues": int(df.isnull().sum().sum()),
        "claves_repetidas": claves_repetidas,
    }
    return df, resumen


def limpiar_game_events(df):
    """Limpia game_events.csv: duplicados, espacios en actor y 'pts' en valor."""
    filas_antes = len(df)
    nulos_antes = int(df.isnull().sum().sum())
    duplicados = int(df.duplicated().sum())

    df = df.drop_duplicates().reset_index(drop=True).copy()

    df["evento"] = df["evento"].astype("string").str.strip().str.lower()
    df["actor"] = df["actor"].astype("string").str.strip().str.capitalize()

    # Quitar 'pts' de la columna valor ('10 pts' -> 10.0)
    col_val = df["valor"].astype("string").str.lower()
    col_val = col_val.str.replace("pts", "", regex=False).str.replace("pt", "", regex=False).str.strip()
    df["valor"] = pd.to_numeric(col_val, errors="coerce").astype(float)

    claves_repetidas = int(df.duplicated(subset=["partida_id", "evento_id"]).sum())

    resumen = {
        "archivo": "game_events.csv",
        "filas_antes": filas_antes,
        "duplicados_quitados": duplicados,
        "filas_despues": len(df),
        "nulos_antes": nulos_antes,
        "errores_anulados": 0,
        "nulos_despues": int(df.isnull().sum().sum()),
        "claves_repetidas": claves_repetidas,
    }
    return df, resumen


def ejecutar_limpieza_completa(ruta_raw=None):
    """Carga los 6 archivos desde data/raw, limpia los 5 CSV y devuelve tablas + reporte."""
    if ruta_raw is None:
        ruta_raw = RUTA_RAW_DEFECTO
    mapas = cargar_mapas(os.path.join(ruta_raw, "maze_layouts.json"))

    df_games_raw = pd.read_csv(os.path.join(ruta_raw, "games.csv"))
    df_meta_raw = pd.read_csv(os.path.join(ruta_raw, "game_metadata.csv"))
    df_pac_raw = pd.read_csv(os.path.join(ruta_raw, "pacman_states.csv"))
    df_ghost_raw = pd.read_csv(os.path.join(ruta_raw, "ghost_states.csv"))
    df_events_raw = pd.read_csv(os.path.join(ruta_raw, "game_events.csv"))

    df_games, res_games = limpiar_games(df_games_raw)

    # Diccionario {partida_id: mapa_id} para validar coordenadas en pacman y fantasmas
    mapa_por_partida = dict(zip(df_games["partida_id"], df_games["mapa_id"]))

    df_meta, res_meta = limpiar_metadata(df_meta_raw)
    df_pac, res_pac = limpiar_pacman_states(df_pac_raw, mapas, mapa_por_partida)
    df_ghost, res_ghost = limpiar_ghost_states(df_ghost_raw, mapas, mapa_por_partida)
    df_events, res_events = limpiar_game_events(df_events_raw)

    tablas_limpias = {
        "mapas": mapas,
        "games": df_games,
        "metadata": df_meta,
        "pacman": df_pac,
        "ghosts": df_ghost,
        "events": df_events,
    }

    df_reporte = pd.DataFrame([res_games, res_meta, res_pac, res_ghost, res_events])
    return tablas_limpias, df_reporte


if __name__ == "__main__":
    print("Ejecutando limpieza y validación contra mapas...")
    tablas, reporte = ejecutar_limpieza_completa()
    print("\n=== REPORTE ANTES VS. DESPUÉS POR FUENTE ===")
    print(reporte.to_string(index=False))