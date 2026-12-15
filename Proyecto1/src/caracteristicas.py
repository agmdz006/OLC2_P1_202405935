import os
import sys
import numpy as np
import pandas as pd

# Rutas automáticas
CARPETA_SRC = os.path.dirname(os.path.abspath(__file__))
CARPETA_PROYECTO = os.path.dirname(CARPETA_SRC)
RUTA_JSON_MAPAS = os.path.join(CARPETA_PROYECTO, "data", "raw", "maze_layouts.json")
RUTA_INTEGRADOS = os.path.join(CARPETA_PROYECTO, "data", "processed", "estados_integrados.csv")
RUTA_FEATURES = os.path.join(CARPETA_PROYECTO, "data", "processed", "estados_con_caracteristicas.csv")

if CARPETA_SRC not in sys.path:
    sys.path.insert(0, CARPETA_SRC)

from laberinto import (
    cargar_mapas,
    precalcular_distancias_bfs,
    distancia_manhattan,
    obtener_distancia_bfs,
)

# Valor alto fijo para representar "no hay amenaza activa" o "no quedan píldoras/comida"
VALOR_SIN_AMENAZA_O_RECURSO = 99.0


def dividir_por_partidas(df, prop_train=0.70, prop_val=0.15, semilla=42):
    """
    Divide la tabla en Entrenamiento (70%), Validación (15%) y Prueba (15%)
    agrupando por partida completa (partida_id). Ninguna partida se repite entre conjuntos.
    """
    # 1. Sacamos la lista de partidas únicas ordenadas para que la semilla siempre haga lo mismo
    partidas_unicas = sorted(df["partida_id"].unique())
    total_partidas = len(partidas_unicas)

    # 2. Revolvemos las partidas con semilla fija (reproducible)
    rng = np.random.RandomState(semilla)
    partidas_mezcladas = rng.permutation(partidas_unicas)

    # 3. Calculamos los puntos de corte (70% y 85%)
    corte_train = int(total_partidas * prop_train)
    corte_val = int(total_partidas * (prop_train + prop_val))

    ids_train = set(partidas_mezcladas[:corte_train])
    ids_val = set(partidas_mezcladas[corte_train:corte_val])
    ids_test = set(partidas_mezcladas[corte_val:])

    # 4. Filtramos la tabla original según a qué grupo cayó cada partida
    df_train = df[df["partida_id"].isin(ids_train)].reset_index(drop=True).copy()
    df_val = df[df["partida_id"].isin(ids_val)].reset_index(drop=True).copy()
    df_test = df[df["partida_id"].isin(ids_test)].reset_index(drop=True).copy()

    # 5. Verificación matemática de cero traslape entre partidas
    resumen_split = {
        "partidas_train": len(ids_train),
        "partidas_val": len(ids_val),
        "partidas_test": len(ids_test),
        "filas_train": len(df_train),
        "filas_val": len(df_val),
        "filas_test": len(df_test),
        "traslape_train_val": len(ids_train & ids_val),
        "traslape_train_test": len(ids_train & ids_test),
        "traslape_val_test": len(ids_val & ids_test),
    }
    return df_train, df_val, df_test, resumen_split


def agregar_caracteristicas(df, mapas, tabla_bfs):
    """
    Calcula y agrega las nuevas variables de ingeniería de características.
    Esta MISMA función se usa tanto para los 138,234 registros de entrenamiento
    como para 1 sola fila cuando el usuario hace una predicción en la interfaz.
    """
    df_out = df.copy()
    fantasmas = ["blinky", "pinky", "inky", "clyde"]

    # 1. Calcular distancia Manhattan y distancia BFS real hacia cada uno de los 4 fantasmas
    for f in fantasmas:
        lista_man = []
        lista_bfs = []

        for mid, px, py, gx, gy in zip(
            df_out["mapa_id"],
            df_out["pacman_x"],
            df_out["pacman_y"],
            df_out[f"{f}_x"],
            df_out[f"{f}_y"],
        ):
            d_man = distancia_manhattan(px, py, gx, gy)
            d_bfs = obtener_distancia_bfs(tabla_bfs, mid, px, py, gx, gy)

            lista_man.append(np.nan if d_man is None else float(d_man))
            lista_bfs.append(np.nan if d_bfs is None else float(d_bfs))

        df_out[f"dist_man_{f}"] = lista_man
        df_out[f"dist_bfs_{f}"] = lista_bfs

    # 2. Calcular variables resumen de amenaza, vulnerabilidad y protección de paredes
    dist_man_min_list = []
    dist_bfs_min_list = []
    dist_man_amenaza_list = []
    dist_bfs_amenaza_list = []
    amenazas_cercanas_list = []
    num_vulnerables_list = []

    for i in range(len(df_out)):
        todas_man = []
        todas_bfs = []
        amenazas_man = []
        amenazas_bfs = []
        cercanas_bfs = 0
        vulnerables = 0
        hay_fantasma_normal = False

        for f in fantasmas:
            d_man = df_out[f"dist_man_{f}"].iat[i]
            d_bfs = df_out[f"dist_bfs_{f}"].iat[i]
            estado = df_out[f"{f}_estado"].iat[i]

            if not pd.isna(d_man):
                todas_man.append(d_man)
            if not pd.isna(d_bfs):
                todas_bfs.append(d_bfs)

            if estado == "vulnerable":
                vulnerables += 1
            elif estado == "normal":
                hay_fantasma_normal = True
                if not pd.isna(d_man):
                    amenazas_man.append(d_man)
                if not pd.isna(d_bfs):
                    amenazas_bfs.append(d_bfs)
                    if d_bfs <= 4:
                        cercanas_bfs += 1

        # Mínimos generales (sin distinguir vulnerabilidad)
        dist_man_min_list.append(min(todas_man) if len(todas_man) > 0 else np.nan)
        dist_bfs_min_list.append(min(todas_bfs) if len(todas_bfs) > 0 else np.nan)

        # Mínimos SOLO hacia fantasmas peligrosos ('normal')
        if len(amenazas_man) > 0:
            dist_man_amenaza_list.append(min(amenazas_man))
        elif not hay_fantasma_normal:
            # Todos los fantasmas están vulnerables -> no hay amenaza real
            dist_man_amenaza_list.append(VALOR_SIN_AMENAZA_O_RECURSO)
        else:
            # Había fantasma normal pero le faltaban coordenadas -> NaN para imputar en train
            dist_man_amenaza_list.append(np.nan)

        if len(amenazas_bfs) > 0:
            dist_bfs_amenaza_list.append(min(amenazas_bfs))
        elif not hay_fantasma_normal:
            dist_bfs_amenaza_list.append(VALOR_SIN_AMENAZA_O_RECURSO)
        else:
            dist_bfs_amenaza_list.append(np.nan)

        amenazas_cercanas_list.append(float(cercanas_bfs))
        num_vulnerables_list.append(float(vulnerables))

    df_out["dist_man_min"] = dist_man_min_list
    df_out["dist_bfs_min"] = dist_bfs_min_list
    df_out["dist_man_amenaza_min"] = dist_man_amenaza_list
    df_out["dist_bfs_amenaza_min"] = dist_bfs_amenaza_list
    df_out["amenazas_cercanas_bfs"] = amenazas_cercanas_list
    df_out["num_fantasmas_vulnerables"] = num_vulnerables_list

    # 3. Proporción de comida restante (0.0 a 1.0) según el tamaño de cada mapa
    comida_max_mapa = {mid: info["comida_maxima"] for mid, info in mapas.items()}
    max_por_fila = df_out["mapa_id"].map(comida_max_mapa)
    df_out["prop_comida_restante"] = df_out["comida_restante"] / max_por_fila

    # 4. Tratamiento correcto del valor especial -1 en dist_comida y dist_pildora
    # Indicador binario: 1 si todavía hay recurso en el mapa, 0 si es -1
    df_out["tiene_comida_disp"] = np.where(
        df_out["dist_comida"].isna(), np.nan, (df_out["dist_comida"] >= 0).astype(float)
    )
    df_out["tiene_pildora_disp"] = np.where(
        df_out["dist_pildora"].isna(), np.nan, (df_out["dist_pildora"] >= 0).astype(float)
    )
    # Versión segura donde -1 se cambia por 99.0 para que no parezca "distancia muy corta"
    df_out["dist_comida_segura"] = np.where(
        df_out["dist_comida"] == -1, VALOR_SIN_AMENAZA_O_RECURSO, df_out["dist_comida"]
    )
    df_out["dist_pildora_segura"] = np.where(
        df_out["dist_pildora"] == -1, VALOR_SIN_AMENAZA_O_RECURSO, df_out["dist_pildora"]
    )

    # 5. Relación entre BFS y Manhattan (si es > 1, hay paredes protegiendo a Pac-Man)
    df_out["ratio_bfs_manhattan_min"] = df_out["dist_bfs_min"] / (df_out["dist_man_min"] + 1.0)

    return df_out


if __name__ == "__main__":
    print("Cargando mapas y precalculando BFS...")
    mapas = cargar_mapas(RUTA_JSON_MAPAS)
    tabla_bfs = precalcular_distancias_bfs(mapas)

    print("Cargando estados_integrados.csv...")
    df_int = pd.read_csv(RUTA_INTEGRADOS)

    print("Calculando distancias Manhattan, BFS y nuevas características (tarda ~2-4 seg)...")
    df_feat = agregar_caracteristicas(df_int, mapas, tabla_bfs)
    df_feat.to_csv(RUTA_FEATURES, index=False)

    print(f"Guardado en: {RUTA_FEATURES}")
    print(f"Total filas: {len(df_feat)} | Total columnas: {len(df_feat.columns)}")

    # Probamos la partición 70 / 15 / 15 por partidas completas
    df_train, df_val, df_test, info_split = dividir_por_partidas(df_feat)
    print("\n=== VERIFICACIÓN DE PARTICIÓN AGRUPADA POR PARTIDA (70/15/15) ===")
    for k, v in info_split.items():
        print(f"  - {k}: {v}")

    # Pequeña comparación de promedio Manhattan vs BFS en entrenamiento
    print("\n=== COMPARACIÓN RÁPIDA EN TRAIN: MANHATTAN VS BFS ===")
    print(f"  - Promedio dist_man_min: {df_train['dist_man_min'].mean():.2f}")
    print(f"  - Promedio dist_bfs_min: {df_train['dist_bfs_min'].mean():.2f}")
    print(f"  - Promedio dist_bfs_amenaza_min (cuando hay amenaza < 99): "
          f"{df_train[df_train['dist_bfs_amenaza_min'] < 99]['dist_bfs_amenaza_min'].mean():.2f}")