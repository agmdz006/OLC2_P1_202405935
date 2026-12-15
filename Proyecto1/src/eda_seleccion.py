import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier

# Rutas automáticas
CARPETA_SRC = os.path.dirname(os.path.abspath(__file__))
CARPETA_PROYECTO = os.path.dirname(CARPETA_SRC)
RUTA_FEATURES = os.path.join(CARPETA_PROYECTO, "data", "processed", "estados_con_caracteristicas.csv")

if CARPETA_SRC not in sys.path:
    sys.path.insert(0, CARPETA_SRC)

from caracteristicas import dividir_por_partidas

# Variables que NUNCA entran como entrada de un modelo (son IDs, semillas o la etiqueta objetivo)
COLS_IDENTIFICADORES = ["partida_id", "turno", "semilla_simulacion", "codigo_sesion", "pierde_vida"]


def resumen_eda_entrenamiento(df_train):
    """
    Calcula las tablas estadísticas mínimas exigidas por la Sección B.1
    trabajando únicamente sobre los datos de entrenamiento.
    """
    # 1. Balance de la variable objetivo (0 vs 1)
    conteo_clase = df_train["pierde_vida"].value_counts().sort_index()
    prop_clase = df_train["pierde_vida"].value_counts(normalize=True).sort_index() * 100
    tabla_clases = pd.DataFrame({
        "cantidad": conteo_clase,
        "porcentaje": prop_clase.round(2),
    })

    # 2. Tasa de riesgo (promedio de pierde_vida) por mapa y por estrategia
    riesgo_mapa = df_train.groupby("mapa_id", as_index=False).agg(
        estados=("pierde_vida", "count"),
        tasa_pierde_vida=("pierde_vida", "mean"),
    )
    riesgo_mapa["tasa_pierde_vida"] = (riesgo_mapa["tasa_pierde_vida"] * 100).round(2)

    riesgo_estrategia = df_train.groupby("estrategia", as_index=False).agg(
        estados=("pierde_vida", "count"),
        tasa_pierde_vida=("pierde_vida", "mean"),
    )
    riesgo_estrategia["tasa_pierde_vida"] = (riesgo_estrategia["tasa_pierde_vida"] * 100).round(2)

    # 3. Comparación de promedios por clase (pierde_vida = 0 vs 1) en variables clave
    cols_comparar = [
        "dist_man_min", "dist_bfs_min", "dist_bfs_amenaza_min",
        "amenazas_cercanas_bfs", "tiempo_poder", "num_fantasmas_vulnerables",
        "movimientos_validos", "prop_comida_restante", "volumen", "ruido_aleatorio",
    ]
    cols_disponibles = [c for c in cols_comparar if c in df_train.columns]
    comparacion_clases = df_train.groupby("pierde_vida")[cols_disponibles].mean().round(3).T

    # 4. Medidas descriptivas básicas de variables numéricas
    descriptivas = df_train[cols_disponibles].describe().T[["count", "mean", "std", "min", "50%", "max"]].round(3)

    return {
        "tabla_clases": tabla_clases,
        "riesgo_mapa": riesgo_mapa,
        "riesgo_estrategia": riesgo_estrategia,
        "comparacion_clases": comparacion_clases,
        "descriptivas": descriptivas,
    }


def evaluar_importancia_variables(df_train):
    """
    Sección B.3: Evalúa cuantitativamente la utilidad de cada variable en df_train
    usando (1) correlación absoluta con pierde_vida y (2) importancia en un Random Forest.
    Incluye las columnas de game_metadata para demostrar con números que son ruido.
    """
    # Separamos la etiqueta y quitamos identificadores/semillas
    y_train = df_train["pierde_vida"].astype(int)
    cols_entrada = [c for c in df_train.columns if c not in COLS_IDENTIFICADORES]
    X_raw = df_train[cols_entrada].copy()

    # 1. Correlación de Pearson con pierde_vida (solo numéricas)
    correlaciones = df_train[cols_entrada + ["pierde_vida"]].corr(numeric_only=True)["pierde_vida"]
    correlaciones_abs = correlaciones.drop("pierde_vida", errors="ignore").abs()

    # 2. Preparar X_train para un Random Forest de diagnóstico (ajustando imputación SOLO en train)
    cols_num = list(X_raw.select_dtypes(include="number").columns)
    cols_cat = [c for c in cols_entrada if c not in cols_num]

    # Imputar numéricas con la mediana de entrenamiento
    imputador = SimpleImputer(strategy="median")
    X_num = pd.DataFrame(imputador.fit_transform(X_raw[cols_num]), columns=cols_num)

    # Rellenar categorías vacías con 'desconocido' y pasarlas a columnas 0/1 (One-Hot)
    X_cat_texto = X_raw[cols_cat].astype("string").fillna("desconocido")
    X_cat = pd.get_dummies(X_cat_texto, dtype=float)

    X_preparado = pd.concat([X_num, X_cat], axis=1)

    # Entrenamos un Random Forest rápido para medir qué variables usa más para separar 0 vs 1
    rf_diag = RandomForestClassifier(
        n_estimators=50,
        max_depth=10,
        random_state=42,
        n_jobs=-1,
    )
    rf_diag.fit(X_preparado, y_train)

    # Agrupamos la importancia de las columnas One-Hot de vuelta a su variable original
    # (ej. estrategia_evasivo + estrategia_hibrido -> suma total de 'estrategia')
    importancias_originales = {}
    for col_num in cols_num:
        importancias_originales[col_num] = 0.0
    for col_cat in cols_cat:
        importancias_originales[col_cat] = 0.0

    for nombre_col_prep, imp in zip(X_preparado.columns, rf_diag.feature_importances_):
        if nombre_col_prep in importancias_originales:
            importancias_originales[nombre_col_prep] += float(imp)
        else:
            # Buscar a qué columna categórica pertenece el prefijo
            for col_cat in cols_cat:
                if nombre_col_prep.startswith(f"{col_cat}_"):
                    importancias_originales[col_cat] += float(imp)
                    break

    # Armamos la tabla final ordenada de mayor a menor importancia
    filas_ranking = []
    for var, imp in importancias_originales.items():
        corr_val = correlaciones_abs.get(var, np.nan)
        filas_ranking.append({
            "variable": var,
            "importancia_rf": round(imp, 5),
            "corr_abs_objetivo": round(float(corr_val), 4) if not pd.isna(corr_val) else np.nan,
        })

    df_ranking = pd.DataFrame(filas_ranking).sort_values("importancia_rf", ascending=False).reset_index(drop=True)
    return df_ranking


# --- FUNCIONES DE GRÁFICAS DINÁMICAS (reutilizables en Streamlit) ---

def grafica_balance_clases(df_train):
    """Gráfica de barras de la distribución de pierde_vida (0 vs 1)."""
    fig, ax = plt.subplots(figsize=(6, 4))
    conteos = df_train["pierde_vida"].value_counts().sort_index()
    ax.bar(["0 (Sobrevive)", "1 (Pierde vida)"], conteos.values, color=["#2E86AB", "#D9534F"])
    ax.set_title("Distribución de la variable objetivo (Train)")
    ax.set_ylabel("Cantidad de estados")
    for i, val in enumerate(conteos.values):
        ax.text(i, val + 500, f"{val:,}", ha="center", fontweight="bold")
    fig.tight_layout()
    return fig


def grafica_riesgo_por_categoria(df_train, columna="estrategia"):
    """Gráfica de tasa de pérdida de vida (%) agrupada por mapa_id o estrategia."""
    fig, ax = plt.subplots(figsize=(7, 4))
    tasas = df_train.groupby(columna)["pierde_vida"].mean().sort_values(ascending=False) * 100
    ax.bar(tasas.index.astype(str), tasas.values, color="#4C72B0")
    ax.set_title(f"Tasa de pérdida de vida (%) por {columna} (Train)")
    ax.set_ylabel("% de estados con pierde_vida = 1")
    ax.set_ylim(0, max(tasas.values) * 1.15)
    for i, val in enumerate(tasas.values):
        ax.text(i, val + 0.8, f"{val:.1f}%", ha="center")
    fig.tight_layout()
    return fig


def grafica_correlaciones(df_train):
    """Mapa de calor de correlaciones entre variables numéricas clave y pierde_vida."""
    cols = [
        "pierde_vida", "dist_bfs_amenaza_min", "dist_man_amenaza_min",
        "dist_bfs_min", "dist_man_min", "amenazas_cercanas_bfs",
        "tiempo_poder", "num_fantasmas_vulnerables", "movimientos_validos",
        "prop_comida_restante", "vidas", "volumen", "ruido_aleatorio",
    ]
    cols_ok = [c for c in cols if c in df_train.columns]
    corr = df_train[cols_ok].corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Matriz de Correlaciones (Train)")
    fig.tight_layout()
    return fig


def grafica_histograma_por_clase(df_train, columna="dist_bfs_amenaza_min"):
    """Compara la distribución de una variable numérica entre clase 0 y clase 1."""
    fig, ax = plt.subplots(figsize=(7, 4))
    # Filtramos el valor centinela 99 para ver mejor la escala real si es una distancia
    datos = df_train[df_train[columna] < 99] if "dist" in columna else df_train
    c0 = datos[datos["pierde_vida"] == 0][columna].dropna()
    c1 = datos[datos["pierde_vida"] == 1][columna].dropna()

    ax.hist(c0, bins=20, alpha=0.6, label="0 (Sobrevive)", color="#2E86AB", density=True)
    ax.hist(c1, bins=20, alpha=0.6, label="1 (Pierde vida)", color="#D9534F", density=True)
    ax.set_title(f"Distribución de {columna} por clase (Train)")
    ax.set_xlabel(columna)
    ax.set_ylabel("Densidad")
    ax.legend()
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    print("Cargando dataset con características y separando Train (70%)...")
    df_all = pd.read_csv(RUTA_FEATURES)
    df_train, _, _, _ = dividir_por_partidas(df_all)

    res = resumen_eda_entrenamiento(df_train)

    print("\n=== 1. DISTRIBUCIÓN DE LA VARIABLE OBJETIVO (TRAIN) ===")
    print(res["tabla_clases"])

    print("\n=== 2. RIESGO DE PERDER VIDA POR MAPA (%) ===")
    print(res["riesgo_mapa"].to_string(index=False))

    print("\n=== 3. RIESGO DE PERDER VIDA POR ESTRATEGIA (%) ===")
    print(res["riesgo_estrategia"].to_string(index=False))

    print("\n=== 4. PROMEDIOS POR CLASE (0 = Sobrevive vs 1 = Pierde vida) ===")
    print(res["comparacion_clases"])

    print("\n=== 5. RANKING CUANTITATIVO DE IMPORTANCIA DE VARIABLES (TRAIN) ===")
    ranking = evaluar_importancia_variables(df_train)
    print("\n--- TOP 15 VARIABLES MÁS IMPORTANTES ---")
    print(ranking.head(15).to_string(index=False))

    print("\n--- ÚLTIMAS 15 VARIABLES (RUIDO / CONSTANTES / BAJA UTILIDAD) ---")
    print(ranking.tail(15).to_string(index=False))