import os
import sys
import time
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

# Rutas automáticas
CARPETA_SRC = os.path.dirname(os.path.abspath(__file__))
CARPETA_PROYECTO = os.path.dirname(CARPETA_SRC)
RUTA_RAW = os.path.join(CARPETA_PROYECTO, "data", "raw")
RUTA_FEATURES = os.path.join(CARPETA_PROYECTO, "data", "processed", "estados_con_caracteristicas.csv")
RUTA_MODELO_FINAL = os.path.join(CARPETA_PROYECTO, "models", "modelo_final.joblib")
RUTA_REPORTE_EXP = os.path.join(CARPETA_PROYECTO, "reports", "resultados_experimentos.csv")

if CARPETA_SRC not in sys.path:
    sys.path.insert(0, CARPETA_SRC)

from integracion import aplanar_fantasmas, COLUMNAS_FUTURAS_PROHIBIDAS
from caracteristicas import dividir_por_partidas

SEMILLA = 42

# --- LISTAS DE COLUMNAS PARA CADA ETAPA ---

# Etapas 1 y 2: columnas originales observables (incluye el ruido de game_metadata)
COLS_ORIG_NUM = [
    "pacman_x", "pacman_y", "vidas", "puntuacion", "comida_restante",
    "pildoras_restantes", "tiempo_poder", "dist_comida", "dist_pildora",
    "movimientos_validos", "dist_min_registrada", "fantasmas_cercanos", "poder_activo",
    "blinky_x", "blinky_y", "pinky_x", "pinky_y", "inky_x", "inky_y", "clyde_x", "clyde_y",
    "prob_mov_fantasma", "agresividad", "vidas_iniciales", "volumen", "ruido_aleatorio",
]
COLS_ORIG_CAT = [
    "mapa_id", "direccion",
    "blinky_dir", "blinky_estado", "pinky_dir", "pinky_estado",
    "inky_dir", "inky_estado", "clyde_dir", "clyde_estado",
    "estrategia", "tema_visual", "resolucion", "control", "idioma",
]

# Etapa 3 (Selección): quitamos game_metadata (ruido) y vidas_iniciales (constante)
COLS_SEL_NUM = [
    "pacman_x", "pacman_y", "vidas", "puntuacion", "comida_restante",
    "pildoras_restantes", "tiempo_poder", "dist_comida", "dist_pildora",
    "movimientos_validos", "dist_min_registrada", "fantasmas_cercanos", "poder_activo",
    "blinky_x", "blinky_y", "pinky_x", "pinky_y", "inky_x", "inky_y", "clyde_x", "clyde_y",
    "prob_mov_fantasma", "agresividad",
]
COLS_SEL_CAT = [
    "mapa_id", "direccion",
    "blinky_dir", "blinky_estado", "pinky_dir", "pinky_estado",
    "inky_dir", "inky_estado", "clyde_dir", "clyde_estado",
    "estrategia",
]

# Etapa 4 (Ingeniería): agregamos Manhattan, BFS y nuestras variables nuevas
COLS_ING_SOLO_MAN = [
    "dist_man_blinky", "dist_man_pinky", "dist_man_inky", "dist_man_clyde",
    "dist_man_min", "dist_man_amenaza_min",
]
COLS_ING_SOLO_BFS = [
    "dist_bfs_blinky", "dist_bfs_pinky", "dist_bfs_inky", "dist_bfs_clyde",
    "dist_bfs_min", "dist_bfs_amenaza_min", "amenazas_cercanas_bfs",
]
COLS_ING_EXTRAS = [
    "num_fantasmas_vulnerables", "prop_comida_restante",
    "dist_comida_segura", "dist_pildora_segura", "ratio_bfs_manhattan_min",
]
COLS_ING_NUM = COLS_SEL_NUM + COLS_ING_SOLO_MAN + COLS_ING_SOLO_BFS + COLS_ING_EXTRAS
COLS_ING_CAT = COLS_SEL_CAT


def preparar_X(df, cols_num, cols_cat):
    """Asegura tipos limpios (float en numéricas, object/np.nan en texto) para Scikit-learn."""
    X = df[cols_num + cols_cat].copy()
    for c in cols_num:
        X[c] = pd.to_numeric(X[c], errors="coerce").astype(float)
    for c in cols_cat:
        X[c] = X[c].astype(object)
        X.loc[pd.isna(X[c]), c] = np.nan
    return X


def construir_pipeline(modelo, cols_num, cols_cat, escalar=False):
    """
    Arma un Pipeline completo: imputa y codifica SOLO con train al hacer .fit(),
    evitando cualquier fuga de información hacia validación o prueba.
    """
    pasos_num = [("imputador", SimpleImputer(strategy="median"))]
    if escalar:
        pasos_num.append(("escalador", StandardScaler()))

    pasos_cat = [
        ("imputador", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]

    preprocesador = ColumnTransformer(
        transformers=[
            ("num", Pipeline(pasos_num), cols_num),
            ("cat", Pipeline(pasos_cat), cols_cat),
        ]
    )

    return Pipeline([
        ("preprocesador", preprocesador),
        ("modelo", modelo),
    ])


def calcular_metricas(y_real, probas, umbral=0.50):
    """Calcula las 5 métricas exigidas + los 4 números de la matriz de confusión."""
    y_pred = (probas >= umbral).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_real, y_pred).ravel()
    return {
        "accuracy": round(float(accuracy_score(y_real, y_pred)), 4),
        "precision": round(float(precision_score(y_real, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_real, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_real, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_real, probas)), 4),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def cargar_datos_etapa1_basico():
    """
    Construye la tabla para la Etapa 1 (preprocesamiento básico válido):
    solo elimina duplicados exactos, excluye columnas futuras y une las fuentes
    SIN hacer limpieza ampliada de '6 bloques', 'nomral', outliers ni paredes '#'.
    """
    df_games = pd.read_csv(os.path.join(RUTA_RAW, "games.csv")).drop_duplicates()
    df_meta = pd.read_csv(os.path.join(RUTA_RAW, "game_metadata.csv")).drop_duplicates()
    df_pac = pd.read_csv(os.path.join(RUTA_RAW, "pacman_states.csv")).drop_duplicates()
    df_ghost = pd.read_csv(os.path.join(RUTA_RAW, "ghost_states.csv")).drop_duplicates()

    df_ghost_plano = aplanar_fantasmas(df_ghost)
    df_games_obs = df_games.drop(columns=COLUMNAS_FUTURAS_PROHIBIDAS + ["mapa_id"])

    df = pd.merge(df_pac, df_ghost_plano, on=["partida_id", "turno"], how="left")
    df = pd.merge(df, df_games_obs, on="partida_id", how="left")
    df = pd.merge(df, df_meta, on="partida_id", how="left")
    return df


def evaluar_modelos_en_etapa(nombre_etapa, df_train, df_val, cols_num, cols_cat):
    """Entrena los 3 modelos con configuración base sobre una etapa y mide en Validación."""
    X_train = preparar_X(df_train, cols_num, cols_cat)
    y_train = df_train["pierde_vida"].astype(int).values
    X_val = preparar_X(df_val, cols_num, cols_cat)
    y_val = df_val["pierde_vida"].astype(int).values

    modelos = [
        ("Regresión Logística", LogisticRegression(C=1.0, max_iter=500, random_state=SEMILLA), True, "C=1.0, cw=None"),
        ("Árbol de Decisión", DecisionTreeClassifier(max_depth=10, min_samples_leaf=10, random_state=SEMILLA), False, "depth=10, leaf=10"),
        ("Random Forest", RandomForestClassifier(n_estimators=60, max_depth=12, random_state=SEMILLA, n_jobs=-1), False, "n=60, depth=12"),
    ]

    resultados = []
    for nombre, clf, escalar, desc_cfg in modelos:
        inicio = time.time()
        pipe = construir_pipeline(clf, cols_num, cols_cat, escalar=escalar)
        pipe.fit(X_train, y_train)
        tiempo = round(time.time() - inicio, 2)

        probas_val = pipe.predict_proba(X_val)[:, 1]
        metricas = calcular_metricas(y_val, probas_val, umbral=0.50)

        fila = {
            "etapa": nombre_etapa,
            "modelo": nombre,
            "configuracion": desc_cfg,
            "tiempo_seg": tiempo,
            **metricas,
        }
        resultados.append(fila)
        print(f"  [{nombre_etapa}] {nombre:20s} -> F1={metricas['f1']:.4f} | ROC-AUC={metricas['roc_auc']:.4f} | {tiempo}s")

    return resultados


def ajustar_con_group_kfold(df_train, df_val, cols_num, cols_cat):
    """
    Sección C.2: Evalúa 3 configuraciones por cada modelo usando validación cruzada
    agrupada por partida (GroupKFold de 3 folds) para elegir la mejor configuración
    de cada clasificador en la Etapa 4.
    """
    X_train = preparar_X(df_train, cols_num, cols_cat)
    y_train = df_train["pierde_vida"].astype(int).values
    grupos = df_train["partida_id"].values

    X_val = preparar_X(df_val, cols_num, cols_cat)
    y_val = df_val["pierde_vida"].astype(int).values

    gkf = GroupKFold(n_splits=3)

    # 3 configuraciones por modelo explorando los parámetros pedidos en la tabla C.2
    grilla = {
        "Regresión Logística": [
            ("C=0.1, cw=None", LogisticRegression(C=0.1, max_iter=500, random_state=SEMILLA), True),
            ("C=1.0, cw=None", LogisticRegression(C=1.0, max_iter=500, random_state=SEMILLA), True),
            ("C=1.0, cw=balanced", LogisticRegression(C=1.0, class_weight="balanced", max_iter=500, random_state=SEMILLA), True),
        ],
        "Árbol de Decisión": [
            ("depth=8, leaf=20, nodes=80", DecisionTreeClassifier(max_depth=8, min_samples_leaf=20, max_leaf_nodes=80, random_state=SEMILLA), False),
            ("depth=12, leaf=15, nodes=200", DecisionTreeClassifier(max_depth=12, min_samples_leaf=15, max_leaf_nodes=200, random_state=SEMILLA), False),
            ("depth=16, leaf=10, nodes=350", DecisionTreeClassifier(max_depth=16, min_samples_leaf=10, max_leaf_nodes=350, random_state=SEMILLA), False),
        ],
        "Random Forest": [
            ("n=60, depth=10, nodes=150", RandomForestClassifier(n_estimators=60, max_depth=10, max_leaf_nodes=150, random_state=SEMILLA, n_jobs=-1), False),
            ("n=80, depth=14, nodes=350", RandomForestClassifier(n_estimators=80, max_depth=14, max_leaf_nodes=350, random_state=SEMILLA, n_jobs=-1), False),
            ("n=100, depth=18, nodes=600", RandomForestClassifier(n_estimators=100, max_depth=18, max_leaf_nodes=600, random_state=SEMILLA, n_jobs=-1), False),
        ],
    }

    historial_cv = []
    mejores_etapa4 = []
    pipelines_entrenados = {}

    for nombre_modelo, configs in grilla.items():
        mejor_cv_f1 = -1.0
        mejor_cfg_tupla = None

        print(f"\n  Ajustando {nombre_modelo} con GroupKFold (3 folds)...")
        for desc_cfg, clf, escalar in configs:
            f1_folds = []
            auc_folds = []

            for idx_tr, idx_va in gkf.split(X_train, y_train, groups=grupos):
                pipe_fold = construir_pipeline(clf, cols_num, cols_cat, escalar=escalar)
                pipe_fold.fit(X_train.iloc[idx_tr], y_train[idx_tr])
                probas_fold = pipe_fold.predict_proba(X_train.iloc[idx_va])[:, 1]
                m_fold = calcular_metricas(y_train[idx_va], probas_fold, umbral=0.50)
                f1_folds.append(m_fold["f1"])
                auc_folds.append(m_fold["roc_auc"])

            prom_f1 = round(float(np.mean(f1_folds)), 4)
            prom_auc = round(float(np.mean(auc_folds)), 4)
            print(f"    - {desc_cfg:28s} -> CV F1={prom_f1:.4f} | CV ROC-AUC={prom_auc:.4f}")

            historial_cv.append({
                "modelo": nombre_modelo,
                "configuracion": desc_cfg,
                "cv_f1_promedio": prom_f1,
                "cv_roc_auc_promedio": prom_auc,
            })

            if prom_f1 > mejor_cv_f1:
                mejor_cv_f1 = prom_f1
                mejor_cfg_tupla = (desc_cfg, clf, escalar)

        # Reentrenamos la mejor configuración de este modelo sobre todo df_train y medimos en df_val
        desc_gan, clf_gan, esc_gan = mejor_cfg_tupla
        inicio = time.time()
        pipe_final = construir_pipeline(clf_gan, cols_num, cols_cat, escalar=esc_gan)
        pipe_final.fit(X_train, y_train)
        tiempo = round(time.time() - inicio, 2)

        probas_val = pipe_final.predict_proba(X_val)[:, 1]
        metricas_val = calcular_metricas(y_val, probas_val, umbral=0.50)

        mejores_etapa4.append({
            "etapa": "4_ingenieria_ajuste",
            "modelo": nombre_modelo,
            "configuracion": desc_gan,
            "tiempo_seg": tiempo,
            **metricas_val,
        })
        pipelines_entrenados[nombre_modelo] = (pipe_final, desc_gan, metricas_val)

    return mejores_etapa4, historial_cv, pipelines_entrenados


def buscar_mejor_umbral(y_val, probas_val):
    """Prueba umbrales de 0.30 a 0.65 en Validación para elegir el que maximiza F1."""
    mejor_u = 0.50
    mejor_f1 = -1.0
    for u in [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]:
        m = calcular_metricas(y_val, probas_val, umbral=u)
        if m["f1"] > mejor_f1:
            mejor_f1 = m["f1"]
            mejor_u = u
    return mejor_u, mejor_f1


def ejecutar_experimentos_completos():
    """Corre las 4 etapas + Dummy + comparación Manhattan vs BFS + evaluación final en Test."""
    print("1. Cargando datasets y generando particiones constantes (70/15/15 por partida)...")
    df_feat = pd.read_csv(RUTA_FEATURES)
    df_train, df_val, df_test, info_split = dividir_por_partidas(df_feat, semilla=SEMILLA)

    df_basico = cargar_datos_etapa1_basico()
    df_train_b, df_val_b, _, _ = dividir_por_partidas(df_basico, semilla=SEMILLA)

    todos_resultados = []

    # 0. Clasificador base (Dummy: clase mayoritaria)
    y_train = df_train["pierde_vida"].astype(int).values
    y_val = df_val["pierde_vida"].astype(int).values
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(df_train[["turno"]], y_train)
    probas_dummy = dummy.predict_proba(df_val[["turno"]])[:, 1]
    m_dummy = calcular_metricas(y_val, probas_dummy, umbral=0.50)
    todos_resultados.append({
        "etapa": "0_base_dummy",
        "modelo": "Dummy (Mayoritaria)",
        "configuracion": "most_frequent",
        "tiempo_seg": 0.0,
        **m_dummy,
    })
    print(f"  [0_base_dummy] Dummy -> Accuracy={m_dummy['accuracy']} | F1={m_dummy['f1']} | ROC-AUC={m_dummy['roc_auc']}")

    # Etapa 1: Preprocesamiento básico válido
    print("\n2. Ejecutando Etapa 1 (Preprocesamiento básico válido)...")
    todos_resultados += evaluar_modelos_en_etapa("1_basico", df_train_b, df_val_b, COLS_ORIG_NUM, COLS_ORIG_CAT)

    # Etapa 2: Limpieza ampliada
    print("\n3. Ejecutando Etapa 2 (Limpieza ampliada)...")
    todos_resultados += evaluar_modelos_en_etapa("2_limpieza", df_train, df_val, COLS_ORIG_NUM, COLS_ORIG_CAT)

    # Etapa 3: Selección de características (sin ruido de metadata)
    print("\n4. Ejecutando Etapa 3 (Selección de características)...")
    todos_resultados += evaluar_modelos_en_etapa("3_seleccion", df_train, df_val, COLS_SEL_NUM, COLS_SEL_CAT)

    # Etapa 4: Ingeniería de características + Ajuste con GroupKFold
    print("\n5. Ejecutando Etapa 4 (Ingeniería + Ajuste con GroupKFold)...")
    res_e4, historial_cv, pipes_e4 = ajustar_con_group_kfold(df_train, df_val, COLS_ING_NUM, COLS_ING_CAT)
    todos_resultados += res_e4

    # Comparación directa Manhattan vs BFS (requisito B.2) con Random Forest
    print("\n6. Comparando Manhattan vs BFS (Sección B.2) en Validación...")
    for etiqueta_comp, cols_extra in [
        ("Solo Manhattan", COLS_ING_SOLO_MAN),
        ("Solo BFS", COLS_ING_SOLO_BFS),
        ("Manhattan + BFS + Extras", COLS_ING_SOLO_MAN + COLS_ING_SOLO_BFS + COLS_ING_EXTRAS),
    ]:
        cols_n = COLS_SEL_NUM + cols_extra
        X_tr_c = preparar_X(df_train, cols_n, COLS_SEL_CAT)
        X_va_c = preparar_X(df_val, cols_n, COLS_SEL_CAT)
        rf_c = construir_pipeline(
            RandomForestClassifier(n_estimators=60, max_depth=12, random_state=SEMILLA, n_jobs=-1),
            cols_n, COLS_SEL_CAT, escalar=False
        )
        rf_c.fit(X_tr_c, y_train)
        m_c = calcular_metricas(y_val, rf_c.predict_proba(X_va_c)[:, 1])
        print(f"  - {etiqueta_comp:25s} -> F1={m_c['f1']:.4f} | ROC-AUC={m_c['roc_auc']:.4f}")

    # Seleccionar el modelo ganador de Etapa 4 por mejor F1 en Validación
    ganador_nombre = max(pipes_e4.keys(), key=lambda k: pipes_e4[k][2]["f1"])
    pipe_ganador, cfg_ganadora, _ = pipes_e4[ganador_nombre]

    # Buscar el mejor umbral en Validación
    X_val_ing = preparar_X(df_val, COLS_ING_NUM, COLS_ING_CAT)
    probas_val_gan = pipe_ganador.predict_proba(X_val_ing)[:, 1]
    mejor_umbral, _ = buscar_mejor_umbral(y_val, probas_val_gan)
    metricas_val_final = calcular_metricas(y_val, probas_val_gan, umbral=mejor_umbral)

    # Evaluación FINAL sin reajuste sobre el conjunto de PRUEBA (df_test)
    X_test_ing = preparar_X(df_test, COLS_ING_NUM, COLS_ING_CAT)
    y_test = df_test["pierde_vida"].astype(int).values
    probas_test_gan = pipe_ganador.predict_proba(X_test_ing)[:, 1]
    metricas_test_final = calcular_metricas(y_test, probas_test_gan, umbral=mejor_umbral)

    # Análisis de errores por mapa y por estrategia en Prueba (Sección C.3)
    df_err = df_test[["mapa_id", "estrategia", "pierde_vida"]].copy()
    df_err["pred"] = (probas_test_gan >= mejor_umbral).astype(int)
    df_err["error"] = (df_err["pred"] != df_err["pierde_vida"]).astype(int)
    err_mapa = df_err.groupby("mapa_id")["error"].mean().mul(100).round(2).to_dict()
    err_estrategia = df_err.groupby("estrategia")["error"].mean().mul(100).round(2).to_dict()

    # Guardar tabla de experimentos en reports/
    df_resultados = pd.DataFrame(todos_resultados)
    os.makedirs(os.path.dirname(RUTA_REPORTE_EXP), exist_ok=True)
    df_resultados.to_csv(RUTA_REPORTE_EXP, index=False)

    # Guardar el modelo ganador completo con joblib en models/
    paquete_modelo = {
        "pipeline": pipe_ganador,
        "nombre_modelo": ganador_nombre,
        "configuracion": cfg_ganadora,
        "umbral": mejor_umbral,
        "cols_num": COLS_ING_NUM,
        "cols_cat": COLS_ING_CAT,
        "semilla": SEMILLA,
        "metricas_val": metricas_val_final,
        "metricas_test": metricas_test_final,
        "errores_por_mapa_pct": err_mapa,
        "errores_por_estrategia_pct": err_estrategia,
        "info_split": info_split,
    }
    os.makedirs(os.path.dirname(RUTA_MODELO_FINAL), exist_ok=True)
    joblib.dump(paquete_modelo, RUTA_MODELO_FINAL)

    return df_resultados, pd.DataFrame(historial_cv), paquete_modelo


if __name__ == "__main__":
    df_res, df_cv, paquete = ejecutar_experimentos_completos()

    print("\n=== TABLA COMPARATIVA DE LOS 3 MODELOS Y LAS 4 ETAPAS (VALIDACIÓN) ===")
    print(df_res[["etapa", "modelo", "accuracy", "precision", "recall", "f1", "roc_auc", "tiempo_seg"]].to_string(index=False))

    print(f"\n=== MODELO GANADOR GUARDADO EN {RUTA_MODELO_FINAL} ===")
    print(f"  - Modelo:        {paquete['nombre_modelo']} ({paquete['configuracion']})")
    print(f"  - Umbral óptimo: {paquete['umbral']} (elegido en Validación)")
    print(f"  - Métricas VAL:  {paquete['metricas_val']}")
    print(f"  - Métricas TEST: {paquete['metricas_test']}")
    print(f"  - % Error en TEST por mapa:       {paquete['errores_por_mapa_pct']}")
    print(f"  - % Error en TEST por estrategia: {paquete['errores_por_estrategia_pct']}")