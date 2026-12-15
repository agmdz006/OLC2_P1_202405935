"""
Pruebas de validación, integridad e inferencia para GhostPredict.
"""
import os
import sys
import joblib
import pandas as pd

# Rutas automáticas del proyecto
CARPETA_TESTS = os.path.dirname(os.path.abspath(__file__))
CARPETA_PROYECTO = os.path.dirname(CARPETA_TESTS)
CARPETA_SRC = os.path.join(CARPETA_PROYECTO, "src")

if CARPETA_PROYECTO not in sys.path:
    sys.path.insert(0, CARPETA_PROYECTO)
if CARPETA_SRC not in sys.path:
    sys.path.insert(0, CARPETA_SRC)

from src.laberinto import (
    cargar_mapas,
    precalcular_distancias_bfs,
    es_celda_transitable,
    contar_vecinos_validos,
    distancia_manhattan,
    obtener_distancia_bfs,
)
from src.caracteristicas import dividir_por_partidas, agregar_caracteristicas
from src.modelos import preparar_X, RUTA_MODELO_FINAL, RUTA_REPORTE_EXP, RUTA_FEATURES
from src.reportes import generar_reporte_pdf


def test_validacion_laberinto_y_distancias():
    """Verifica carga de los 5 mapas, rechazo de paredes '#' y cálculo Manhattan vs BFS."""
    ruta_json = os.path.join(CARPETA_PROYECTO, "data", "raw", "maze_layouts.json")
    mapas = cargar_mapas(ruta_json)
    tabla_bfs = precalcular_distancias_bfs(mapas)

    assert len(mapas) == 5, "Deben existir exactamente 5 mapas (M01 a M05)."
    assert es_celda_transitable(mapas, "M01", 0, 0) is False, "(0,0) es pared '#' y debe ser rechazada."
    assert es_celda_transitable(mapas, "M01", 999, 1) is False, "Coordenada fuera de rango debe ser rechazada."
    assert es_celda_transitable(mapas, "M01", 1, 1) is True, "(1,1) es pasillo '.' en M01."

    d_man = distancia_manhattan(1, 1, 7, 7)
    d_bfs = obtener_distancia_bfs(tabla_bfs, "M01", 1, 1, 7, 7)
    assert d_man == 12, f"Manhattan esperado 12, obtenido {d_man}"
    assert d_bfs >= d_man, "La distancia BFS rodeando paredes nunca puede ser menor a Manhattan."
    print("[OK] Prueba 1: Validación de mapas, paredes y distancias Manhattan/BFS.")
    return mapas, tabla_bfs


def test_particion_sin_fuga():
    """Verifica que ninguna partida se repita entre entrenamiento, validación y prueba."""
    df = pd.read_csv(RUTA_FEATURES)
    _, _, _, info = dividir_por_partidas(df, semilla=42)

    assert info["traslape_train_val"] == 0, "Fuga detectada: partidas repetidas entre Train y Val."
    assert info["traslape_train_test"] == 0, "Fuga detectada: partidas repetidas entre Train y Test."
    assert info["traslape_val_test"] == 0, "Fuga detectada: partidas repetidas entre Val y Test."
    assert info["partidas_train"] + info["partidas_val"] + info["partidas_test"] == 1530
    print("[OK] Prueba 2: Partición agrupada por partida (0 traslapes entre Train/Val/Test).")


def test_persistencia_e_inferencia(mapas, tabla_bfs):
    """Verifica que el modelo guardado cargue sin reentrenar y responda con lógica ante peligro."""
    assert os.path.exists(RUTA_MODELO_FINAL), "No existe models/modelo_final.joblib."
    paq = joblib.load(RUTA_MODELO_FINAL)

    def estimar(blinky_pos, estado_fant, tiempo_poder):
        pac_x, pac_y = 1, 1
        pos_f = {"Blinky": blinky_pos, "Pinky": (13, 1), "Inky": (1, 11), "Clyde": (7, 7)}
        dists = [obtener_distancia_bfs(tabla_bfs, "M01", pac_x, pac_y, gx, gy) for gx, gy in pos_f.values()]
        fila = pd.DataFrame([{
            "mapa_id": "M01",
            "pacman_x": float(pac_x),
            "pacman_y": float(pac_y),
            "direccion": "E",
            "vidas": 3.0,
            "puntuacion": 200.0,
            "comida_restante": 50.0,
            "pildoras_restantes": 3.0,
            "tiempo_poder": float(tiempo_poder),
            "dist_comida": 1.0,
            "dist_pildora": 5.0,
            "movimientos_validos": float(contar_vecinos_validos(mapas, "M01", pac_x, pac_y)),
            "dist_min_registrada": float(min(dists)),
            "fantasmas_cercanos": float(sum(1 for d in dists if d <= 4)),
            "poder_activo": 1.0 if tiempo_poder > 0 else 0.0,
            "blinky_x": float(pos_f["Blinky"][0]),
            "blinky_y": float(pos_f["Blinky"][1]),
            "blinky_dir": "N",
            "blinky_estado": estado_fant,
            "pinky_x": 13.0,
            "pinky_y": 1.0,
            "pinky_dir": "N",
            "pinky_estado": estado_fant,
            "inky_x": 1.0,
            "inky_y": 11.0,
            "inky_dir": "N",
            "inky_estado": estado_fant,
            "clyde_x": 7.0,
            "clyde_y": 7.0,
            "clyde_dir": "N",
            "clyde_estado": estado_fant,
            "estrategia": "hibrido",
            "prob_mov_fantasma": 0.7,
            "agresividad": 0.75,
        }])
        fila_feat = agregar_caracteristicas(fila, mapas, tabla_bfs)
        X = preparar_X(fila_feat, paq["cols_num"], paq["cols_cat"])
        prob = float(paq["pipeline"].predict_proba(X)[0, 1])
        return prob

    prob_seguro = estimar((13, 11), "normal", 0)
    prob_peligro = estimar((1, 2), "normal", 0)
    prob_con_poder = estimar((1, 2), "vulnerable", 10)

    assert 0.0 <= prob_seguro <= 1.0
    assert prob_peligro > prob_seguro, "Un fantasma normal pegado debe tener mayor riesgo que lejos."
    assert prob_peligro > prob_con_poder, "Un fantasma normal pegado debe tener mayor riesgo que uno vulnerable."
    print(
        f"[OK] Prueba 3: Persistencia e inferencia sin reentrenar "
        f"(Lejos={prob_seguro*100:.1f}%, Peligro={prob_peligro*100:.1f}%, Con poder={prob_con_poder*100:.1f}%)."
    )
    return paq


def test_exportacion_reportes(paq):
    """Verifica que el CSV de experimentos exista y que la exportación a PDF sea válida."""
    assert os.path.exists(RUTA_REPORTE_EXP), "No existe reports/resultados_experimentos.csv."
    df_exp = pd.read_csv(RUTA_REPORTE_EXP)
    assert len(df_exp) >= 12, "Deben existir resultados de las 4 etapas x 3 modelos."

    pdf_bytes = generar_reporte_pdf(paq, df_exp)
    assert pdf_bytes.startswith(b"%PDF"), "El reporte generado no tiene encabezado PDF válido."
    print(f"[OK] Prueba 4: Exportación CSV ({len(df_exp)} filas) y PDF ({len(pdf_bytes)} bytes).")


if __name__ == "__main__":
    print("=== EJECUTANDO PRUEBAS DE GHOSTPREDICT ===\n")
    mapas, tabla_bfs = test_validacion_laberinto_y_distancias()
    test_particion_sin_fuga()
    paq = test_persistencia_e_inferencia(mapas, tabla_bfs)
    test_exportacion_reportes(paq)
    print("\nTodas las pruebas pasaron correctamente.")
