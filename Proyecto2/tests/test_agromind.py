"""
Pruebas automáticas para verificar que AgroMind cumple todas las ecuaciones
y ejemplos oficiales del enunciado (páginas 11, 15 y 19) y la persistencia JSON.
"""
import os
import sys
import numpy as np

# Configuro las rutas para que funcione al ejecutarlo desde Proyecto2/ o Proyecto2/tests/
CARPETA_TESTS = os.path.dirname(os.path.abspath(__file__))
CARPETA_PROYECTO = os.path.dirname(CARPETA_TESTS)
CARPETA_SRC = os.path.join(CARPETA_PROYECTO, "src")

if CARPETA_PROYECTO not in sys.path:
    sys.path.insert(0, CARPETA_PROYECTO)
if CARPETA_SRC not in sys.path:
    sys.path.insert(0, CARPETA_SRC)

from src.entorno import Entorno_Parcela
from src.agentes import AgenteQLearning, AgenteSARSA, cargar_agente_desde_json
from src.experimentos import simular_una_temporada


def test_ejemplo_tres_dias_pag11():
    """Verifico que el simulador reproduzca exactamente la tabla de la página 11."""
    env = Entorno_Parcela()
    s1 = env.reiniciar(climas_fijos=[0, 1, 2, 0])
    assert s1 == (0, 2, 0, 3), f"Estado inicial incorrecto: {s1}"

    # Día 1: Soleado, a=0
    s2, r1, fin1, info1 = env.ejecutar_dia(0)
    assert (info1["humedad"], info1["salud"], info1["crecimiento"], info1["agua_acumulada"], r1) == (42, 81, 1.0, 0, 4.0)
    assert s2 == (0, 1, 1, 3) and not fin1

    # Día 2: Nublado, a=2
    _, r2, fin2, info2 = env.ejecutar_dia(2)
    assert (info2["humedad"], info2["salud"], info2["crecimiento"], info2["agua_acumulada"], r2) == (47, 84, 3.0, 10, 5.0)
    assert not fin2

    # Día 3: Lluvia ligera, a=0
    _, r3, fin3, info3 = env.ejecutar_dia(0)
    assert (info3["humedad"], info3["salud"], info3["crecimiento"], info3["agua_acumulada"], r3) == (49, 87, 5.0, 10, 7.0)
    assert info3["recompensa_acumulada"] == 16.0 and not fin3
    print("[OK] Prueba 1: Ejemplo oficial de 3 días (página 11) reproducido al 100%.")


def test_ejemplo_un_paso_pag19():
    """Verifico el ejemplo de interacción de un día (H=54, S=86, G=4, W=20, Nublado, a=2)."""
    env = Entorno_Parcela()
    env.reiniciar(climas_fijos=[0, 0, 1, 0])  # Día 3 es índice 2 -> clima 1 (Nublado)
    env.dia = 3
    env.humedad = 54
    env.salud = 86
    env.crecimiento = 4.0
    env.agua = 20
    env.recompensa_acumulada = 10.0

    _, r, fin, info = env.ejecutar_dia(2)
    assert (info["humedad"], info["salud"], info["crecimiento"], info["agua_acumulada"]) == (59, 89, 6.0, 30)
    assert r == 5.0 and info["recompensa_acumulada"] == 15.0 and env.dia == 4 and not fin
    print("[OK] Prueba 2: Ejemplo de interacción de 1 día (página 19) reproducido al 100%.")


def test_actualizaciones_q_y_sarsa_pag15():
    """Verifico las fórmulas manuales de Q-Learning (2.87), SARSA (2.68) y terminal (-2.20)."""
    s, s_sig = (0, 2, 0, 3), (0, 1, 1, 3)

    ql = AgenteQLearning(alpha=0.1, gamma=0.95)
    ql.q_table[s][1] = 2.0
    ql.q_table[s_sig] = np.array([2.0, 6.0, 4.0, 1.0])
    ql.actualizar(s, 1, 5.0, s_sig, terminado=False)
    assert round(ql.q_table[s][1], 4) == 2.87

    sa = AgenteSARSA(alpha=0.1, gamma=0.95)
    sa.q_table[s][1] = 2.0
    sa.q_table[s_sig] = np.array([2.0, 6.0, 4.0, 1.0])
    sa.actualizar(s, 1, 5.0, s_sig, accion_siguiente=2, terminado=False)
    assert round(sa.q_table[s][1], 4) == 2.68

    ql_t = AgenteQLearning(alpha=0.1, gamma=0.95)
    ql_t.q_table[s][1] = 2.0
    ql_t.actualizar(s, 1, -40.0, None, terminado=True)
    assert round(ql_t.q_table[s][1], 4) == -2.2
    print("[OK] Prueba 3: Ecuaciones de Q-Learning, SARSA y paso terminal (página 15) verificadas.")


def test_persistencia_sin_modificar_q():
    """Verifico que las tablas Q guardadas en models/ cargan y evalúan sin modificarse."""
    ruta_ql = os.path.join(CARPETA_PROYECTO, "models", "q_learning_final.json")
    ruta_sa = os.path.join(CARPETA_PROYECTO, "models", "sarsa_final.json")
    assert os.path.exists(ruta_ql) and os.path.exists(ruta_sa), "Faltan tablas Q en models/."

    ag_ql, _ = cargar_agente_desde_json(ruta_ql)
    copia_antes = ag_ql.q_table.copy()
    res, traza = simular_una_temporada(ag_ql, semilla_clima=200000)

    assert np.array_equal(copia_antes, ag_ql.q_table), "Error: la evaluación modificó la tabla Q."
    assert len(traza) == res["dias_ejecutados"] and res["supervivencia"] == 1
    print(f"[OK] Prueba 4: Persistencia JSON sin alterar Q (semilla 200000 -> R={res['recompensa_total']}, G={res['crecimiento_final']}).")


if __name__ == "__main__":
    print("=== EJECUTANDO PRUEBAS DE AGROMIND ===\n")
    test_ejemplo_tres_dias_pag11()
    test_ejemplo_un_paso_pag19()
    test_actualizaciones_q_y_sarsa_pag15()
    test_persistencia_sin_modificar_q()
    print("\nTodas las pruebas pasaron correctamente.")