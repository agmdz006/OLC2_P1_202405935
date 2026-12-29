'''Entrenamiento, 3 configuraciones por algoritmo y evaluacion'''
'''Este script ejecuta exactamente el protocolo de la seccion G y genera los archivos de models/ y los 3 reportes CSV de reports/'''
'''
Caracteristicas del archivo:

    - Entrena 3 configuraciones de Q-learning y 3 configuraciones de SARSA 
    - Selecciona el mejor Q-learning y el mejor SARSA en Validacion
    - Evalua los 5 agentes en Prueba Final sin reentrenar ni ajustar
'''

import os
import sys
import pandas as pd

#calculo de rutas automaticas usando __file__ para que el script funcione desde cualquier carpeta
CARPETA_SRC = os.path.dirname(os.path.abspath(__file__))
CARPETA_PROYECTO = os.path.dirname(CARPETA_SRC)
CARPETA_MODELS = os.path.join(CARPETA_PROYECTO, "models")
CARPETA_REPORTS = os.path.join(CARPETA_PROYECTO, "reports")

if CARPETA_SRC not in sys.path:
    sys.path.insert(0, CARPETA_SRC)
    
from entorno import Entorno_Parcela
from agentes import (AgenteAleatorio, AgenteReigoFijo, AgenteRiegoUmbral, AgenteQLearning, AgenteSARSA)


#Protocolo de semillas obligatorio de la pagina 16 del enunciado
SEMILLAS_VALIDACION = list(range(100000, 100100))       #100 temporadas (100,000 a 100,099)
SEMILLAS_PRUEBA = list(range(200000, 200100))           #100 temporadas (200,000 a 200,099)
OFFSET_BASELINE_ALEATORIO = 300000


#Definicion de las 3 configuraciones por algoritmo partiendo de la recomendada en el PDF (C1_base)
CONFIGURACIONES = [
    {
        "nombre": "C1_base",
        "alpha": 0.10,
        "gamma": 0.95,
        "epsilon_inicial": 1.0,
        "epsilon_min": 0.05,
        "decaimiento": 0.995,
    },
    {
        "nombre": "C2_rapido",
        "alpha": 0.20,
        "gamma": 0.95,
        "epsilon_inicial": 1.0,
        "epsilon_min": 0.05,
        "decaimiento": 0.997,
    },
    {
        "nombre": "C3_largo_plazo",
        "alpha": 0.05,
        "gamma": 0.98,
        "epsilon_inicial": 1.0,
        "epsilon_min": 0.02,
        "decaimiento": 0.996,
    },
]




def entrenar_agente(agente, num_episodios=2500, nombre_config="C1_base"):
    '''
    Entrenamiento de un agente Q-learning o SARSA sin pausas artificiales. Para cada episodio uso la semilla climatica 
    igual al indice del episodio (0, 1, 2, ...)
    '''
    env = Entorno_Parcela()
    historial = []
    es_sarsa = isinstance(agente, AgenteSARSA)
    
    for ep in range(num_episodios):
        estado = env.reiniciar(semilla=ep)
        
        if es_sarsa:
            #En el modelo SARSA elijo la accion inicial ANTES del ciclo para poder actualizar con (s', a')
            accion = agente.elegir_accion(estado, humedad_exacta=env.humedad, en_evaluacion=False)
            
            while not env.terminado:
                estado_sig, recompensa, terminado, _ = env.ejecutar_dia(accion)
                if not terminado:
                    accion_sig = agente.elegir_accion(estado_sig, humedad_exacta=env.humedad, en_evaluacion=False)
                else:
                    accion_sig = None
                
                agente.actualizar(estado, accion, recompensa, estado_sig, accion_sig, terminado)
                estado = estado_sig
                accion = accion_sig
                
        else:
            #En Q-learning elijo accion, ejecuto el dia y actualizo usando el maximo Q de s' 
            while not env.terminado:
                accion = agente.elegir_accion(estado, humedad_exacta=env.humedad, en_evaluacion=False)
                estado_sig, recompensa, terminado, _ = env.ejecutar_dia(accion)
                agente.actualizar(estado, accion, recompensa, estado_sig, terminado)
                estado = estado_sig
                
        sobrevivio = 1 if env.motivo_fin == "dia_90_completado" else 0
        historial.append({
            "algoritmo": agente.algoritmo,
            "configuracion": nombre_config,
            "episodio": ep,
            "semilla_clima": agente.semilla_agente,
            "dias_ejecutados": env.dia,
            "recompensa_total": env.recompensa_acumulada,
            "crecimiento_final": env.crecimiento,
            "salud_final": env.salud,
            "agua_riego": env.agua,
            "supervivencia": sobrevivio,
            "dias_optimos": env.dias_optimos,
            "epsilon": round(agente.epsilon, 5),
        })

        agente.decaer_epsilon()
    return historial



def simular_una_temporada(agente, semilla_clima):
    """
    Ejecuto una sola temporada completa en modo evaluación (sin explorar ni modificar Q)
    y devuelvo tanto el resumen final como la trazabilidad día por día.
    """
    env = Entorno_Parcela()
    estado = env.reiniciar(semilla=semilla_clima)
    
    
    #Regla obligatorio, el baseline aleatorio usa una semilla climatica + 300,000
    if isinstance(agente, AgenteAleatorio):
        agente.reiniciar_generador(semilla_clima + OFFSET_BASELINE_ALEATORIO)
        
    traza_diaria = []
    while not env.terminado:
        accion = agente.elegir_accion(estado, humedad_exacta=env.humedad, en_evaluacion=True)
        estado_sig, _, _, info_paso = env.ejecutar_dia(accion)
        traza_diaria.append(info_paso)
        estado=estado_sig
        
        
    sobrevivio = 1 if env.motivo_fin == "dia_90_completado" else 0
    resumen = {
        "agente": agente.nombre,
        "semilla_clima": semilla_clima,
        "dias_ejecutados": env.dia,
        "recompensa_total": env.recompensa_acumulada,
        "crecimiento_final": env.crecimiento,
        "salud_final": env.salud,
        "agua_riego": env.agua,
        "supervivencia": sobrevivio,
        "dias_optimos": env.dias_optimos,
        "motivo_fin": env.motivo_fin,
    }
    return resumen, traza_diaria








def evaluar_agente_en_semilla(agente, lista_semillas):
    '''Evaluo un agente sobre las 100 temporadas dadas y calculo de promedios obligaotorios'''
    filas = []
    for s in lista_semillas: 
        res, _ = simular_una_temporada(agente, s)
        filas.append(res)
        
    df_detalle = pd.DataFrame(filas)
    promedios = {
        "agente": agente.nombre,
        "recompensa_prom": round(float(df_detalle["recompensa_total"].mean()), 2),
        "crecimiento_prom": round(float(df_detalle["crecimiento_final"].mean()), 2),
        "salud_prom": round(float(df_detalle["salud_final"].mean()), 2),
        "agua_prom_mm": round(float(df_detalle["agua_riego"].mean()), 2),
        "supervivencia_pct": round(float(df_detalle["supervivencia"].mean() * 100.0), 2),
        "dias_optimos_prom": round(float(df_detalle["dias_optimos"].mean()), 2),
    }
    return promedios, df_detalle




def ejecutar_experimento_completo(num_episodios=2500, semilla_agente=42):
    """
    Orquesto todo el protocolo experimental de la Sección G:
    1) Entrenar 3 configs de Q-Learning y 3 de SARSA.
    2) Elegir la mejor configuración de cada uno usando Validación (100,000..100,099).
    3) Evaluar los 5 agentes en Prueba Final (200,000..200,099) sin modificar tablas Q.
    4) Guardar las tablas Q ganadoras en models/ y todos los CSV en reports/.
    """
    os.makedirs(CARPETA_MODELS, exist_ok=True)
    os.makedirs(CARPETA_REPORTS, exist_ok=True)

    todos_episodios = []
    resultados_validacion = []
    mejor_ql = {"recompensa": -1e9, "agente": None, "config": None}
    mejor_sarsa = {"recompensa": -1e9, "agente": None, "config": None}

    # 1 y 2. Entrenar y validar las 3 configuraciones de cada algoritmo RL
    for clase_agente, nombre_alg in [(AgenteQLearning, "Q-Learning"), (AgenteSARSA, "SARSA")]:
        print(f"\nEntrenando y validando {nombre_alg} ({num_episodios} episodios por config)...")
        for cfg in CONFIGURACIONES:
            agente = clase_agente(
                alpha=cfg["alpha"],
                gamma=cfg["gamma"],
                epsilon_inicial=cfg["epsilon_inicial"],
                epsilon_min=cfg["epsilon_min"],
                decaimiento=cfg["decaimiento"],
                semilla_agente=semilla_agente,
            )
            hist = entrenar_agente(agente, num_episodios=num_episodios, nombre_config=cfg["nombre"])
            todos_episodios.extend(hist)

            prom_val, _ = evaluar_agente_en_semilla(agente, SEMILLAS_VALIDACION)
            fila_val = {
                "algoritmo": nombre_alg,
                "configuracion": cfg["nombre"],
                "alpha": cfg["alpha"],
                "gamma": cfg["gamma"],
                "epsilon_min": cfg["epsilon_min"],
                "decaimiento": cfg["decaimiento"],
                **prom_val,
            }
            resultados_validacion.append(fila_val)
            print(
                f"  - {cfg['nombre']:15s} -> Val R={prom_val['recompensa_prom']:6.2f} | "
                f"G={prom_val['crecimiento_prom']:6.2f} | Agua={prom_val['agua_prom_mm']:6.1f} mm | "
                f"Superv={prom_val['supervivencia_pct']:5.1f}%"
            )

            # Selecciono la mejor configuración según el promedio de recompensa en Validación
            if nombre_alg == "Q-Learning" and prom_val["recompensa_prom"] > mejor_ql["recompensa"]:
                mejor_ql = {"recompensa": prom_val["recompensa_prom"], "agente": agente, "config": cfg}
            elif nombre_alg == "SARSA" and prom_val["recompensa_prom"] > mejor_sarsa["recompensa"]:
                mejor_sarsa = {"recompensa": prom_val["recompensa_prom"], "agente": agente, "config": cfg}

    # Guardo las tablas Q ganadoras en models/ para cargarlas luego desde Streamlit sin reentrenar
    ruta_ql = os.path.join(CARPETA_MODELS, "q_learning_final.json")
    ruta_sarsa = os.path.join(CARPETA_MODELS, "sarsa_final.json")
    mejor_ql["agente"].guardar_json(ruta_ql, metadatos_extra={"configuracion": mejor_ql["config"]["nombre"], "episodios": num_episodios})
    mejor_sarsa["agente"].guardar_json(ruta_sarsa, metadatos_extra={"configuracion": mejor_sarsa["config"]["nombre"], "episodios": num_episodios})

    # 3. Evaluación FINAL en Prueba (200,000..200,099) de los 5 agentes en las mismas 100 temporadas
    print("\nEvaluando los 5 agentes en las 100 temporadas de Prueba Final (200,000..200,099)...")
    agentes_prueba = [
        AgenteAleatorio(),
        AgenteReigoFijo(),
        AgenteRiegoUmbral(),
        mejor_ql["agente"],
        mejor_sarsa["agente"],
    ]

    resumen_prueba = []
    detalles_prueba = []
    for ag in agentes_prueba:
        prom_p, det_p = evaluar_agente_en_semilla(ag, SEMILLAS_PRUEBA)
        resumen_prueba.append(prom_p)
        detalles_prueba.append(det_p)

    # 4. Guardar los reportes CSV obligatorios en reports/
    df_entrenamiento = pd.DataFrame(todos_episodios)
    df_validacion = pd.DataFrame(resultados_validacion)
    df_prueba_resumen = pd.DataFrame(resumen_prueba)
    df_prueba_detalle = pd.concat(detalles_prueba, ignore_index=True)

    df_entrenamiento.to_csv(os.path.join(CARPETA_REPORTS, "entrenamiento_episodios.csv"), index=False)
    df_validacion.to_csv(os.path.join(CARPETA_REPORTS, "evaluacion_validacion.csv"), index=False)
    df_prueba_resumen.to_csv(os.path.join(CARPETA_REPORTS, "evaluacion_prueba_resumen.csv"), index=False)
    df_prueba_detalle.to_csv(os.path.join(CARPETA_REPORTS, "evaluacion_prueba_detalle.csv"), index=False)

    # También exporto un ejemplo de trazabilidad diaria (temporada 200,000 con Q-Learning)
    _, traza_ej = simular_una_temporada(mejor_ql["agente"], SEMILLAS_PRUEBA[0])
    pd.DataFrame(traza_ej).to_csv(os.path.join(CARPETA_REPORTS, "trazabilidad_diaria_ejemplo.csv"), index=False)

    return df_validacion, df_prueba_resumen


if __name__ == "__main__":
    df_val, df_test = ejecutar_experimento_completo(num_episodios=2500, semilla_agente=42)

    print("\n=== COMPARATIVA DE CONFIGURACIONES EN VALIDACIÓN (100,000..100,099) ===")
    print(df_val[["algoritmo", "configuracion", "recompensa_prom", "crecimiento_prom", "agua_prom_mm", "supervivencia_pct", "dias_optimos_prom"]].to_string(index=False))

    print("\n=== COMPARATIVA FINAL DE LOS 5 AGENTES EN PRUEBA (200,000..200,099) ===")
    print(df_test.to_string(index=False))
    print(f"\nModelos guardados en:  {CARPETA_MODELS}")
    print(f"Reportes CSV en:       {CARPETA_REPORTS}")