import os
import json
import random
import numpy as np

#vamos a marcar la dimension fija de la tabla Q segun la discretizacion de la pagina 13:
# (3 fases, 5 niveles humedad, 4 climas, 4 niveles de salud, 4 acciones) = 960 valores
FORMA_TABLA_Q = (3, 5, 4, 4, 4)

#================================================================
#            Estrategias de referencia (Baselines)              #
#================================================================

class AgenteAleatorio:
    '''
    Baseline 1: elige una de las 4 acciones de manera uniforme.
    '''
    def __init__(self, semilla=300000):
        self.nombre = 'Aleatorio'
        self.rng = random.Random(semilla)
        
    def reiniciar_generador(self, semilla):
        self.rng = random.Random(semilla)
        
    def elegir_accion(self, estado, humedad_exacta=None, en_evaluacion=True):
        return self.rng.choice([0, 1, 2, 3])
    



class AgenteReigoFijo:
    '''Baseline 2: aplica siempre riego bajo de 5 mm (accion 1)'''
    def __init__(self):
        self.nombre = 'riego fijo'
        
    def elegir_accion(self, estado, humedad_exacta=None, en_evaluacion=True):
        return 1
    
    
    
class AgenteRiegoUmbral:
    '''Baseline 3: si la humedad exacta del suelo es menor a 45, aplica 10 mm (accion 2); en cualquier otro caso decide no regar (accion 0)'''
    def __init__(self):
        self.nombre = 'riego por umbral'
        
    def elegir_accion(self, estado, humedad_exacta=None, en_evaluacion=True):
        if humedad_exacta < 45:
            return 2
        return 0
    
    
    
    
    
    
    
    
    
    
    
    
    
    
# =====================================================================#
#  AGENTES DE APRENDIZAJE POR REFUERZO TABULAR (Q-LEARNING Y SARSA)    #
# =====================================================================#

class AgenteRLBase:
    '''
    Logre analizar que Q-Learning y SARSA comparten exactamente la misma tabla Q. la misma seccion e-greedy, el mismo decaimiento de e y la
    misma forma de guardarse en JSON. Por eso junte lo comun en esta clase base y deje unicamente la formula de actualizacion en cada subclase
    '''
    
    def __init__(self, algoritmo, alpha=0.1, gamma=0.95, epsilon_inicial=1.0, epsilon_min=0.05, decaimiento=0.995, semilla_agente=42):
        self.algoritmo = algoritmo
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.epsilon_inicial = float(epsilon_inicial)
        self.epsilon = float(epsilon_inicial)
        self.epsilon_min = float(epsilon_min)
        self.decaimiento = float(decaimiento)
        self.semilla_agente = int(semilla_agente)
        
        #Use un generador propio para la exploracion, independiente del clima
        self.rng = random.Random(self.semilla_agente)
        
        #inicializo la tabla Q de 240 estados x 4 acciones complemtamente en 0.0 con Numpy
        self.q_table = np.zeros(FORMA_TABLA_Q, dtype=float)
        
    def elegir_accion(self, estado, humedad_exacta=None, en_evaluacion=False):
        '''
        politica e-greedy:
        en evaluacion (e = 0) siempre exploto el maximo Q y desempato con el menor codigo
        en entrenamiento: con probabilidad e exploro al azar; si no, exploto un maximo Q resolviendo empates de forma aleatoria
        '''
        valores_q = self.q_table[estado]  # Arreglo de 4 floats: [Q(s,0), Q(s,1), Q(s,2), Q(s,3)]

        if en_evaluacion:
            # np.argmax devuelve siempre el primer índice (menor código) en caso de empate
            return int(np.argmax(valores_q))

        # Exploración con probabilidad epsilon
        if self.rng.random() < self.epsilon:
            return self.rng.choice([0, 1, 2, 3])

        # Explotación: busco todas las acciones que empatan con el máximo Q y elijo una al azar
        max_q = float(np.max(valores_q))
        mejores_acciones = [a for a in range(4) if valores_q[a] == max_q]
        return self.rng.choice(mejores_acciones)

    def decaer_epsilon(self):
        """Aplico el decaimiento multiplicativo al final de cada episodio sin bajar de epsilon_min."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.decaimiento)

    def guardar_json(self, ruta_archivo, metadatos_extra=None):
        """Persisto la tabla Q, hiperparámetros y esquema de estados en un JSON legible."""
        os.makedirs(os.path.dirname(ruta_archivo), exist_ok=True)
        datos = {
            "algoritmo": self.algoritmo,
            "esquema_estado": "(Fase 0..2, Humedad_nivel 0..4, Clima 0..3, Salud_nivel 0..3)",
            "forma_tabla_q": list(FORMA_TABLA_Q),
            "hiperparametros": {
                "alpha": self.alpha,
                "gamma": self.gamma,
                "epsilon_inicial": self.epsilon_inicial,
                "epsilon_min": self.epsilon_min,
                "decaimiento": self.decaimiento,
                "epsilon_final": round(self.epsilon, 6),
                "semilla_agente": self.semilla_agente,
            },
            "metadatos": metadatos_extra if metadatos_extra is not None else {},
            "q_table": self.q_table.tolist(),
        }
        with open(ruta_archivo, "w", encoding="utf-8") as f:
            json.dump(datos, f, indent=2)








class AgenteQLearning(AgenteRLBase):
    """
    Implementación manual de Q-Learning (off-policy):
    actualizo Q(s, a) usando el MÁXIMO valor Q del siguiente estado s'.
    """

    def __init__(self, **kwargs):
        super().__init__(algoritmo="Q-Learning", **kwargs)
        self.nombre = "Q-Learning"

    def actualizar(self, estado, accion, recompensa, estado_siguiente, terminado):
        q_actual = self.q_table[estado][accion]

        # En un paso terminal no existe acción siguiente, así que el objetivo es únicamente r
        if terminado or estado_siguiente is None:
            objetivo = recompensa
        else:
            mejor_q_futuro = float(np.max(self.q_table[estado_siguiente]))
            objetivo = recompensa + self.gamma * mejor_q_futuro

        # Ecuación: Q(s,a) <- Q(s,a) + alpha * [objetivo - Q(s,a)]
        self.q_table[estado][accion] = q_actual + self.alpha * (objetivo - q_actual)









class AgenteSARSA(AgenteRLBase):
    """
    Implementación manual de SARSA (on-policy):
    actualizo Q(s, a) usando el valor Q de la acción a' que la política realmente eligió en s'.
    """

    def __init__(self, **kwargs):
        super().__init__(algoritmo="SARSA", **kwargs)
        self.nombre = "SARSA"

    def actualizar(self, estado, accion, recompensa, estado_siguiente, accion_siguiente, terminado):
        q_actual = self.q_table[estado][accion]

        # En un paso terminal elimino el término de valor futuro igual que en Q-Learning
        if terminado or estado_siguiente is None:
            objetivo = recompensa
        else:
            q_futuro_elegido = float(self.q_table[estado_siguiente][accion_siguiente])
            objetivo = recompensa + self.gamma * q_futuro_elegido

        self.q_table[estado][accion] = q_actual + self.alpha * (objetivo - q_actual)


def cargar_agente_desde_json(ruta_archivo):
    """
    Reconstruye un agente Q-Learning o SARSA desde su JSON guardado en models/
    para poder evaluarlo y simularlo en la interfaz sin volver a entrenar.
    """
    with open(ruta_archivo, "r", encoding="utf-8") as f:
        datos = json.load(f)

    hp = datos["hiperparametros"]
    params = {
        "alpha": hp["alpha"],
        "gamma": hp["gamma"],
        "epsilon_inicial": hp["epsilon_inicial"],
        "epsilon_min": hp["epsilon_min"],
        "decaimiento": hp["decaimiento"],
        "semilla_agente": hp["semilla_agente"],
    }

    if datos["algoritmo"] == "Q-Learning":
        agente = AgenteQLearning(**params)
    elif datos["algoritmo"] == "SARSA":
        agente = AgenteSARSA(**params)
    else:
        raise ValueError(f"Algoritmo desconocido en JSON: {datos['algoritmo']}")

    agente.epsilon = hp.get("epsilon_final", hp["epsilon_min"])
    agente.q_table = np.array(datos["q_table"], dtype=float)
    return agente, datos


# Bloque de prueba directa: verifico los 3 cálculos manuales de la página 15 del PDF
if __name__ == "__main__":
    s = (0, 2, 0, 3)
    s_sig = (0, 1, 1, 3)

    # 1. Prueba Q-Learning (esperado: 2.87)
    ql = AgenteQLearning(alpha=0.1, gamma=0.95)
    ql.q_table[s][1] = 2.0
    ql.q_table[s_sig] = np.array([2.0, 6.0, 4.0, 1.0])
    ql.actualizar(s, accion=1, recompensa=5.0, estado_siguiente=s_sig, terminado=False)
    print(f"Q-Learning no terminal -> obtenido: {ql.q_table[s][1]:.2f} (esperado PDF pág. 15: 2.87)")

    # 2. Prueba SARSA eligiendo a'=2 donde Q=4 (esperado: 2.68)
    sarsa = AgenteSARSA(alpha=0.1, gamma=0.95)
    sarsa.q_table[s][1] = 2.0
    sarsa.q_table[s_sig] = np.array([2.0, 6.0, 4.0, 1.0])
    sarsa.actualizar(s, accion=1, recompensa=5.0, estado_siguiente=s_sig, accion_siguiente=2, terminado=False)
    print(f"SARSA no terminal      -> obtenido: {sarsa.q_table[s][1]:.2f} (esperado PDF pág. 15: 2.68)")

    # 3. Prueba paso terminal con r = -40 (esperado: -2.20)
    ql_term = AgenteQLearning(alpha=0.1, gamma=0.95)
    ql_term.q_table[s][1] = 2.0
    ql_term.actualizar(s, accion=1, recompensa=-40.0, estado_siguiente=None, terminado=True)
    print(f"Paso terminal (r=-40)  -> obtenido: {ql_term.q_table[s][1]:.2f} (esperado PDF pág. 15: -2.20)")
        
        
    