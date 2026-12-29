import random

'''Este archivo modela las reglas fisicas de cada clima en un diccionario para consultar rapido cuanta
lluvia aporta (P) y cuanta humedad se evapora (E) sin llenar el codigo de IF/ELIF'''

TABLA_CLIMA = {
    0: {"nombre": "soleado",        "lluvia": 0, "perdida": 8},
    1: {"nombre": "nublado",        "lluvia": 0, "perdida": 5},
    2: {"nombre": "lluvia ligera",  "lluvia": 5, "perdida": 3},
    3: {"nombre": "lluvia fuerte",  "lluvia": 10,"perdida": 2},
}

#definimos los pesos obligatorios de probabilidad del enunciado (45%, 30%, 15%, 10%)
CODIGOS_CLIMA = [0, 1, 2, 3]
PESOS_CLIMA = [45, 30, 15, 10]

#Etiquetas legibles para las 4 acciones de riego I(a) = 5a
NOMBRE_ACCIONES = {
    0: "No regar (0 mm)",
    1: "Riego Bajo (5 mm)",
    2: "Riego Medio (10 mm)",
    3: "Riego Alto (15 mm)",
}



def clip_entero(valor, minimo=0, maximo=100):
    '''
    El sentido de esta funcion clip es para asegurar que la humedad (H) y la salud (S) nunca bajen de 0 ni pasen de 100
    tal como pide la seccion B del enunciado
    '''
    
    if valor < minimo:
        return minimo
    if valor > maximo:
        return maximo
    return int(valor)




def calcular_fase(dia):
    '''Traduciendo el numero de dia (1 a 90) al codigo de fase F (0, 1 o 2)'''
    if dia <= 30:
        return 0        #fase temprana (1-30)
    if dia <= 60:
        return 1        #fase media (31-60)
    else:
        return 2        #fase tardia (61-90)
    
    
    
    
def discretizar_humedad(h_exacta):
    '''Agrupando humedad entera (0-100) en los 5 niveles discretos de la tabla E'''
    if h_exacta <= 29:
        return 0    #muy baja (0-29)
    elif h_exacta <= 44:
        return 1    #Baja (30-44)
    elif h_exacta <= 75:
        return 2    #Adecuada(45-75)
    elif h_exacta <= 85:
        return 3    #Alta(76-85)
    else:
        return 4    # Muy alta(86-100)
    
    
    
def discretizar_salud(s_exacta):
    """Agrupo la salud entera (1-100) en los 4 niveles discretos; S=0 es estado terminal."""
    if s_exacta <= 24:
        return 0  # Crítica (1-24)
    elif s_exacta <= 49:
        return 1  # Baja (25-49)
    elif s_exacta <= 69:
        return 2  # Media (50-69)
    else:
        return 3  # Alta (70-100)
    
    
class Entorno_Parcela:
    '''
    En esta clase encapsulo el simulador de una temporada de 90 dias. Elegi usar una clase porque cada temporada necesita 
    recordar su estado actual (dia, humedad, salud, crecimiento, agua y su propia secuencia de 90 climas).
    '''
    def __init__(self):
        self.dia = 1
        self.humedad = 50
        self.salud = 80
        self.crecimiento = 0.0
        self.agua = 0
        self.recompensa_acumulada = 0.0
        self.dias_optimos = 0
        self.terminado = False
        self.motivo_fin = "en_curso"
        self.climas = []
        
        
    def reiniciar(self, semilla=0, climas_fijos=None):
        '''
        reinicia todas las variables a los valores iniciales obligatorios. Genero los 90 climas usando random.Random(semilla).choices 
        como un generador propio para que las acciones aleatorias del agente nunca alteren el clima
        '''
        self.dia = 1
        self.humedad = 50
        self.salud = 80
        self.crecimiento = 0.0
        self.agua = 0
        self.recompensa_acumulada = 0.0
        self.dias_optimos = 0
        self.terminado = False
        self.motivo_fin = "en_curso"
        
        if climas_fijos is not None:
            #esta opcion permite inyectar climas manuales para reproducir las pruebas del PDF
            self.climas = list(climas_fijos)
        else:
            generador_clima = random.Random(semilla)
            self.climas = generador_clima.choices(CODIGOS_CLIMA, weights=PESOS_CLIMA, k=90)
        return self.obtener_estado_discreto()
    
    
    
    def clima_actual(self):
        '''devuelve unicamente el clima del dia en curso (el agente nunca ve dias futuros)'''
        return self.climas[self.dia-1]
    
    
    def obtener_estado_discreto(self):
        '''
        Construyo la tupla ordenada (F, H_nivel, C, S_nivel) que usara el agente para consultar y actualizar su tabla Q de 240 estados
        '''
        if self.terminado:
            return None
        f = calcular_fase(self.dia)
        h_nivel = discretizar_humedad(self.humedad)
        c = self.clima_actual()
        s_nivel = discretizar_salud(self.salud)
        return (f, h_nivel, c, s_nivel)
    
    
    
    
    
    
    
    
    
    
    
    
    def ejecutar_dia(self, accion):
        '''
        Ejecuta un dia completo siguiente el orden obligatorio que se definio en la pagina 13:
        1) Humedad -> 2) Salud -> 3) Crecimiento -> 4) Consumo de agua -> 5) Recompensa diaria -> 6) Condicion terminal y abono B ->
        7) Avanzar dia si sigue vivo.
        '''
        if self.terminado:
            raise ValueError("El episodio ya termino: no se puede ejecutar otra accion")
        if accion not in (0, 1, 2, 3):
            raise ValueError(f"Accion invalida: {accion} Debe ser 0, 1, 2 o 3")
        
        dia_ejecutado = self.dia
        estado_anterior = self.obtener_estado_discreto()
        clima = self.clima_actual()
        riego = 5 * accion
        lluvia = TABLA_CLIMA[clima]["lluvia"]
        perdida = TABLA_CLIMA[clima]["perdida"]
        
        
        #1. actualizacion de humedad: H_{t+1} = clip(H_t + 1*(I_t + P_t) - E_t, 0, 100)
        h_nueva = clip_entero(self.humedad + (riego + lluvia) - perdida, 0, 100)
        
        
        #2. actualizacion de salud y componente R_H segun en que intervalo se encuentra h_nueva
        if 45 <= h_nueva <= 75:
            delta_s, r_h = 3, 5
        elif(30 <= h_nueva <= 44) or (76 <= h_nueva <= 85):
            delta_s, r_h = 1, 2
        elif(20 <= h_nueva <= 29) or (86 <= h_nueva <= 95):
            delta_s, r_h = -3, -3
        else:
            delta_s, r_h = -6, -8
            
        s_anterior = self.salud
        s_nueva = clip_entero(s_anterior+delta_s, 0, 100)
        
        
        #3. Crecimiento acumulado siguiendo estrictamente las prioridades 1 a 4
        if s_nueva == 0:
            delta_g = 0.0
        elif (45 <= h_nueva <= 75) and (s_nueva >= 70):
            delta_g = 2.0
        elif (30 <= h_nueva <= 85) and (s_nueva >= 40):
            delta_g = 1.0
        else:
            delta_g = 0.2
           
        #se uso round(..., 4) para evitar impresiciones decimales 
        g_nueva = round(self.crecimiento + delta_g, 4)
        
        
        #4. Consumo de agua: acumulo solo el riego aplicado (la lluvia no cuenta aqui)
        w_nueva = self.agua + riego
        
        #5. Recompensa diaria: comparo S_nueva vs S_anterior Despues de aplicar clip
        if s_nueva > s_anterior:
            r_s = 2
        elif s_nueva == s_anterior:
            r_s = 0
        else:
            r_s =- 2
            
        r_diaria = r_h + r_s - (riego / 5.0)
        
        #6. Condicion terminal y bono B (este se suma una sola vez al finalizar)
        if s_nueva == 0:
            #si la salud llega a cero, el cultivo muere incluso si ocurrio en el dia 90
            terminado = True
            bono = -30.0
            motivo = "muerte"
        elif dia_ejecutado == 90:
            terminado = True
            bono = 20.0 + 0.5 * g_nueva
            motivo = "dia_90_completado"
        else:
            terminado=False
            bono=0.0
            motivo="en curso"
            
        r_paso = round(r_diaria + bono, 4)
        
        #Ahora procedo a guardar las variables actualizadas dentro del simulador
        self.humedad = h_nueva
        self.salud = s_nueva
        self.crecimiento = g_nueva
        self.agua = w_nueva
        self.recompensa_acumulada = round(self.recompensa_acumulada + r_paso, 4)
        if 45 <= h_nueva <= 75:
            self.dias_optimos +=1
            
        self.terminado = terminado
        self.motivo_fin = motivo

        # 7. Solo avanzo al día siguiente si el episodio sigue activo (nunca creo día 91)
        if not self.terminado:
            self.dia += 1
            estado_siguiente = self.obtener_estado_discreto()
        else:
            estado_siguiente = None

        # Devuelvo un diccionario detallado del paso para trazabilidad diaria y reportes CSV
        info_paso = {
            "dia": dia_ejecutado,
            "estado": estado_anterior,
            "clima_codigo": clima,
            "clima_nombre": TABLA_CLIMA[clima]["nombre"],
            "fase": estado_anterior[0],
            "accion": accion,
            "riego_mm": riego,
            "humedad": self.humedad,
            "salud": self.salud,
            "delta_g": delta_g,
            "crecimiento": self.crecimiento,
            "agua_acumulada": self.agua,
            "r_diaria": r_diaria,
            "bono": bono,
            "recompensa": r_paso,
            "recompensa_acumulada": self.recompensa_acumulada,
            "terminado": self.terminado,
            "motivo_fin": self.motivo_fin,
        }
        return estado_siguiente, r_paso, self.terminado, info_paso
    
    
# Bloque de prueba directa: reproduzco el ejemplo oficial de 3 días de la página 11 del PDF
if __name__ == "__main__":
    env = Entorno_Parcela()
    estado_d1 = env.reiniciar(climas_fijos=[0, 1, 2, 0])  # Soleado, Nublado, Lluvia ligera...
    print("Estado inicial discretizado (esperado (0, 2, 0, 3)):", estado_d1)

    acciones_pdf = [0, 2, 0]  # Día 1: a=0, Día 2: a=2, Día 3: a=0
    for a in acciones_pdf:
        sig, r, fin, info = env.ejecutar_dia(a)
        print(
            f"Día {info['dia']} ({info['clima_nombre']}, a={a}): "
            f"H={info['humedad']}, S={info['salud']}, G={info['crecimiento']}, "
            f"W={info['agua_acumulada']} mm, R_paso={r}, R_acum={info['recompensa_acumulada']} | s'={sig}"
        )
            