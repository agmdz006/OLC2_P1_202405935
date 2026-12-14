import json
from collections import deque
import pandas as pd


def cargar_mapas(ruta_json="data/raw/maze_layouts.json"):
    '''Cargamos los 5 mapas en un diccionario para poder consultarlos facilmente por su nombre'''
    with open(ruta_json, "r", encoding="utf-8") as archivo:
        
        #json.load convierte el texto del .json en diccionarios y listas de python
        datos = json.load(archivo)
        
    mapas = {}
    
    for m in datos["mapas"]:
        mapa_id = m["mapa_id"]
        filas = m["filas"]
        
        
        
        
        #creamos un conjunto vacío en donde se guardarán todas las coordenadas (x, y) que están conformadas
        #por pasillos al tener un '.'
        transitables = set()
    
        #usamos 'enumerate' para que nos de el índice (numero de fila) y el texto de la fila
        for y, fila_texto in enumerate(filas):
            #recorremos con un for los caracteres en 'x' que corresponde al texto de las filas
            for x, caracter in enumerate(fila_texto):
                if caracter == ".":
                    transitables.add((x, y))    #si el caracter en 'x' es un '.' entonces se agrega la coordenada
                    
        
        
        
        
        '''Calculo de cuanta comida máxima puede tener el mapa al empezar la partida'''
        ocupadas_al_inicio = set()
        
        #tuple() convierte la lista [x, y] del JSON en una tupla (x, y) para poder insertarla en el set
        pos_pacman = tuple(m["inicio_pacman"])
        ocupadas_al_inicio.add(pos_pacman)
        
        
        
        
        '''
        accedemos a la posicion de los fantasmas en el json y las recorremos para añadir las tuplas al set() de coordenadas
        '''
        for pos_fantasma in m["inicio_fantasmas"].values():
            ocupadas_al_inicio.add(tuple(pos_fantasma))
            
            
        '''creamos un arreglo para lista las pildoras, convertimos a tuplas las posiciones de pildoras
        para poder añadir sus posiciones a la lista de coordenadas ocupadas al inicio también'''
        lista_pildoras = []
        for pos_pildora in m["pildoras"]:
            tupla_pildora = tuple(pos_pildora)
            ocupadas_al_inicio.add(tupla_pildora)
            lista_pildoras.append(tupla_pildora)
            
        
        #quitamos las celdas ocuapadas de las transitables
        celdas_con_comida = transitables - ocupadas_al_inicio
        comida_maxima = len(celdas_con_comida)
        
        
        '''Guardamos la información util del mapa'''
        
        mapas[mapa_id] = {
            "ancho": m["ancho"],
            "alto": m["alto"],
            "filas": filas,
            "transitables": transitables,
            "comida_maxima": comida_maxima,
            "pildoras": lista_pildoras
        }
    return mapas












def es_celda_transitable(mapas, mapa_id, x, y):
    '''
    Esta funcion se encarga de revisar si una coordenada (x, y) es válida en el mapa si:
    -   No está vacía
    -   Que sea un numero entero
    -   Que pase por un pasillo con '.' y no una pared que es '#' ni fuera del tablero
    '''
    
    # al usar pd.isna() validamos T o F si un valor viene vacío en el CSV
    if pd.isna(x) or pd.isna(y):
        return False
    
    # verificamos que exista el nombre del mapa dentro del diccionario de mapas
    if mapa_id not in mapas:
        return False
    
    #intentamos convertir a entero valores que probablemente vengan como decimales
    try:
        entero_x = int(x)
        entero_y = int(y)
        #verificamos que no sea un decimal inválido
        if entero_x != float(x) or entero_y != float(y):
            return False
    except (ValueError, TypeError):
        return False
    
    
    #verificamos que la tupla (x, y) exista dentro del conjunto de pasillos '.' de ese mapa
    conjunto_pasillos = mapas[mapa_id]["transitables"]
    return (entero_x, entero_y) in conjunto_pasillos









def contar_vecinos_validos(mapas, mapa_id, x, y):
    '''Esta funcion cuenta cuantas direcciones se puede mover un personaje desde (x, y) sin 
    chocar contra la pared'''
    
    if not es_celda_transitable(mapas, mapa_id, x, y):
        return None
    
    ix = int(x)
    iy = int(y)
    conjunto_pasillos = mapas[mapa_id]["transitables"]
    
     # Las 4 celdas vecinas posibles: Arriba, Abajo, Izquierda, Derecha
    vecinos_posibles = [
        (ix, iy - 1),  # Norte
        (ix, iy + 1),  # Sur
        (ix - 1, iy),  # Oeste
        (ix + 1, iy),  # Este
    ]
    
    contador = 0
    for vecino in vecinos_posibles:
        if vecino in conjunto_pasillos:
            contador += 1
    return contador
    

    


def distancia_manhattan(x1, y1, x2, y2):
    '''
    Esta funcion se encarga de calcular una distancia usando la formula: [x1 - x2] - [y1 - y2]
    esta distancia atraviesa paredes
    '''
    if pd.isna(x1) or pd.isna(x2) or pd.isna(y1) or pd.isna(y2):
        return None
    
    diferencia_x = abs(int(x1) - int(x2))
    diferencia_y = abs(int(y1) - int(y2))
    return diferencia_x + diferencia_y









def bfs_desde_celda(filas, origen_x, origen_y):
    '''
    Aplicacion del algoritmo BFS (búsqueda por anchura)
    
    camina por los pasillos '.' paso a paso usando una cola FIFO para saber cuantos 
    movimientos reales toma llegar desde (origen_x, origen_y) a cualquier otra casilla del laberinto
    sin atravesar las paredes
    '''
    
    alto = len(filas)
    ancho = len(filas[0])
    
    #Creamos un diccionario clave-valor donde: clave = coordenada (x, y) visitada, valor = pasos para llegar ahí
    distancias = {}
    distancias[(origen_x, origen_y)] = 0
    
    #creamos la cola FIFO con la casilla inicial
    cola = deque()
    cola.append((origen_x, origen_y))
    
    #deplazamientos a lo largo del laberinto en 'x' y 'y'
    movimientos = [(0, -1), (0, 1), (-1, 0), (1, 0)]
    
    # Mientras todavía queden casillas en la fila por explorar:
    while len(cola) > 0:
        # popleft() saca la casilla más antigua (la que está al frente de la fila)
        x_actual, y_actual = cola.popleft()
        pasos_actuales = distancias[(x_actual, y_actual)]

        # Probamos movernos en las 4 direcciones
        for dx, dy in movimientos:
            nuevo_x = x_actual + dx
            nuevo_y = y_actual + dy

            # 1. Que no se salga de los bordes del mapa
            if 0 <= nuevo_x < ancho and 0 <= nuevo_y < alto:
                # 2. Que sea pasillo '.' y que NO la hayamos visitado antes
                if filas[nuevo_y][nuevo_x] == "." and (nuevo_x, nuevo_y) not in distancias:
                    distancias[(nuevo_x, nuevo_y)] = pasos_actuales + 1
                    cola.append((nuevo_x, nuevo_y))

    return distancias










def precalcular_distancias_bfs(mapas):
    """
    Para no repetir el algoritmo BFS cientos de miles de veces al procesar el CSV,
    lo corremos una sola vez para todas las casillas de los 5 mapas y guardamos
    las respuestas en un diccionario de consulta rápida.
    """
    tabla_bfs = {}

    for mapa_id, info in mapas.items():
        tabla_bfs[mapa_id] = {}

        for origen_x, origen_y in info["transitables"]:
            # Obtenemos las distancias desde este origen hacia todo el mapa
            distancias_desde_origen = bfs_desde_celda(info["filas"], origen_x, origen_y)

            for (destino_x, destino_y), pasos in distancias_desde_origen.items():
                llave_par = ((origen_x, origen_y), (destino_x, destino_y))
                tabla_bfs[mapa_id][llave_par] = pasos

    return tabla_bfs









def obtener_distancia_bfs(tabla_bfs, mapa_id, x1, y1, x2, y2):
    """
    Consulta en nuestro diccionario precalculado cuántos pasos BFS hay
    entre el punto 1 (x1, y1) y el punto 2 (x2, y2).
    """
    if pd.isna(x1) or pd.isna(y1) or pd.isna(x2) or pd.isna(y2):
        return None

    if mapa_id not in tabla_bfs:
        return None

    llave_par = ((int(x1), int(y1)), (int(x2), int(y2)))

    if llave_par in tabla_bfs[mapa_id]:
        return tabla_bfs[mapa_id][llave_par]
    else:
        return None
    
    
    
    
    
    
    
    
    
    
    
if __name__ == "__main__":
    mapas = cargar_mapas()
    tabla_bfs = precalcular_distancias_bfs(mapas)

    print("Resumen de mapas cargados:")
    for mid, info in mapas.items():
        print(f"  {mid}: pasillos = {len(info['transitables'])}, comida inicial máx = {info['comida_maxima']}")

    d_man = distancia_manhattan(1, 1, 7, 7)
    d_bfs = obtener_distancia_bfs(tabla_bfs, "M01", 1, 1, 7, 7)
    print(f"\nPrueba en M01 de (1,1) a (7,7) -> Manhattan: {d_man} | BFS real: {d_bfs}")
    print(f"¿Es (0,0) pasillo en M01? {es_celda_transitable(mapas, 'M01', 0, 0)}")
    print(f"¿Es (1,1) pasillo en M01? {es_celda_transitable(mapas, 'M01', 1, 1)}")