import os
import json
import pandas as pd

# Ruta relativa de los datos crudos (ejecutando desde la raiz del proyecto)
ruta_raw = "data/raw"

#Archivos que vamos a auditar y limpiar:
archivos_csv = [
    "games.csv", 
    "game_metadata.csv",
    "pacman_states.csv",
    "ghost_states.csv",
    "game_events.csv"
    ]

print("\n -----------  Auditando Archivos Raw  -------------  \n")

for nombre in archivos_csv:
    ruta_archivo = os.path.join(ruta_raw, nombre)
    

    '''
    Cargamos el archivo CSV en una tabla/DataFrame de la libreria de Pandas
    '''
    df = pd.read_csv(ruta_archivo)








    '''Revisamos tamanio y filas que estan repetidas'''
    total_filas = len(df)
    duplicados = df.duplicated().sum()      #obtenemos el valor de duplicados

    print(f"Archivo: {nombre}")
    print(f"    - Filas totales: {total_filas}  -   Filas Duplicadas: {duplicados}")
    print(f"    - Columnas ({len(df.columns)}): {list(df.columns)}")







    '''Conteo de celdas vacias/nulas por columna'''
    nulos = df.isnull().sum()
    nulos_encontrados = nulos[nulos > 0]    #filtramos las columnas que tienen al menos un nulo

    if len(nulos_encontrados > 0):
        print(f"  - Valores faltantes (nulos): {nulos_encontrados.to_dict()}")
    else:
        print("     - Valores nulos faltantes: Ninguno")
        
        




    '''Verificamos el maximo y minimo de las columnas'''
    cols_numericas = df.select_dtypes(include="number").columns
    print("Rangos de Columnas numericas: ")
    for col in cols_numericas:
        minimo = df[col].min()
        maximo = df[col].max()
        
        print(f"    - {col}: min = {minimo} | max = {maximo}")
        
        
        
        
    '''Revisamos las columnas que pandas leyo como texto'''
    print("Columnas detectadas como texto: ")
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            valores_distintos = df[col].dropna().unique()
            print(f"      * {col} ({len(valores_distintos)} distintos): muestra -> {valores_distintos[:10]}")
            
    print("-" * 60)




'''revisamos que los laberintos en tipo json carguen sin problemas'''
ruta_json = os.path.join(ruta_raw, "maze_layouts.json")
with open(ruta_json, "r", encoding="utf-8") as archivo_json:
    datos_mapas = json.load(archivo_json)
    
print(f"\nMapas cargados desde maze_layouts.json: {len(datos_mapas['mapas'])}")
for m in datos_mapas["mapas"]:
    print(f"  - {m['mapa_id']}: ancho={m['ancho']}, alto={m['alto']}")