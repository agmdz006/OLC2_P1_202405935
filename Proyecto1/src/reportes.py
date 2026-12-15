import matplotlib.pyplot as plt
import matplotlib.patches as patches
import seaborn as sns
from fpdf import FPDF


def dibujar_laberinto(mapas, mapa_id, pos_pacman, pos_fantasmas, estados_fantasmas):
    """
    Dibuja el tablero 15x13 del mapa elegido con:
    - Paredes '#' en azul oscuro y pasillos '.' en fondo oscuro.
    - Píldoras en dorado, Pac-Man en amarillo y los 4 fantasmas con sus colores
      (o en azul brillante si su estado es 'vulnerable').
    """
    info = mapas[mapa_id]
    filas = info["filas"]
    ancho = info["ancho"]
    alto = info["alto"]

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    fig.patch.set_facecolor("#0B1020")
    ax.set_facecolor("#0B1020")

    # 1. Pintar paredes '#' y pasillos '.'
    for y, fila_texto in enumerate(filas):
        for x, celda in enumerate(fila_texto):
            if celda == "#":
                cuadro = patches.Rectangle((x, y), 1, 1, facecolor="#1F3A68", edgecolor="#2B4E8A", linewidth=0.6)
                ax.add_patch(cuadro)
            else:
                cuadro = patches.Rectangle((x, y), 1, 1, facecolor="#0E1628", edgecolor="#16213B", linewidth=0.3)
                ax.add_patch(cuadro)
                # Puntito decorativo de pasillo
                ax.plot(x + 0.5, y + 0.5, marker=".", color="#495A7A", markersize=3)

    # 2. Dibujar las 4 píldoras de poder del mapa
    for px, py in info["pildoras"]:
        ax.plot(px + 0.5, py + 0.5, marker="o", color="#F4D35E", markersize=7, alpha=0.85)

    # 3. Dibujar a Pac-Man en su celda (x, y)
    pac_x, pac_y = pos_pacman
    ax.plot(pac_x + 0.5, pac_y + 0.5, marker="o", color="#FFD700", markersize=18, markeredgecolor="#FFF3B0")
    ax.text(pac_x + 0.5, pac_y + 0.5, "P", color="#0B1020", ha="center", va="center", fontweight="bold", fontsize=9)

    # 4. Dibujar los 4 fantasmas (desplazamiento pequeño si comparten la misma celda)
    colores_normal = {
        "Blinky": "#E63946",  # Rojo
        "Pinky": "#FF8FAB",   # Rosa
        "Inky": "#00B4D8",    # Celeste
        "Clyde": "#F77F00",   # Naranja
    }
    conteo_celda = {}
    desplazamientos = [(0.0, 0.0), (0.18, -0.18), (-0.18, 0.18), (0.18, 0.18)]

    for nombre in ["Blinky", "Pinky", "Inky", "Clyde"]:
        gx, gy = pos_fantasmas[nombre]
        veces = conteo_celda.get((gx, gy), 0)
        conteo_celda[(gx, gy)] = veces + 1
        dx, dy = desplazamientos[veces % len(desplazamientos)]

        estado = estados_fantasmas[nombre]
        color = "#3A86FF" if estado == "vulnerable" else colores_normal[nombre]
        borde = "#FFFFFF" if estado == "vulnerable" else "#111111"

        ax.plot(gx + 0.5 + dx, gy + 0.5 + dy, marker="o", color=color, markersize=15, markeredgecolor=borde)
        ax.text(
            gx + 0.5 + dx, gy + 0.5 + dy, nombre[0],
            color="#FFFFFF", ha="center", va="center", fontweight="bold", fontsize=8,
        )

    # Configurar ejes con origen (0,0) arriba a la izquierda
    ax.set_xlim(0, ancho)
    ax.set_ylim(0, alto)
    ax.invert_yaxis()
    ax.set_xticks([i + 0.5 for i in range(ancho)])
    ax.set_xticklabels(range(ancho), color="#CBD5E1", fontsize=8)
    ax.set_yticks([i + 0.5 for i in range(alto)])
    ax.set_yticklabels(range(alto), color="#CBD5E1", fontsize=8)
    ax.set_xlabel("Columna (x)", color="#CBD5E1")
    ax.set_ylabel("Fila (y)", color="#CBD5E1")
    ax.set_title(f"Laberinto {mapa_id}  (P=Pac-Man | B,P,I,C=Fantasmas | Azul=Vulnerable)", color="#F8FAFC", fontsize=10)
    ax.set_aspect("equal")
    fig.tight_layout()
    return fig


def grafica_matriz_confusion(metricas, titulo="Matriz de Confusión"):
    """Dibuja la matriz de confusión 2x2 a partir del diccionario de métricas."""
    matriz = [
        [metricas["TN"], metricas["FP"]],
        [metricas["FN"], metricas["TP"]],
    ]
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        matriz,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Pred: 0 (Sobrevive)", "Pred: 1 (Pierde vida)"],
        yticklabels=["Real: 0 (Sobrevive)", "Real: 1 (Pierde vida)"],
        ax=ax,
    )
    ax.set_title(titulo)
    fig.tight_layout()
    return fig


def generar_reporte_pdf(paquete_modelo, df_experimentos):
    """
    Genera un reporte PDF en memoria con los resultados de evaluación y los 4 experimentos,
    y devuelve los bytes listos para descargar o guardar en reports/.
    """
    pdf = FPDF()
    pdf.add_page()

    # Título
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "GhostPredict - Reporte de Evaluacion", new_x="LMARGIN", new_y="NEXT")

    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 7, f"Modelo ganador: {paquete_modelo['nombre_modelo']} ({paquete_modelo['configuracion']})", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 7, f"Semilla: {paquete_modelo['semilla']} | Umbral optimo: {paquete_modelo['umbral']}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    # Métricas en Validación y Prueba
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "1. Metricas del Modelo Final", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)

    for nombre_conj, m in [("Validacion", paquete_modelo["metricas_val"]), ("Prueba (Test)", paquete_modelo["metricas_test"])]:
        linea = (
            f"{nombre_conj}: Accuracy={m['accuracy']} | Precision={m['precision']} | "
            f"Recall={m['recall']} | F1={m['f1']} | ROC-AUC={m['roc_auc']}"
        )
        pdf.cell(0, 6, linea, new_x="LMARGIN", new_y="NEXT")
        pdf.cell(0, 6, f"   Matriz -> TN={m['TN']}, FP={m['FP']}, FN={m['FN']}, TP={m['TP']}", new_x="LMARGIN", new_y="NEXT")

    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "2. Analisis de Errores en Prueba (%)", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, f"Por mapa: {paquete_modelo['errores_por_mapa_pct']}", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 6, f"Por estrategia: {paquete_modelo['errores_por_estrategia_pct']}", new_x="LMARGIN", new_y="NEXT")

    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "3. Comparativa de las 4 Etapas y los 3 Modelos (Validacion)", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 8)

    for _, fila in df_experimentos.iterrows():
        texto = (
            f"{fila['etapa']} | {fila['modelo']} | Acc={fila['accuracy']} | "
            f"Prec={fila['precision']} | Rec={fila['recall']} | F1={fila['f1']} | AUC={fila['roc_auc']}"
        )
        # Reemplazar acentos largos solo si hiciera falta mantener alineacion limpia
        pdf.cell(0, 5, texto, new_x="LMARGIN", new_y="NEXT")

    return bytes(pdf.output())