import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import pandas as pd


def dibujar_parcela_bloques(humedad, salud, crecimiento, clima_codigo, dia, ultimo_riego=0):
    """
    Dibujo una vista 2D inspirada en bloques (como las figuras A y B del PDF).
    Decidí que la altura de las plantas dependa del crecimiento acumulado G (0..180),
    el color de las hojas refleje la salud S, el tono del suelo refleje la humedad H
    y el cielo muestre sol, nubes o lluvia según el clima actual.
    """
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7)
    ax.axis("off")

    # 1. Color del cielo según el clima (0=Soleado, 1=Nublado, 2=Lluvia ligera, 3=Lluvia fuerte)
    colores_cielo = {
        0: "#87CEEB",  # Azul despejado
        1: "#9FB6CD",  # Gris azulado nublado
        2: "#7A93AC",  # Gris lluvia ligera
        3: "#53687E",  # Gris oscuro lluvia fuerte
    }
    ax.add_patch(patches.Rectangle((0, 2.5), 12, 4.5, facecolor=colores_cielo.get(clima_codigo, "#87CEEB")))

    # Elementos del cielo en bloques (sol, nubes o gotas de lluvia)
    if clima_codigo == 0:
        ax.add_patch(patches.Rectangle((9.8, 5.4), 1.2, 1.1, facecolor="#FFD700", edgecolor="#F4B400"))
    else:
        color_nube = "#ECEFF1" if clima_codigo == 1 else "#CFD8DC"
        for nx in [1.2, 5.0, 8.6]:
            ax.add_patch(patches.Rectangle((nx, 5.6), 2.1, 0.7, facecolor=color_nube))
            ax.add_patch(patches.Rectangle((nx + 0.4, 6.1), 1.3, 0.4, facecolor=color_nube))

        if clima_codigo in (2, 3):
            paso_x = 1.1 if clima_codigo == 2 else 0.65
            x_gota = 0.5
            while x_gota < 11.6:
                for y_gota in [3.2, 4.2, 5.0]:
                    ax.plot([x_gota, x_gota - 0.12], [y_gota, y_gota - 0.3], color="#4FC3F7", linewidth=1.6)
                x_gota += paso_x

    # 2. Color de la tierra según la humedad resultante H
    if humedad <= 29:
        color_suelo = "#C49A6C"  # Seco claro
    elif humedad <= 44:
        color_suelo = "#9C6B3B"  # Ligeramente seco
    elif humedad <= 75:
        color_suelo = "#6D4C41"  # Óptimo húmedo
    else:
        color_suelo = "#3E2723"  # Muy húmedo / saturado

    # Franja de césped superior y capas de suelo
    ax.add_patch(patches.Rectangle((0, 2.2), 12, 0.4, facecolor="#558B2F"))
    ax.add_patch(patches.Rectangle((0, 0.0), 12, 2.2, facecolor=color_suelo))

    # Si se aplicó riego en el último paso, dibujo una franja azulita de agua en superficie
    if ultimo_riego > 0:
        ax.add_patch(patches.Rectangle((0, 2.15), 12, 0.14, facecolor="#29B6F6", alpha=0.85))

    # 3. Plantas de papa: su altura depende de G/180 y su color depende de la salud S
    progreso_g = min(1.0, max(0.0, crecimiento / 180.0))
    altura_tallo = 0.25 + 1.85 * progreso_g  # Crece visualmente de 0.25 a 2.10 bloques

    if salud == 0:
        color_hoja = "#795548"  # Cultivo muerto / marchito
    elif salud < 40:
        color_hoja = "#C0CA33"  # Amarillento / enfermo
    elif salud < 70:
        color_hoja = "#7CB342"  # Verde medio
    else:
        color_hoja = "#2E7D32"  # Verde saludable

    posiciones_plantas = [1.5, 3.7, 6.0, 8.3, 10.5]
    for px in posiciones_plantas:
        # Tallo vertical
        ax.add_patch(patches.Rectangle((px - 0.12, 2.55), 0.24, altura_tallo, facecolor=color_hoja))
        # Hojas superiores en bloques si la planta sigue viva y ya creció algo
        if salud > 0 and progreso_g > 0.05:
            ancho_copa = 0.6 + 0.55 * progreso_g
            ax.add_patch(
                patches.Rectangle(
                    (px - ancho_copa / 2, 2.55 + altura_tallo - 0.35),
                    ancho_copa,
                    0.45,
                    facecolor=color_hoja,
                )
            )
        # Papitas subterráneas visibles en el suelo conforme crece G
        if progreso_g >= 0.25:
            ax.add_patch(patches.Rectangle((px - 0.22, 1.15), 0.44, 0.30, facecolor="#E6C280", edgecolor="#A1887F"))
        if progreso_g >= 0.65:
            ax.add_patch(patches.Rectangle((px + 0.10, 0.60), 0.42, 0.28, facecolor="#E6C280", edgecolor="#A1887F"))

    # Etiqueta superior con día y porcentaje de crecimiento
    nombres_clima = {0: "Soleado", 1: "Nublado", 2: "Lluvia ligera", 3: "Lluvia fuerte"}
    ax.text(
        0.3, 6.55,
        f"Día {dia}/90 · {nombres_clima.get(clima_codigo, '')} · Crecimiento {progreso_g*100:.1f}%",
        color="#FFFFFF",
        fontsize=10,
        fontweight="bold",
        bbox=dict(facecolor="#1E293B", alpha=0.75, edgecolor="none", pad=4),
    )

    fig.tight_layout(pad=0.2)
    return fig


def grafica_curvas_aprendizaje(df_entrenamiento, algoritmo="Q-Learning", ventana=50):
    """
    Grafico el promedio móvil de la recompensa total por episodio para visualizar
    cómo converge cada configuración durante el entrenamiento.
    """
    df_sub = df_entrenamiento[df_entrenamiento["algoritmo"] == algoritmo].copy()
    fig, ax = plt.subplots(figsize=(7.5, 4.0))

    for cfg, grupo in df_sub.groupby("configuracion"):
        grupo = grupo.sort_values("episodio")
        suavizada = grupo["recompensa_total"].rolling(window=ventana, min_periods=1).mean()
        ax.plot(grupo["episodio"], suavizada, label=cfg, linewidth=1.8)

    ax.set_title(f"Curvas de aprendizaje — {algoritmo} (promedio móvil {ventana} episodios)")
    ax.set_xlabel("Episodio")
    ax.set_ylabel("Recompensa total promedio")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig


def grafica_comparativa_agentes(df_prueba_resumen):
    """
    Comparo visualmente a los 5 agentes en Prueba Final usando 4 subgráficas:
    Recompensa promedio, Crecimiento final, Agua usada (mm) y Días óptimos.
    """
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5))
    colores = ["#94A3B8", "#F59E0B", "#3B82F6", "#10B981", "#8B5CF6"]

    metricas_panel = [
        ("recompensa_prom", "Recompensa promedio (Prueba)", axes[0, 0]),
        ("crecimiento_prom", "Crecimiento final promedio (máx 180)", axes[0, 1]),
        ("agua_prom_mm", "Agua de riego promedio (mm)", axes[1, 0]),
        ("dias_optimos_prom", "Días con humedad óptima 45-75 (de 90)", axes[1, 1]),
    ]

    for col, titulo, ax in metricas_panel:
        barras = ax.bar(df_prueba_resumen["agente"], df_prueba_resumen[col], color=colores[: len(df_prueba_resumen)])
        ax.set_title(titulo, fontsize=10, fontweight="bold")
        ax.tick_params(axis="x", rotation=18, labelsize=8)
        ax.grid(axis="y", alpha=0.25)
        for b in barras:
            val = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, val, f"{val:.1f}", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    return fig


# Prueba rápida: guardo las gráficas principales en reports/ para usarlas en el Manual Técnico PDF
if __name__ == "__main__":
    carpeta_src = os.path.dirname(os.path.abspath(__file__))
    carpeta_rep = os.path.join(os.path.dirname(carpeta_src), "reports")

    df_ent = pd.read_csv(os.path.join(carpeta_rep, "entrenamiento_episodios.csv"))
    df_test = pd.read_csv(os.path.join(carpeta_rep, "evaluacion_prueba_resumen.csv"))

    fig1 = grafica_curvas_aprendizaje(df_ent, "Q-Learning")
    fig1.savefig(os.path.join(carpeta_rep, "curva_q_learning.png"), dpi=140)
    plt.close(fig1)

    fig2 = grafica_curvas_aprendizaje(df_ent, "SARSA")
    fig2.savefig(os.path.join(carpeta_rep, "curva_sarsa.png"), dpi=140)
    plt.close(fig2)

    fig3 = grafica_comparativa_agentes(df_test)
    fig3.savefig(os.path.join(carpeta_rep, "comparativa_5_agentes.png"), dpi=140)
    plt.close(fig3)

    print("Gráficas generadas y guardadas correctamente en:", carpeta_rep)