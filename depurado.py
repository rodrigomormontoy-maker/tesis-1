"""
PTAP Miguel de la Cuba Ibarra
SCRIPT 1 - Depurado/filtrado de senales + reporte de Spearman
=============================================================
Adaptado para ejecutarse directamente en VS Code (boton Play) o desde terminal.
"""
import argparse
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ==============================================================================
# CONFIGURACIÓN RÁPIDA PARA VS CODE (Edita estos valores si lo deseas)
# ==============================================================================
CSV_ENTRADA      = "PTAP_dataset.csv"  # Nombre o ruta de tu archivo CSV
CARPETA_SALIDA   = "resultados"        # Carpeta donde se guardarán los reportes
MODO             = "colab"             # "colab" (recorta) o "estricto" (elimina inválidos)
VENTANA          = 3                   # Media móvil centrada (1 = sin suavizado)
FREQ             = "1min"              # "1min", "10min", "30min", "1h"
MIN_FRAC         = 0.5                 # Fracción mínima de datos válidos al remuestrear
MOSTRAR_GRAFICOS = True                # True = abre ventanas con los gráficos al terminar
# ==============================================================================

PERTURBACIONES = ["Q_Ingreso_Ls", "Turbidez_NTU", "pH_Bocatoma", "pH_Decantada"]
CONTROL        = ["PreCl_ppm", "PreCl_N20_ppm", "PreCl_N20A_ppm"]
SALIDAS        = ["Cl_Residual_N20", "Cl_Residual_N20A"]
VARS           = PERTURBACIONES + CONTROL + SALIDAS

# Rangos fisicos del Colab
RANGOS = {
    "Q_Ingreso_Ls": (0.0, 3.0),
    "Turbidez_NTU": (0.0, 2500.0),
    "pH_Bocatoma": (5.0, 10.0),
    "pH_Decantada": (5.0, 10.0),
}
RANGO_DEFAULT = (0.0, 15.0)  # dosis y cloro residual


def filtro_colab(x):
    """Recorta (clip) a rangos fisicos. Devuelve (x_filtrado, reporte)."""
    x = x.copy()
    rep = {}
    for c in VARS:
        lo, hi = RANGOS.get(c, RANGO_DEFAULT)
        antes = x[c].copy()
        x[c] = x[c].clip(lower=lo, upper=hi)
        rep[c] = int((antes.notna() & (antes != x[c])).sum())
    return x, pd.DataFrame({"valores_recortados": rep}).T


def filtro_estricto(x, q_min=0.5, turb_max=1990.0, dosis_max=5.0):
    """Elimina (NaN) los datos invalidos en vez de recortarlos."""
    x = x.copy()
    rep = {}

    def inval(nombre, masks):
        r = {}
        for c, m in masks.items():
            m = m & x[c].notna()
            r[c] = int(m.sum())
            x.loc[m, c] = np.nan
        rep[nombre] = r

    paro = x["Q_Ingreso_Ls"] < q_min
    inval(f"paro de planta (Q<{q_min})", {c: paro for c in VARS})
    inval("Cl residual = 0 (falla analizador)", {c: x[c] == 0 for c in SALIDAS})
    inval(
        "turbidez <0 o saturada",
        {"Turbidez_NTU": (x["Turbidez_NTU"] < 0) | (x["Turbidez_NTU"] >= turb_max)},
    )
    inval(
        "pH fuera de rango",
        {
            "pH_Bocatoma": (x["pH_Bocatoma"] < 6) | (x["pH_Bocatoma"] > 9),
            "pH_Decantada": (x["pH_Decantada"] < 5.5) | (x["pH_Decantada"] > 9),
        },
    )
    inval(
        f"dosis de linea > {dosis_max} ppm",
        {c: x[c] > dosis_max for c in ["PreCl_N20_ppm", "PreCl_N20A_ppm"]},
    )
    return x, pd.DataFrame(rep).T


def suavizar(x, ventana):
    """Media movil centrada. No rellena los datos que ya estaban vacios."""
    if ventana <= 1:
        return x
    s = x.rolling(window=ventana, min_periods=1, center=True).mean()
    s[x.isna()] = np.nan
    return s


def remuestrear(x, freq, min_frac):
    if freq in ("1min", "1T"):
        return x
    g = x.resample(freq)
    media, cuenta = g.mean(), g.count()
    pasos = int(pd.Timedelta(freq) / pd.Timedelta("1min"))
    media[cuenta < np.ceil(min_frac * pasos)] = np.nan
    return media


def heat(ax, m, titulo, vmin=-1, vmax=1, cmap="coolwarm", size=8):
    sns.heatmap(
        m,
        annot=True,
        fmt=".2f",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        linewidths=0.5,
        linecolor="white",
        ax=ax,
        annot_kws={"size": size},
        cbar=False,
    )
    ax.set_title(titulo, fontsize=11, fontweight="bold")


def resolver_rutas(csv_arg, out_arg):
    """Busca el CSV relativo al directorio de trabajo o junto al script."""
    base_script = Path(__file__).resolve().parent
    ruta_csv = Path(csv_arg)
    if not ruta_csv.is_absolute() and not ruta_csv.exists():
        candidato = base_script / ruta_csv
        if candidato.exists():
            ruta_csv = candidato

    ruta_out = Path(out_arg)
    if not ruta_out.is_absolute():
        ruta_out = base_script / ruta_out

    return ruta_csv, ruta_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=CSV_ENTRADA, help="Ruta al archivo CSV")
    ap.add_argument("--out", default=CARPETA_SALIDA, help="Carpeta de salida")
    ap.add_argument("--modo", choices=["colab", "estricto"], default=MODO)
    ap.add_argument("--ventana", type=int, default=VENTANA)
    ap.add_argument("--freq", default=FREQ, help="1min (original), 10min, 30min, 1h")
    ap.add_argument("--min-frac", type=float, default=MIN_FRAC)
    ap.add_argument("--show", action="store_true", default=MOSTRAR_GRAFICOS)
    ap.add_argument("--no-show", action="store_false", dest="show")
    a = ap.parse_args()

    ruta_csv, ruta_out = resolver_rutas(a.csv, a.out)

    if not ruta_csv.exists():
        print(f"[ERROR] No se encontró el archivo: {ruta_csv}")
        print(f"Asegúrate de colocar '{a.csv}' en la misma carpeta que este script.")
        sys.exit(1)

    os.makedirs(ruta_out, exist_ok=True)

    df = pd.read_csv(ruta_csv)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.sort_values("timestamp").set_index("timestamp")
    else:
        df.index = pd.date_range("2000-01-01", periods=len(df), freq="1min")
        print("[AVISO] El CSV no tiene 'timestamp'; se asume 1 dato por minuto.")

    x0 = df[VARS].astype(float)
    print(f"Dataset: {len(x0)} filas | modo={a.modo} | ventana={a.ventana} | freq={a.freq}")

    # ANTES
    antes = x0.dropna()
    # FILTRADO
    x1, rep = filtro_colab(x0) if a.modo == "colab" else filtro_estricto(x0)
    x1 = suavizar(x1, a.ventana)
    x1 = remuestrear(x1, a.freq, a.min_frac)
    despues = x1.dropna()

    print("\nReporte del filtrado:")
    print(rep.to_string())
    print(f"\nFilas sin vacios ANTES  (crudo)    : {len(antes)}")
    print(f"Filas sin vacios DESPUES (filtrado): {len(despues)}")

    rep.to_csv(ruta_out / "reporte_filtrado.csv")
    despues.reset_index().to_csv(ruta_out / "datos_filtrados.csv", index=False)

    s0, s1 = antes.corr(method="spearman"), despues.corr(method="spearman")
    s0.to_csv(ruta_out / "spearman_antes.csv")
    s1.to_csv(ruta_out / "spearman_despues.csv")

    sns.set_theme(style="white")
    fig, axes = plt.subplots(1, 3, figsize=(24, 7.5))
    heat(axes[0], s0, f"ANTES - crudo ({len(antes):,} filas)")
    heat(axes[1], s1, f"DESPUES - filtrado ({len(despues):,} filas)")
    heat(axes[2], s1 - s0, "Cambio (despues - antes)", vmin=-0.5, vmax=0.5, cmap="PuOr")
    for ax in axes[1:]:
        ax.set_yticklabels([])
    plt.tight_layout()
    plt.savefig(ruta_out / "spearman_antes_despues.png", dpi=170, bbox_inches="tight")

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        s1,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        linecolor="white",
        ax=ax,
        annot_kws={"size": 11},
    )
    ax.set_title(
        "Matriz de Correlación de Spearman (Variables PTAP)",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(ruta_out / "spearman_filtrado.png", dpi=200, bbox_inches="tight")

    # Lo que mas se relaciona con el cloro residual
    print("\nSpearman de cada variable de entrada con el cloro residual (filtrado):")
    print(s1.loc[PERTURBACIONES + CONTROL, SALIDAS].round(2).to_string())
    print(f"\nArchivos guardados en: {ruta_out}")

    if a.show:
        plt.show()


if __name__ == "__main__":
    main()