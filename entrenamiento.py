"""
PTAP Miguel de la Cuba Ibarra
SCRIPT 3 - Ajuste de Hiperparámetros de XGBoost (Split 80/20 + 5 Gráficas)
=========================================================================
Evalúa 5 configuraciones distintas de XGBoost sobre los datos filtrados
y genera 5 gráficas diagnósticas para seleccionar el modelo óptimo.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

# ==============================================================================
# CONFIGURACIÓN RÁPIDA PARA VS CODE (Edita estos valores si lo deseas)
# ==============================================================================
CSV_ENTRADA      = "resultados/datos_filtrados.csv"   # Salida del Script 1
CARPETA_SALIDA   = "resultados/tuning_xgboost"        # Carpeta para tablas y 5 gráficas
N_LAGS           = 8                                  # Rezagos temporales (lags)
TRAIN_FRAC       = 0.80                               # 80% entrenamiento / 20% prueba
MUESTRAS_ZOOM    = 180                                # Muestras a mostrar en la Gráfica 1
SIN_LAGS_SALIDA  = False                              # True = predice sin Cl_Residual pasado
MOSTRAR_GRAFICOS = True                               # True = abre las 5 gráficas al terminar
# ==============================================================================

PERTURBACIONES = ["Q_Ingreso_Ls", "Turbidez_NTU", "pH_Bocatoma", "pH_Decantada"]
CONTROL        = ["PreCl_ppm", "PreCl_N20_ppm", "PreCl_N20A_ppm"]
SALIDAS        = ["Cl_Residual_N20", "Cl_Residual_N20A"]
SEED = 42

# Las 5 configuraciones de XGBoost a evaluar
CONFIGURACIONES_XGB = [
    {
        "nombre": "1. Base Colab (80 arb, d=5, lr=0.05)",
        "corto": "Base (80, d=5)",
        "params": dict(n_estimators=80, max_depth=5, learning_rate=0.05),
    },
    {
        "nombre": "2. Más Árboles (250 arb, d=5, lr=0.05)",
        "corto": "250 arb (d=5)",
        "params": dict(n_estimators=250, max_depth=5, learning_rate=0.05),
    },
    {
        "nombre": "3. Profundo + Subsample (300 arb, d=7, lr=0.05)",
        "corto": "Profundo (300, d=7)",
        "params": dict(
            n_estimators=300,
            max_depth=7,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
        ),
    },
    {
        "nombre": "4. Ajuste Fino L2 (500 arb, d=6, lr=0.03)",
        "corto": "Fino L2 (500, d=6)",
        "params": dict(
            n_estimators=500,
            max_depth=6,
            learning_rate=0.03,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=2.0,
        ),
    },
    {
        "nombre": "5. Conservador Reg. (200 arb, d=4, lr=0.08)",
        "corto": "Regul. (200, d=4)",
        "params": dict(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.08,
            reg_alpha=0.5,
            reg_lambda=2.0,
        ),
    },
]


def construir_lags(df, n_lags, con_lags_salida):
    """Construye la matriz de rezagos X, salidas y, y referencia de persistencia."""
    feature_cols = PERTURBACIONES + CONTROL
    cols_con_lag = feature_cols + (SALIDAS if con_lags_salida else [])
    partes = [df[SALIDAS]]
    for col in cols_con_lag:
        for lag in range(1, n_lags + 1):
            partes.append(df[[col]].shift(lag).rename(columns={col: f"{col}_lag{lag}"}))
    persist = df[SALIDAS].shift(1)
    persist.columns = [f"{c}__persist" for c in SALIDAS]
    todo = pd.concat(partes + [persist], axis=1).dropna()
    y = todo[SALIDAS]
    P = todo[persist.columns]
    X = todo.drop(columns=SALIDAS + list(persist.columns))
    return X, y, P


def calcular_metricas(y_true, y_pred):
    out = {}
    for i, c in enumerate(SALIDAS):
        out[f"R2_{c}"] = r2_score(y_true[:, i], y_pred[:, i])
        out[f"RMSE_{c}"] = float(np.sqrt(mean_squared_error(y_true[:, i], y_pred[:, i])))
        out[f"MAE_{c}"] = float(mean_absolute_error(y_true[:, i], y_pred[:, i]))
    out["RMSE_Promedio"] = float(np.mean([out[f"RMSE_{c}"] for c in SALIDAS]))
    out["R2_Promedio"] = float(np.mean([out[f"R2_{c}"] for c in SALIDAS]))
    return out


def resolver_rutas(csv_arg, out_arg):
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
    ap.add_argument("--csv", default=CSV_ENTRADA)
    ap.add_argument("--out", default=CARPETA_SALIDA)
    ap.add_argument("--lags", type=int, default=N_LAGS)
    ap.add_argument("--train-frac", type=float, default=TRAIN_FRAC)
    ap.add_argument("--muestras", type=int, default=MUESTRAS_ZOOM)
    ap.add_argument("--sin-lags-salida", action="store_true", default=SIN_LAGS_SALIDA)
    ap.add_argument("--show", action="store_true", default=MOSTRAR_GRAFICOS)
    ap.add_argument("--no-show", action="store_false", dest="show")
    a = ap.parse_args()

    ruta_csv, ruta_out = resolver_rutas(a.csv, a.out)
    if not ruta_csv.exists():
        print(f"[ERROR] No se encontró: {ruta_csv}")
        print("Ejecuta primero '1_depurado_spearman.py' para generar 'resultados/datos_filtrados.csv'.")
        sys.exit(1)

    os.makedirs(ruta_out, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Carga y preparación temporal
    df = pd.read_csv(ruta_csv)
    if "timestamp" in df.columns:
        df = df.sort_values("timestamp").set_index("timestamp")
    df = df[PERTURBACIONES + CONTROL + SALIDAS].dropna()

    X, y, P = construir_lags(df, a.lags, not a.sin_lags_salida)
    nombres_features = list(X.columns)

    n_tr = int(len(X) * a.train_frac)
    Xtr, Xte = X.values[:n_tr], X.values[n_tr:]
    ytr, yte = y.values[:n_tr], y.values[n_tr:]
    Pte = P.values[n_tr:]

    print(f"Total muestras : {len(X):,} | Variables entrada: {X.shape[1]}")
    print(f"Aprendizaje    : {len(Xtr):,} ({a.train_frac*100:.0f}%)")
    print(f"Pruebas        : {len(Xte):,} ({(1-a.train_frac)*100:.0f}%)\n")

    sx = StandardScaler()
    Xtr_s = sx.fit_transform(Xtr)
    Xte_s = sx.transform(Xte)

    # 2. Entrenamiento de las 5 configuraciones
    modelos_entrenados = {}
    predicciones = {}
    filas_resultados = []

    # Referencia Persistencia
    m_pers = calcular_metricas(yte, Pte)
    m_pers["Configuracion"] = "Referencia: Persistencia y(t-1)"
    m_pers["Corto"] = "Persistencia"
    m_pers["Tiempo_s"] = 0.0
    filas_resultados.append(m_pers)

    for cfg in CONFIGURACIONES_XGB:
        nombre = cfg["nombre"]
        print(f"Entrenando -> {nombre} ...")
        t0 = time.time()
        modelo = MultiOutputRegressor(
            xgb.XGBRegressor(
                tree_method="hist",
                random_state=SEED,
                n_jobs=-1,
                **cfg["params"],
            )
        )
        modelo.fit(Xtr_s, ytr)
        y_hat = modelo.predict(Xte_s)
        dt = time.time() - t0

        modelos_entrenados[nombre] = modelo
        predicciones[nombre] = y_hat

        m = calcular_metricas(yte, y_hat)
        m["Configuracion"] = nombre
        m["Corto"] = cfg["corto"]
        m["Tiempo_s"] = round(dt, 2)
        filas_resultados.append(m)
        print(
            f"   Listo en {dt:.2f} s | RMSE medio: {m['RMSE_Promedio']:.4f} ppm | "
            f"R2 medio: {m['R2_Promedio']*100:.2f}%"
        )

    tabla = pd.DataFrame(filas_resultados)
    cols_orden = [
        "Configuracion",
        "R2_Cl_Residual_N20",
        "RMSE_Cl_Residual_N20",
        "MAE_Cl_Residual_N20",
        "R2_Cl_Residual_N20A",
        "RMSE_Cl_Residual_N20A",
        "MAE_Cl_Residual_N20A",
        "RMSE_Promedio",
        "Tiempo_s",
    ]
    tabla[cols_orden].to_csv(ruta_out / "tabla_tuning_xgboost.csv", index=False)

    # Identificar la mejor configuración de XGBoost (menor RMSE promedio)
    solo_xgb = tabla[tabla["Corto"] != "Persistencia"].copy()
    idx_mejor = solo_xgb["RMSE_Promedio"].idxmin()
    mejor_nombre = tabla.loc[idx_mejor, "Configuracion"]
    mejor_corto = tabla.loc[idx_mejor, "Corto"]
    mejor_pred = predicciones[mejor_nombre]
    mejor_modelo = modelos_entrenados[mejor_nombre]

    # Imprimir resumen en consola
    vista = tabla[cols_orden].copy()
    for c in vista.columns:
        if c.startswith("R2_"):
            vista[c] = (vista[c] * 100).map("{:.2f}%".format)
        elif c.startswith(("RMSE_", "MAE_")):
            vista[c] = vista[c].map("{:.4f}".format)
    print("\n" + "=" * 115)
    print("RESULTADOS COMPARATIVOS XGBOOST (80% Aprendizaje / 20% Pruebas)")
    print("=" * 115)
    print(vista.to_string(index=False))
    print(f"\n>>> MEJOR CONFIGURACIÓN XGBOOST: {mejor_nombre}")

    # ==========================================================================
    # GRÁFICA 1: Comparación de series temporales (Zoom en conjunto de prueba)
    # ==========================================================================
    n_zoom = min(a.muestras, len(yte))
    paleta = ["#0284C7", "#16A34A", "#D97706", "#9333EA", "#E11D48"]
    estilos = ["--", "-.", ":", "--", "-."]

    fig1, axes1 = plt.subplots(2, 1, figsize=(13, 7.5), dpi=130, sharex=True)
    for i, sal in enumerate(SALIDAS):
        ax = axes1[i]
        ax.plot(yte[:n_zoom, i], color="#0F172A", lw=2.3, label="Señal Real Filtrada", zorder=10)
        for j, cfg in enumerate(CONFIGURACIONES_XGB):
            nom = cfg["nombre"]
            ax.plot(
                predicciones[nom][:n_zoom, i],
                color=paleta[j],
                ls=estilos[j],
                lw=1.4,
                alpha=0.9,
                label=cfg["corto"],
            )
        ax.set_title(f"Gráfica 1 - Respuesta Temporal en Prueba (20%): {sal}", fontweight="bold")
        ax.set_ylabel("Cloro Residual (ppm)")
        ax.legend(loc="upper right", ncol=3, fontsize=8.5, frameon=True)
    axes1[-1].set_xlabel("Muestras en conjunto de prueba")
    plt.tight_layout()
    fig1.savefig(ruta_out / "1_comparacion_series_temporales.png", dpi=180)

    # ==========================================================================
    # GRÁFICA 2: Comparación de RMSE y R² por configuración y línea
    # ==========================================================================
    fig2, axes2 = plt.subplots(1, 2, figsize=(13, 5.2), dpi=130)
    x_pos = np.arange(len(solo_xgb))
    ancho = 0.36

    # Subgráfica RMSE
    b1 = axes2[0].bar(x_pos - ancho / 2, solo_xgb["RMSE_Cl_Residual_N20"], width=ancho, label="N20", color="#0284C7")
    b2 = axes2[0].bar(x_pos + ancho / 2, solo_xgb["RMSE_Cl_Residual_N20A"], width=ancho, label="N20A", color="#0D9488")
    axes2[0].set_title("Error Cuadrático Medio (RMSE - menor es mejor)", fontweight="bold")
    axes2[0].set_ylabel("RMSE (ppm)")
    axes2[0].set_xticks(x_pos)
    axes2[0].set_xticklabels(solo_xgb["Corto"], rotation=20, ha="right")
    axes2[0].legend()
    axes2[0].bar_label(b1, fmt="%.4f", fontsize=7.5, padding=2)
    axes2[0].bar_label(b2, fmt="%.4f", fontsize=7.5, padding=2)

    # Subgráfica R2
    b3 = axes2[1].bar(x_pos - ancho / 2, solo_xgb["R2_Cl_Residual_N20"] * 100, width=ancho, label="N20", color="#2563EB")
    b4 = axes2[1].bar(x_pos + ancho / 2, solo_xgb["R2_Cl_Residual_N20A"] * 100, width=ancho, label="N20A", color="#7C3AED")
    axes2[1].set_title("Coeficiente de Determinación R² (% - mayor es mejor)", fontweight="bold")
    axes2[1].set_ylabel("R² (%)")
    min_r2 = max(0, (solo_xgb[["R2_Cl_Residual_N20", "R2_Cl_Residual_N20A"]].min().min() * 100) - 5)
    axes2[1].set_ylim(min_r2, 100.5)
    axes2[1].set_xticks(x_pos)
    axes2[1].set_xticklabels(solo_xgb["Corto"], rotation=20, ha="right")
    axes2[1].legend(loc="lower right")
    axes2[1].bar_label(b3, fmt="%.1f%%", fontsize=7.5, padding=2)
    axes2[1].bar_label(b4, fmt="%.1f%%", fontsize=7.5, padding=2)

    fig2.suptitle("Gráfica 2 - Desempeño por Hiperparámetros de XGBoost", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig2.savefig(ruta_out / "2_metricas_rmse_r2.png", dpi=180)

    # ==========================================================================
    # GRÁFICA 3: Compromiso Tiempo de Entrenamiento vs. Precisión (RMSE Medio)
    # ==========================================================================
    fig3, ax3 = plt.subplots(figsize=(9.5, 5.2), dpi=130)
    scatter = ax3.scatter(
        solo_xgb["Tiempo_s"],
        solo_xgb["RMSE_Promedio"],
        s=220,
        c=paleta,
        edgecolors="#0F172A",
        linewidth=1.5,
        zorder=5,
    )
    for idx_r, row in solo_xgb.iterrows():
        ax3.annotate(
            f"{row['Corto']}\n({row['Tiempo_s']:.1f}s | {row['RMSE_Promedio']:.4f})",
            (row["Tiempo_s"], row["RMSE_Promedio"]),
            textcoords="offset points",
            xytext=(0, 12),
            ha="center",
            fontsize=8.5,
            fontweight="bold",
        )
    ax3.set_title("Gráfica 3 - Compromiso Costo Computacional vs. Error (XGBoost)", fontweight="bold")
    ax3.set_xlabel("Tiempo de entrenamiento en CPU (segundos)")
    ax3.set_ylabel("RMSE Promedio N20 y N20A (ppm)")
    ax3.margins(x=0.18, y=0.22)
    plt.tight_layout()
    fig3.savefig(ruta_out / "3_tradeoff_tiempo_error.png", dpi=180)

    # ==========================================================================
    # GRÁFICA 4: Dispersión Real vs. Predicho (Mejor Modelo XGBoost)
    # ==========================================================================
    fig4, axes4 = plt.subplots(1, 2, figsize=(12, 5.2), dpi=130)
    # Submuestreo visual si el test es muy grande para evitar saturar el renderizado
    paso_vis = max(1, len(yte) // 5000)
    for i, sal in enumerate(SALIDAS):
        ax = axes4[i]
        yr = yte[::paso_vis, i]
        yp = mejor_pred[::paso_vis, i]
        ax.scatter(yr, yp, alpha=0.25, s=12, color="#0284C7", edgecolors="none")
        lims = [min(yr.min(), yp.min()), max(yr.max(), yp.max())]
        ax.plot(lims, lims, color="#DC2626", ls="--", lw=1.8, label="Ajuste Ideal (y = x)")
        r2_val = tabla.loc[idx_mejor, f"R2_{sal}"] * 100
        rmse_val = tabla.loc[idx_mejor, f"RMSE_{sal}"]
        ax.set_title(f"{sal}\nR² = {r2_val:.2f}% | RMSE = {rmse_val:.4f} ppm", fontweight="bold")
        ax.set_xlabel("Valor Real Filtrado (ppm)")
        ax.set_ylabel("Valor Predicho XGBoost (ppm)")
        ax.legend(loc="upper left")
    fig4.suptitle(f"Gráfica 4 - Paridad Real vs. Predicho ({mejor_corto})", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig4.savefig(ruta_out / "4_dispersion_real_vs_predicho.png", dpi=180)

    # ==========================================================================
    # GRÁFICA 5: Top 12 Variables más Importantes + Distribución de Residuos
    # ==========================================================================
    fig5, axes5 = plt.subplots(1, 2, figsize=(13.5, 5.5), dpi=130)

    # Importancia promedio entre los dos regresores de salida (N20 y N20A)
    imp_n20 = mejor_modelo.estimators_[0].feature_importances_
    imp_n20a = mejor_modelo.estimators_[1].feature_importances_
    imp_media = (imp_n20 + imp_n20a) / 2.0
    top_idx = np.argsort(imp_media)[-12:]

    axes5[0].barh(
        [nombres_features[k] for k in top_idx],
        imp_media[top_idx] * 100,
        color="#0F766E",
    )
    axes5[0].set_title(f"Top 12 Variables más Influyentes ({mejor_corto})", fontweight="bold")
    axes5[0].set_xlabel("Importancia relativa (%)")

    # Distribución de residuos (Real - Predicho)
    for i, sal in enumerate(SALIDAS):
        residuos = yte[:, i] - mejor_pred[:, i]
        sns.kdeplot(residuos, ax=axes5[1], fill=True, alpha=0.35, lw=2, label=f"{sal} (std={residuos.std():.4f})")
    axes5[1].axvline(0, color="#0F172A", ls="--", lw=1.2)
    axes5[1].set_title("Distribución de Errores Residuales (Real - Predicho)", fontweight="bold")
    axes5[1].set_xlabel("Error (ppm)")
    axes5[1].set_ylabel("Densidad")
    axes5[1].legend()

    fig5.suptitle("Gráfica 5 - Interpretabilidad y Diagnóstico de Errores del Modelo Óptimo", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig5.savefig(ruta_out / "5_importancia_variables_y_residuos.png", dpi=180)

    print(f"\nTabla y 5 gráficas guardadas en: {ruta_out}")
    if a.show:
        plt.show()


if __name__ == "__main__":
    main()