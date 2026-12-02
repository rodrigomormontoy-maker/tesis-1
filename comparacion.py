"""
PTAP Miguel de la Cuba Ibarra
SCRIPT 2 - Comparacion XGBoost vs LSTM (datos ya filtrados)
===========================================================
Adaptado para ejecutarse directamente en VS Code (boton Play) o desde terminal.
Lee el CSV que genera 1_depurado_spearman.py (resultados/datos_filtrados.csv).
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
CSV_ENTRADA      = "resultados/datos_filtrados.csv"  # Salida generada por el Script 1
CARPETA_SALIDA   = "resultados"                      # Carpeta donde se guardan tablas y gráficos
N_LAGS           = 8                                 # Cantidad de rezagos (lags) por variable
TRAIN_FRAC       = 0.8                               # 80% entrenamiento / 20% prueba
EPOCHS           = 25                                # Épocas de entrenamiento para LSTM
BATCH_SIZE       = 64                                # Tamaño de lote para LSTM
MUESTRAS_GRAF    = 150                               # Cantidad de muestras de prueba a graficar
SIN_LAGS_SALIDA  = False                             # True = predice sin usar Cl_Residual pasado
SKIP_LSTM        = False                             # True = omite LSTM (útil si no tienes TensorFlow)
MOSTRAR_GRAFICOS = True                              # True = abre el gráfico en pantalla al terminar
# ==============================================================================

PERTURBACIONES = ["Q_Ingreso_Ls", "Turbidez_NTU", "pH_Bocatoma", "pH_Decantada"]
CONTROL        = ["PreCl_ppm", "PreCl_N20_ppm", "PreCl_N20A_ppm"]
SALIDAS        = ["Cl_Residual_N20", "Cl_Residual_N20A"]
SEED = 42


def construir_lags(df, n_lags, con_lags_salida):
    """Devuelve X (DataFrame), y (DataFrame) y la persistencia y(t-1)."""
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


def metricas(y_true, y_pred):
    out = {}
    for i, c in enumerate(SALIDAS):
        out[f"R2 {c}"] = r2_score(y_true[:, i], y_pred[:, i])
        out[f"RMSE {c}"] = float(np.sqrt(mean_squared_error(y_true[:, i], y_pred[:, i])))
        out[f"MAE {c}"] = mean_absolute_error(y_true[:, i], y_pred[:, i])
    return out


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
    ap.add_argument("--csv", default=CSV_ENTRADA)
    ap.add_argument("--out", default=CARPETA_SALIDA)
    ap.add_argument("--lags", type=int, default=N_LAGS)
    ap.add_argument("--train-frac", type=float, default=TRAIN_FRAC)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--batch", type=int, default=BATCH_SIZE)
    ap.add_argument("--muestras", type=int, default=MUESTRAS_GRAF, help="muestras a graficar")
    ap.add_argument("--sin-lags-salida", action="store_true", default=SIN_LAGS_SALIDA)
    ap.add_argument("--skip-lstm", action="store_true", default=SKIP_LSTM)
    ap.add_argument("--show", action="store_true", default=MOSTRAR_GRAFICOS)
    ap.add_argument("--no-show", action="store_false", dest="show")
    a = ap.parse_args()

    ruta_csv, ruta_out = resolver_rutas(a.csv, a.out)

    if not ruta_csv.exists():
        print(f"[ERROR] No se encontró el archivo: {ruta_csv}")
        print("Ejecuta primero '1_depurado_spearman.py' para generar 'resultados/datos_filtrados.csv'.")
        sys.exit(1)

    os.makedirs(ruta_out, exist_ok=True)
    np.random.seed(SEED)

    df = pd.read_csv(ruta_csv)
    if "timestamp" in df.columns:
        df = df.sort_values("timestamp").set_index("timestamp")
    df = df[PERTURBACIONES + CONTROL + SALIDAS].dropna()
    print(f"Datos filtrados: {len(df)} filas")

    X, y, P = construir_lags(df, a.lags, not a.sin_lags_salida)
    print(
        f"Matriz X: {X.shape[0]} muestras x {X.shape[1]} variables"
        f"  ({'CON' if not a.sin_lags_salida else 'SIN'} lags de la salida)"
    )

    n_tr = int(len(X) * a.train_frac)
    Xtr, Xte = X.values[:n_tr], X.values[n_tr:]
    ytr, yte = y.values[:n_tr], y.values[n_tr:]
    Pte = P.values[n_tr:]
    print(f"Entrenamiento: {len(Xtr)} | Prueba: {len(Xte)}")

    sx, sy = StandardScaler(), StandardScaler()
    Xtr_s = sx.fit_transform(Xtr)
    Xte_s = sx.transform(Xte)
    ytr_s = sy.fit_transform(ytr)

    preds, tiempos = {}, {}
    preds["Persistencia"] = Pte
    tiempos["Persistencia"] = 0.0

    # --- XGBoost ---
    print("\nEntrenando XGBoost...")
    t0 = time.time()
    m_xgb = MultiOutputRegressor(
        xgb.XGBRegressor(
            n_estimators=80,
            max_depth=5,
            learning_rate=0.05,
            tree_method="hist",
            random_state=SEED,
            n_jobs=-1,
        )
    )
    m_xgb.fit(Xtr_s, ytr)
    preds["XGBoost"] = m_xgb.predict(Xte_s)
    tiempos["XGBoost"] = time.time() - t0

    # --- LSTM ---
    if not a.skip_lstm:
        try:
            import tensorflow as tf
            from tensorflow.keras.layers import LSTM, Dense, Input
            from tensorflow.keras.models import Sequential
        except ImportError:
            sys.exit(
                "Falta tensorflow: pip install tensorflow\n"
                "(o cambia SKIP_LSTM = True en la configuracion superior para comparar solo XGBoost)"
            )
        tf.random.set_seed(SEED)
        print("Entrenando LSTM...")
        t0 = time.time()
        Xtr_l = Xtr_s.reshape((Xtr_s.shape[0], 1, Xtr_s.shape[1]))
        Xte_l = Xte_s.reshape((Xte_s.shape[0], 1, Xte_s.shape[1]))
        m_lstm = Sequential(
            [
                Input(shape=(1, Xtr_s.shape[1])),
                LSTM(32, activation="tanh"),
                Dense(16, activation="relu"),
                Dense(ytr.shape[1]),
            ]
        )
        m_lstm.compile(optimizer="adam", loss="mse")
        m_lstm.fit(Xtr_l, ytr_s, epochs=a.epochs, batch_size=a.batch, verbose=0)
        preds["LSTM"] = sy.inverse_transform(m_lstm.predict(Xte_l, verbose=0))
        tiempos["LSTM"] = time.time() - t0

    # --- Tabla ---
    filas = []
    for nombre, p in preds.items():
        m = metricas(yte, p)
        m["Modelo"] = nombre
        m["Tiempo entrenamiento (s)"] = round(tiempos[nombre], 1)
        filas.append(m)
    tabla = pd.DataFrame(filas)
    tabla = tabla[["Modelo"] + [c for c in tabla.columns if c != "Modelo"]]
    tabla.to_csv(ruta_out / "resultados_comparacion.csv", index=False)

    vista = tabla.copy()
    for c in vista.columns:
        if c.startswith("R2"):
            vista[c] = (vista[c] * 100).map("{:.2f}%".format)
        elif c.startswith(("RMSE", "MAE")):
            vista[c] = vista[c].map("{:.4f}".format)
    print("\n" + "=" * 100)
    print("TABLA COMPARATIVA (conjunto de prueba, ultimo 20% del tiempo)")
    print("=" * 100)
    print(vista.to_string(index=False))

    rmse_cols = [c for c in tabla.columns if c.startswith("RMSE")]
    glob = tabla.set_index("Modelo")[rmse_cols].mean(axis=1)
    mejor = glob.drop("Persistencia").idxmin()
    print(f"\nRMSE medio: {glob.round(4).to_dict()}")
    print(f"Mejor modelo entre XGBoost/LSTM: {mejor}")
    if glob.drop("Persistencia").min() >= glob["Persistencia"]:
        print(
            "OJO: ningun modelo supera a la persistencia (repetir el ultimo valor). "
            "El R2 alto viene de que el cloro cambia muy poco entre muestras."
        )

    # --- Grafica ---
    sns.set_theme(style="whitegrid", palette="muted")
    n = min(a.muestras, len(yte))
    fig, axes = plt.subplots(len(SALIDAS), 1, figsize=(12, 3.5 * len(SALIDAS)), dpi=120)
    for i, c in enumerate(SALIDAS):
        ax = axes[i]
        ax.plot(yte[:n, i], color="#0F172A", lw=2, label="Señal Filtrada Real")
        ax.plot(preds["XGBoost"][:n, i], color="#0284C7", ls="--", label="XGBoost")
        if "LSTM" in preds:
            ax.plot(preds["LSTM"][:n, i], color="#059669", ls="-.", label="LSTM")
        ax.set_title(f"Predicción con Datos Filtrados: {c}", fontsize=11, fontweight="bold")
        ax.set_ylabel("ppm", fontsize=9)
        ax.legend(loc="upper right", frameon=True)
    plt.tight_layout()
    plt.savefig(ruta_out / "comparacion_predicciones.png", dpi=170)
    print(f"\nArchivos guardados en: {ruta_out}")

    if a.show:
        plt.show()


if __name__ == "__main__":
    main()