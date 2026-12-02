import argparse
import os
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

CSV_ENTRADA       = "resultados/datos_filtrados.csv"
CARPETA_SALIDA    = "resultados/mpc"
N_LAGS            = 8
TRAIN_FRAC        = 0.80
PASOS_SIMULACION  = 120

NP_PREDICCION     = 10
NC_CONTROL        = 3

PESO_Q            = np.array([100.0, 100.0])
PESO_R            = np.array([2.0, 1.5, 1.5])
PESO_SOFT_Y       = 10000.0

U_MIN             = np.array([0.0, 0.0, 0.0])
U_MAX             = np.array([5.0, 5.0, 5.0])
DU_MAX            = np.array([0.35, 0.35, 0.35])
Y_MIN             = np.array([0.60, 0.60])
Y_MAX             = np.array([2.50, 2.50])

CEM_MUESTRAS      = 240
CEM_ELITE         = 30
CEM_ITERACIONES   = 6

MOSTRAR_GRAFICOS  = True

PERTURBACIONES = ["Q_Ingreso_Ls", "Turbidez_NTU", "pH_Bocatoma", "pH_Decantada"]
CONTROL        = ["PreCl_ppm", "PreCl_N20_ppm", "PreCl_N20A_ppm"]
SALIDAS        = ["Cl_Residual_N20", "Cl_Residual_N20A"]
TODAS_VARS     = PERTURBACIONES + CONTROL + SALIDAS
SEED           = 42


def construir_dataset_lags(df, n_lags):
    partes = [df[SALIDAS]]
    for col in TODAS_VARS:
        for lag in range(1, n_lags + 1):
            partes.append(df[[col]].shift(lag).rename(columns={col: f"{col}_lag{lag}"}))
    todo = pd.concat(partes, axis=1).dropna()
    y = todo[SALIDAS].values
    X = todo.drop(columns=SALIDAS).values
    return X, y, todo.index


def construir_batch_features(hist_batch, n_lags):
    M = hist_batch.shape[0]
    return np.transpose(hist_batch, (0, 2, 1)).reshape(M, -1)


class ControladorMPC_XGBoost:

    def __init__(
        self,
        modelo_xgb,
        scaler_x,
        n_lags,
        np_hor,
        nc_hor,
        Q,
        R,
        u_min,
        u_max,
        du_max,
        y_min,
        y_max,
        peso_soft=10000.0,
        n_muestras=240,
        n_elite=30,
        n_iters=6,
        seed=42,
    ):
        self.modelo = modelo_xgb
        self.sx = scaler_x
        self.n_lags = n_lags
        self.Np = np_hor
        self.Nc = nc_hor
        self.Q = Q
        self.R = R
        self.u_min = u_min
        self.u_max = u_max
        self.du_max = du_max
        self.y_min = y_min
        self.y_max = y_max
        self.peso_soft = peso_soft
        self.M = n_muestras
        self.n_elite = n_elite
        self.n_iters = n_iters
        self.rng = np.random.default_rng(seed)

    def evaluar_trayectorias(self, hist_inicial, d_actual, u_anterior, setpoints_np, U_cand):
        M = U_cand.shape[0]
        hist = np.repeat(hist_inicial[np.newaxis, :, :], M, axis=0)
        costo_y = np.zeros(M, dtype=np.float64)
        costo_soft = np.zeros(M, dtype=np.float64)

        costo_du = np.zeros(M, dtype=np.float64)
        u_prev = np.repeat(u_anterior[np.newaxis, :], M, axis=0)
        for j in range(self.Nc):
            du = U_cand[:, j, :] - u_prev
            costo_du += np.sum((du ** 2) * self.R, axis=1)
            u_prev = U_cand[:, j, :]

        d_rep = np.repeat(d_actual[np.newaxis, :], M, axis=0)
        for j in range(self.Np):
            u_step = U_cand[:, min(j, self.Nc - 1), :]

            X_batch = construir_batch_features(hist, self.n_lags)
            X_scaled = self.sx.transform(X_batch)
            y_pred = self.modelo.predict(X_scaled)

            err = y_pred - setpoints_np[j]
            costo_y += np.sum((err ** 2) * self.Q, axis=1)

            viol_low = np.maximum(0.0, self.y_min - y_pred)
            viol_high = np.maximum(0.0, y_pred - self.y_max)
            costo_soft += self.peso_soft * np.sum(viol_low ** 2 + viol_high ** 2, axis=1)

            nuevo_registro = np.concatenate([d_rep, u_step, y_pred], axis=1)
            hist = np.concatenate([nuevo_registro[:, np.newaxis, :], hist[:, :-1, :]], axis=1)

        return costo_y + costo_du + costo_soft

    def calcular_accion(self, hist_inicial, d_actual, u_anterior, setpoints_np):
        media = np.tile(u_anterior, (self.Nc, 1))
        std = np.tile(self.du_max * 0.8, (self.Nc, 1))

        mejor_U = media.copy()
        mejor_J = np.inf

        for _ in range(self.n_iters):
            ruido = self.rng.normal(0.0, 1.0, size=(self.M, self.Nc, 3))
            U_cand = media[np.newaxis, :, :] + std[np.newaxis, :, :] * ruido
            U_cand[0] = media

            u_prev = np.repeat(u_anterior[np.newaxis, :], self.M, axis=0)
            for j in range(self.Nc):
                u_j = np.clip(U_cand[:, j, :], u_prev - self.du_max, u_prev + self.du_max)
                u_j = np.clip(u_j, self.u_min, self.u_max)
                U_cand[:, j, :] = u_j
                u_prev = u_j

            costos = self.evaluar_trayectorias(hist_inicial, d_actual, u_anterior, setpoints_np, U_cand)

            idx_orden = np.argsort(costos)
            if costos[idx_orden[0]] < mejor_J:
                mejor_J = float(costos[idx_orden[0]])
                mejor_U = U_cand[idx_orden[0]].copy()

            elites = U_cand[idx_orden[: self.n_elite]]
            media = 0.7 * elites.mean(axis=0) + 0.3 * media
            std = np.maximum(elites.std(axis=0), 1e-3)

        return mejor_U[0], mejor_J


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


def imprimir_formulacion(sp_inicial, sp_escalon):
    print("=" * 95)
    print("FORMULACIÓN MATEMÁTICA DEL CONTROLADOR MPC - PTAP MIGUEL DE LA CUBA IBARRA")
    print("=" * 95)
    print(f"1. Horizonte de Predicción (Np) : {NP_PREDICCION} pasos")
    print(f"2. Horizonte de Control    (Nc) : {NC_CONTROL} pasos")
    print(f"3. Pesos Función de Costo  (Q)  : diag({PESO_Q[0]:.1f}, {PESO_Q[1]:.1f})  [Error de seguimiento]")
    print(f"4. Pesos Esfuerzo Control  (R)  : diag({PESO_R[0]:.1f}, {PESO_R[1]:.1f}, {PESO_R[2]:.1f})  [Suavizado bombas]")
    print(f"5. Restricciones Amplitud  (u)  : [{U_MIN[0]:.2f}, {U_MAX[0]:.2f}] ppm en las 3 líneas de dosificación")
    print(f"6. Restricciones Tasa     (du)  : +/- {DU_MAX[0]:.2f} ppm/paso")
    print(f"7. Banda Salida Calidad    (y)  : [{Y_MIN[0]:.2f}, {Y_MAX[0]:.2f}] ppm de Cloro Residual")
    print(f"8. Trayectoria Referencia  (r)  : {sp_inicial:.2f} ppm (pasos 0..59) -> {sp_escalon:.2f} ppm (pasos 60..{PASOS_SIMULACION-1})")
    print("=" * 95 + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=CSV_ENTRADA)
    ap.add_argument("--out", default=CARPETA_SALIDA)
    ap.add_argument("--pasos", type=int, default=PASOS_SIMULACION)
    ap.add_argument("--show", action="store_true", default=MOSTRAR_GRAFICOS)
    ap.add_argument("--no-show", action="store_false", dest="show")
    a = ap.parse_args()

    ruta_csv, ruta_out = resolver_rutas(a.csv, a.out)
    if not ruta_csv.exists():
        print(f"[ERROR] No se encontró el archivo: {ruta_csv}")
        print("Ejecuta primero '1_depurado_spearman.py' para generar 'resultados/datos_filtrados.csv'.")
        sys.exit(1)

    os.makedirs(ruta_out, exist_ok=True)
    sns.set_theme(style="whitegrid")

    df = pd.read_csv(ruta_csv)
    if "timestamp" in df.columns:
        df = df.sort_values("timestamp").set_index("timestamp")
    df = df[TODAS_VARS].dropna()

    X, y, idx_tiempo = construir_dataset_lags(df, N_LAGS)
    n_tr = int(len(X) * TRAIN_FRAC)

    Xtr, Xte = X[:n_tr], X[n_tr:]
    ytr, yte = y[:n_tr], y[n_tr:]
    df_test = df.iloc[N_LAGS + n_tr :].copy()

    sx = StandardScaler()
    Xtr_s = sx.fit_transform(Xtr)

    print("Entrenando modelo predictivo interno XGBoost (80% datos)...")
    t0 = time.time()
    modelo_mpc = MultiOutputRegressor(
        xgb.XGBRegressor(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            tree_method="hist",
            random_state=SEED,
            n_jobs=-1,
        )
    )
    modelo_mpc.fit(Xtr_s, ytr)
    print(f"Modelo interno XGBoost listo en {time.time() - t0:.2f} s.")

    print("Inicializando simulador de proceso PTAP...")
    planta_virtual = ExtraTreesRegressor(
        n_estimators=120, max_depth=14, random_state=SEED + 10, n_jobs=-1
    )
    planta_virtual.fit(Xtr_s, ytr)

    n_sim = min(a.pasos, len(df_test) - N_LAGS - NP_PREDICCION)
    mediana_cl = float(np.median(df_test[SALIDAS].iloc[:n_sim].values))
    sp_base = round(np.clip(mediana_cl, 0.90, 1.80), 2)
    sp_escalon = round(min(sp_base + 0.15, Y_MAX[0] - 0.10), 2)

    imprimir_formulacion(sp_base, sp_escalon)

    mitad = n_sim // 2
    setpoints = np.zeros((n_sim + NP_PREDICCION, 2))
    setpoints[:mitad, :] = sp_base
    setpoints[mitad:, :] = sp_escalon

    mpc = ControladorMPC_XGBoost(
        modelo_xgb=modelo_mpc,
        scaler_x=sx,
        n_lags=N_LAGS,
        np_hor=NP_PREDICCION,
        nc_hor=NC_CONTROL,
        Q=PESO_Q,
        R=PESO_R,
        u_min=U_MIN,
        u_max=U_MAX,
        du_max=DU_MAX,
        y_min=Y_MIN,
        y_max=Y_MAX,
        peso_soft=PESO_SOFT_Y,
        n_muestras=CEM_MUESTRAS,
        n_elite=CEM_ELITE,
        n_iters=CEM_ITERACIONES,
        seed=SEED,
    )

    datos_sim = df_test.values
    hist_actual = datos_sim[:N_LAGS][::-1].copy()
    u_anterior = hist_actual[0, 4:7].copy()

    hist_y_mpc = np.zeros((n_sim, 2))
    hist_u_mpc = np.zeros((n_sim, 3))
    hist_costos = np.zeros(n_sim)
    hist_tiempos_step = np.zeros(n_sim)

    y_manual = datos_sim[N_LAGS : N_LAGS + n_sim, 7:9]
    u_manual = datos_sim[N_LAGS : N_LAGS + n_sim, 4:7]

    print(f"Ejecutando simulación MPC en lazo cerrado ({n_sim} pasos)...")
    t_sim_ini = time.time()
    for k in range(n_sim):
        t_step = time.time()
        d_actual = datos_sim[N_LAGS + k, 0:4]
        sp_ventana = setpoints[k + 1 : k + 1 + NP_PREDICCION]

        u_opt, costo_k = mpc.calcular_accion(hist_actual, d_actual, u_anterior, sp_ventana)

        x_planta = construir_batch_features(hist_actual[np.newaxis, :, :], N_LAGS)
        y_siguiente = planta_virtual.predict(sx.transform(x_planta))[0]

        hist_u_mpc[k] = u_opt
        hist_y_mpc[k] = y_siguiente
        hist_costos[k] = costo_k
        hist_tiempos_step[k] = (time.time() - t_step) * 1000.0

        nuevo_reg = np.concatenate([d_actual, u_opt, y_siguiente])
        hist_actual = np.vstack([nuevo_reg, hist_actual[:-1]])
        u_anterior = u_opt.copy()

        if (k + 1) % 25 == 0 or (k + 1) == n_sim:
            print(
                f"  Paso {k+1:3d}/{n_sim} | Cl_N20={y_siguiente[0]:.3f} ppm | "
                f"Cl_N20A={y_siguiente[1]:.3f} ppm | Dosis_N20={u_opt[1]:.2f} ppm | "
                f"J={costo_k:.2f} ({hist_tiempos_step[k]:.1f} ms)"
            )

    print(f"Simulación MPC completada en {time.time() - t_sim_ini:.2f} s.\n")

    sp_eval = setpoints[:n_sim]
    rmse_n20 = float(np.sqrt(mean_squared_error(sp_eval[:, 0], hist_y_mpc[:, 0])))
    rmse_n20a = float(np.sqrt(mean_squared_error(sp_eval[:, 1], hist_y_mpc[:, 1])))
    mae_n20 = float(mean_absolute_error(sp_eval[:, 0], hist_y_mpc[:, 0]))
    mae_n20a = float(mean_absolute_error(sp_eval[:, 1], hist_y_mpc[:, 1]))

    dosis_media_manual = float(u_manual.mean())
    dosis_media_mpc = float(hist_u_mpc.mean())
    variacion_dosis = ((dosis_media_mpc - dosis_media_manual) / max(dosis_media_manual, 1e-6)) * 100.0

    resumen = pd.DataFrame(
        [
            {"Parámetro / Métrica": "Horizonte de Predicción (Np)", "Valor": f"{NP_PREDICCION} pasos"},
            {"Parámetro / Métrica": "Horizonte de Control (Nc)", "Valor": f"{NC_CONTROL} pasos"},
            {"Parámetro / Métrica": "Pesos Seguimiento Q (N20, N20A)", "Valor": f"[{PESO_Q[0]}, {PESO_Q[1]}]"},
            {"Parámetro / Métrica": "Pesos Esfuerzo R (PreCl, N20, N20A)", "Valor": f"[{PESO_R[0]}, {PESO_R[1]}, {PESO_R[2]}]"},
            {"Parámetro / Métrica": "Restricción Amplitud u [min, max]", "Valor": f"[{U_MIN[0]}, {U_MAX[0]}] ppm"},
            {"Parámetro / Métrica": "Restricción Tasa Cambio |du|_max", "Valor": f"{DU_MAX[0]} ppm/paso"},
            {"Parámetro / Métrica": "Banda Calidad Salida y [min, max]", "Valor": f"[{Y_MIN[0]}, {Y_MAX[0]}] ppm"},
            {"Parámetro / Métrica": "RMSE Seguimiento Cl_Residual_N20", "Valor": f"{rmse_n20:.4f} ppm"},
            {"Parámetro / Métrica": "RMSE Seguimiento Cl_Residual_N20A", "Valor": f"{rmse_n20a:.4f} ppm"},
            {"Parámetro / Métrica": "MAE Seguimiento Cl_Residual_N20", "Valor": f"{mae_n20:.4f} ppm"},
            {"Parámetro / Métrica": "MAE Seguimiento Cl_Residual_N20A", "Valor": f"{mae_n20a:.4f} ppm"},
            {"Parámetro / Métrica": "Dosis Promedio Histórica vs. MPC", "Valor": f"{dosis_media_manual:.3f} vs {dosis_media_mpc:.3f} ppm ({variacion_dosis:+.1f}%)"},
            {"Parámetro / Métrica": "Tiempo medio de cómputo por paso", "Valor": f"{hist_tiempos_step.mean():.1f} ms"},
        ]
    )
    resumen.to_csv(ruta_out / "parametros_y_metricas_mpc.csv", index=False)

    print("=" * 80)
    print("RESUMEN DE PARÁMETROS Y MÉTRICAS DEL CONTROLADOR MPC")
    print("=" * 80)
    print(resumen.to_string(index=False))

    df_res = pd.DataFrame(
        {
            "paso": np.arange(n_sim),
            "Setpoint_ppm": sp_eval[:, 0],
            "Cl_N20_MPC": hist_y_mpc[:, 0],
            "Cl_N20A_MPC": hist_y_mpc[:, 1],
            "Cl_N20_Manual": y_manual[:, 0],
            "Cl_N20A_Manual": y_manual[:, 1],
            "PreCl_MPC": hist_u_mpc[:, 0],
            "PreCl_N20_MPC": hist_u_mpc[:, 1],
            "PreCl_N20A_MPC": hist_u_mpc[:, 2],
            "Costo_J": hist_costos,
        }
    )
    df_res.to_csv(ruta_out / "simulacion_lazo_cerrado_mpc.csv", index=False)

    t_eje = np.arange(n_sim)
    fig1, axes1 = plt.subplots(2, 1, figsize=(12.5, 7), dpi=130, sharex=True)
    nombres_y = ["Cl_Residual_N20", "Cl_Residual_N20A"]
    for i in range(2):
        ax = axes1[i]
        ax.plot(t_eje, sp_eval[:, i], color="#DC2626", ls="--", lw=2.0, label="Setpoint Referencia r(k)")
        ax.plot(t_eje, hist_y_mpc[:, i], color="#0284C7", lw=2.2, label="Respuesta MPC + XGBoost")
        ax.plot(t_eje, y_manual[:, i], color="#64748B", ls=":", lw=1.4, alpha=0.85, label="Operación Histórica (sin MPC)")
        ax.axhline(Y_MIN[i], color="#B45309", ls="-.", lw=1.0, alpha=0.7, label="Límites Operativos [0.60, 2.50]")
        ax.axhline(Y_MAX[i], color="#B45309", ls="-.", lw=1.0, alpha=0.7)
        rmse_i = rmse_n20 if i == 0 else rmse_n20a
        ax.set_title(f"Control en Lazo Cerrado: {nombres_y[i]} (RMSE = {rmse_i:.4f} ppm)", fontweight="bold")
        ax.set_ylabel("Cloro Residual (ppm)")
        ax.legend(loc="upper left", ncol=2, fontsize=8.5, frameon=True)
    axes1[-1].set_xlabel("Pasos de control (k)")
    plt.tight_layout()
    fig1.savefig(ruta_out / "1_mpc_seguimiento_setpoint.png", dpi=180)

    fig2, axes2 = plt.subplots(3, 1, figsize=(12.5, 8), dpi=130, sharex=True)
    nombres_u = ["PreCl_ppm (Cabecera)", "PreCl_N20_ppm (Línea N20)", "PreCl_N20A_ppm (Línea N20A)"]
    colores_u = ["#0F766E", "#2563EB", "#7C3AED"]
    for j in range(3):
        ax = axes2[j]
        ax.step(t_eje, hist_u_mpc[:, j], where="post", color=colores_u[j], lw=2.0, label="Dosis Óptima MPC u(k)")
        ax.plot(t_eje, u_manual[:, j], color="#94A3B8", ls="--", lw=1.3, label="Dosis Manual Histórica")
        ax.axhline(U_MAX[j], color="#DC2626", ls=":", lw=1.0, label="Límite Máximo (5.0 ppm)")
        ax.set_title(f"Variable Manipulada: {nombres_u[j]}", fontweight="bold")
        ax.set_ylabel("Dosis (ppm)")
        ax.set_ylim(-0.2, U_MAX[j] + 0.4)
        ax.legend(loc="upper right", ncol=3, fontsize=8.5)
    axes2[-1].set_xlabel("Pasos de control (k)")
    plt.tight_layout()
    fig2.savefig(ruta_out / "2_mpc_acciones_control_dosis.png", dpi=180)

    fig3, axes3 = plt.subplots(2, 1, figsize=(12.5, 6.2), dpi=130, sharex=True)
    axes3[0].plot(t_eje, hist_costos, color="#B91C1C", lw=1.8)
    axes3[0].axvline(mitad, color="#0F172A", ls="--", lw=1.1, label="Cambio de Setpoint (+0.15 ppm)")
    axes3[0].set_title("Evolución de la Función de Costo Óptima J(k)", fontweight="bold")
    axes3[0].set_ylabel("Costo J(k)")
    axes3[0].legend()

    err_n20 = sp_eval[:, 0] - hist_y_mpc[:, 0]
    err_n20a = sp_eval[:, 1] - hist_y_mpc[:, 1]
    axes3[1].plot(t_eje, err_n20, color="#0284C7", lw=1.6, label="Error N20: r(k) - y(k)")
    axes3[1].plot(t_eje, err_n20a, color="#059669", lw=1.6, label="Error N20A: r(k) - y(k)")
    axes3[1].axhline(0.0, color="#0F172A", ls="--", lw=1.1)
    axes3[1].set_title("Error de Seguimiento en Lazo Cerrado", fontweight="bold")
    axes3[1].set_ylabel("Error (ppm)")
    axes3[1].set_xlabel("Pasos de control (k)")
    axes3[1].legend()

    plt.tight_layout()
    fig3.savefig(ruta_out / "3_mpc_funcion_costo_y_error.png", dpi=180)

    print(f"\nArchivos y gráficas del MPC guardados en: {ruta_out}")
    if a.show:
        plt.show()


if __name__ == "__main__":
    main()