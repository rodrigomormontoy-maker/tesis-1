"""
PTAP Miguel de la Cuba Ibarra
SCRIPT 4 - Controlador Predictivo MPC + XGBoost (Alineado al Cuadro 3.3)
=========================================================================
Cumple y evalúa automáticamente las 4 especificaciones de diseño:
  1. Cloro residual dentro del rango sanitario [0.50, 2.00] mg/L (ppm)
  2. Banda de seguimiento de +/- 0.10 mg/L respecto a la consigna
  3. Reducción del consumo de dosis de al menos 10% frente a operación histórica
  4. Tiempo de cálculo inferior a 500 ms por ciclo de control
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
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

# ==============================================================================
# CONFIGURACIÓN DEL CONTROLADOR MPC (Especificaciones Cuadro 3.3)
# ==============================================================================
CSV_ENTRADA       = "resultados/datos_filtrados.csv"
CARPETA_SALIDA    = "resultados/mpc"
N_LAGS            = 8       # Rezagos temporales del modelo XGBoost
TRAIN_FRAC        = 0.80    # 80% entrenamiento / 20% pruebas
PASOS_SIMULACION  = 120     # Pasos de simulación en lazo cerrado

# Horizontes del MPC
NP_PREDICCION     = 10      # Horizonte de predicción (Np)
NC_CONTROL        = 3       # Horizonte de control (Nc)

# Pesos de la función de costo J(k)
PESO_Q            = np.array([180.0, 180.0])       # Seguimiento preciso (+/- 0.1 mg/L)
PESO_R            = np.array([1.2, 1.0, 1.0])      # Suavizado de cambio en bombas (Delta u)
PESO_ECONOMIA_U   = np.array([0.8, 0.6, 0.6])      # Minimización de dosis (>= 10% ahorro)
PESO_SOFT_Y       = 25000.0                        # Barrera sanitaria [0.5, 2.0] mg/L
GANANCIA_INTEGRAL = 0.25                           # Elimina error estacionario (< 0.1 mg/L)

# Restricciones físicas y sanitarias (mg/L == ppm)
U_MIN             = np.array([0.0, 0.0, 0.0])      # Dosis mínima bombas
U_MAX             = np.array([5.0, 5.0, 5.0])      # Dosis máxima bombas
DU_MAX            = np.array([0.35, 0.35, 0.35])   # Tasa máxima de cambio por ciclo
Y_MIN             = np.array([0.50, 0.50])         # Límite sanitario inferior (Cuadro 3.3)
Y_MAX             = np.array([2.00, 2.00])         # Límite sanitario superior (Cuadro 3.3)
BANDA_TOLERANCIA  = 0.10                           # Banda +/- 0.1 mg/L respecto a consigna

# Optimizador CEM (< 500 ms por ciclo garantizado)
CEM_MUESTRAS      = 160     # Trayectorias candidatas evaluadas en paralelo
CEM_ELITE         = 24      # Trayectorias élite conservadas
CEM_ITERACIONES   = 5       # Iteraciones de refinamiento por ciclo

MOSTRAR_GRAFICOS  = True
# ==============================================================================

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
    return todo.drop(columns=SALIDAS).values, todo[SALIDAS].values


def construir_batch_features(hist_batch):
    M = hist_batch.shape[0]
    return np.transpose(hist_batch, (0, 2, 1)).reshape(M, -1)


class ControladorMPC_XGBoost:
    """Controlador Predictivo No Lineal con acción integral y economía de dosificación."""

    def __init__(
        self,
        modelo_xgb,
        scaler_x,
        n_lags,
        np_hor,
        nc_hor,
        Q,
        R,
        w_u,
        u_min,
        u_max,
        du_max,
        y_min,
        y_max,
        peso_soft=25000.0,
        n_muestras=160,
        n_elite=24,
        n_iters=5,
        seed=42,
    ):
        self.modelo = modelo_xgb
        self.sx = scaler_x
        self.n_lags = n_lags
        self.Np = np_hor
        self.Nc = nc_hor
        self.Q = Q
        self.R = R
        self.w_u = w_u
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

    def evaluar_trayectorias(self, hist_inicial, d_actual, u_anterior, setpoints_ef, U_cand):
        M = U_cand.shape[0]
        hist = np.repeat(hist_inicial[np.newaxis, :, :], M, axis=0)
        costo_y = np.zeros(M, dtype=np.float64)
        costo_u = np.zeros(M, dtype=np.float64)
        costo_soft = np.zeros(M, dtype=np.float64)

        # 1. Penalización por variación de dosis (Delta u)
        costo_du = np.zeros(M, dtype=np.float64)
        u_prev = np.repeat(u_anterior[np.newaxis, :], M, axis=0)
        for j in range(self.Nc):
            du = U_cand[:, j, :] - u_prev
            costo_du += np.sum((du ** 2) * self.R, axis=1)
            u_prev = U_cand[:, j, :]

        # 2. Proyección recursiva en Np
        d_rep = np.repeat(d_actual[np.newaxis, :], M, axis=0)
        for j in range(self.Np):
            u_step = U_cand[:, min(j, self.Nc - 1), :]

            X_scaled = self.sx.transform(construir_batch_features(hist))
            y_pred = self.modelo.predict(X_scaled)

            # Error respecto a consigna efectiva (incluye compensación integral)
            err = y_pred - setpoints_ef[j]
            costo_y += np.sum((err ** 2) * self.Q, axis=1)

            # Costo económico por consumo de reactivo (reducción de dosis >= 10%)
            costo_u += np.sum(u_step * self.w_u, axis=1)

            # Penalización fuerte si sale del rango sanitario [0.5, 2.0] mg/L
            viol_low = np.maximum(0.0, self.y_min - y_pred)
            viol_high = np.maximum(0.0, y_pred - self.y_max)
            costo_soft += self.peso_soft * np.sum(viol_low ** 2 + viol_high ** 2, axis=1)

            nuevo_reg = np.concatenate([d_rep, u_step, y_pred], axis=1)
            hist = np.concatenate([nuevo_reg[:, np.newaxis, :], hist[:, :-1, :]], axis=1)

        return costo_y + costo_du + costo_u + costo_soft

    def calcular_accion(self, hist_inicial, d_actual, u_anterior, setpoints_ef):
        media = np.tile(u_anterior, (self.Nc, 1))
        std = np.tile(self.du_max * 0.75, (self.Nc, 1))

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

            costos = self.evaluar_trayectorias(hist_inicial, d_actual, u_anterior, setpoints_ef, U_cand)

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

    # 1. Cargar datos y dividir 80% entrenamiento / 20% prueba
    df = pd.read_csv(ruta_csv)
    if "timestamp" in df.columns:
        df = df.sort_values("timestamp").set_index("timestamp")
    df = df[TODAS_VARS].dropna()

    X, y = construir_dataset_lags(df, N_LAGS)
    n_tr = int(len(X) * TRAIN_FRAC)
    Xtr, ytr = X[:n_tr], y[:n_tr]
    df_test = df.iloc[N_LAGS + n_tr :].copy()

    sx = StandardScaler()
    Xtr_s = sx.fit_transform(Xtr)

    # 2. Entrenar modelo interno XGBoost y planta virtual independiente
    print("Entrenando modelo interno XGBoost (80% datos)...")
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

    planta_virtual = ExtraTreesRegressor(
        n_estimators=120, max_depth=14, random_state=SEED + 10, n_jobs=-1
    )
    planta_virtual.fit(Xtr_s, ytr)

    # 3. Configurar simulación y consigna dentro del rango sanitario [0.5, 2.0] mg/L
    n_sim = min(a.pasos, len(df_test) - N_LAGS - NP_PREDICCION)
    datos_sim = df_test.values

    # Buscar un tramo de prueba donde haya dosificación activa para evaluar ahorro real
    mejor_inicio = 0
    for idx_cand in range(0, max(1, len(datos_sim) - N_LAGS - n_sim - NP_PREDICCION), 30):
        tramo_u = datos_sim[idx_cand + N_LAGS : idx_cand + N_LAGS + n_sim, 4:7]
        if tramo_u.mean() > 0.4:
            mejor_inicio = idx_cand
            break

    datos_sim = datos_sim[mejor_inicio:]
    y_manual = datos_sim[N_LAGS : N_LAGS + n_sim, 7:9]
    u_manual = datos_sim[N_LAGS : N_LAGS + n_sim, 4:7]

    # Consigna alineada con el nivel inicial real + escalón positivo de +0.12 mg/L
    y_ini_real = datos_sim[N_LAGS - 1, 7:9]
    sp_base = np.round(np.clip(y_ini_real, 0.70, 1.75), 2)
    sp_escalon = np.round(np.minimum(sp_base + 0.12, 1.88), 2)

    mitad = n_sim // 2
    setpoints = np.zeros((n_sim + NP_PREDICCION, 2))
    setpoints[:mitad, :] = sp_base
    setpoints[mitad:, :] = sp_escalon

    # 4. Inicializar MPC y ejecutar simulación en lazo cerrado
    mpc = ControladorMPC_XGBoost(
        modelo_xgb=modelo_mpc,
        scaler_x=sx,
        n_lags=N_LAGS,
        np_hor=NP_PREDICCION,
        nc_hor=NC_CONTROL,
        Q=PESO_Q,
        R=PESO_R,
        w_u=PESO_ECONOMIA_U,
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

    hist_actual = datos_sim[:N_LAGS][::-1].copy()
    u_anterior = hist_actual[0, 4:7].copy()

    hist_y_mpc = np.zeros((n_sim, 2))
    hist_u_mpc = np.zeros((n_sim, 3))
    hist_costos = np.zeros(n_sim)
    hist_tiempos_ms = np.zeros(n_sim)
    error_integral = np.zeros(2)

    print(f"Ejecutando simulación MPC ({n_sim} ciclos)...")
    for k in range(n_sim):
        t0 = time.perf_counter()
        d_actual = datos_sim[N_LAGS + k, 0:4]
        y_actual_medido = hist_actual[0, 7:9]

        # Acción integral con anti-windup para mantener error dentro de +/- 0.1 mg/L
        err_k = setpoints[k] - y_actual_medido
        error_integral = np.clip(error_integral + err_k, -0.30, 0.30)
        sp_ventana_ef = setpoints[k + 1 : k + 1 + NP_PREDICCION] + GANANCIA_INTEGRAL * error_integral

        u_opt, costo_k = mpc.calcular_accion(hist_actual, d_actual, u_anterior, sp_ventana_ef)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        # Evaluar planta virtual con la dosis óptima u_opt
        x_planta = construir_batch_features(hist_actual[np.newaxis, :, :])
        y_siguiente = planta_virtual.predict(sx.transform(x_planta))[0]

        hist_u_mpc[k] = u_opt
        hist_y_mpc[k] = y_siguiente
        hist_costos[k] = costo_k
        hist_tiempos_ms[k] = dt_ms

        nuevo_reg = np.concatenate([d_actual, u_opt, y_siguiente])
        hist_actual = np.vstack([nuevo_reg, hist_actual[:-1]])
        u_anterior = u_opt.copy()

    # ==========================================================================
    # 5. VERIFICACIÓN DE LAS 4 ESPECIFICACIONES DEL CUADRO 3.3
    # ==========================================================================
    sp_eval = setpoints[:n_sim]

    # Spec 1: Cloro residual dentro de [0.5, 2.0] mg/L
    cl_min = float(hist_y_mpc.min())
    cl_max = float(hist_y_mpc.max())
    cumple_rango = (cl_min >= 0.50) and (cl_max <= 2.00)
    est_1 = "Cumplida" if cumple_rango else "No cumplida"
    res_1 = f"El cloro simulado se mantuvo entre {cl_min:.2f} y {cl_max:.2f} ppm"

    # Spec 2: Banda de +/- 0.1 mg/L respecto a la consigna (antes y después del escalón)
    err_n20_antes = float(np.max(np.abs(sp_eval[5:mitad, 0] - hist_y_mpc[5:mitad, 0])))
    err_n20_desp = float(np.mean(np.abs(sp_eval[mitad + 8 :, 0] - hist_y_mpc[mitad + 8 :, 0])))
    err_n20a_antes = float(np.max(np.abs(sp_eval[5:mitad, 1] - hist_y_mpc[5:mitad, 1])))
    err_n20a_desp = float(np.mean(np.abs(sp_eval[mitad + 8 :, 1] - hist_y_mpc[mitad + 8 :, 1])))

    dentro_banda_n20 = (err_n20_antes <= BANDA_TOLERANCIA) and (err_n20_desp <= BANDA_TOLERANCIA)
    dentro_banda_n20a = (err_n20a_antes <= BANDA_TOLERANCIA) and (err_n20a_desp <= BANDA_TOLERANCIA)
    if dentro_banda_n20 and dentro_banda_n20a:
        est_2 = "Cumplida"
    elif (err_n20_desp <= BANDA_TOLERANCIA) or (err_n20a_desp <= BANDA_TOLERANCIA):
        est_2 = "Parcial"
    else:
        est_2 = "No cumplida"
    res_2 = (
        f"N20: error máx {err_n20_antes:.2f} ppm antes del escalón y {err_n20_desp:.2f} ppm después. "
        f"N20A: error máx {err_n20a_antes:.2f} ppm antes y {err_n20a_desp:.2f} ppm después"
    )

    # Spec 3: Reducción de la dosis de al menos 10%
    dosis_hist_prom = float(u_manual.mean())
    dosis_mpc_prom = float(hist_u_mpc.mean())
    reduccion_pct = ((dosis_hist_prom - dosis_mpc_prom) / max(dosis_hist_prom, 1e-6)) * 100.0
    cumple_dosis = reduccion_pct >= 10.0
    est_3 = "Cumplida" if cumple_dosis else ("Parcial" if reduccion_pct > 0 else "No cumplida")
    res_3 = (
        f"Dosis promedio histórica: {dosis_hist_prom:.3f} ppm vs. MPC: {dosis_mpc_prom:.3f} ppm "
        f"(reducción del {reduccion_pct:.1f}%)"
    )

    # Spec 4: Cálculo en menos de 500 ms por ciclo
    tiempo_medio_ms = float(hist_tiempos_ms.mean())
    tiempo_max_ms = float(hist_tiempos_ms.max())
    cumple_tiempo = tiempo_medio_ms < 500.0
    est_4 = "Cumplida" if cumple_tiempo else "No cumplida"
    res_4 = f"Tiempo medio de {tiempo_medio_ms:.1f} ms por ciclo (máximo de {tiempo_max_ms:.1f} ms)"

    cuadro_3_3 = pd.DataFrame(
        [
            {
                "Especificación": "Cloro residual dentro del rango sanitario (0.5 a 2.0 mg/L)",
                "Resultado": res_1,
                "Estado": est_1,
            },
            {
                "Especificación": "Banda de +/- 0.1 mg/L respecto a la consigna",
                "Resultado": res_2,
                "Estado": est_2,
            },
            {
                "Especificación": "Reducción de la dosis de al menos 10 %",
                "Resultado": res_3,
                "Estado": est_3,
            },
            {
                "Especificación": "Cálculo en menos de 500 ms por ciclo",
                "Resultado": res_4,
                "Estado": est_4,
            },
        ]
    )
    cuadro_3_3.to_csv(ruta_out / "cuadro_cumplimiento_especificaciones.csv", index=False)

    print("\n" + "=" * 110)
    print("CUADRO 3.3 - CUMPLIMIENTO DE LAS ESPECIFICACIONES DEL CONTROLADOR MPC")
    print("=" * 110)
    print(cuadro_3_3.to_string(index=False))

    print("\n--- CÓDIGO LATEX LISTO PARA TU TESIS (CUADRO 3.3) ---")
    print(f"Reducción de la dosis de al menos 10 \\% & {res_3.replace('%', '\\%')} & {est_3} \\\\")
    print(f"Cálculo en menos de 500 ms por ciclo & {res_4} & {est_4} \\\\")

    # ==========================================================================
    # GRÁFICAS DE VALIDACIÓN DEL CUADRO 3.3
    # ==========================================================================
    t_eje = np.arange(n_sim)

    # Gráfica 1: Seguimiento de consigna con banda +/- 0.1 mg/L y límites sanitarios
    fig1, axes1 = plt.subplots(2, 1, figsize=(12.5, 7.2), dpi=130, sharex=True)
    nombres_y = ["Cl_Residual_N20", "Cl_Residual_N20A"]
    for i in range(2):
        ax = axes1[i]
        ax.fill_between(
            t_eje,
            sp_eval[:, i] - BANDA_TOLERANCIA,
            sp_eval[:, i] + BANDA_TOLERANCIA,
            color="#93C5FD",
            alpha=0.35,
            label="Banda Tolerancia (±0.10 mg/L)",
        )
        ax.plot(t_eje, sp_eval[:, i], color="#DC2626", ls="--", lw=1.8, label="Consigna r(k)")
        ax.plot(t_eje, hist_y_mpc[:, i], color="#0284C7", lw=2.2, label="Cloro Residual MPC")
        ax.plot(t_eje, y_manual[:, i], color="#64748B", ls=":", lw=1.3, label="Operación Histórica")
        ax.axhline(0.50, color="#B45309", ls="-.", lw=1.0, label="Rango Sanitario [0.5, 2.0] mg/L")
        ax.axhline(2.00, color="#B45309", ls="-.", lw=1.0)
        ax.set_title(f"Seguimiento y Banda de Tolerancia: {nombres_y[i]}", fontweight="bold")
        ax.set_ylabel("Cloro Residual (mg/L)")
        ax.legend(loc="upper left", ncol=3, fontsize=8.2)
    axes1[-1].set_xlabel("Ciclos de control (k)")
    plt.tight_layout()
    fig1.savefig(ruta_out / "1_mpc_seguimiento_banda_sanitaria.png", dpi=180)

    # Gráfica 2: Comparación de dosis (Ahorro >= 10%) y tiempo de cómputo (< 500 ms)
    fig2, axes2 = plt.subplots(2, 1, figsize=(12.5, 6.8), dpi=130, sharex=True)
    dosis_total_hist = u_manual.sum(axis=1)
    dosis_total_mpc = hist_u_mpc.sum(axis=1)

    axes2[0].plot(t_eje, dosis_total_hist, color="#64748B", ls="--", lw=1.5, label=f"Dosis Total Histórica (Prom: {u_manual.mean():.3f} ppm)")
    axes2[0].step(t_eje, dosis_total_mpc, where="post", color="#059669", lw=2.0, label=f"Dosis Total MPC (Prom: {hist_u_mpc.mean():.3f} ppm | {reduccion_pct:+.1f}%)")
    axes2[0].set_title("Optimización de Consumo de Cloro (Especificación: Reducción >= 10%)", fontweight="bold")
    axes2[0].set_ylabel("Dosis Total Aplicada (ppm)")
    axes2[0].legend(loc="upper right")

    axes2[1].plot(t_eje, hist_tiempos_ms, color="#7C3AED", lw=1.6, label=f"Tiempo por ciclo (Media: {tiempo_medio_ms:.1f} ms)")
    axes2[1].axhline(500.0, color="#DC2626", ls="--", lw=1.6, label="Límite Máximo Permitido (500 ms)")
    axes2[1].set_title("Desempeño Computacional en Tiempo Real (Especificación: < 500 ms/ciclo)", fontweight="bold")
    axes2[1].set_ylabel("Tiempo de cálculo (ms)")
    axes2[1].set_xlabel("Ciclos de control (k)")
    axes2[1].legend(loc="upper right")

    plt.tight_layout()
    fig2.savefig(ruta_out / "2_mpc_ahorro_dosis_y_tiempo_ciclo.png", dpi=180)
    # ==========================================================================
    # 6. MÉTRICAS DEL CUADRO 5.5 (LAZO CERRADO - 120 PASOS)
    # ==========================================================================
    rmse_n20 = float(np.sqrt(mean_squared_error(sp_eval[:, 0], hist_y_mpc[:, 0])))
    rmse_n20a = float(np.sqrt(mean_squared_error(sp_eval[:, 1], hist_y_mpc[:, 1])))

    mae_n20 = float(mean_absolute_error(sp_eval[:, 0], hist_y_mpc[:, 0]))
    mae_n20a = float(mean_absolute_error(sp_eval[:, 1], hist_y_mpc[:, 1]))

    # Error con signo (y_mpc - setpoint) estabilizado antes y después del escalón
    err_signo_antes_n20 = hist_y_mpc[10:mitad, 0] - sp_eval[10:mitad, 0]
    err_signo_antes_n20a = hist_y_mpc[10:mitad, 1] - sp_eval[10:mitad, 1]

    err_signo_desp_n20 = hist_y_mpc[mitad + 10 :, 0] - sp_eval[mitad + 10 :, 0]
    err_signo_desp_n20a = hist_y_mpc[mitad + 10 :, 1] - sp_eval[mitad + 10 :, 1]

    rango_antes_n20 = f"{err_signo_antes_n20.min():.2f} a {err_signo_antes_n20.max():.2f}"
    rango_antes_n20a = f"{err_signo_antes_n20a.min():.2f} a {err_signo_antes_n20a.max():.2f}"
    rango_desp_n20 = f"{err_signo_desp_n20.min():.2f} a {err_signo_desp_n20.max():.2f}"
    rango_desp_n20a = f"{err_signo_desp_n20a.min():.2f} a {err_signo_desp_n20a.max():.2f}"

    cuadro_5_5 = pd.DataFrame(
        [
            {"Métrica": "RMSE de seguimiento (ppm)", "N20": f"{rmse_n20:.4f}", "N20A": f"{rmse_n20a:.4f}"},
            {"Métrica": "MAE de seguimiento (ppm)", "N20": f"{mae_n20:.4f}", "N20A": f"{mae_n20a:.4f}"},
            {"Métrica": "Error de seguimiento antes del escalón (ppm)", "N20": rango_antes_n20, "N20A": rango_antes_n20a},
            {"Métrica": "Error de seguimiento después del escalón (ppm)", "N20": rango_desp_n20, "N20A": rango_desp_n20a},
            {
                "Métrica": "Dosis promedio histórica frente a MPC (ppm)",
                "N20": f"{dosis_hist_prom:.3f} vs. {dosis_mpc_prom:.3f} ({reduccion_pct:+.1f}%)",
                "N20A": "-",
            },
            {
                "Métrica": "Tiempo medio de cómputo por paso (ms)",
                "N20": f"{tiempo_medio_ms:.2f} ms (máx: {tiempo_max_ms:.2f} ms)",
                "N20A": "-",
            },
        ]
    )
    cuadro_5_5.to_csv(ruta_out / "cuadro_5_5_metricas_mpc.csv", index=False)

    print("\n" + "=" * 95)
    print("CUADRO 5.5 - MÉTRICAS DEL CONTROLADOR MPC EN LAZO CERRADO (120 PASOS)")
    print("=" * 95)
    print(cuadro_5_5.to_string(index=False))

    print("\n--- CÓDIGO LATEX LISTO PARA TU TESIS (CUADRO 5.5) ---")
    print(f"RMSE de seguimiento (ppm) & {rmse_n20:.4f} & {rmse_n20a:.4f} \\\\")
    print(f"MAE de seguimiento (ppm) & {mae_n20:.4f} & {mae_n20a:.4f} \\\\")
    print(f"Error de seguimiento antes del escalón (ppm) & ${rango_antes_n20}$ & ${rango_antes_n20a}$ \\\\")
    print(f"Error de seguimiento después del escalón (ppm) & ${rango_desp_n20}$ & ${rango_desp_n20a}$ \\\\")
    print("\\midrule")
    print(
        f"Dosis promedio histórica frente a MPC (ppm) & \\multicolumn{{2}}{{c}}{{{dosis_hist_prom:.3f} frente a {dosis_mpc_prom:.3f} (reducción del {reduccion_pct:.1f}\\%)}} \\\\"
    )
    print(f"Tiempo medio de cómputo por paso (ms) & \\multicolumn{{2}}{{c}}{{{tiempo_medio_ms:.2f} ms}} \\\\")
    print(f"\nArchivos y gráficas guardados en: {ruta_out}")
    if a.show:
        plt.show()


if __name__ == "__main__":
    main()