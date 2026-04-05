import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# --- Daten einlesen ---
def load_data(filename, time_col='time', data_col='xAs'):
    df = pd.read_csv(filename)
    return df[time_col].values, df[data_col].values

# --- Aperiodisches PT2-Modell mit K = 1 ---
def pt2_model(t, y0, tau1, tau2):
    if np.isclose(tau1, tau2):
        tau = tau1
        return y0 + (1 - (1 + t / tau) * np.exp(-t / tau))
    else:
        return y0 + 1 - (tau1 * np.exp(-t / tau1) - tau2 * np.exp(-t / tau2)) / (tau1 - tau2)

# --- Hauptablauf ---
filename = 'Daten/sensor_ident.csv'
t, y_meas = load_data(filename)

# --- PT2-Fit ---
y0_init = y_meas[0]
tau1_init = 2.0
tau2_init = 4.0
bounds = ([-np.inf, 1.0, 1.0], [np.inf, np.inf, np.inf])  # tau ≥ 1

popt, _ = curve_fit(pt2_model, t, y_meas,
                    p0=[y0_init, tau1_init, tau2_init],
                    bounds=bounds,
                    maxfev=10000)
y0_fit, tau1_fit, tau2_fit = popt
y_model = pt2_model(t, *popt)

# --- Rauschmodellierung aus Residuen ---
residuals = y_meas - y_model
mu = np.mean(residuals)
sigma = np.std(residuals, ddof=0)

# --- Simuliertes Modell mit Rauschen ---
np.random.seed(0)
noise = np.random.normal(mu, sigma, size=len(t))
y_simulated = y_model + noise

# --- Plot ---
plt.figure(figsize=(8, 4))
plt.plot(t, y_meas, 'o', markersize=2, color='#062691', label='Messdaten')
plt.plot(t, y_simulated,  lw = 2,color='#ff7f0e', label='PT2 + simuliertes Rauschen')
plt.xlabel('Zeit in s')
plt.ylabel('xAs in mol/m³')  # ggf. anpassen
plt.title('PT2-Modellierung mit rekonstruiertem Rauschsignal')
plt.grid(True, linestyle='--', alpha=0.4)
plt.xlim(-0.5, 30)
plt.tight_layout()
plt.show()

# --- Ausgabe ---
print("PT2-Parameter:")
print(f"  y0   = {y0_fit:.4f}")
print(f"  τ1   = {tau1_fit:.4f} s")
print(f"  τ2   = {tau2_fit:.4f} s")

print("\nRauschstatistik (aus Residuen):")
print(f"  μ    = {mu:.4e}")
print(f"  σ    = {sigma:.4e}")
