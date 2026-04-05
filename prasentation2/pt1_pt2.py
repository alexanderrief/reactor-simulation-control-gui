import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# --- Daten einlesen ---
def load_data(filename, time_col='time', data_col='xAs'):
    df = pd.read_csv(filename)
    return df[time_col].values, df[data_col].values

# --- PT1-Funktion mit K = 1 ---
def pt1_fixedK(t, y0, tau):
    return y0 + (1.0 - np.exp(-t / tau))

# --- Aperiodisches PT2 mit zwei reellen Zeitkonstanten (K = 1) ---
def pt2_aperiodic(t, y0, tau1, tau2):
    if np.isclose(tau1, tau2):
        tau = tau1
        return y0 + (1 - (1 + t / tau) * np.exp(-t / tau))  # Grenzfall
    else:
        return y0 + 1 - (tau1 * np.exp(-t / tau1) - tau2 * np.exp(-t / tau2)) / (tau1 - tau2)

# --- Fehlermaße ---
def mse(y_true, y_pred):
    return np.mean((y_true - y_pred)**2)

def rmse(y_true, y_pred):
    return np.sqrt(mse(y_true, y_pred))

# --- Hauptablauf ---
filename = 'Daten/sensor_ident.csv'
t, y_raw = load_data(filename)

# --- PT1 Fit ---
p1, _ = curve_fit(pt1_fixedK, t, y_raw, p0=[y_raw[0], 2.0], bounds=([-np.inf, 1.0], [np.inf, np.inf]))
y1 = pt1_fixedK(t, *p1)

# --- PT2 Fit (aperiodisch, K = 1) ---
y0_init, tau1_init = p1
tau2_init = tau1_init * 0.5 + 1.0  # sicherstellen, dass Startwert > 1
bounds = ([-np.inf, 1.0, 1.0], [np.inf, np.inf, np.inf])  # y0 frei, tau1 & tau2 ≥ 1

p2, _ = curve_fit(pt2_aperiodic, t, y_raw,
                  p0=[y0_init, tau1_init, tau2_init],
                  bounds=bounds,
                  maxfev=10000)
y2 = pt2_aperiodic(t, *p2)

# --- Plot ---
plt.figure(figsize=(8, 4))
plt.plot(t, y_raw, 'o', markersize=2, color='#062691', label='Messdatem')
plt.plot(t, y1, '--', lw=2, label=f'PT1')
plt.plot(t, y2, '-.', lw=2, label=f'PT2')
plt.xlabel('Zeit in s')
plt.ylabel('xAs in mol/m³')
plt.title('Sensormodellierung im Zeitbereich')
plt.grid(True, linestyle='--', alpha=0.4)
plt.xlim(-0.5, 30)  # <--- Hier Begrenzung auf 30 Sekunden
loc='lower right'
plt.legend(loc=loc, fontsize=10)
plt.tight_layout()
plt.show()


# --- Ausgabe ---
print("PT1-Fit (K = 1):")
print(f"  y0   = {p1[0]:.4f}")
print(f"  τ    = {p1[1]:.4f} s")
print(f"  MSE  = {mse(y_raw, y1):.2e}")
print(f"  RMSE = {rmse(y_raw, y1):.4f}")

print("\nPT2-Fit (aperiodisch, K = 1):")
print(f"  y0   = {p2[0]:.4f}")
print(f"  τ1   = {p2[1]:.4f} s")
print(f"  τ2   = {p2[2]:.4f} s")
print(f"  MSE  = {mse(y_raw, y2):.2e}")
print(f"  RMSE = {rmse(y_raw, y2):.4f}")
