import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# Daten einlesen
def load_data(filename, time_col='time', data_col='xAs'):
    df = pd.read_csv(filename)
    t = df[time_col].values
    y = df[data_col].values
    return t, y

# PT1-Modell
def pt1(t, y0, tau):
    return y0 + (1 - np.exp(-t / tau)) 

# PT2-Modell 
def pt2(t, y0, tau1, tau2, A1):
    A2 = -A1 * tau2 / tau1 
    return y0 + A1 * (1 - np.exp(-t / tau1)) + A2 * (1 - np.exp(-t / tau2))

# Fehlermaß
def calc_mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)

# Rauschmittelwert berechnen
def noise_mean(y_true, y_fit):
    return np.mean(y_true - y_fit)

# Rauschstandardabweichung berechnen
def noise_std(y_true, y_fit):
    return np.std(y_true - y_fit, ddof=1)

filename = 'Daten/sensor_ident.csv'
t, y = load_data(filename)


popt1, _ = curve_fit(pt1, t, y, p0=[y[0], 4.0], bounds=([-np.inf, 0.5], [np.inf, 10.0]))
y0_pt1, tau_pt1 = popt1
y1 = pt1(t, *popt1)
mse1 = calc_mse(y, y1)

popt2, _ = curve_fit(
    pt2, t, y,
    p0=[y[0], 2.0, 4.0, 1],
    bounds=([-np.inf, 1.0, 1.0, 0.0], [np.inf, 10.0, 10.0, 10])
)

y0_pt2, tau1, tau2, A1 = popt2
A2 = -A1 * tau2 / tau1
y2 = pt2(t, *popt2)
mse2 = calc_mse(y, y2)

mu_noise = noise_mean(y, y2)
sigma_noise = noise_std(y, y2)


print("PT1-Fit:")
print(f"  y0 = {y0_pt1:.4f}, tau = {tau_pt1:.4f} s")
print(f"  MSE = {mse1:.2e}\n")

print("PT2-Fit:")
print(f"  y0 = {y0_pt2:.4f}")
print(f"  tau_1 = {tau1:.4f} s, tau2 = {tau2:.4f} s")
print(f"  A1 = {A1:.4f}, A2 = {A2:.4f}")
print(f"  MSE = {mse2:.2e}")
print(f"  Rauschmittelwert μ = {mu_noise:.4e}")
print(f"  Rauschstandardabweichung σ = {sigma_noise:.4e}")

# --- Plot ---
plt.figure(figsize=(8, 5))
plt.plot(t, y, color='dimgray', alpha=0.6, label='Messdaten')
plt.plot(t, y2, '-', color='tab:blue', label='PT2')
plt.plot(t, y1, '--', color='tab:orange', label='PT1')
plt.xlabel(r'$\text{Zeit } t \text{ in } \mathrm{s}$')
plt.ylabel(r"$x_A \text{ in } \mathrm{mol~m^{-3}}$")
plt.grid(True)
plt.xlim(0, 50)
plt.tight_layout()
plt.show()
