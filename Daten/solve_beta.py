import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit


def fit_beta_from_energy(csv_path, header=1):
    df = pd.read_csv(csv_path, delimiter=",", header=header)
    df = df.dropna()

    V = df.iloc[:, 0].astype(float).values  
    E = df.iloc[:, 1].astype(float).values 

    def linear_model(V, beta, d):
        return beta * V + d

    popt, _ = curve_fit(linear_model, V, E)
    beta, offset = popt

    V_fit = np.linspace(min(V), max(V), 300)
    E_fit = linear_model(V_fit, *popt)

    plt.figure(figsize=(8, 4.5))

    plt.plot(V, E,
         linestyle='--',
         linewidth=2,
         label='Messdaten')

    plt.plot(V_fit, E_fit,
         linestyle='-',
         color='r',
         alpha=0.5,
         linewidth=2,
         label=f"Fit: $E = {beta:.2f}\\,V + {offset:.2f}$")

    plt.xlabel("Volumen in m³")
    plt.ylabel("Energie in J")
    plt.title("Linearer Fit zur Bestimmung von $\\beta$")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

    return beta


csv_datei = "Daten/beta_ident.csv" 
beta = fit_beta_from_energy(csv_datei)
print(f"Berechnetes beta: {beta:.2f} J/m^3")
