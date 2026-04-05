import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit


def arrhenius_fit(csv_path, R=8.314, header=1):
    df = pd.read_csv(csv_path, delimiter=",", header=header)
    df = df.dropna()

    T = df.iloc[:, 0].astype(float).values 
    k = df.iloc[:, 2].astype(float).values 

    def exp_model(T, k_0, E_A,):
        return k_0 * np.exp(E_A / (R * (T+273.15)))
    
    popt, _ = curve_fit(exp_model, T, k, p0=[k[-1], 5]) 
    k_0_fit, E_A_fit = popt

    plt.figure(figsize=(8, 4.5))

    plt.plot(T, k,
         linestyle='dashdot',
         linewidth=2,
         label='Messdaten')

    plt.plot(T,
         exp_model(T, k_0_fit, E_A_fit),
         linestyle='-',
         color='r',
         alpha=0.5,
         linewidth=2,
         label=f"Fit: $k_B$={k_0_fit:.2e}, $E_B$={E_A_fit:.0f} J/mol")

    plt.xlabel("Temperatur $T$ in °C")
    plt.ylabel("Reaktionsrate $k$ in 1/s")
    plt.title("Arrhenius‐Fit")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


    return  k_0_fit, E_A_fit

csv_datei = "Daten/r_ident.csv" 
k0, E_A = arrhenius_fit(csv_datei)
print(f"Aktivierungsenergie: {E_A:.2f} J/mol")
print(f"Praexponentieller Faktor k0: {k0:.2e} 1/s")
