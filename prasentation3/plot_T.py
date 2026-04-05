import pandas as pd
import matplotlib.pyplot as plt

# Daten laden
df_lin = pd.read_csv('T_linear.csv')
df_nonlin = pd.read_csv('T_nonlinear.csv')

# Extrahieren
t = df_lin['t']
T_lin = df_lin['T_nonlin']
T_nonlin = df_nonlin['T_nonlin']

# Plot erstellen
plt.figure(figsize=(8, 4.5))

plt.plot(t, T_lin, label='T (linear)', color='#1f77b4', linewidth=2)
plt.plot(t, T_nonlin, '--', label='T (nichtlinear)', color='#ff7f0e', linewidth=2)

# Achsentitel und Beschriftung wie bisher
plt.xlabel('Zeit in s', fontsize=13)
plt.ylabel('Temperatur in K', fontsize=13)
plt.xlim(-0.5, 400)
plt.grid(True)
plt.legend(fontsize=11)
plt.tight_layout()

# Speichern
plt.savefig('vergleich_temperatur.pdf', format='pdf', bbox_inches='tight')
plt.show()
