import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from libs.parameter import params

import numpy as np
import matplotlib.pyplot as plt

from libs.model import  observer

#####################################################################
##                    Beobachter-Simulation
#####################################################################
mode = "linear" # "linear" oder "nonlinear"
noise = False  # True oder False, ob Rauschen hinzugefügt werden soll
x0 = np.array([273.15 + 20, 1, 0, 1, 0])  # Anfangszustand
xhat0 = np.array([0, 0, 0, 0, 0])  # Anfangszustand des Beobachters
P = 0 # Anfangswert Eingangssignal
verschiebung = 0.1
t_span = (0, 200)
t_eval = np.linspace(*t_span, 400)
####################################################################
##
####################################################################
eigvals_5x5 = np.array([
    -1,
    -0.555524690,
    -0.0158623659,
    -184.869028,
    -6.77186978
])


desired_poles = eigvals_5x5  - verschiebung * np.array([1, 1, 1, 1, 1])  # Pole Verschiebung

L = np.array([-0.1, 0.01, 0.1, 0.01, 0.01]).reshape(-1, 1)

# 2) Erstelle Observer-Objekt
model = observer(params, L = None, desired_poles = desired_poles)


print("Beobachterverstärkung L =")
print(model.L)


t, x, xhat = model.simulate( x0, xhat0, P, t_span, t_eval, mode, noise=noise)

labels_true = [r'$T$', r'$x_A$', r'$x_B$', r'$x_{A,s}$']
labels_est  = [r'$\hat{T}$', r'$\hat{x}_A$', r'$\hat{x}_B$', r'$\hat{x}_{A,s}$']
colors_true = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red']
colors_est  = ['tab:cyan', 'tab:brown', 'tab:olive', 'tab:pink']
ylims = [(290, 310), (-0.2, 1.2), (-0.2, 2), (-0.2, 1.2)]
yunits = ['K', 'mol/m³', 'mol/m³', 'mol/m³']


fig, axes = plt.subplots(2, 2, figsize=(10,6 ), sharex=True)
fig.suptitle('Nichtlineares Modell mit Rauschanteil', fontsize=16, fontweight='bold')
axes = axes.flatten()  # flach machen für einfaches Iterieren

for i, ax in enumerate(axes):
    ax.plot(t, x[i, :],     label=labels_true[i], color=colors_true[i], linewidth=2)
    ax.plot(t, xhat[i, :], '--', label=labels_est[i], color=colors_est[i], linewidth=1.5)
    ax.set_ylabel(f"{labels_true[i]} / {labels_est[i]}\nin {yunits[i]}")
    ax.set_ylim(ylims[i])
    ax.grid(True)
    ax.legend(loc='best')

for ax in axes[2:]:  # untere Reihe: x-Achse beschriften
    ax.set_xlabel('Zeit in s')

plt.tight_layout(rect=[0, 0, 1, 0.95])  # Platz für Titel lassen
plt.show()




# Fehler berechnen: x̂ - x
error = xhat - x

# Index für t = 200 s finden
t_target = 200
idx_200 = np.argmin(np.abs(t - t_target))

# Fehlerwerte bei t = 200 s
err_T_200 = error[0, idx_200]
err_conc_200 = error[1:4, idx_200]  # x_A, x_B, x_A_s

# Fehlerplot
fig, ax1 = plt.subplots(figsize=(10, 5))

# Temperaturfehler (linke Achse)
ax1.plot(t, error[0, :], label=r'$\tilde{T}$', color='tab:blue', linewidth=2)
ax1.set_ylabel('Temperaturfehler in K', color='tab:blue')
ax1.tick_params(axis='y', labelcolor='tab:blue')
ax1.set_xlim(0, 200)
ax1.set_ylim(-5, 8)

# Konzentrationsfehler (rechte Achse)
ax2 = ax1.twinx()
labels = [r'$\tilde{x}_{A}$', r'$\tilde{x}_{B}$', r'$\tilde{x}_{A,s}$']
colors = ['tab:orange', 'tab:green', 'tab:red']
linestyles = ['-', '-', '-']

for i in range(1, 4):
    ax2.plot(t, error[i, :], label=labels[i-1], color=colors[i-1],
             linestyle=linestyles[i-1], linewidth=1.5)

ax2.set_ylabel('Konzentrationsfehler in mol/m³')
ax2.tick_params(axis='y')
ax2.set_ylim(-1.5, 1.5)

# Titel und Legende
ax1.set_xlabel('Zeit in s')
ax1.set_title('Beobachtungsfehler')
ax1.grid(True, linestyle='--', alpha=0.4)

# Gemeinsame Legende
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right', fontsize=10)

plt.tight_layout()
plt.show()

#####################################################################
#                     Terminalausgabe bei t = 200 s
#####################################################################

print(f"\nFehler bei t = {t[idx_200]:.1f} s:")
print(f"  Temperaturfehler       : {err_T_200:.6f} K")
print(f"  Fehler x_A             : {err_conc_200[0]:.6f} mol/m³")
print(f"  Fehler x_B             : {err_conc_200[1]:.6f} mol/m³")
print(f"  Fehler x_A_s (Sensor)  : {err_conc_200[2]:.6f} mol/m³")