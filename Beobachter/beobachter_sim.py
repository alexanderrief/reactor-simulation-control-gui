import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from libs.parameter import params
from libs.model import  observer

#####################################################################
##                    Beobachter-Simulation
#####################################################################
mode = "nonlinear" # "linear" oder "nonlinear"
noise = True  # True oder False
method = "rk4" # rk4 oder rk45
x0 = np.array([273.15 + 20, 1, 0, 1, 0])  # Anfangszustand
xhat0 = np.array([0, 0, 0, 0, 0])  # Anfangszustand des Beobachters
P = 0 # Anfangswert Eingangssignal
t_span = (0, 400)
t_eval = np.arange(*t_span, 0.01)  
####################################################################
##
####################################################################

L = np.array([-0.1, 5, 5, 1, 0.01]).reshape(-1, 1)
#L = np.array([-0.1, 0.01, 0.1, 1, 0.01]).reshape(-1, 1)

model = observer(params, L = L)

A = model.A_aug
C = model.C_aug
L = model.L

eigs = np.linalg.eigvals(A - L @ C)
print("Eigenwerte des geschlossenen Systems:")
print(eigs) 

print("Beobachterverstärkung L =")
print(model.L)


t, x, xhat = model.simulate( x0, xhat0, P, t_span, t_eval, mode, noise=noise, method=method)

fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True)
ax1, ax2, ax3, ax4 = axes.flatten()
step = 100

colors = [
    ("#00ff55", "#004e1a90"),  
    ("#00f2ff", "#0084ff"), 
    ("#a200ffeb", "#C60000"), 
    ("#f2fa00", "#f88900")   
]


plant_color, obs_color = colors[0]
ax1.plot(t[::step], x[0,    ::step], color=plant_color, linestyle='-')
ax1.plot(t[::step], xhat[0, ::step], color=obs_color, linestyle='--')
ax1.set_ylabel(r'$T$ in K', labelpad=6)
ax1.grid(which='both', linestyle=':', linewidth=0.5)
ax1.set_ylim(295, 305)

plant_color, obs_color = colors[1]
ax2.plot(t[::step], x[1,    ::step], color=plant_color, linestyle='-')
ax2.plot(t[::step], xhat[1, ::step], color=obs_color, linestyle='--')
ax2.set_ylabel(r'$x_A$ in mol/m$^3$', labelpad=6)
ax2.grid(which='both', linestyle=':', linewidth=0.5)
ax2.set_ylim(0, 1)

plant_color, obs_color = colors[2]
ax3.plot(t[::step], x[2,    ::step], color=plant_color, linestyle='-')
ax3.plot(t[::step], xhat[2, ::step], color=obs_color, linestyle='--')
ax3.set_ylabel(r'$x_B$ in mol/m$^3$', labelpad=6)
ax3.grid(which='both', linestyle=':', linewidth=0.5)
ax3.set_ylim(0, 2)

plant_color, obs_color = colors[3]
ax4.plot(t[::step], x[3,    ::step], color=plant_color, linestyle='-')
ax4.plot(t[::step], xhat[3, ::step], color=obs_color, linestyle='--')
ax4.set_ylabel(r'$x_{A,S}$ in mol/m$^3$', labelpad=6)
ax4.grid(which='both', linestyle=':', linewidth=0.5)
ax4.set_ylim(0, 1)

ax3.set_xlabel(r'Zeit $t$ in s', labelpad=6)
ax4.set_xlabel(r'Zeit $t$ in s', labelpad=6)

plt.tight_layout()
plt.subplots_adjust(top=0.93)
plt.show()
