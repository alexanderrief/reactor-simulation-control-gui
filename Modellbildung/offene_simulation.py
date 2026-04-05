import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import matplotlib.pyplot as plt

from libs.parameter import params
from libs.model import ReactorModel


modell = ReactorModel(params)

# Startbedingungen
T0 = 20+273.15  
x_A0 = 1  
x_B0 = 0.0 

# Simulationsdaten
t_span = (0, 400)  
t_eval = np.linspace(*t_span, 40000)
P = 0  # konstante Heizleistung 

# Simulation starten
sol = modell.simulate("nonlinear", T0, x_A0, x_B0, P, t_span, t_eval)
sol_linear = modell.simulate("linear", T0, x_A0, x_B0, P, t_span, t_eval)
fig, axs = plt.subplots(3, 1, figsize=(8, 4.5))  

# Temperatur T 
axs[0].plot(sol.t, sol.y[0], label='nichtlinear', color='blue')
axs[0].plot(sol_linear.t, sol_linear.y[0], label='linear', color='cyan', linestyle='--')
axs[0].set_xlabel('t [s]')
axs[0].set_ylabel('T [K]')
axs[0].legend()
axs[0].grid(True)

# Konzentration x_A 
axs[1].plot(sol.t, sol.y[1], label='nichtlinear', color='green')
axs[1].plot(sol_linear.t, sol_linear.y[1], label='linear', color='lime', linestyle='--')
axs[1].set_xlabel('t [s]')
axs[1].set_ylabel('xA [mol/m³]')
axs[1].legend()
axs[1].grid(True)

# Konzentration x_B 
axs[2].plot(sol.t, sol.y[2], label='nichtlinear', color='red')
axs[2].plot(sol_linear.t, sol_linear.y[2], label='linear', color='orange', linestyle='--')
axs[2].set_xlabel('t [s]')
axs[2].set_ylabel('xB [mol/m³]')
axs[2].legend()
axs[2].grid(True)

plt.tight_layout()
plt.show()