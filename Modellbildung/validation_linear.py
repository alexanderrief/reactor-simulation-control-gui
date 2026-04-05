import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from libs.parameter import params
from libs.model import ReactorModel

modell = ReactorModel(params)

T0 = 20 + 273.15
x_A0 = 1.0             
x_B0 = 0.0            

# Validierungsdaten laden
df_val = pd.read_csv('Daten/Validierung.csv')
t = df_val['time'].values
P = 0.0  

# Simulation lineares Modell
sol_lin = modell.simulate(
    'linear', T0, x_A0, x_B0, P,
    (t.min(), t.max()), t
)


fig, axes = plt.subplots(3, 1, figsize=(8, 4.5), sharex=True)


plots = [
    ('T [K]', sol_lin.y[0], 'linear-alpha'),
    ('xA [mol/m³]', sol_lin.y[1], 'linear-xA'),
    ('xB [mol/m³]', sol_lin.y[2], 'linear-xB'),
]

for ax, (ylabel, y_mod, col_val) in zip(axes, plots):
    ax.plot(t, y_mod, '-', label='Modell')
    ax.plot(t, df_val[col_val], '--', label='Validierung')
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(True)

axes[-1].set_xlabel('Zeit [s]')
plt.tight_layout()
plt.show()
