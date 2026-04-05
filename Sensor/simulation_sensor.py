import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from libs.parameter import params
from libs.model import SensorReactorModel  

modell = SensorReactorModel(params)

#  Startbedingungen 
T0     = 20 + 273.15   
x_A0   = 1.0          
x_B0   = 0.0           

x_A_s0 = x_A0
dx_A_s0 = 0.0            


t_span = (0, 200)                     
t_eval = np.linspace(*t_span, 200)  
P = 0.0                         


t_nl, sol_nl = modell.simulate(
    model_type="nonlinear",
    T0=T0, x_A0=x_A0, x_B0=x_B0, x_A_s0=x_A_s0, dx_A_s0=dx_A_s0,
    P=P, t_span=t_span, t_eval=t_eval, with_noise=False
)


t_lin, sol_lin = modell.simulate(
    model_type="linear",
    T0=T0, x_A0=x_A0, x_B0=x_B0, x_A_s0=x_A_s0, dx_A_s0=dx_A_s0,
    P=P, t_span=t_span, t_eval=t_eval, with_noise=False
)

print("A: ",modell.A_aug)
print('B: ', modell.B_aug)
print("x_op: ", modell.x_op)
print("u_op: ", modell.u_op)


plt.figure(figsize=(10, 6))
plt.plot(t_nl, sol_nl[:, 1], label='xa', color='red')
plt.plot(t_lin, sol_nl[:, 3], label='xa_sensorr',    color='orange', linestyle='--')
plt.title('Sensormodell nichtlinear')
plt.xlabel('Zeit [s]')
plt.ylabel('x_A [mol/m³]')
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.figure(figsize=(10, 6))
plt.plot(t_nl, sol_lin[:, 1], label='xa', color='magenta')
plt.plot(t_lin, sol_lin[:, 3], label='xa_sensor',    color='pink',    linestyle='--')
plt.title('Sensormodell linear')
plt.xlabel('Zeit [s]')
plt.ylabel('x_A [mol/m³]')
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.show()