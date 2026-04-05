import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --- Daten einlesen ---
def load_data(filename, time_col='time', data_col='xAs'):
    df = pd.read_csv(filename)
    t = df[time_col].values
    y = df[data_col].values
    return t, y

# --- Hauptausführung ---
filename = 'Daten/sensor_ident.csv'
t, y_raw = load_data(filename)

# --- Plot der Messpunkte ---
plt.figure(figsize=(8, 5))
plt.plot(t, y_raw, 'o', markersize=2, color="#062691")  
plt.xlabel('Zeit in s')
plt.ylabel('xAs in mol/m³')
plt.title('Sensor Sprungantwort')
plt.grid(True, which='both', linestyle='--', alpha=0.3)
plt.tight_layout()
plt.show()
