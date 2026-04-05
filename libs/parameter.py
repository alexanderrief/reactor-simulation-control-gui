from math import pi

params = {
    'V': 1.2 * 0.1**2 * pi,     # Reaktorvolumen in m³
    'cp_vol': 1440,             # Wärmekapazität pro Volumen (J/m³K)
    'V_dot': 0.1**3 * pi,       # Volumenstrom (m³/s)
    'T_in': 80+273.15,          # Zulauftemperatur (°C)
    'alpha_ma': 476.97,         # Wärmeübergangskoeffizient (W/m²K)
    'A_O': 0.2 * 1.2 * pi,      # Oberfläche des Reaktors (m²)
    'T_amb': 12.5+273.15,       # Umgebungstemperatur (°C)
    'beta': 989.23,             # Reaktionswärmefreisetzung (J/mol)
    'k_A': 122.36,              # Präexponentieller Faktor A (1/s)
    'E_A': 540.23,              # Aktivierungsenergie A (J/mol)
    'k_B': 211.82,              # Präexponentieller Faktor B (1/s)
    'E_B': -4822.54,            # Aktivierungsenergie B (J/mol)
    'R': 8.314,                 # Gaskonstante (J/molK)
    'x_A_in': 0.35,             # Eingangs-Konzentration von A (mol/m³)
    'v': 0.1,
    'l': 1.2,
    #Ruhelagen
    'T_': 50 + 273.15,          # Ruhelage Temperatur (°C)
    'x_A_': 0.35,               # Ruhelage Konzentration A (mol/m³)
    # Sensorparameter
    'K': 1,               
    'tau1': 1, 
    'tau2': 1.8001,         
    # Rauschparameter
    'mu': 0,
    'sigma': 7.5956e-02,
}
        