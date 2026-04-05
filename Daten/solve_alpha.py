import numpy as np

# Daten aus deiner Tabelle
x1 = np.array([72, 44, 44, 40, 93, 35])

x2 = np.array([76, 40, 46, 45, 100, 39])


var1 = np.var(x1,ddof=1)
var2 = np.var(x2,ddof=1)

pooledvar = ((np.size(x1)-1)*var1 + (np.size(x2)-1)*var2) / (np.size(x1) + np.size(x2) - 2)

T = (np.mean(x1) - np.mean(x2)) / np.sqrt(pooledvar * (1/np.size(x1) + 1/np.size(x2)))