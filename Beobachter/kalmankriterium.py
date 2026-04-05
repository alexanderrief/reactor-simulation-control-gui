import sys
import os
import matplotlib.pyplot as plt
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from libs.parameter import params

from libs.model import SensorReactorModel  


modell = SensorReactorModel(params)
O, rank_O, is_obs = modell.check_observability()

print("Observability-Matrix O:")
print(O)
print(f"Rang(O) = {rank_O}")
if is_obs:
    print("=> Das System ist vollständig beobachtbar.")
else:
    print("=> Das System ist NICHT vollständig beobachtbar.")
