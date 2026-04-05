
import sys
import os
import numpy as np
from numpy.linalg import matrix_rank
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


from libs.parameter import params
from libs.model import SensorReactorModel

def check_controllability(A, B):
 
    n = A.shape[0]
    S = np.hstack([np.linalg.matrix_power(A, i) @ B for i in range(n)])
    rank_S = matrix_rank(S)
    is_controllable = (rank_S == n)
    return S, rank_S, is_controllable

modell = SensorReactorModel(params)
A = modell.A_aug
B = modell.B_aug

S, rank_S, is_controllable = check_controllability(A, B)

print("Steuerbarkeitsmatrix S:")
print(S)
print(f"Rang(S) = {rank_S}")
if is_controllable:
    print("=> Das System ist vollständig steuerbar.")
else:
    print("=> Das System ist NICHT vollständig steuerbar.")
