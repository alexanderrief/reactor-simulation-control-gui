import numpy as np
from scipy.signal import place_poles
from numpy.linalg import inv

class StateFeedbackController:
    def __init__(self, A, B, C, x_op, u_op, r, K=None, poles=None):
        """
        Zustandsregler mit Vorfilter-Berechnung.

        A, B, C : Matrizen des linearen Modells
        x_op   : Arbeitspunkt 
        K      : Rückführmatrix)
        poles  : Zielpole für place_poles (wenn K nicht gegeben)
        """
        self.A = A
        self.B = B
        self.C = C
        self.x_op = x_op.reshape((-1,1))
        self.u_op = u_op.reshape((-1,1))
        self.r = r
        
        if K is not None:
            self.K = np.array(K).reshape(1, -1)
        elif poles is not None:
            self.K = place_poles(A, B, poles, method = 'YT').gain_matrix
        else:
            raise ValueError("Entweder K oder poles müssen angegeben werden.")

        # Vorfilter berechnen
        A_cl = A - B @ self.K
        CB = C @ inv(A_cl) @ B
        self.V = -inv(CB)

    def control_law(self, x_hat, t):
        """
        Berechnet Stellgröße u = -K(x_hat - x_op) + V r
        """
        y_op = self.C @ self.x_op 
        delta_r = self.r - y_op
        dx = x_hat - self.x_op
        du = -self.K @ dx + self.V * delta_r
        u = du + self.u_op
        return u.item()

    def print_info(self):
        print("K =")
        print(self.K)
        print("V =")
        print(self.V)

class FlatnessFeedbackController:
    def __init__(self, A, B, C, x_op, u_op, P_ff_function, r=None, K=None, poles=None):
        """
        Zustandsregler mit Falchem Ausgang

        A, B, C : Matrizen des linearen Modells
        x_op   : Arbeitspunkt (für Offset-Kompensation)
        K      : Rückführmatrix 
        poles  : Zielpole für place_poles (wenn K nicht gegeben)
        """
        self.A = A
        self.B = B
        self.C = C
        self.x_op = x_op.reshape((-1,1))
        self.u_op = u_op.reshape((-1,1))
      
        if K is not None:
            self.K = np.array(K).reshape(1, -1)
        elif poles is not None:
            self.K = place_poles(A, B, poles, method = 'YT').gain_matrix
        else:
            raise ValueError("Entweder K oder poles müssen angegeben werden.")

        self.P_ff_function = P_ff_function

    def control_law(self, x_hat, t):
        """
        Steuergröße: u = P_ff(t) - K(x_hat - x_op)
        """
        x_hat = x_hat.reshape((-1,1))
        dx = x_hat - self.x_op
        u_fb= -self.K @ dx
        u_ff = float(self.P_ff_function(t))
        u = u_ff  + self.u_op + u_fb 
        return float(u)

    def print_info(self):
        print("K =")
        print(self.K)
        print("P_ff_function =")
        print(self.P_ff_function)