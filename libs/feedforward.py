import numpy as np

def flatness_feedforward(t, b, y0, y1, T):
    """
    Berechnet u_ff(t) aus eta(t), eta'(t), eta''(t), eta'''(t)

    Parameter:
    ----------
    t     :  Zeit 
    b     :  Nennerpolynomkoeffizienten
    y0    :  Anfangswert von y
    y1    :  Zielwert von y
    T     :  Dauer der Übergangsphase 
    
    Rückgabe:
    ---------
    u_ff(t) :  Feedforward-Steuergröße
    """
    b3, b2, b1, b0 = b

    # In Kleinsignal
    y1 = y1-y0
    y0 = 0 
    

    a0 = -4.96512925e-04
    eta0 = y0/a0  # Startwert von eta
    eta1 = y1/a0  # Zielwert von eta
    
    
    s = np.clip(t / T, 0, 1)

    eta     = eta0 + (eta1 - eta0) * (6*s**5 - 15*s**4 + 10*s**3)
    deta    = (eta1 - eta0) * (30*s**4 - 60*s**3 + 30*s**2) * (1/T)
    ddeta   = (eta1 - eta0) * (120*s**3 - 180*s**2 + 60*s) * (1/T**2)
    dddeta  = (eta1 - eta0) * (360*s**2 - 360*s + 60) * (1/T**3)
   
    u_ff = b0 * eta + b1 * deta + b2 * ddeta +b3*dddeta

    return u_ff


def create_flatness_function(b, y0, y1, T):
    """
    Erzeugt eine Funktion u_ff(t) basierend auf dem Flatness-Prinzip.
    """
    def u_ff_func(t):
        return flatness_feedforward(t, b, y0, y1, T)
    
    return u_ff_func

