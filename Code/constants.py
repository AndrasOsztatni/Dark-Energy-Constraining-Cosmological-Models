import numpy as np

H0 = 70
OMEGA_M_VALUES = np.array([0.1, 0.3, 0.6, 1])
Z_MIN = 0
Z_MAX = 2
Z_GRID = np.linspace(Z_MIN, Z_MAX, 1000)
C_LIGHT = 299792.458
OMEGA_LINSPACE = np.linspace(0.2, 0.4, 100)
H0_LINSPACE = np.linspace(65, 75, 100)
ALPHA_VALUES = [-2.0, -1.0, 0.0, 0.3, 1.0, 1.9]
OMEGA_DGP_LINSPACE = np.linspace(0.05, 0.55, 100)
ALPHA_LINSPACE = np.linspace(-7.0, 1.9, 300)
