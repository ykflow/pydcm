import numpy as np
import pandas as pd
from plotting_tools.set_plotting_theme import set_theme
import matplotlib.pyplot as pl
from models.dynamic_curve_models import DynamicCurveModels

set_theme()

n = 2500
p = 2
y = np.random.multivariate_normal(np.arange(p), cov=np.eye(p), size=(n,)).reshape(n,p,1)

F = np.array([[1,1],
             [1, -1]])
Z = np.kron(np.ones((n,1)),np.eye(p)).reshape(n,p,2)
Z = np.kron(np.ones((n,1)), F).reshape(n,p,2)

model = DynamicCurveModels(y, Z)
model.specify_design_matrix()
model.fit(custom_sutse=True, m_fixed=2)
model


