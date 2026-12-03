import numpy as np
import matplotlib.pyplot as plt
from pysr import PySRRegressor


x = np.linspace(-3,3 , 100)
X = x.reshape(-1,1) # (100,) -> (100,1)
y = x**2 + 2.5 * np.cos(x)


model = PySRRegressor( binary_operators=["+", "-", "*", "/"], unary_operators=["cos", "exp"], niterations= 40)
model.fit(X, y)
model.sympy()