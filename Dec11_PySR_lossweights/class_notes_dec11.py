import numpy as np
import sympy as sp
import matplotlib.pyplot as plt
from pysr import PySRRegressor

names = ["Mercury", "Venus", "Earth", "Mars", "Ceres", "Jupiter", "Saturn", "Uranus", "Neptune", "Pluto"]
a = np.array([0.387, 0.723, 1.000, 1.524, 2.767, 5.203, 9.537, 19.191, 30.069, 39.482])   # AU
T = np.array([0.241, 0.615, 1.000, 1.881, 4.604, 11.862, 29.457, 84.011, 164.79, 247.94])  # years

X_kep = a.reshape(-1, 1)
y_kep = T


# fig, ax = plt.subplots(1, 2, figsize=(12, 6))
# ax[0].plot(a, T, "ko", label="data")
# ax[1].loglog(a, T, "ko", label="data")
# for i in [0,1]:
#     ax[i].set_xlabel("a (AU)")
#     ax[i].set_ylabel("T (years)")
#     ax[i].legend()
# plt.show()
# plt.close(fig)

model = PySRRegressor( binary_operators=["+", "-", "*", "/", "^"],
                      constraints={"^": (-1, 1)},
                       unary_operators=["exp"],
                        maxdepth= 10,
                         model_selection="score",
                          niterations=40 )

model.fit(X_kep, y_kep, variable_names=["a"], weights=1/y_kep**2)
print(model)
print(sp.nsimplify(model.sympy(), tolerance=1e-3, rational=True))


