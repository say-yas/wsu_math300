import numpy as np
import sympy as sp
import matplotlib.pyplot as plt
from pysr import PySRRegressor

def f(x):
    return 3.0 * x**0.8 + np.sin(2 * x)

def f_symbolic(xs):
    return 3 * xs**sp.Rational(8,10) + sp.sin(2 * xs)

x= np.linspace(0, 5, 50)
y  = f(x)
X = x.reshape(-1,1)

# fig, ax =plt.subplots()
# ax.plot(x,y, "ko", label="data")
# ax.set_xlabel("x")
# plt.show()
# plt.close(fig)

model = PySRRegressor( binary_operators=["+", "-", "*", "/", "^"],
                      unary_operators= ["sin", "exp"],
                      constraints={"^":(-1, 1)},
                      nested_constraints={"sin":{"sin":0, "exp":0},
                                          "exp":{"sin":0, "exp":0}},
                       niterations=50,
                        model_selection="score" )
model.fit(X, y)
print(model)

eqs = model.equations_

# fig, axs = plt.subplots(1,2, figsize=(10,4))
# axs[0].semilogy(eqs["complexity"], eqs["loss"], "-o")
# axs[1].plot(eqs["complexity"], eqs["score"], "-o")
# axs[0].set_xlabel("Complexity")
# axs[1].set_xlabel("Complexity")
# axs[0].set_ylabel("Loss")
# axs[1].set_ylabel("Score")
# plt.show()
# plt.close(fig)

xnew = np.linspace(0,10, 100)
Xnew = xnew.reshape(-1,1)
ynew = f(xnew)
ypred = model.predict(Xnew)

fig, ax = plt.subplots()
ax.plot(xnew, ynew, "k-", label="Truth:$" + sp.latex(f_symbolic(sp.symbols("x"))) + "$")
ax.plot(xnew, ypred, "--", color="cyan", label="PySR: $" + model.latex(precision=2)  + "$")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.legend()
plt.show()
plt.close(fig)



