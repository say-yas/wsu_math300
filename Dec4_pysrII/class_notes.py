import sympy as sp
import numpy as np
import matplotlib.pyplot as plt
from pysr import PySRRegressor

def f(x):
    return 2. * np.sin(2*x) + x**2 

x = np.linspace(-3, 3, 50)
y =f(x)
X = x.reshape(-1,1)

# fig,ax = plt.subplots()
# ax.plot(x,y, "ko", label="data")
# ax.set_xlabel("x")
# ax.set_ylabel("f(x)")
# fig.savefig("mydata.png")
# plt.show()
# plt.close(fig) 

model_f = PySRRegressor( binary_operators=["+", "-", "*", "/"], 
                        unary_operators=["sin"], 
                        niterations=20)

model_f.fit(X, y, variable_names=["x"])
print(model_f)

all_eqs = model_f.equations_

# fig,ax = plt.subplots()
# ax.semilogy(all_eqs["complexity"], all_eqs["loss"], "k-o")
# ax.set_xlabel("complexity")
# ax.set_ylabel("loss")
# fig.savefig("loss_vs_compelxity.png")
# plt.show()
# plt.close(fig)

idx_bestscore = all_eqs["score"].idxmax()
best_eq = all_eqs.loc[idx_bestscore]
print(best_eq)
print(model_f.sympy(idx_bestscore))


