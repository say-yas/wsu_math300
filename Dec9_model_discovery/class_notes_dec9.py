# dx/dt = 0.5  x (1 - x / 10) Model discovery
# x(0) = 0.5


import numpy as np
import sympy as sp
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from pysr import PySRRegressor 

def true_eq(t, x):
    return 0.5 * x * (1.0 - x / 10.0)

x0 = 0.5
t_val  = np.linspace(0, 20, 100)
sol = solve_ivp(true_eq, [0, 20], [x0], t_val=t_val, rtol= 1e-10, atol = 1e-10 )
t = sol.t
x = sol.y[0]

# fig, ax = plt.subplots()
# ax.plot(t, x , "ko", label ="True solution")
# ax.set_xlabel("time")
# ax.set_ylabel("x(t)")
# ax.legend()
# plt.show()
# plt.close(fig)

# y = f(x)
# dx/dt = F(x)
y = np.gradient(x, t)
X = x.reshape(-1, 1)

model = PySRRegressor(binary_operators=["+", "-", "*", "/"], 
                      unary_operators=["sin"],
                        nested_constraints={"sin":{"sin":0}}  , # sin(sin(.)) is not allowed
                        model_selection="score", niterations= 40)
model.fit(X, y)
print(model)
print(sp.nsimplify(model.sympy(), tolerance = 1e-3, rational=True))

def pysr_eq(t, state):
    return model.predict(state.reshape(-1,1))


sol_pysr = solve_ivp(pysr_eq, [0,30], [x0], 
                     t_val= np.linspace(0,30, 200), rtol= 1e-10, atol=1e-10 )
t_pysr = sol_pysr.t
x_pysr = sol_pysr.y[0]

sol_exact = solve_ivp(true_eq, [0,30], [x0], 
                     t_val= np.linspace(0,30, 200), rtol= 1e-10, atol=1e-10 )
t_exact = sol_exact.t
x_exact = sol_exact.y[0]

fig, ax = plt.subplots() 
ax.plot(t_exact, x_exact, "k-", label="Exact")
ax.plot(t_pysr, x_pysr, "--", color="cyan", label="PySR")
ax.set_xlabel("time")
ax.set_ylabel("x(t)")
ax.legend()
plt.show()
plt.close(fig)






