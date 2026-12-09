"""
PySR: discovering equations of motion (ODEs)
============================================

What this script is about
-------------------------
Last time PySR found a formula y = f(x). Many laws of nature are written
instead as a RULE OF CHANGE: how fast does something change, given where it
is now? Such a rule is an ordinary differential equation (ODE), or equation
of motion. For one ODE, and then for a system of two ODEs, we
1. make data,
2. let PySR find the equation of motion from the data,
3. solve the found equation and compare its solution with the true one.

How to run
----------
    pip install pysr
    python pysr_odes.py

Each PySR search takes a few minutes. Every plot opens in a window;
close it to let the script continue.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp        # solves an ODE
from pysr import PySRRegressor


# =============================================================================
# 1. One ODE: a growing population
# =============================================================================
# A population p grows fast while it is small, then levels off at 10 (there
# is only so much food):
#
#     dp/dt = 0.5 p (1 - p/10)
#
# Data
# ----
# We pretend to measure p at 200 times. To make the data we solve the ODE
# with solve_ivp:
#     rule(t, p)   function that returns dp/dt (it gets t too, even if unused)
#     (0, 20)      from t = 0 to t = 20
#     [0.5]        starting value p(0) = 0.5 (a list: one number per quantity)
#     t_eval=...   the times where we want the answer
# The answer sol holds the times in sol.t and the values in sol.y[0]
# (row 0 = the first quantity).

def rule_true(t, p):
    "The hidden equation of motion: dp/dt."
    return 0.5 * p * (1 - p / 10)


sol = solve_ivp(rule_true, (0, 20), [0.5], t_eval=np.linspace(0, 20, 200), rtol=1e-10, atol=1e-10)
t = sol.t
p = sol.y[0]

fig, ax = plt.subplots(figsize=(5, 4))
ax.plot(t, p, "k.")
ax.set_xlabel("t")
ax.set_ylabel("p")
ax.set_title("Data")
plt.show()
plt.close(fig)

# Find the equation of motion
# ---------------------------
# The trick: we ask PySR for the rate of change instead of the curve.
#
#                  last time    today
#     input  X     x            p       (the state now)
#     output y     y            dp/dt   (how fast p changes now)
#
# Time t is NOT an input: the rule only looks at the current state.
# Nobody measures dp/dt, so we estimate it from the data: np.gradient(p, t)
# takes the slope between the two neighbours of each point.
#
# One settings dictionary for the whole script:
#     binary_operators, unary_operators   the blocks: + - * / and sin
#     nested_constraints={"sin": {"sin": 0}}
#                                         no sin inside a sin (as last time)
#     model_selection="score"             choose the row with the highest score;
#                                         model.sympy() and model.predict(...) use it

settings = dict(
    binary_operators=["+", "-", "*", "/"],
    unary_operators=["sin"],
    nested_constraints={"sin": {"sin": 0}},
    model_selection="score",
    niterations=40,
)

dpdt = np.gradient(p, t)

P = p.reshape(-1, 1)                          # one column per variable: (200,) -> (200, 1)
y = dpdt

model = PySRRegressor(**settings)
model.fit(P, y, variable_names=["p"])
print("found: dp/dt =", model.sympy())

# The true equation is 0.5 p - 0.05 p^2. PySR's numbers are close but not
# exact (e.g. 0.4998), because the rates from np.gradient are estimates.

# Compare solutions
# -----------------
# To solve the found equation, solve_ivp needs a function rule(t, state) that
# returns dp/dt. model.predict is that function: it takes the state as one
# row, state.reshape(1, -1). Both equations start from the first data point
# p[0], and we go up to t = 30, longer than we measured.

def rule_found(t, state):
    return model.predict(state.reshape(1, -1))


sol_true = solve_ivp(rule_true, (0, 30), [p[0]], t_eval=np.linspace(0, 30, 300), rtol=1e-8)
sol_found = solve_ivp(rule_found, (0, 30), [p[0]], t_eval=np.linspace(0, 30, 300), rtol=1e-8)

fig, ax = plt.subplots(figsize=(8, 5))
ax.axvspan(0, 20, color="0.9", label="measured time range")
ax.plot(t, p, "k.", label="data")
ax.plot(sol_true.t, sol_true.y[0], "k-", lw=3, alpha=0.3, label="true equation")
ax.plot(sol_found.t, sol_found.y[0], "--", lw=2, label="found equation")
ax.set_xlabel("t")
ax.set_ylabel("p")
ax.legend()
plt.show()
plt.close(fig)


# =============================================================================
# 2. A system of ODEs: a pendulum with big swings
# =============================================================================
# A pendulum is pulled far out (2.5 rad, about 143 degrees) and let go. A
# sensor measures two numbers: the angle theta and the angular speed v (how
# fast the angle changes, in rad/s). The equations of motion are
#
#     dtheta/dt = v            dv/dt = -4 sin(theta) - 0.2 v
#
#     dtheta/dt = v     the angle changes with the speed (that is what speed means)
#     -4 sin(theta)     gravity pulls the pendulum back to the bottom
#     -0.2 v            friction slows it down
#
# For big swings sin(theta) is not close to theta, so PySR needs the block sin.
# The state is now TWO numbers: solve_ivp gets two starting values, the rule
# returns two rates, and sol.y[0] is theta, sol.y[1] is v.
#
# Data
# ----

def pendulum_true(t, state):
    theta, v = state
    return [v, -4 * np.sin(theta) - 0.2 * v]


sol = solve_ivp(pendulum_true, (0, 20), [2.5, 0], t_eval=np.linspace(0, 20, 400), rtol=1e-10, atol=1e-10)
t = sol.t
theta = sol.y[0]
v = sol.y[1]

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(t, theta, ".", label="angle theta")
ax.plot(t, v, ".", label="speed v")
ax.set_xlabel("t")
ax.set_title("Data")
ax.legend()
plt.show()
plt.close(fig)

# Find the equations of motion
# ----------------------------
# Each rate may depend on both theta and v, so the input has TWO columns.
# We run PySR ONCE PER EQUATION: once with output dtheta/dt, once with
# output dv/dt.

X = np.column_stack([theta, v])               # shape (400, 2): one column per variable
y_theta = np.gradient(theta, t)
y_v = np.gradient(v, t)

model_theta = PySRRegressor(**settings)
model_theta.fit(X, y_theta, variable_names=["theta", "v"])

model_v = PySRRegressor(**settings)
model_v.fit(X, y_v, variable_names=["theta", "v"])

print("dtheta/dt =", model_theta.sympy())
print("dv/dt     =", model_v.sympy())

# Compare solutions
# -----------------
# The found rule returns both rates. Both systems start from the first data
# point [theta[0], v[0]], and we go up to t = 40, twice as long as we measured.

def pendulum_found(t, state):
    X_now = state.reshape(1, -1)
    return [model_theta.predict(X_now)[0], model_v.predict(X_now)[0]]


sol_true = solve_ivp(pendulum_true, (0, 40), [theta[0], v[0]], t_eval=np.linspace(0, 40, 800), rtol=1e-8)
sol_found = solve_ivp(pendulum_found, (0, 40), [theta[0], v[0]], t_eval=np.linspace(0, 40, 800), rtol=1e-8)

fig, ax = plt.subplots(figsize=(8, 4))
ax.axvspan(0, 20, color="0.9", label="measured time range")
ax.plot(sol_true.t, sol_true.y[0], "k-", lw=3, alpha=0.3, label="true equations")
ax.plot(sol_found.t, sol_found.y[0], "--", lw=2, label="found equations")
ax.set_xlabel("t")
ax.set_ylabel("theta")
ax.legend(fontsize=8)
plt.show()
plt.close(fig)


# =============================================================================
# Help for Exercise 1
# =============================================================================
#     data           N = 400
#                    t = np.linspace(0, 20, N)
#                    theta = 20 * np.exp(-0.1 * t) * np.sin(1.5 * t)
#     speed, accel.  v = np.gradient(theta, t)
#                    a = np.gradient(v, t)
#     input, output  X = np.column_stack([theta, v])
#                    y = a
#     run            model = PySRRegressor(**settings)
#                    model.fit(X, y, variable_names=["theta", "v"])
#                    model.sympy()
#     found rule     def swing(t, state):
#                        return [state[1], model.predict(state.reshape(1, -1))[0]]
#     solve          sol = solve_ivp(swing, (0, 40), [theta[0], v[0]], t_eval=np.linspace(0, 40, 400))
#     true curve     20 * np.exp(-0.1 * sol.t) * np.sin(1.5 * sol.t)
#     angle at 30 s  np.interp(30, sol.t, sol.y[0])
#     fewer points   change N (200, 100, 50) and run everything again


# =============================================================================
# Exercise 1: the swing again
# =============================================================================
# Last time PySR had to find the swing's CURVE
#
#     theta(t) = 20 * exp(-0.1 t) * sin(1.5 t)
#
# This time, find its EQUATION OF MOTION. Three quantities describe the motion:
#
#     theta              angle: how far the swing is from the bottom   (degrees)
#     v = dtheta/dt      angular speed: how fast the angle changes right now,
#                        positive when moving forward                  (degrees/s)
#     a = dv/dt          angular acceleration: how fast the speed
#       = d2theta/dt2    changes right now                             (degrees/s^2)
#
# Newton's law says the forces decide the ACCELERATION, and the forces depend
# on where the swing is (theta) and how fast it moves (v, friction). So the
# equation we look for is a = f(theta, v). Unlike the pendulum in Section 2,
# we only measured theta: we get v and a by using np.gradient twice.
# As a system for solve_ivp: the state is [theta, v], and the rule returns [v, a].
#
# 1. Make the data with N = 400 points in 20 seconds. Compute v and a.
#    Run PySR with input (theta, v) and output a. How big is the equation
#    compared with the formula you found last time?
# 2. Solve your equation with solve_ivp from the first data point up to
#    t = 40 s and plot it with the true curve. What angle does it predict at
#    t = 30 s?
# 3. Run everything again with FEWER points: N = 200, 100, then 50, in the same
#    20 seconds. Watch the number in front of theta. Why does it change?
#    (Hint: compare np.gradient(np.sin(t), t) with np.cos(t) when the points
#    are far apart.)

# Your solution: Exercise 1



# =============================================================================
# Help for Exercise 2
# =============================================================================
#     true rule      def lv_true(t, state):
#                        R, F = state
#                        return [1.0 * R - 0.5 * R * F, 0.2 * R * F - 0.6 * F]
#     data           sol = solve_ivp(lv_true, (0, 20), [5, 1], t_eval=np.linspace(0, 20, 200), rtol=1e-8)
#                    t = sol.t
#                    R = sol.y[0]
#                    F = sol.y[1]
#     input, output  X = np.column_stack([R, F])
#                    y_R = np.gradient(R, t)
#                    y_F = np.gradient(F, t)
#     run            model_R = PySRRegressor(**settings)
#                    model_R.fit(X, y_R, variable_names=["R", "F"])
#                    the same for model_F with y_F
#     found rule     def lv_found(t, state):
#                        X_now = state.reshape(1, -1)
#                        return [model_R.predict(X_now)[0], model_F.predict(X_now)[0]]
#     solve          solve_ivp(lv_found, (0, 60), [R[0], F[0]], t_eval=np.linspace(0, 60, 600), rtol=1e-8)
#                    and the same with lv_true
#     shorter time   (0, 10) with t_eval=np.linspace(0, 10, 100),
#                    then (0, 5) with t_eval=np.linspace(0, 5, 50)


# =============================================================================
# Exercise 2: rabbits and foxes
# =============================================================================
# Rabbits R eat grass, foxes F eat rabbits (numbers in hundreds). The
# Lotka-Volterra equations are
#
#     dR/dt = 1.0 R - 0.5 R F          dF/dt = 0.2 R F - 0.6 F
#
#     1.0 R      rabbits have babies
#     -0.5 R F   foxes meet and eat rabbits
#     0.2 R F    well-fed foxes have babies
#     -0.6 F     foxes die
#
# 1. Make the data: start R = 5, F = 1, 200 points in 20 time units.
#    Plot R and F against t.
# 2. Estimate dR/dt and dF/dt with np.gradient. Run PySR once per equation,
#    with input (R, F). Did it find the equations above?
# 3. Solve the found system from the first data point up to t = 60 and
#    compare with the true one.
# 4. Measure for a shorter time: 10, then 5 time units, with the same 10 points
#    per time unit. Does PySR still find the equations? Plot F against R for
#    the data you gave it: can you see why?

# Your solution: Exercise 2
