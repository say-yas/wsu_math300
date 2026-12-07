"""
PySR: rules for the building blocks
===================================

What this script is about
-------------------------
PySR searches for a formula that fits data, built from blocks we choose
(+, *, sin, ...). Here we learn to
1. give PySR a power block "^", for powers like x^0.8 that cannot be built
   from square roots,
2. stop PySR from building formulas we do not want, with constraints (how big
   each argument of a block may be) and nested_constraints (which functions
   may go inside which),
3. read the results table and pick the formula with the highest score,
4. use the picked formula to predict and extrapolate outside the data.

The hidden formula is   y = 3 x^0.8 + sin(2x),   for 0 <= x <= 5.

How to run
----------
    pip install pysr
    python pysr_constraints.py

Each PySR search takes a few minutes. Every plot opens in a window;
close it to let the script continue.
"""

import numpy as np
import matplotlib.pyplot as plt
import sympy as sp
from pysr import PySRRegressor


# =============================================================================
# 1. Data from a hidden formula
# =============================================================================
# x^0.8 only makes sense for x >= 0 (0^0.8 = 0), so x runs from 0 to 5.
# 0.8 = 4/5 cannot be built from sqrt (that only gives halves, quarters, ...),
# so PySR needs a power block "^"  (a ^ b = a to the power b).

def f_true(x):
    """The hidden formula that PySR should find."""
    return 3 * x**0.8 + np.sin(2 * x)


x = np.linspace(0, 5, 100)
X = x.reshape(-1, 1)            # PySR wants one column per variable: (100,) -> (100, 1)
y = f_true(x)

fig, ax = plt.subplots(figsize=(5, 4))
ax.plot(x, y, "k.")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_title("Data")
plt.show()


# =============================================================================
# 2. Rules for the building blocks
# =============================================================================
# Blocks: + - * / ^ and the functions sin and exp. (The true formula does not
# use exp, but in real problems we do not know which blocks are needed.)
#
# Without rules PySR may build formulas such as
#     sin(sin(x)), exp(exp(x))     a function inside itself
#     sin(exp(x)), exp(sin(x))     one function inside another
#     x ^ sin(x), x ^ (0.3 * x)    an exponent that is itself a formula
# We do not want these: they rarely describe a real process, they are hard to
# read, they can fit the data but predict badly outside it, and PySR wastes
# time trying them.
#
# constraints: maximum size (complexity = number of nodes) of each argument.
#     "^": (-1, 1)   base: any size (-1 = no limit); exponent: size 1, i.e. one
#                    number or one variable.  x^0.8 is allowed, x^sin(x) is not.
#                    (x^x is still allowed: x is a single node.)
#     "sin": 5       would allow at most 5 nodes inside sin (not used here).
#     A binary block gets a pair (left, right); a unary block gets one number.
#
# nested_constraints: {outer: {inner: n}} means "inside outer, inner may
# appear at most n times"; 0 forbids it. Blocks not listed have no limit.
#     "sin": {"sin": 0, "exp": 0}   no sin and no exp inside a sin
#     "exp": {"exp": 0, "sin": 0}   no exp and no sin inside an exp
# Products such as exp(-x) * sin(x) are still allowed: nothing is inside anything.
#
# All settings go into one dictionary so they can be reused:
# PySRRegressor(**settings) is the same as typing every setting by hand.

settings = dict(
    binary_operators=["+", "-", "*", "/", "^"],
    unary_operators=["sin", "exp"],
    constraints={"^": (-1, 1)},
    nested_constraints={
        "sin": {"sin": 0, "exp": 0},
        "exp": {"exp": 0, "sin": 0},
    },
    niterations=100,
)

model = PySRRegressor(**settings)
model.fit(X, y, variable_names=["x"])     # variable_names: write "x" instead of "x0"


# =============================================================================
# 3. Picking a formula by its score
# =============================================================================
# model.equations_ holds the best formula PySR found for each size:
#     complexity : number of nodes (operators, variables and numbers)
#     loss       : mean squared error on the data (smaller = better fit)
#     score      : how much the loss dropped compared with the previous,
#                  smaller formula. Big score = a few extra nodes bought a
#                  much better fit.

eqs = model.equations_
print(eqs[["complexity", "loss", "score", "equation"]].to_string())

# Look for the "elbow": the size where the loss falls off a cliff and then
# stays flat. The highest point of the score plot is the elbow.
fig, axs = plt.subplots(1, 2, figsize=(10, 4))

axs[0].semilogy(eqs["complexity"], eqs["loss"], "o-")
axs[0].set_xlabel("complexity")
axs[0].set_ylabel("loss (log scale)")
axs[0].set_title("Loss against complexity")

axs[1].plot(eqs["complexity"], eqs["score"], "o-")
axs[1].set_xlabel("complexity")
axs[1].set_ylabel("score")
axs[1].set_title("Score against complexity")

plt.tight_layout()
plt.show()

# Pick the row with the highest score
# (the same as PySRRegressor(..., model_selection="score")).
row = eqs["score"].idxmax()
print("picked row", row, " complexity", eqs.loc[row, "complexity"])

# model.sympy(row) gives the formula as a SymPy expression.
# nsimplify turns almost-exact numbers into exact ones (0.79998 -> 4/5).
found = model.sympy(row)
clean = sp.nsimplify(found, tolerance=1e-3, rational=True)
print("found formula:", clean)

# If simplify(found - true) is 0, the two formulas are the same.
xs = sp.Symbol("x")                                  # same name we gave PySR
true_expr = 3 * xs**sp.Rational(4, 5) + sp.sin(2 * xs)
print("found - true =", sp.simplify(clean - true_expr))

# A note on the number e:
# PySR only finds decimal numbers, so e never appears by name. It shows up as
# 2.7182817 (or 0.36787945 for 1/e, 7.389056 for e^2). In Python, np.e is also
# just the float 2.718281828459045. Because "^" is a building block, PySR can
# write e^(-0.1 t) as  2.7182817 ^ (t * -0.1)  instead of  exp(t * -0.1),
# or even as  0.9048374 ^ t  (= e^-0.1 to the power t). These are the same
# function written differently. nsimplify will not turn such numbers into e,
# so when you see a strange decimal, ask whether it could be e, 1/e or a power of e.


# =============================================================================
# 4. Predict and extrapolate
# =============================================================================
# model.predict(X_new, index=row) evaluates the formula of row `row` at new
# points. We trained on 0 <= x <= 5; here we look up to x = 12.

x_far = np.linspace(0, 12, 300)
X_far = x_far.reshape(-1, 1)

fig, ax = plt.subplots(figsize=(8, 5))
ax.axvspan(0, 5, color="0.9", label="training data range")
ax.plot(x, y, "k.", label="data")
ax.plot(x_far, f_true(x_far), "k-", lw=3, alpha=0.3,
        label="true: $" + sp.latex(true_expr) + "$")
ax.plot(x_far, model.predict(X_far, index=row), "--", lw=2,
        label="PySR: $" + model.latex(row, precision=2) + "$")
ax.set_ylim(-2, 25)
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.legend(fontsize=9, loc="upper left")
plt.show()

# The same in numbers: predictions at a few points outside the data.
x_new = np.array([6.0, 8.0, 10.0, 12.0])
y_pred = model.predict(x_new.reshape(-1, 1), index=row)

print(f"{'x':>5s} {'true':>8s} {'PySR':>8s}")
for xi, yi in zip(x_new, y_pred):
    print(f"{xi:5.1f} {f_true(xi):8.2f} {yi:8.2f}")

# The picked formula has the right shape (x^0.8 plus a wave), so it keeps
# working far from the data: it captured the rule, not just the points.


# =============================================================================
# Exercise: a swing slowing down
# =============================================================================
# A child on a swing is pushed once and then left alone. Air and friction
# slowly take the energy away. The angle of the swing (in degrees) after
# t seconds is
#
#     theta(t) = 20 * exp(-0.1 t) * sin(1.5 t)
#
# You measured it for the first 20 seconds.
#
# 1. Make the data and plot it. Run PySR with the `settings` from Section 2.
#    Plot loss and score against complexity, pick the row with the highest
#    score and clean it with nsimplify. Is it the formula above?
#    (Read the note on e in Section 3 if you see strange decimals or a "^".)
# 2. Extrapolate to t = 40 s and plot your formula with the true curve.
#    What angle does it predict at t = 30 s?
# 3. Start with N = 100 points. Run PySR again with fewer points:
#    N = 80, 40, then 20, in the same 20 seconds. How does the table change?
#    Does PySR still find the formula? Plot the points you gave it together
#    with the true curve: can you see why?
#
# Help:
#     data         N = 100
#                  t = np.linspace(0, 20, N)
#                  theta = 20 * np.exp(-0.1 * t) * np.sin(1.5 * t)
#     one column   T_in = t.reshape(-1, 1)
#     run          model = PySRRegressor(**settings)
#                  model.fit(T_in, theta, variable_names=["t"])
#     pick, clean  row = model.equations_["score"].idxmax()
#                  sp.nsimplify(model.sympy(row), tolerance=1e-3, rational=True)
#     extrapolate  t_far = np.linspace(0, 40, 400)
#                  model.predict(t_far.reshape(-1, 1), index=row)
#     fewer points change N (80, 40, 20) and run everything again

# Your solution
