# # PySR, part 2: choosing a formula and extrapolating


# %pip install pysr


import numpy as np
import matplotlib.pyplot as plt
import sympy as sp
from pysr import PySRRegressor


# ## 1. Data from a hidden formula
#
# $$y = 2\sin(2x) + x^{3/2}$$
#
# $x^{3/2}$ is a **fractional power**. It only makes sense for $x \ge 0$, so we use $x$ from 0 to 5.
# PySR has no "power 1.5" block, but $x^{3/2} = x\sqrt{x}$, so we give it `sqrt`.


def f_true(x):
    return 2 * np.sin(2 * x) + x**1.5

x = np.linspace(0, 5, 100)
X = x.reshape(-1, 1)            # shape (100,) -> (100, 1)
y = f_true(x)

fig, ax = plt.subplots(figsize=(5, 4))
ax.plot(x, y, "k.")
ax.set_xlabel("x")
ax.set_ylabel("y")
plt.show()


# ## 2. Search for the formula
#
# This takes a few minutes.
#
# New: `variable_names=["x"]` makes PySR write `x` instead of `x0`.


model = PySRRegressor(
    binary_operators=["+", "-", "*", "/"],
    unary_operators=["sin", "sqrt"],
    niterations=100,
)
model.fit(X, y, variable_names=["x"])


# ## 3. The table: complexity, loss, score
#
# - `complexity`: number of nodes (operators, variables and numbers) in the formula.
# - `loss`: mean squared error. Smaller means a better fit.
# - `score`: **how much the loss dropped** compared with the previous, smaller formula.
#   A big score means "a few extra nodes bought a much better fit".


eqs = model.equations_
eqs[["complexity", "loss", "score", "equation"]]


# The table is easier to read as a plot. We use a **log scale** for the loss, because it goes from about 10 down to about 0.000000000001.


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

ax1.semilogy(eqs["complexity"], eqs["loss"], "o-")
ax1.set_xlabel("complexity")
ax1.set_ylabel("loss (log scale)")
ax1.set_title("Loss gets smaller as formulas grow")

ax2.bar(eqs["complexity"], eqs["score"])
ax2.set_xlabel("complexity")
ax2.set_ylabel("score")
ax2.set_title("Score: the big drop")

plt.tight_layout()
plt.show()


# Look for the **elbow** in the left plot: the point where the loss falls off a cliff and then stays flat.
# Formulas after the elbow are bigger but hardly better. The tall bar on the right is the same point.


# ## 4. How to pick one formula
#
# There are several reasonable rules:
#
# | rule | idea | code |
# |---|---|---|
# | **accuracy** | smallest loss, whatever the size | `eqs["loss"].idxmin()` |
# | **score** | the biggest drop (the elbow) | `eqs["score"].idxmax()` |
# | **best** (PySR's default) | biggest score among formulas with loss at most 1.5 × the smallest loss | see below |
# | **good enough** | the *simplest* formula whose loss is below a target you choose | see below |


row_accuracy = eqs["loss"].idxmin()
row_score = eqs["score"].idxmax()

threshold = 1.5 * eqs["loss"].min()
row_best = eqs[eqs["loss"] <= threshold]["score"].idxmax()

target = 1e-6                        # "good enough" loss
good = eqs[eqs["loss"] < target]     # all rows below the target
if len(good) > 0:
    row_enough = good.index[0]       # the first one is the simplest
else:
    print("No formula reached the target. Using the most accurate one instead.")
    row_enough = row_accuracy

for name, row in [("accuracy", row_accuracy), ("score", row_score),
                  ("best", row_best), ("good enough", row_enough)]:
    print(f"{name:12s} row {row:2d}  complexity {eqs.loc[row, 'complexity']:2d}  {eqs.loc[row, 'equation']}")


# `model.sympy()` uses the **best** rule. You can change the rule when you create the model,
# e.g. `PySRRegressor(..., model_selection="accuracy")`.
#
# **Why "best" can go wrong:** with perfect data, many rows have a loss near $10^{-13}$. These tiny numbers are just
# rounding error, so "1.5 × the smallest loss" picks among them almost at random.
# The **good enough** rule avoids this: you decide what "small" means.
# If no formula reaches the target, the search did not find the exact formula: try a larger `niterations`.
#
# From now on we use one row. Change it to try another.


row = row_enough


# ## 5. The formula in SymPy
#
# `model.sympy(row)` gives a SymPy expression. Then we can:
# - **clean** them into exact numbers with `sp.nsimplify` (1.9999998 → 2, 0.5 → 1/2),
# - **compare** with the true formula: if `simplify(found - true)` is 0, they are the same.


found = model.sympy(row)
found


clean = sp.nsimplify(found, tolerance=1e-3, rational=True)
clean


xs = sp.Symbol("x")                                    # the same name we gave PySR
true_expr = 2 * sp.sin(2 * xs) + xs**sp.Rational(3, 2)

print("found - true =", sp.simplify(clean - true_expr))


# `model.predict(X, index=row)` evaluates the formula in row `row`. We plot three of them:
# one **just before** the elbow, the **chosen** one, and the **most accurate** one.
# The legend shows each formula, written in LaTeX with `model.latex(r)`.


rows_to_plot = [max(row_score - 1, 0), row, row_accuracy]

fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(x, y, "k.", label="data")
for r in rows_to_plot:
    ax.plot(x, model.predict(X, index=r), lw=2,
            label=f"c={eqs.loc[r, 'complexity']}: " + "$" + model.latex(r) + "$")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.legend(fontsize=9)
plt.show()


# Inside the data, the last two curves look **identical**. So how do we tell them apart? Look outside the data.


# ## 6. Extrapolation: predicting outside the data
#
# We trained on $0 \le x \le 5$. What happens at $x = 12$?


x_far = np.linspace(0, 12, 300)
X_far = x_far.reshape(-1, 1)

coeffs = np.polyfit(x, y, 7)

fig, ax = plt.subplots(figsize=(8, 5))
ax.axvspan(0, 5, color="0.9", label="training data range")
ax.plot(x, y, "k.", label="data")
ax.plot(x_far, f_true(x_far), "k-", lw=3, alpha=0.3, label="true: " + "$" + sp.latex(true_expr) + "$")
ax.plot(x_far, model.predict(X_far, index=row), "--", lw=2, label="PySR: " + "$" + model.latex(row) + "$")
ax.plot(x_far, model.predict(X_far, index=max(row_score - 1, 0)), ":", lw=2, label="PySR, too simple")
ax.set_ylim(-5, 50)
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.legend(fontsize=9, loc="upper left")
plt.show()


x_test = np.array([[10.0]])
print("true      :", f_true(10.0))
print("PySR      :", model.predict(x_test, index=row)[0])
print("polynomial:", np.polyval(coeffs, 10.0))


# The **right formula** keeps working
# far away, because it captured the *rule*, not just the shape of the points. This is the main reason to search for formulas.


# ## Summary
#
# | task | code |
# |---|---|
# | name the variables | `model.fit(X, y, variable_names=["x"])` |
# | table with scores | `model.equations_[["complexity", "loss", "score", "equation"]]` |
# | loss against complexity | `ax.semilogy(eqs["complexity"], eqs["loss"], "o-")` |
# | row with smallest loss | `eqs["loss"].idxmin()` |
# | row at the elbow | `eqs["score"].idxmax()` |
# | simplest row that is good enough | `eqs[eqs["loss"] < target].index[0]` |
# | change PySR's rule | `PySRRegressor(..., model_selection="accuracy")` |
# | evaluate a given row | `model.predict(X, index=row)` |
# | clean up the numbers | `sp.nsimplify(model.sympy(row), tolerance=1e-3, rational=True)` |
# | formula as a legend label | `"$" + model.latex(row) + "$"` |
# | compare with the truth | `sp.simplify(found - true_expr)` |
#
# ## Help for the exercise
#
# | task | code |
# |---|---|
# | data | `t = np.linspace(0, 30, 100)`, `temp = 20 + 70 * np.exp(-0.05 * t)` |
# | one column per variable | `T_in = t.reshape(-1, 1)` |
# | building blocks | `PySRRegressor(binary_operators=["+", "-", "*", "/"], unary_operators=["exp"], niterations=100)` |
# | run the search | `model.fit(T_in, temp, variable_names=["t"])` |
# | table | `eqs = model.equations_`, `eqs[["complexity", "loss", "score", "equation"]]` |
# | loss against complexity | `ax.semilogy(eqs["complexity"], eqs["loss"], "o-")` |
# | pick a row | `eqs["loss"].idxmin()`, `eqs["score"].idxmax()`, `eqs[eqs["loss"] < target].index[0]` |
# | clean formula | `sp.nsimplify(model.sympy(row), tolerance=1e-3, rational=True)` |
# | true formula in SymPy | `ts = sp.Symbol("t")`, `true_expr = 20 + 70 * sp.exp(-sp.Rational(1, 20) * ts)` |
# | compare | `sp.simplify(clean - true_expr)` |
# | plot with formula label | `ax.plot(t, model.predict(T_in, index=row), label="$" + model.latex(row) + "$")` |
# | extrapolate | `t_far = np.linspace(0, 120, 300)`, `model.predict(t_far.reshape(-1, 1), index=row)` |
# | value after 2 hours | `model.predict(np.array([[120.0]]), index=row)` |
# | when is it 40 °C? | `t_far[np.argmin(np.abs(model.predict(t_far.reshape(-1, 1), index=row) - 40))]` |
#
# ## Exercise: a cooling cup of coffee
#
# A cup of coffee at 90 °C cools down in a room at 20 °C. Its temperature after $t$ minutes is
#
# $$T(t) = 20 + 70 e^{-0.05 t}$$
#
# - Make 100 points for the first 30 minutes and plot the data.
# - Run PySR with `exp` as a building block and `variable_names=["t"]`.
# - Plot loss and score against complexity. Which row would you pick with each rule (accuracy, score, best, good enough)?
# - Write your formula with `sp.nsimplify`. Is it the same as $20 + 70 e^{-0.05 t}$?
# - Plot your formula against the true curve, with the formula as the legend label.
# - **Extrapolate:** plot up to $t = 120$ minutes. What temperature does your formula predict after 2 hours? When does the coffee reach 40 °C?


# Your solution
