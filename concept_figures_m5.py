"""
Module 5: illustrations for the Overview sections of the GradientBoosting and
XGBoost tabs, and the final version of the Introduction's Figure 2. Like concept_figures.py (Modules 2-4), they use small made-up
data on purpose: they explain the methods.

    python concept_figures_m5.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.datasets import make_classification
from sklearn.metrics import mean_squared_error
from sklearn.tree import DecisionTreeRegressor

BLUE, ORANGE = "#2a78d6", "#eb6834"
GB = "assets/figures/gradientboosting/"
XG = "assets/figures/xgboost/"


def save(path):
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()


#---------------------------------------------------------------- GradientBoosting
#a running sum of small trees (GradientBoosting, Figure 1): made-up points, squared-error loss
rng = np.random.default_rng(3)
x = np.sort(rng.uniform(0, 10, 40))
y = 2 + np.sin(x) + 0.15 * x + rng.normal(0, 0.25, 40)
X = x.reshape(-1, 1)
grid = np.linspace(0, 10, 400).reshape(-1, 1)
nu = 0.5

F = np.full(40, y.mean())
Fg = np.full(400, y.mean())
models = []
for m in range(100):
    h = DecisionTreeRegressor(max_depth=1).fit(X, y - F)
    models.append(h)
    F = F + nu * h.predict(X)
    Fg = Fg + nu * h.predict(grid)
    if m == 0:
        F1, F1g = F.copy(), Fg.copy()
    if m == 9:
        F10g = Fg.copy()

fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), sharey=False)
a, b, c, d = axes
a.scatter(x, y, s=14, color="k")
a.axhline(y.mean(), color=ORANGE, lw=2)
for xi, yi in zip(x, y):
    a.plot([xi, xi], [y.mean(), yi], color="#999999", lw=0.8)
a.set_title(f"Start: F0 = mean of y = {y.mean():.2f}\ngrey lines = residuals y - F0", fontsize=9)
r0 = y - y.mean()
b.scatter(x, r0, s=14, color="#777777")
b.plot(grid, models[0].predict(grid), color=BLUE, lw=2)
b.axhline(0, color="k", lw=0.6)
b.set_title("Tree 1 is fit to the residuals\n(a stump: one split, two leaf values)", fontsize=9)
c.scatter(x, y, s=14, color="k")
c.axhline(y.mean(), color=ORANGE, lw=1, ls="--")
c.plot(grid, F1g, color=BLUE, lw=2)
c.set_title(f"F1 = F0 + {nu} x tree 1\nMSE {mean_squared_error(y, np.full(40, y.mean())):.2f} -> "
            f"{mean_squared_error(y, F1):.2f}", fontsize=9)
d.scatter(x, y, s=14, color="k")
d.plot(grid, F10g, color="#5ba3e6", lw=1.5, label="after 10 trees")
d.plot(grid, Fg, color=BLUE, lw=2, label="after 100 trees")
d.set_title(f"Keep adding trees\nMSE after 100 trees {mean_squared_error(y, F):.2f}", fontsize=9)
d.legend(fontsize=8, loc="lower right")
for ax in axes:
    ax.set_xlabel("x")
fig.tight_layout()
save(GB + "concept_running_sum.png")

#the residual is the negative gradient (GradientBoosting, Figure 2)
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8))
Fs = np.linspace(-1, 5, 200)
yi, Fi = 3.0, 1.0
a.plot(Fs, 0.5 * (yi - Fs) ** 2, color="k")
slope = -(yi - Fi)
a.plot(Fs, 0.5 * (yi - Fi) ** 2 + slope * (Fs - Fi), color=ORANGE, ls="--", lw=1)
a.scatter([Fi], [0.5 * (yi - Fi) ** 2], color=ORANGE, zorder=5)
a.annotate("", xy=(Fi + 1.2, 0.5 * (yi - Fi) ** 2 - 0.05), xytext=(Fi, 0.5 * (yi - Fi) ** 2),
           arrowprops=dict(arrowstyle="->", color=BLUE, lw=2))
a.axvline(yi, color="#999999", lw=0.8)
a.text(yi + 0.05, 4, "y = 3", fontsize=8)
a.set_ylim(-0.2, 5)
a.set_xlabel("current prediction F for one point")
a.set_ylabel("loss")
a.set_title("Squared error L = (y - F)^2 / 2\nslope = -(y - F), so -slope = residual y - F = 2", fontsize=9)
ps = np.linspace(0.01, 0.99, 200)
z = np.log(ps / (1 - ps))
b.plot(z, -np.log(1 / (1 + np.exp(-z))), color="k", label="y = 1 (electronic)")
b.plot(z, -np.log(1 - 1 / (1 + np.exp(-z))), color="#999999", label="y = 0")
zi = 0.0
b.scatter([zi], [np.log(2)], color=ORANGE, zorder=5)
b.annotate("", xy=(zi + 1.0, np.log(2) - 0.5 * 1.0 + 0.02), xytext=(zi, np.log(2)),
           arrowprops=dict(arrowstyle="->", color=BLUE, lw=2))
b.set_xlabel("current log-odds F (p = 1 / (1 + e^-F))")
b.set_ylabel("log-loss")
b.set_title("Log-loss for a yes/no label\n-slope = y - p: at p = 0.5 an electronic event pulls up by 0.5", fontsize=9)
b.legend(fontsize=8)
fig.tight_layout()
save(GB + "concept_negative_gradient.png")

#learning rate and too many trees (GradientBoosting, Figure 3): made-up noisy data, separate validation points
rng = np.random.default_rng(11)
xt = rng.uniform(0, 10, 60)
xv = rng.uniform(0, 10, 300)
f = lambda t: 2 + np.sin(t) + 0.15 * t
yt = f(xt) + rng.normal(0, 0.5, 60)
yv = f(xv) + rng.normal(0, 0.5, 300)
fig, axes = plt.subplots(1, 3, figsize=(14, 3.6), sharey=True)
for ax, rate in zip(axes, [1.0, 0.3, 0.05]):
    Ft, Fv = np.full(60, yt.mean()), np.full(300, yt.mean())
    tr, va = [], []
    for m in range(400):
        h = DecisionTreeRegressor(max_depth=2).fit(xt.reshape(-1, 1), yt - Ft)
        Ft = Ft + rate * h.predict(xt.reshape(-1, 1))
        Fv = Fv + rate * h.predict(xv.reshape(-1, 1))
        tr.append(mean_squared_error(yt, Ft))
        va.append(mean_squared_error(yv, Fv))
    best = int(np.argmin(va))
    ax.plot(np.arange(1, 401), tr, color=BLUE, label="training error")
    ax.plot(np.arange(1, 401), va, color=ORANGE, label="validation error")
    ax.scatter([best + 1], [va[best]], color="k", zorder=5, s=20)
    ax.axhline(0.25, color="#999999", lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_title(f"learning rate {rate}: best at {best + 1} trees\nvalidation MSE {va[best]:.3f}, "
                 f"after 400 trees {va[-1]:.3f}", fontsize=9)
    ax.set_xlabel("number of trees (depth 2), log scale")
axes[0].set_ylabel("mean squared error")
axes[0].text(1.2, 0.27, "noise level", fontsize=7, color="#777777")
axes[0].legend(fontsize=8)
fig.tight_layout()
save(GB + "concept_learning_rate.png")

#---------------------------------------------------------------- XGBoost
#the regularized objective (XGBoost, Figure 1): leaf weight with lambda, split gain with gamma
fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4))
lams = np.linspace(0, 20, 200)
for G, H, col, lab in [(-20.0, 10.0, BLUE, "big leaf: 40 events, all electronic"),
                       (-2.5, 1.25, ORANGE, "small leaf: 5 events, all electronic")]:
    a.plot(lams, -G / (H + lams), color=col, lw=2, label=f"{lab} (G = {G}, H = {H})")
a.set_xlabel("lambda")
a.set_ylabel("best leaf weight  w = -G / (H + lambda)")
a.set_title("Lambda shrinks leaf weights, small leaves the most", fontsize=10)
a.legend(fontsize=8)
a.set_ylim(0, 2.2)


def gain(GL, HL, GR, HR, lam=1.0):
    return 0.5 * (GL ** 2 / (HL + lam) + GR ** 2 / (HR + lam) - (GL + GR) ** 2 / (HL + HR + lam))


splits = {"start after 8 pm?": (-14, 13, 12, 13), "Friday?": (-6, 6, 4, 20), "lineup over 3?": (-2.5, 4, 0.5, 22),
          "month = 12?": (-1.5, 3, -0.5, 23)}
gains = {k: gain(*v) for k, v in splits.items()}
gamma = 1.0
b.barh(list(gains.keys())[::-1], list(gains.values())[::-1],
       color=[BLUE if g > gamma else "#c9c9c9" for g in list(gains.values())[::-1]])
b.axvline(gamma, color=ORANGE, lw=2)
b.text(gamma * 1.1, 0.5, "gamma = 1: a split must gain\nmore than this to be kept", fontsize=8, color=ORANGE,
       va="center")
b.set_xscale("log")
b.set_xlabel("gain of the split (log scale), lambda = 1")
b.set_title("Gamma prunes splits that gain too little", fontsize=10)
fig.tight_layout()
save(XG + "concept_objective.png")

#early stopping (XGBoost, Figure 2): made-up data, fast trees with no penalties
X, yy = make_classification(n_samples=600, n_features=8, n_informative=3, flip_y=0.15, random_state=4)
m = xgb.XGBClassifier(n_estimators=300, learning_rate=0.3, max_depth=4, reg_lambda=0, eval_metric="logloss",
                      random_state=42)
m.fit(X[:300], yy[:300], eval_set=[(X[:300], yy[:300]), (X[300:450], yy[300:450])], verbose=False)
tr = np.array(m.evals_result()["validation_0"]["logloss"])
va = np.array(m.evals_result()["validation_1"]["logloss"])
best = int(np.argmin(va[:60]))
stop = best + 20
plt.figure(figsize=(8, 4))
plt.plot(np.arange(1, 301), tr, color=BLUE, label="training loss")
plt.plot(np.arange(1, 301), va, color=ORANGE, label="validation loss")
plt.axvline(best + 1, color="k", ls="--", lw=1)
plt.axvspan(best + 1, stop + 1, color="#e6e6e6", zorder=0)
plt.text(110, 0.45, f"best validation loss at tree {best + 1};\nwait 20 more trees (patience),\n"
         "no improvement -> stop and\nkeep the model at the best tree", fontsize=8, va="top")
plt.xlabel("number of trees")
plt.ylabel("log-loss")
plt.title("Early stopping: stop adding trees when the validation loss stops improving")
plt.legend(fontsize=8, loc="center right")
save(XG + "concept_early_stopping.png")
#---------------------------------------------------------------- Introduction
#the finished project, in plain words (Introduction, Figure 2). Same layout as the Module 2-4
#version in concept_figures.py, which is left as it was; the boxes now describe each step in
#everyday language, because the Introduction has no technical terms
def box(x, y, text, color):
    plt.text(x, y, text, ha="center", va="center", fontsize=11,
             bbox=dict(boxstyle="round,pad=0.55", fc="white", ec=color, lw=2))


def arrow(x1, y1, x2, y2):
    plt.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color="grey", lw=1.5))


plt.figure(figsize=(12, 3.6))
box(0, 0, "Listings\n(Ticketmaster,\nevery 2 days)", "lightgrey")
box(2.2, 0, "Clean events", "lightgrey")
box(4.6, 0.9, "Venue profiles", "lightgrey")
box(7.2, 0.9, "Which venues\nprogram alike?", BLUE)
box(4.6, -0.9, "Events with known\ngenre + on-sale dates", "lightgrey")
box(7.3, -0.45, "Is it an electronic\nnight?", BLUE)
box(7.3, -1.45, "How early do\ntickets go on sale?", BLUE)
box(10, 0, "Recommend\nshows", "lightgrey")
arrow(0.75, 0, 1.45, 0)
arrow(2.95, 0.1, 3.75, 0.8)
arrow(2.95, -0.1, 3.5, -0.75)
arrow(5.45, 0.9, 6.25, 0.9)
arrow(5.75, -0.75, 6.2, -0.5)
arrow(5.75, -1.05, 6.1, -1.35)
arrow(8.15, 0.8, 9.35, 0.15)
arrow(8.4, -0.4, 9.35, -0.1)
arrow(8.5, -1.4, 9.4, -0.2)
plt.xlim(-0.9, 10.9)
plt.ylim(-2.0, 1.6)
plt.axis("off")
save("assets/figures/intro_pipeline_final.png")
print("done")
