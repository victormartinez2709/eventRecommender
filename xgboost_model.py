"""
Module 5: XGBoost tab.

    python xgboost_model.py      (after labeled_data.py from Module 3)
    (needs the xgboost package: pip install xgboost)

The file is not called xgboost.py on purpose: a script with that name would
hide the xgboost package from itself.

Same labeled events, the same 11 numeric columns and the same training /
testing split as the AdaBoost and GradientBoosting tabs. XGBoost needs numbers,
so the weekday (a category) is one-hot encoded into 7 columns of 0/1.
The label is coded 1 = electronic, 0 = not electronic.

Inside the training set, 20% of the events are held out as a validation set
for early stopping. The tree depth and the two penalties (lambda on large leaf
weights, gamma on every extra leaf) are chosen with 5-fold cross validation on
the training set, with early stopping inside each fold. The testing set is
used once, at the end.
"""

import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

FIGS = "assets/figures/xgboost/"
DATA3 = "exports/module3/"
DATA4 = "exports/module4/"
DATA5 = "exports/module5/"
BLUE, ORANGE = "#2a78d6", "#eb6834"
NAMES = ["electronic", "not_electronic"]
DAYS = {0: "sun", 1: "mon", 2: "tue", 3: "wed", 4: "thu", 5: "fri", 6: "sat"}
DEPTHS = [1, 2, 3, 4, 6]
LAMBDAS = [0, 1, 10, 50]
GAMMAS = [0, 0.5, 2]
RATE = 0.05          #learning rate (eta), kept small so early stopping can find the right number of trees
MAX_TREES = 2000
PATIENCE = 50        #stop when the validation log-loss has not improved for 50 trees


def table_image(df, title, path, width=13, fontsize=8):
    fig, ax = plt.subplots(figsize=(width, 0.3 * len(df) + 1))
    ax.axis("off")
    tbl = ax.table(cellText=df.astype(object).values, colLabels=df.columns, cellLoc="left", bbox=[0, 0, 1, 1])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(fontsize)
    ax.set_title(title, fontsize=11, weight="bold")
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def booster(depth, lam, gamma):
    return xgb.XGBClassifier(n_estimators=MAX_TREES, learning_rate=RATE, max_depth=depth, reg_lambda=lam,
                             gamma=gamma, objective="binary:logistic", eval_metric="logloss",
                             early_stopping_rounds=PATIENCE, random_state=42)


df = pd.read_csv(DATA3 + "events_labeled.csv")

#one-hot encoding: the weekday becomes 7 columns of 0/1
day = df["weekday"].map(DAYS)
onehot = pd.get_dummies(day, prefix="day").astype(int)[["day_" + d for d in DAYS.values()]]
X = pd.concat([df[["start_hour", "lineup_size", "lead_time_days", "month"]], onehot], axis=1)
print("X:", X.shape, " dtypes:", X.dtypes.unique())

before = df.head(6)[["start_hour", "weekday", "lineup_size", "lead_time_days", "month", "label"]].copy()
before.insert(2, "day", day.head(6))
table_image(before, "Before: weekday is a category, the label is text", FIGS + "onehot_before.png", width=9)
after = X.head(6).assign(electronic=(df["label"].head(6) == "electronic").astype(int))
table_image(after, "After: only numbers (7 day columns of 0/1, label 1 = electronic)", FIGS + "onehot_after.png",
            width=14)

#training and testing sets: disjoint, 70% / 30%, split on the text label exactly as in Modules 3 and 4
X_train, X_test, lab_train, lab_test = train_test_split(X, df["label"], test_size=0.3, random_state=42,
                                                        stratify=df["label"])
assert (X_test.index == pd.read_csv(DATA4 + "ada_test.csv", index_col=0).index).all()
y_train = (lab_train == "electronic").astype(int)
y_test = (lab_test == "electronic").astype(int)

#a validation set for early stopping, taken out of the training set (20%)
X_fit, X_val, y_fit, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42, stratify=y_train)
print("fit:", X_fit.shape, " validation:", X_val.shape, " test:", X_test.shape)
print("overlaps:", len(set(X_fit.index) & set(X_val.index)), len(set(X_train.index) & set(X_test.index)))
role = pd.Series("fit", index=X_train.index)
role[X_val.index] = "validation"
X_train.assign(electronic=y_train, set=role).to_csv(DATA5 + "xgb_train.csv")
X_test.assign(electronic=y_test).to_csv(DATA5 + "xgb_test.csv")
table_image(X_fit.assign(electronic=y_fit).head(6).reset_index(),
            f"Training set, part used to grow the trees (first 6 of {len(X_fit)})",
            FIGS + "train_sample.png", width=16, fontsize=7.5)
table_image(X_val.assign(electronic=y_val).head(6).reset_index(),
            f"Training set, part held out for early stopping (first 6 of {len(X_val)})",
            FIGS + "validation_sample.png", width=16, fontsize=7.5)
table_image(X_test.assign(electronic=y_test).head(6).reset_index(), f"Testing set (first 6 of {len(X_test)})",
            FIGS + "test_sample.png", width=16, fontsize=7.5)

#tuning: 5-fold CV on the training set; in each fold the held-out fifth is the early-stopping set
folds = StratifiedKFold(5, shuffle=True, random_state=42)
rows = []
for depth in DEPTHS:
    for lam in LAMBDAS:
        for gamma in GAMMAS:
            accs, losses, stops = [], [], []
            for tr, va in folds.split(X_train, y_train):
                m = booster(depth, lam, gamma)
                m.fit(X_train.iloc[tr], y_train.iloc[tr], eval_set=[(X_train.iloc[va], y_train.iloc[va])],
                      verbose=False)
                p = m.predict_proba(X_train.iloc[va])[:, 1]
                accs.append(accuracy_score(y_train.iloc[va], p > 0.5))
                losses.append(log_loss(y_train.iloc[va], p))
                stops.append(m.best_iteration + 1)
            rows.append({"max_depth": depth, "lambda": lam, "gamma": gamma, "cv_accuracy": np.mean(accs),
                         "cv_logloss": np.mean(losses), "trees_at_stop": np.mean(stops)})
cv = pd.DataFrame(rows)
cv.round(4).to_csv(DATA5 + "xgb_cv_results.csv", index=False)
print("\n" + cv.round(3).to_string(index=False))

#chosen by the lowest validation log-loss (same rule as the GradientBoosting tab)
best = cv.loc[cv["cv_logloss"].idxmin()]
best_depth, best_lam, best_gamma = int(best["max_depth"]), best["lambda"], best["gamma"]
print(f"\nchosen: max_depth {best_depth}, lambda {best_lam:g}, gamma {best_gamma:g} "
      f"(CV accuracy {best['cv_accuracy']:.3f}, log-loss {best['cv_logloss']:.3f}, "
      f"about {best['trees_at_stop']:.0f} trees)")

#validation accuracy and log-loss for each depth and lambda (gamma at the chosen value)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
cols = ["#b9b9b9", "#5ba3e6", BLUE, ORANGE]
for lam, col in zip(LAMBDAS, cols):
    part = cv[(cv["lambda"] == lam) & (cv["gamma"] == best_gamma)]
    axes[0].plot(part["max_depth"], part["cv_accuracy"], marker="o", color=col, label=f"lambda = {lam}")
    axes[1].plot(part["max_depth"], part["cv_logloss"], marker="o", color=col, label=f"lambda = {lam}")
for ax in axes:
    ax.set_xlabel("max_depth (depth of each tree)")
    ax.set_xticks(DEPTHS)
    ax.scatter([best_depth], [best["cv_accuracy"] if ax is axes[0] else best["cv_logloss"]], s=140,
               facecolors="none", edgecolors="k", zorder=5)
axes[0].set_ylabel("validation accuracy (5-fold CV)")
axes[1].set_ylabel("validation log-loss (5-fold CV), lower is better")
axes[0].set_title("Validation accuracy")
axes[1].set_title("Validation log-loss")
axes[0].legend(fontsize=8)
fig.suptitle(f"Tuning the depth and lambda (gamma = {best_gamma:g}, learning rate {RATE}, "
             f"early stopping in every fold); circle = chosen", fontsize=10)
fig.tight_layout()
fig.savefig(FIGS + "tuning_depth_lambda.png", dpi=160, bbox_inches="tight")
plt.close(fig)

#gamma at the chosen depth and lambda
part = cv[(cv["max_depth"] == best_depth) & (cv["lambda"] == best_lam)]
print("\ngamma at the chosen depth and lambda:\n", part.round(3).to_string(index=False))

#the chosen model: grown on the fit part, stopped early on the validation part
#(XGBoost watches the last set in eval_set for early stopping, here the validation set)
model = booster(best_depth, best_lam, best_gamma)
model.fit(X_fit, y_fit, eval_set=[(X_fit, y_fit), (X_val, y_val)], verbose=False)
hist = model.evals_result()
stop = model.best_iteration + 1
train_curve = np.array(hist["validation_0"]["logloss"])
val_curve = np.array(hist["validation_1"]["logloss"])
print(f"\nearly stopping: best validation log-loss {val_curve[stop - 1]:.3f} at tree {stop}, "
      f"training stopped after {len(val_curve)} trees")

plt.figure(figsize=(8, 4.2))
plt.plot(np.arange(1, len(train_curve) + 1), train_curve, color=BLUE, label="training (fit part)")
plt.plot(np.arange(1, len(val_curve) + 1), val_curve, color=ORANGE, label="validation (held out)")
plt.axvline(stop, color="k", lw=1, ls="--")
plt.axvspan(stop, len(val_curve), color="#eeeeee", zorder=0)
plt.text(stop + 2, val_curve.max() - 0.01, f"best: tree {stop}\n{PATIENCE} more trees\nwithout improving,\nthen stop",
         fontsize=8, va="top")
plt.xlabel("number of trees")
plt.ylabel("log-loss (lower is better)")
plt.title("Early stopping on the validation set")
plt.legend(fontsize=8, loc="lower left")
plt.savefig(FIGS + "early_stopping.png", dpi=160, bbox_inches="tight")
plt.close()

prob = model.predict_proba(X_test)[:, 1]
pred = (prob > 0.5).astype(int)
acc = accuracy_score(y_test, pred)
auc = roc_auc_score(y_test, prob)
print(f"\nXGBoost ({stop} trees, depth {best_depth}, lambda {best_lam:g}, gamma {best_gamma:g}): "
      f"train accuracy {accuracy_score(y_fit, model.predict(X_fit)):.3f}, "
      f"validation accuracy {accuracy_score(y_val, model.predict(X_val)):.3f}, "
      f"test accuracy {acc:.3f}, ROC AUC {auc:.3f}")
cm = confusion_matrix(y_test, pred, labels=[1, 0])
print(cm)
pd.DataFrame({"electronic": y_test, "p_electronic": prob.round(4), "pred": pred},
             index=X_test.index).to_csv(DATA5 + "xgb_test_predictions.csv")

fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay(cm, display_labels=NAMES).plot(cmap="Blues", colorbar=False, ax=ax)
ax.set_title(f"XGBoost, {stop} trees of depth {best_depth}\naccuracy {acc:.2f}")
fig.savefig(FIGS + "confusion_matrix.png", dpi=160, bbox_inches="tight")
plt.close(fig)

#tree 1 by hand: leaf weight w = -G / (H + lambda), times the learning rate
#g = p - y and h = p(1 - p) for every event in the leaf, with p from the starting score
base = float(json.loads(model.get_booster().save_config())["learner"]["learner_model_param"]["base_score"])
leaf = model.get_booster().predict(xgb.DMatrix(X_fit), pred_leaf=True)[:, 0]
dump = model.get_booster().get_dump(dump_format="json")[0]


def leaves(node, out):
    if "leaf" in node:
        out[node["nodeid"]] = node["leaf"]
    for child in node.get("children", []):
        leaves(child, out)
    return out


xgb_leaf = leaves(json.loads(dump), {})
g = base - y_fit.values
h = np.full(len(y_fit), base * (1 - base))
rows = []
for k in sorted(np.unique(leaf)):
    G, H = g[leaf == k].sum(), h[leaf == k].sum()
    rows.append({"leaf": int(k), "events": int((leaf == k).sum()), "electronic": int(y_fit[leaf == k].sum()),
                 "G": round(G, 2), "H": round(H, 2), "-G/H (lambda 0)": round(-G / H, 3),
                 f"-G/(H+{best_lam:g})": round(-G / (H + best_lam), 3),
                 f"x {RATE} (by hand)": round(RATE * -G / (H + best_lam), 4),
                 "xgboost": round(xgb_leaf[int(k)], 4)})
hand = pd.DataFrame(rows)
print(f"\nstarting score p = {base:.3f}")
print("tree 1:", json.loads(dump)["split"], "<", json.loads(dump)["split_condition"])
print(hand.to_string(index=False))
hand.to_csv(DATA5 + "xgb_tree1_by_hand.csv", index=False)

#feature importance: each feature's share of the total gain of its splits, counted only in the kept
#trees (the booster also holds the trees grown after the best one, before training stopped)
kept = model.get_booster()[:stop]
gain = pd.Series(kept.get_score(importance_type="total_gain")).reindex(X.columns).fillna(0)
weight = pd.Series(kept.get_score(importance_type="weight")).reindex(X.columns).fillna(0)
total = gain / gain.sum()
print("\nshare of the total gain:\n", total.sort_values(ascending=False).round(3).to_string())
print("number of splits on each feature:", weight.astype(int).sort_values(ascending=False).to_dict())
imp = total.sort_values()
plt.figure(figsize=(6.5, 4))
plt.barh(imp.index, imp.values, color=BLUE)
plt.xlabel("share of the total gain")
plt.title("Which features the XGBoost trees rely on")
plt.savefig(FIGS + "feature_importance.png", dpi=160, bbox_inches="tight")
plt.close()

pd.DataFrame([{"max_depth": best_depth, "lambda": best_lam, "gamma": best_gamma, "learning_rate": RATE,
               "trees": stop, "test_accuracy": acc, "roc_auc": auc}]).to_csv(DATA5 + "xgb_chosen.csv", index=False)
