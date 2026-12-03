"""
Module 5: GradientBoosting tab.

    python gradient_boosting.py      (after labeled_data.py from Module 3)

Same labeled events, the same 11 columns and the same training / testing split
as the AdaBoost tab, so the two boosting models are compared on the same 144
test events. The label is coded 1 = electronic, 0 = not electronic.
The learning rate, the tree depth and the number of trees are chosen with
5-fold cross validation on the training set only; the testing set is used
once, at the end.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

FIGS = "assets/figures/gradientboosting/"
DATA3 = "exports/module3/"
DATA4 = "exports/module4/"
DATA5 = "exports/module5/"
BLUE, ORANGE = "#2a78d6", "#eb6834"
NAMES = ["electronic", "not_electronic"]
DAYS = {0: "sun", 1: "mon", 2: "tue", 3: "wed", 4: "thu", 5: "fri", 6: "sat"}
RATES = [0.01, 0.05, 0.1, 0.3, 1.0]
DEPTHS = [1, 2, 3, 4]
MAX_TREES = 500


def table_image(df, title, path, width=13, fontsize=8):
    fig, ax = plt.subplots(figsize=(width, 0.3 * len(df) + 1))
    ax.axis("off")
    tbl = ax.table(cellText=df.astype(object).values, colLabels=df.columns, cellLoc="left", bbox=[0, 0, 1, 1])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(fontsize)
    ax.set_title(title, fontsize=11, weight="bold")
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def gb(lr, depth, n=MAX_TREES):
    return GradientBoostingClassifier(learning_rate=lr, max_depth=depth, n_estimators=n, random_state=42)


df = pd.read_csv(DATA3 + "events_labeled.csv")

#one-hot encoding: the weekday becomes 7 columns of 0/1 (same 11 columns as AdaBoost)
onehot = pd.get_dummies(df["weekday"].map(DAYS), prefix="day").astype(int)[["day_" + d for d in DAYS.values()]]
X = pd.concat([df[["start_hour", "lineup_size", "lead_time_days", "month"]], onehot], axis=1)
print("X:", X.shape)

#training and testing sets: disjoint, 70% / 30% (same split as every supervised tab).
#the split is made on the text label, as in Modules 3 and 4: stratifying on 0/1 instead
#would shuffle differently and give a different testing set
X_train, X_test, lab_train, lab_test = train_test_split(X, df["label"], test_size=0.3, random_state=42,
                                                        stratify=df["label"])
assert (X_test.index == pd.read_csv(DATA4 + "ada_test.csv", index_col=0).index).all()
print("train:", X_train.shape, " test:", X_test.shape, " overlap:", len(set(X_train.index) & set(X_test.index)))
#1 = electronic, 0 = not electronic
y_train = (lab_train == "electronic").astype(int)
y_test = (lab_test == "electronic").astype(int)
X_train.assign(electronic=y_train).to_csv(DATA5 + "gb_train.csv")
X_test.assign(electronic=y_test).to_csv(DATA5 + "gb_test.csv")
table_image(X_train.assign(electronic=y_train).head(6).reset_index(), f"Training set (first 6 of {len(X_train)})",
            FIGS + "train_sample.png", width=16, fontsize=7.5)
table_image(X_test.assign(electronic=y_test).head(6).reset_index(), f"Testing set (first 6 of {len(X_test)})",
            FIGS + "test_sample.png", width=16, fontsize=7.5)

#choosing the learning rate, the depth and the number of trees: 5-fold CV on the training set
folds = StratifiedKFold(5, shuffle=True, random_state=42)
acc_curves, loss_curves, train_curves = {}, {}, {}
for depth in DEPTHS:
    for lr in RATES:
        accs, losses, trains = [], [], []
        for tr, va in folds.split(X_train, y_train):
            m = gb(lr, depth).fit(X_train.iloc[tr], y_train.iloc[tr])
            probs = list(m.staged_predict_proba(X_train.iloc[va]))
            accs.append([accuracy_score(y_train.iloc[va], p[:, 1] > 0.5) for p in probs])
            losses.append([log_loss(y_train.iloc[va], p[:, 1], labels=[0, 1]) for p in probs])
            trains.append([accuracy_score(y_train.iloc[tr], p[:, 1] > 0.5)
                           for p in m.staged_predict_proba(X_train.iloc[tr])])
        acc_curves[(depth, lr)] = np.mean(accs, axis=0)
        loss_curves[(depth, lr)] = np.mean(losses, axis=0)
        train_curves[(depth, lr)] = np.mean(trains, axis=0)
        a = acc_curves[(depth, lr)]
        print(f"depth {depth} rate {lr:<5} best CV accuracy {a.max():.3f} at {a.argmax() + 1:>3} trees, "
              f"after {MAX_TREES}: {a[-1]:.3f}   lowest CV log-loss {loss_curves[(depth, lr)].min():.3f} "
              f"at {loss_curves[(depth, lr)].argmin() + 1}")

#chosen by the lowest validation log-loss: accuracy on a fold of 67 events jumps 1.5 points per event,
#the log-loss changes smoothly
best_depth, best_lr = min(loss_curves, key=lambda k: loss_curves[k].min())
best_n = int(loss_curves[(best_depth, best_lr)].argmin() + 1)
print(f"chosen: depth {best_depth}, learning rate {best_lr}, {best_n} trees")

summary = pd.DataFrame([{"max_depth": d, "learning_rate": lr, "best_cv_accuracy": acc_curves[(d, lr)].max(),
                         "at_trees": acc_curves[(d, lr)].argmax() + 1, "cv_accuracy_500": acc_curves[(d, lr)][-1],
                         "lowest_cv_logloss": loss_curves[(d, lr)].min(),
                         "at_trees_logloss": loss_curves[(d, lr)].argmin() + 1}
                        for (d, lr) in acc_curves])
summary.round(3).to_csv(DATA5 + "gb_cv_summary.csv", index=False)
curves = pd.DataFrame({f"depth{d}_rate{lr}": acc_curves[(d, lr)] for (d, lr) in acc_curves},
                      index=np.arange(1, MAX_TREES + 1))
curves.to_csv(DATA5 + "gb_cv_accuracy_curves.csv", index_label="trees")

#validation log-loss as trees are added (depth 1, every learning rate)
x = np.arange(1, MAX_TREES + 1)
cols = ["#c9c9c9", "#9a9a9a", "#5ba3e6", BLUE, ORANGE]
plt.figure(figsize=(8, 4.3))
for lr, col in zip(RATES, cols):
    plt.plot(x, loss_curves[(best_depth, lr)], lw=1.5, color=col, label=f"learning rate {lr}")
best_loss = loss_curves[(best_depth, best_lr)][best_n - 1]
plt.scatter([best_n], [best_loss], color="k", zorder=5, s=30)
plt.annotate(f"chosen: {best_n} trees, rate {best_lr}", (best_n, best_loss), xytext=(-40, -16),
             textcoords="offset points", fontsize=8)
plt.xscale("log")
plt.ylim(0.48, 0.7)
plt.xlabel("number of trees, log scale")
plt.ylabel("validation log-loss (5-fold CV), lower is better")
plt.title(f"Validation loss as trees are added (trees of depth {best_depth})")
plt.legend(fontsize=8)
plt.savefig(FIGS + "cv_logloss_by_trees.png", dpi=160, bbox_inches="tight")
plt.close()

#training vs validation error as trees are added, for each depth (learning rate fixed at the chosen one)
fig, axes = plt.subplots(1, len(DEPTHS), figsize=(13, 3.6), sharey=True)
for ax, d in zip(axes, DEPTHS):
    ax.plot(x, 1 - train_curves[(d, best_lr)], color=BLUE, lw=1.4, label="training error")
    ax.plot(x, 1 - acc_curves[(d, best_lr)], color=ORANGE, lw=1.4, label="validation error")
    ax.set_xscale("log")
    ax.set_title(f"depth {d}: validation error {1 - acc_curves[(d, best_lr)][-1]:.2f}\nafter {MAX_TREES} trees",
                 fontsize=9)
    ax.set_xlabel("number of trees, log scale")
axes[0].set_ylabel("error = 1 - accuracy")
axes[0].legend(fontsize=8)
fig.suptitle(f"Training and validation error as trees are added (learning rate {best_lr}, 5-fold CV)", fontsize=11)
fig.tight_layout()
fig.savefig(FIGS + "train_vs_validation_error.png", dpi=160, bbox_inches="tight")
plt.close(fig)

#the chosen model, trained on the whole training set and tested once
model = gb(best_lr, best_depth, best_n).fit(X_train, y_train)
prob = model.predict_proba(X_test)[:, 1]
pred = (prob > 0.5).astype(int)
acc = accuracy_score(y_test, pred)
auc = roc_auc_score(y_test, prob)
print(f"\ngradient boosting ({best_n} trees, depth {best_depth}, rate {best_lr}): "
      f"train accuracy {model.score(X_train, y_train):.3f}, test accuracy {acc:.3f}, ROC AUC {auc:.3f}")
print(confusion_matrix(y_test, pred, labels=[1, 0]))

#tree 1 of the chosen model by hand (log-loss): start from the log-odds, fit a small tree to the
#residuals y - p, give each leaf the value sum(residuals) / sum(p(1 - p)), add it times the learning rate
p0 = y_train.mean()
F0 = np.log(p0 / (1 - p0))
r = y_train - p0
h1 = DecisionTreeRegressor(max_depth=best_depth, criterion="friedman_mse", random_state=42).fit(X_train, r)
leaf = h1.apply(X_train)
t1 = model.estimators_[0, 0].tree_
#the tree grown by hand must ask the same questions as scikit-learn's first tree
assert (h1.tree_.feature == t1.feature).all() and np.allclose(h1.tree_.threshold, t1.threshold)
print(f"\ntree 1 by hand: F0 = log({p0:.2f} / {1 - p0:.2f}) = {F0:.3f}, so p = 0.5 and every residual is +/-0.5")
print("tree 1 splits:", [f"{X.columns[t1.feature[i]]} <= {t1.threshold[i]:.2f}" for i in range(t1.node_count)
                         if t1.children_left[i] != -1])
rows = []
for k in np.unique(leaf):
    rk = r[leaf == k]
    value = rk.sum() / (p0 * (1 - p0) * len(rk))
    F1 = F0 + best_lr * value
    p1 = 1 / (1 + np.exp(-F1))
    rows.append({"leaf": k, "events": len(rk), "electronic": int(y_train[leaf == k].sum()),
                 "sum of residuals": round(rk.sum(), 1), "leaf value (by hand)": round(value, 3),
                 "sklearn": round(t1.value[k][0][0], 3), f"F1 = 0 + {best_lr} x value": round(F1, 3),
                 "p1 = P(electronic)": round(p1, 3), "new residual if electronic": round(1 - p1, 3),
                 "new residual if not": round(-p1, 3)})
hand = pd.DataFrame(rows)
print(hand.to_string(index=False))
hand.to_csv(DATA5 + "gb_tree1_by_hand.csv", index=False)

pd.DataFrame({"electronic": y_test, "p_electronic": prob.round(4), "pred": pred},
             index=X_test.index).to_csv(DATA5 + "gb_test_predictions.csv")

#training log-loss and accuracy after 1 tree, 10 trees and all the trees
for n in [1, 10, best_n]:
    p = list(model.staged_predict_proba(X_train))[n - 1][:, 1]
    print(f"after {n:>3} trees: training log-loss {log_loss(y_train, p):.3f}, "
          f"training accuracy {accuracy_score(y_train, p > 0.5):.3f}")

#feature importance: each feature's share of the total squared-error reduction (on the residuals) of its splits
imp = pd.Series(model.feature_importances_, index=X.columns).sort_values()
print("\n", imp.round(3).sort_values(ascending=False).to_string())
plt.figure(figsize=(6.5, 4))
plt.barh(imp.index, imp.values, color=BLUE)
plt.xlabel("share of the total importance")
plt.title("Which features the trees rely on")
plt.savefig(FIGS + "feature_importance.png", dpi=160, bbox_inches="tight")
plt.close()
used = pd.Series([X.columns[e[0].tree_.feature[0]] for e in model.estimators_]).value_counts()
print("first split of each tree:", used.to_dict())

#comparison with AdaBoost from Part 4 (99 stumps, learning rate 1.0, same split)
ada = AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1, random_state=42), n_estimators=99,
                         learning_rate=1.0, random_state=42).fit(X_train, y_train)
ada_prob = ada.predict_proba(X_test)[:, 1]
ada_pred = ada.predict(X_test)
ada_acc = accuracy_score(y_test, ada_pred)
print(f"AdaBoost (Part 4): test accuracy {ada_acc:.3f}, ROC AUC {roc_auc_score(y_test, ada_prob):.3f}")
print(confusion_matrix(y_test, ada_pred, labels=[1, 0]))
print("the two boosting models agree on", int((ada_pred == pred).sum()), "of", len(y_test), "test events")

rows = []
for name, p, pr in [("AdaBoost, 99 stumps, rate 1.0 (Part 4)", ada_pred, ada_prob),
                    (f"Gradient boosting, {best_n} trees of depth {best_depth}, rate {best_lr}", pred, prob)]:
    cm = confusion_matrix(y_test, p, labels=[1, 0])
    rows.append({"model": name, "accuracy": round(accuracy_score(y_test, p), 3),
                 "correct of 144": int((p == y_test).sum()), "roc_auc": round(roc_auc_score(y_test, pr), 3),
                 "electronic found (of 72)": int(cm[0, 0]), "false alarms": int(cm[1, 0])})
pd.DataFrame(rows).to_csv(DATA5 + "gb_vs_adaboost.csv", index=False)
print(pd.DataFrame(rows).to_string(index=False))

#confusion matrices: AdaBoost and gradient boosting
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, p, title in [(axes[0], ada_pred, f"AdaBoost, 99 stumps (Part 4)\naccuracy {ada_acc:.2f}"),
                     (axes[1], pred, f"Gradient boosting, {best_n} trees\naccuracy {acc:.2f}")]:
    ConfusionMatrixDisplay(confusion_matrix(y_test, p, labels=[1, 0]), display_labels=NAMES).plot(
        cmap="Blues", colorbar=False, ax=ax)
    ax.set_title(title)
fig.tight_layout()
fig.savefig(FIGS + "confusion_matrices.png", dpi=160, bbox_inches="tight")
plt.close(fig)
