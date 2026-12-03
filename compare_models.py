"""
Module 5: one table that compares every supervised model on the site.

    python compare_models.py      (after gradient_boosting.py and xgboost_model.py)

Every model is tested on the same 144 events (the testing set made in Module 3).
The earlier models are refit here with exactly the settings shown on their tabs;
gradient boosting and XGBoost are read from the predictions their scripts saved.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier

DATA3 = "exports/module3/"
DATA4 = "exports/module4/"
DATA5 = "exports/module5/"
FIGS = "assets/figures/xgboost/"
BLUE, GREY = "#2a78d6", "#b9b9b9"
BASELINE = ["day_sun", "start_before7pm", "lineup_1", "lead_90to180", "season_fall"]

results = {}

#Naive Bayes (Module 3): multinomial, 0/1 category columns
nb_train = pd.read_csv(DATA3 + "nb_train.csv", index_col=0)
nb_test = pd.read_csv(DATA3 + "nb_test.csv", index_col=0)
test_index = nb_test.index
y = (nb_test["label"] == "electronic").astype(int)
nb = MultinomialNB(alpha=1).fit(nb_train.drop(columns="label"), nb_train["label"])
results["Naive Bayes (multinomial)"] = nb.predict_proba(nb_test.drop(columns="label"))[:, 0]

#decision tree (Module 3): the best of the three trees, Gini, depth 5
dt_train = pd.read_csv(DATA3 + "dt_train.csv", index_col=0)
dt_test = pd.read_csv(DATA3 + "dt_test.csv", index_col=0)
tree = DecisionTreeClassifier(criterion="gini", max_depth=5, random_state=42)
tree.fit(dt_train.drop(columns="label"), dt_train["label"])
results["Decision tree (Gini, depth 5)"] = tree.predict_proba(dt_test.drop(columns="label"))[:, 0]

#logistic regression (Module 4): the same 0/1 columns as Naive Bayes, one baseline per group dropped
logit = LogisticRegression(max_iter=5000)
logit.fit(nb_train.drop(columns=["label"] + BASELINE), (nb_train["label"] == "electronic").astype(int))
results["Logistic regression"] = logit.predict_proba(nb_test.drop(columns=["label"] + BASELINE))[:, 1]

#AdaBoost (Module 4): 99 stumps, learning rate 1.0
ada_train = pd.read_csv(DATA4 + "ada_train.csv", index_col=0)
ada_test = pd.read_csv(DATA4 + "ada_test.csv", index_col=0)
ada = AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1, random_state=42), n_estimators=99,
                         learning_rate=1.0, random_state=42)
ada.fit(ada_train.drop(columns="label"), ada_train["label"])
results["AdaBoost (99 stumps)"] = ada.predict_proba(ada_test.drop(columns="label"))[:, 0]

#gradient boosting and XGBoost (Module 5)
for name, f in [("Gradient boosting", "gb_test_predictions.csv"), ("XGBoost", "xgb_test_predictions.csv")]:
    saved = pd.read_csv(DATA5 + f, index_col=0)
    assert (saved.index == test_index).all()
    results[name] = saved["p_electronic"].values

#every testing set holds the same 144 events in the same order
for t in [dt_test, ada_test]:
    assert (t.index == test_index).all()

rows = []
for name, p in results.items():
    pred = (p > 0.5).astype(int)
    cm = confusion_matrix(y, pred, labels=[1, 0])
    rows.append({"model": name, "accuracy": accuracy_score(y, pred), "correct of 144": int((pred == y).sum()),
                 "roc_auc": roc_auc_score(y, p), "electronic found (of 72)": int(cm[0, 0]),
                 "false alarms (of 72)": int(cm[1, 0])})
table = pd.DataFrame(rows)
table.round(3).to_csv(DATA5 + "model_comparison.csv", index=False)
print(table.round(3).to_string(index=False))

best = table.loc[table["accuracy"].idxmax()]
others = table.drop(table["accuracy"].idxmax())
second = others.loc[others["accuracy"].idxmax()]
print(f"\nbest accuracy: {best['model']} {best['accuracy']:.3f}; next: {second['model']} {second['accuracy']:.3f} "
      f"(+{100 * (best['accuracy'] - second['accuracy']):.1f} points, "
      f"{best['correct of 144'] - second['correct of 144']} more events)")
print(f"best ROC AUC: {table.loc[table['roc_auc'].idxmax(), 'model']} {table['roc_auc'].max():.3f}")

#how many events each pair of models disagree on
preds = pd.DataFrame({k: (v > 0.5).astype(int) for k, v in results.items()})
print("\nevents on which every model is right:", int((preds.values == y.values[:, None]).all(axis=1).sum()),
      " every model is wrong:", int((preds.values != y.values[:, None]).all(axis=1).sum()))

#accuracy of every model on the same 144 test events
order = table.sort_values("accuracy")
fig, ax = plt.subplots(figsize=(8, 4))
bars = ax.barh(order["model"], order["accuracy"], color=[BLUE if m == best["model"] else GREY
                                                         for m in order["model"]])
for b, (acc, n, auc) in zip(bars, order[["accuracy", "correct of 144", "roc_auc"]].values):
    ax.text(acc + 0.004, b.get_y() + b.get_height() / 2, f"{acc:.3f}  ({int(n)}/144, AUC {auc:.3f})",
            va="center", fontsize=8)
ax.axvline(0.5, color="k", lw=0.8, ls="--")
ax.text(0.505, -0.6, "guessing", fontsize=8)
ax.set_xlim(0.45, 0.9)
ax.set_xlabel("accuracy on the same 144 test events")
ax.set_title("Every supervised model on the site, same testing set")
fig.savefig(FIGS + "model_comparison.png", dpi=160, bbox_inches="tight")
plt.close(fig)

#are the differences between models real, or could they be chance on 144 events?
#exact McNemar test for every pair: only the events on which the two models disagree count,
#and if the models were equally good each disagreement would go either way with probability 0.5
from itertools import combinations
from scipy.stats import binomtest

right = preds.eq(y.values, axis=0)
pairs = []
for a, b in combinations(results, 2):
    a_only = int((right[a] & ~right[b]).sum())
    b_only = int((~right[a] & right[b]).sum())
    p = binomtest(min(a_only, b_only), a_only + b_only, 0.5).pvalue if a_only + b_only else 1.0
    pairs.append({"model_a": a, "model_b": b, "a right, b wrong": a_only, "b right, a wrong": b_only,
                  "p_value": p, "p_value x 15 (Bonferroni)": min(1.0, 15 * p)})
pairs = pd.DataFrame(pairs).sort_values("p_value")
pairs.round(3).to_csv(DATA5 + "model_pairwise_tests.csv", index=False)
print("\nexact McNemar test, every pair of models on the same 144 events:")
print(pairs.round(3).to_string(index=False))

#95% Wilson interval for each accuracy: how far it could move on another 144 shows
z = 1.96
for _, r in table.iterrows():
    k, n = r["correct of 144"], 144
    centre = (k + z ** 2 / 2) / (n + z ** 2)
    half = z * np.sqrt(k * (n - k) / n + z ** 2 / 4) / (n + z ** 2)
    print(f"{r['model']:32s} accuracy {r['accuracy']:.3f}  95% interval {centre - half:.3f}-{centre + half:.3f}")
