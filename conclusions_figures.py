"""
Module 5: plain-language figures for the Conclusions tab.

    python conclusions_figures.py      (after compare_models.py)

They read the same frozen tables as the other tabs (the Module 3 labeled
events and the Module 4 on-sale table), so every number matches the rest of
the site. No model names or technical terms appear in the figures.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIGS = "assets/figures/conclusions/"
BLUE, GREY = "#2a78d6", "#b9b9b9"


def save(path):
    plt.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close()


lab = pd.read_csv("exports/module3/events_labeled.csv")
el = lab[lab["label"] == "electronic"]
other = lab[lab["label"] == "not_electronic"]

#when the show starts and which day it falls on
start_bins = [-1, 19.99, 20.01, 20.99, 24]
start_names = ["before 8 pm", "8 pm", "8:01-8:59 pm", "9 pm or later"]
fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4))
xs = np.arange(4)
for shift, part, col, name in [(-0.2, el, BLUE, f"electronic shows ({len(el)})"),
                               (0.2, other, GREY, f"other music ({len(other)})")]:
    share = pd.cut(part["start_hour"], start_bins, labels=start_names).value_counts(normalize=True)[start_names]
    a.bar(xs + shift, 100 * share.values, width=0.4, color=col, label=name)
    for x, v in zip(xs + shift, share.values):
        a.text(x, 100 * v + 1, f"{100 * v:.0f}%", ha="center", fontsize=8)
a.set_xticks(xs, start_names)
a.set_ylabel("% of shows")
a.set_title("When the show starts")
a.legend(fontsize=8)
days = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]
xs = np.arange(7)
for shift, part, col in [(-0.2, el, BLUE), (0.2, other, GREY)]:
    share = part["weekday"].value_counts(normalize=True).reindex(range(7), fill_value=0)
    b.bar(xs + shift, 100 * share.values, width=0.4, color=col)
b.set_xticks(xs, days)
b.set_ylabel("% of shows")
b.set_title(f"Which day: {100 * el['weekday'].isin([5, 6]).mean():.0f}% of electronic shows are on a Friday or "
            f"Saturday,\nagainst {100 * other['weekday'].isin([5, 6]).mean():.0f}% of other music", fontsize=10)
fig.suptitle("Electronic nights in Colorado are late, weekend shows", fontsize=12, weight="bold")
fig.tight_layout()
save(FIGS + "when_shows_happen.png")

#how far ahead tickets go on sale
lt = pd.read_csv("exports/module4/lead_time_events.csv")
bins = [-1, 29, 59, 89, 179, 400]
names = ["under 1 month", "1-2 months", "2-3 months", "3-6 months", "over 6 months"]
fig, ax = plt.subplots(figsize=(9, 4))
xs = np.arange(5)
for shift, flag, col, name in [(-0.2, 1, BLUE, "electronic shows"), (0.2, 0, GREY, "other music")]:
    part = lt[lt["is_electronic"] == flag]["lead_time_days"]
    share = pd.cut(part, bins, labels=names).value_counts(normalize=True)[names]
    ax.bar(xs + shift, 100 * share.values, width=0.4, color=col,
           label=f"{name}: half go on sale {part.median():.0f} days or less before the date")
    for x, v in zip(xs + shift, share.values):
        ax.text(x, 100 * v + 1, f"{100 * v:.0f}%", ha="center", fontsize=8)
ax.set_xticks(xs, names)
ax.set_xlabel("how long before the show the tickets went on sale")
ax.set_ylabel("% of shows")
ax.set_title("Electronic shows are announced late: checking once a month is not enough", fontsize=11)
ax.legend(fontsize=8)
save(FIGS + "how_early_on_sale.png")

#where electronic nights happen
top = el["venue"].value_counts().head(10).sort_values()
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.barh(top.index, top.values, color=BLUE)
for y, v in enumerate(top.values):
    ax.text(v + 0.3, y, str(v), va="center", fontsize=8)
ax.set_xlabel("electronic shows")
ax.set_title(f"Where the {len(el)} electronic shows took place: {el['venue'].nunique()} venues,\n"
             "but the 10 busiest rooms hold "
             f"{100 * el['venue'].value_counts().head(10).sum() / len(el):.0f}% of them", fontsize=10)
save(FIGS + "where_electronic_happens.png")

#how often the listing alone was enough: the best result on the same 144 shows
comp = pd.read_csv("exports/module5/model_comparison.csv")
right = int(comp["correct of 144"].max())
total = 144
fig, ax = plt.subplots(figsize=(8, 5.6))
for i in range(total):
    r, c = divmod(i, 16)
    ax.add_patch(plt.Rectangle((c, -r), 0.86, 0.86, color=BLUE if i < right else GREY))
ax.set_xlim(-0.2, 16)
ax.set_ylim(-8.3, 1)
ax.set_aspect("equal")
ax.axis("off")
ax.set_title(f"{total} shows set aside for the final check: from the listing alone, {right} were sorted correctly "
             f"(nearly {round(10 * right / total)} in 10)\nblue = sorted correctly, grey = got wrong", fontsize=10)
save(FIGS + "how_often_right.png")

print("electronic 9 pm or later:", round(100 * (el["start_hour"] >= 21).mean()),
      "% / other:", round(100 * (other["start_hour"] >= 21).mean(), 1), "%")
print("on sale under 2 months: electronic", round(100 * (lt[lt.is_electronic == 1].lead_time_days < 60).mean()),
      "% / other", round(100 * (lt[lt.is_electronic == 0].lead_time_days < 60).mean()), "%")
print("top 10 venue share:", round(100 * el["venue"].value_counts().head(10).sum() / len(el)), "%")
