"""The report (terminal summary, report.md, report.html) and every chart in it."""
import sys
import time
from html import escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from PIL import Image

sns.set_theme(style="whitegrid")
plt.rcParams["text.parse_math"] = False  # "$" in data must not be read as math markup

STYLE = """body{font:15px/1.5 system-ui,sans-serif;max-width:1200px;margin:auto;padding:16px;color:#1b1b1b;background:#fff}
img{max-width:100%;height:auto}nav a{display:inline-block;margin:0 12px 4px 0}
h2{border-bottom:2px solid #ddd;margin-top:40px}.scroll{overflow:auto;max-height:520px}
table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #ddd;padding:3px 8px;text-align:left;vertical-align:top}"""

START = time.monotonic()


def progress(message):
    """Goes to stderr so it shows live and stays out of the findings."""
    print(f"[eda {time.monotonic() - START:6.1f}s] {message}", file=sys.stderr, flush=True)


def tick(items, label):
    """Yield items, reporting roughly every tenth of the way."""
    step = max(1, len(items) // 10)
    for done, item in enumerate(items, 1):
        yield item
        if done % step == 0 or done == len(items):
            progress(f"{label}: {done}/{len(items)} ({done / len(items):.0%})")


class Report:
    def __init__(self, out):
        self.out, self.sections, self.text, self.plots = out, [], [], 0
        (out / "plots").mkdir(parents=True, exist_ok=True)

    def section(self, title):
        self.sections.append((title, []))

    def add(self, title, lines, cap=25):
        lines = [str(x) for x in lines] or ["none found"]
        self.section(title)
        self.sections[-1][1].append("<ul>" + "".join(f"<li>{escape(x)}</li>" for x in lines) + "</ul>")
        self.text += [f"\n## {title}", *[f"- {x}" for x in lines]]
        print(f"\n## {title}")
        for line in lines[:cap]:
            print(f"- {line[:200]}")
        if len(lines) > cap:
            print(f"- ... {len(lines) - cap} more in report.md")

    def table(self, frame, caption):
        html = frame.to_html(border=0, max_cols=60, escape=True)
        self.sections[-1][1].append(f'<h3>{escape(caption)}</h3><div class="scroll">{html}</div>')

    def figure(self, fig, caption):
        self.plots += 1
        name = f"plots/{self.plots:03d}.png"
        fig.tight_layout()
        fig.savefig(self.out / name, dpi=90)
        plt.close(fig)
        self.sections[-1][1].append(
            f'<h3>{escape(caption)}</h3><img src="{name}" alt="{escape(caption)}" loading="lazy">')

    def save(self):
        (self.out / "report.md").write_text("\n".join(self.text) + "\n", encoding="utf-8")
        links = "".join(f'<a href="#s{i}">{escape(t)}</a>' for i, (t, _) in enumerate(self.sections))
        body = "".join(f'<h2 id="s{i}">{escape(t)}</h2>{"".join(parts)}' for i, (t, parts) in enumerate(self.sections))
        page = self.out / "report.html"
        page.write_text(f'<!doctype html><html lang="en"><meta charset="utf-8"><title>EDA report</title>'
                        f'<meta name="viewport" content="width=device-width,initial-scale=1"><style>{STYLE}</style>'
                        f"<h1>EDA report</h1><nav>{links}</nav>{body}</html>", encoding="utf-8")
        return page.resolve()


def short(value, size=28):
    value = str(value)
    return value if len(value) <= size else value[: size - 1] + "…"


def grid(report, caption, columns, draw):
    """One small chart per column, 12 to a figure."""
    for start in range(0, len(columns), 12):
        chunk = columns[start:start + 12]
        progress(f"drawing '{caption}': {start + len(chunk)}/{len(columns)}")
        rows = (len(chunk) + 2) // 3
        fig, axes = plt.subplots(rows, 3, figsize=(14, 3.4 * rows), squeeze=False)
        for ax in axes.flat[len(chunk):]:
            ax.axis("off")
        for ax, column in zip(axes.flat, chunk):
            draw(ax, column)
            ax.set_title(short(column, 45))
        report.figure(fig, caption if len(columns) <= 12 else f"{caption} ({start + 1} to {start + len(chunk)})")


def bars(ax, series):
    ax.barh(range(len(series)), series.to_numpy())
    ax.set_yticks(range(len(series)), [short(k) for k in series.index])
    ax.invert_yaxis()


def missing_charts(report, data):
    share = data.isna().mean()
    share = share[share > 0].sort_values(ascending=False).head(50)
    if share.empty:
        return
    progress("drawing missing-value charts")
    report.section("Missing values")
    fig, ax = plt.subplots(figsize=(10, 1 + 0.3 * len(share)))
    bars(ax, share)
    report.figure(fig, "Share missing per column")
    rows = data[share.index].sample(min(len(data), 1000), random_state=0).sort_index()
    fig, ax = plt.subplots(figsize=(14, 6))
    sns.heatmap(rows.isna().to_numpy(), cbar=False, yticklabels=False, ax=ax,
                xticklabels=[short(c, 20) for c in rows.columns])
    report.figure(fig, "Where values are missing (light = missing; rows in file order)")


def column_charts(report, data, kinds, ids):
    # shortcut: first 120 columns and 20000 sampled rows are charted, raise for wider data
    columns = [c for c in data.columns if c not in ids and data[c].notna().any()]
    if len(columns) > 120:
        report.add("Chart limit", [f"charted 120 of {len(columns)} columns"])
        columns = columns[:120]
    sample = data.sample(min(len(data), 20_000), random_state=0)
    of_kind = {k: [c for c in columns if kinds[c] == k] for k in ("numeric", "categorical", "date", "text")}
    report.section("Every column")
    grid(report, "Numeric distributions", of_kind["numeric"],
         lambda ax, c: sns.histplot(x=sample[c].dropna().to_numpy(), bins=40, ax=ax))
    grid(report, "Numeric outliers", of_kind["numeric"],
         lambda ax, c: sns.boxplot(x=sample[c].dropna().to_numpy(), ax=ax))
    grid(report, "Most common categories (top 15)", of_kind["categorical"],
         lambda ax, c: bars(ax, data[c].value_counts().head(15)))

    def dates(ax, c):
        when = pd.to_datetime(data[c], format="mixed", errors="coerce", utc=True).dropna()
        ax.hist(when.dt.tz_localize(None), bins=40)
        ax.tick_params(axis="x", rotation=45)

    grid(report, "Rows over time", of_kind["date"], dates)
    grid(report, "Text length in characters", of_kind["text"],
         lambda ax, c: sns.histplot(x=sample[c].dropna().str.len().to_numpy(), bins=40, ax=ax))
    if of_kind["text"]:
        report.table(sample[of_kind["text"]].head(15), "Sample texts")

    numeric = of_kind["numeric"][:40]
    if len(numeric) > 1:
        report.section("Correlations")
        size = max(6, 0.4 * len(numeric))
        fig, ax = plt.subplots(figsize=(size + 2, size))
        sns.heatmap(data[numeric].corr(), vmin=-1, vmax=1, cmap="vlag", annot=len(numeric) <= 12, fmt=".2f", ax=ax)
        report.figure(fig, f"Pearson correlation ({len(numeric)} of {len(of_kind['numeric'])} numeric columns)")


def target_charts(report, data, kinds, ids, target):
    y = data[target]
    classes = kinds[target] != "numeric" or y.nunique() <= 20
    report.section("Target charts")
    fig, ax = plt.subplots(figsize=(10, 5))
    if classes:
        bars(ax, y.value_counts().head(30))
    else:
        sns.histplot(x=y.dropna().to_numpy(), bins=40, ax=ax)
    report.figure(fig, f"Distribution of {target}")
    if classes and y.nunique() > 10:
        report.sections[-1][1].append("<p>More than 10 classes: per-class charts skipped.</p>")
        return
    features = [c for c in data.columns
                if c != target and c not in ids and kinds[c] in ("numeric", "categorical") and data[c].notna().any()][:60]
    sample = data.sample(min(len(data), 5000), random_state=0)

    def against(ax, c):
        both = sample[[c, target]].dropna()
        if kinds[c] == "numeric" and classes:
            sns.boxplot(x=both[target].astype(str).to_numpy(), y=both[c].to_numpy(), ax=ax)
        elif kinds[c] == "numeric":
            sns.scatterplot(x=both[c].to_numpy(), y=both[target].to_numpy(), s=8, ax=ax)
        else:
            top = both[both[c].isin(both[c].value_counts().head(12).index)]
            if top.empty:
                return
            if classes:
                share = pd.crosstab(top[c], top[target], normalize="index")
                share.index = [short(i) for i in share.index]
                share.plot.barh(stacked=True, ax=ax)
                ax.legend(fontsize=7)
            else:
                bars(ax, top.groupby(c)[target].mean())

    grid(report, f"Each feature against {target}", features, against)


def compare_charts(report, train, test, kinds, columns):
    """Overlay train and test for every shared column (called after the text findings)."""
    def overlay(ax, c):
        parts = [frame[c].dropna().sample(min(frame[c].count(), 20_000), random_state=0) for frame in (train, test)]
        if kinds[c] == "numeric":
            both = pd.DataFrame({"value": pd.concat(parts).to_numpy(),
                                 "set": ["train"] * len(parts[0]) + ["test"] * len(parts[1])})
            sns.histplot(both, x="value", hue="set", bins=40, stat="density", common_norm=False, element="step", ax=ax)
        else:
            share = pd.DataFrame({name: p.value_counts(normalize=True) for name, p in zip(("train", "test"), parts)})
            share = share.fillna(0).sort_values("train", ascending=False).head(12)
            share.index = [short(i) for i in share.index]
            share.plot.barh(ax=ax)

    usable = [c for c in columns if kinds[c] in ("numeric", "categorical") and train[c].count() and test[c].count()]
    grid(report, "Train and test overlaid", usable[:60], overlay)


def gallery(report, caption, rows):
    """rows: list of (label, image paths). One row of thumbnails per label."""
    rows = [(label, paths) for label, paths in rows if paths]
    if not rows:
        return
    width = max(len(paths) for _, paths in rows)
    fig, axes = plt.subplots(len(rows), width, figsize=(2 * width, 2.3 * len(rows)), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for line, (label, paths) in zip(axes, rows):
        for ax, path in zip(line, paths):
            with Image.open(path) as im:
                im.thumbnail((256, 256))
                ax.imshow(im.convert("RGB"))
            ax.set_title(short(f"{path.parent.name}/{path.name}", 24), fontsize=7)
        line[0].set_title(f"{short(label, 24)}\n{line[0].get_title()}", fontsize=8)
    report.figure(fig, caption)
