"""First-pass EDA for an unknown dataset. Reads the data only; writes to --out.

python eda.py PATH [--target COL] [--test PATH] [--limit N] [--out DIR] [--open]
PATH is a table file or a folder (images and/or tables).
"""
import argparse
import csv
import hashlib
import random
import sys
import warnings
import webbrowser
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import viz
from PIL import Image, ImageStat

TABLES = {".csv", ".tsv", ".parquet", ".json", ".jsonl", ".xlsx", ".xls"}
IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff"}
# "none"/"unknown" can be real categories, so the report names every token it treated as missing
MISSING = {"", "na", "n/a", "nan", "null", "none", "nil", "-", "--", "?", "missing"}
SENTINELS = {-1, -99, -999, -9999, 999, 9999, 99999}


def load(path, limit, report):
    viz.progress(f"loading {path.name} ({path.stat().st_size / 1e6:.1f} MB)")
    ext = path.suffix.lower()
    if ext in {".csv", ".tsv"}:
        for encoding in ("utf-8-sig", "latin-1"):
            try:
                with open(path, encoding=encoding, newline="") as f:
                    head = f.readline()
                sep = "\t"
                if ext == ".csv":
                    try:
                        sep = csv.Sniffer().sniff(head, delimiters=",;\t|").delimiter
                    except csv.Error:
                        sep = ","
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    df = pd.read_csv(path, sep=sep, encoding=encoding, dtype=str, nrows=limit,
                                     keep_default_na=False, on_bad_lines="warn")
                break
            except UnicodeDecodeError:
                continue
        bad = [str(w.message).strip() for w in caught if "Skipping line" in str(w.message)]
        skipped = sum(m.count("Skipping line") for m in bad)
        report.add(f"Load {path.name}", [f"encoding {encoding}, separator {sep!r}",
                                         f"malformed lines SKIPPED: {skipped}", *bad[:3]])
    elif ext == ".parquet":
        df = pd.read_parquet(path)
    elif ext == ".jsonl":
        df = pd.read_json(path, lines=True, nrows=limit)
    elif ext == ".json":
        df = pd.read_json(path)
    elif ext in {".xlsx", ".xls"}:
        book = pd.ExcelFile(path)
        report.add(f"Load {path.name}", [f"sheets: {book.sheet_names} (profiling the first)"])
        df = pd.read_excel(book, 0)
    else:
        sys.exit(f"unsupported table type: {ext}")
    if limit and len(df) >= limit:
        # shortcut: head rows only, pass --limit 0 when rows are ordered by date, class or split
        df = df.head(limit)
        report.add("WARNING", [f"only the FIRST {limit} rows were profiled (--limit 0 for all)"])
    for c in df.columns:
        if df[c].dtype == object and df[c].map(lambda v: isinstance(v, (list, dict, set)) or hasattr(v, "shape")).any():
            df[c] = df[c].astype(str)
    return df


def clean(series):
    """In-memory view: strip strings and turn missing-like tokens into NA."""
    if pd.api.types.is_bool_dtype(series):
        series = series.astype("string")
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_datetime64_any_dtype(series):
        return series, Counter()
    s = series.astype("string").str.strip()
    hit = s.str.lower().isin(MISSING).fillna(False).astype(bool)
    return s.mask(hit), Counter(s[hit])


def profile_column(raw):
    s, tokens = clean(raw)
    present = s.dropna()
    notes = []
    if tokens:
        notes.append(f"missing written as {dict(tokens.most_common(4))}")
    kind = "categorical"
    if pd.api.types.is_datetime64_any_dtype(s):
        kind = "date"
    elif pd.api.types.is_numeric_dtype(s):
        kind = "numeric"
    elif len(present):
        # commas are removed only as thousands separators, so "1,5" shows up as unparseable
        stripped = present.str.replace(r"[$€£%\s]|,(?=\d{3}(?:\D|$))", "", regex=True)
        numbers = pd.to_numeric(stripped, errors="coerce")
        if numbers.notna().mean() >= 0.9:
            kind = "numeric"
            bad = present[numbers.isna()]
            if len(bad):
                notes.append(f"{len(bad)} non-numbers e.g. {list(bad.unique()[:3])}")
            if (stripped != present).any():
                notes.append("number stored as text (symbols/separators)")
            s = numbers.astype("float64").reindex(s.index)
        else:
            sample = present.head(200)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                dated = sample.str.contains(r"\d.*[-/:. ].*\d").mean() >= 0.9 and pd.to_datetime(
                    sample, format="mixed", errors="coerce", utc=True).notna().mean() >= 0.9
            if dated:
                kind = "date"
                notes.append("date stored as text (check day/month order)")
            elif present.str.len().median() > 40 or present.str.split().str.len().median() > 5:
                kind = "text"
                length = present.str.len()
                notes.append(f"chars median {length.median():.0f}, max {length.max()}; "
                             f"{present.duplicated().sum()} repeated texts")
            else:
                variants = present.nunique() - present.str.lower().nunique()
                if variants:
                    notes.append(f"{variants} values differ only by letter case")
            padded = (raw.astype("string") != raw.astype("string").str.strip()).sum()
            if padded:
                notes.append(f"{padded} values have extra spaces")
    if kind == "numeric":
        s = s.astype("float64")
        infinite = s.isin([float("inf"), float("-inf")])
        if infinite.any():
            notes.append(f"{infinite.sum()} infinite values (counted as missing)")
            s = s.mask(infinite)
    values = s.dropna()
    unique = values.nunique()
    if unique <= 1:
        notes.append("CONSTANT")
    whole = kind == "numeric" and len(values) and (values % 1 == 0).all()
    if len(values) > 20 and unique == len(values) and (kind == "categorical" or whole):
        notes.append("ID-like")
    if kind == "numeric" and unique > 10:
        found = sorted(SENTINELS & set(values.unique()))
        if found:
            notes.append(f"possible placeholder values {found}")
        q1, q3 = values.quantile([0.25, 0.75])
        outliers = ((values < q1 - 3 * (q3 - q1)) | (values > q3 + 3 * (q3 - q1))).sum()
        notes.append(f"range {values.min():g} to {values.max():g}, median {values.median():g}, {outliers} far outliers")
    return s, kind, unique, notes


def profile_table(df):
    cols, kinds, lines, ids = {}, {}, [], []
    for c in viz.tick(list(df.columns), "profiling columns"):
        s, kind, unique, notes = profile_column(df[c])
        cols[c], kinds[c] = s, kind
        if "ID-like" in notes:
            ids.append(c)
        lines.append(f"{c} | {kind} | missing {s.isna().mean():.1%} | unique {unique} | {'; '.join(notes)}")
    return pd.DataFrame(cols, index=df.index), kinds, lines, ids


def row_hashes(frame):
    return pd.util.hash_pandas_object(frame.astype("string"), index=False)


def check_target(data, kinds, ids, target, report):
    viz.progress("checking target, leakage and label conflicts")
    y = data[target]
    classes = kinds[target] != "numeric" or y.nunique() <= 20
    lines = [f"missing target: {y.isna().sum()} rows"]
    if classes:
        counts = y.value_counts()
        lines.append(f"{len(counts)} classes, largest/smallest = {counts.max() / max(counts.min(), 1):.1f}")
        lines += [f"class {k}: {v} ({v / counts.sum():.1%})" for k, v in counts.items()]
    else:
        lines.append(f"regression-like: {y.describe().round(3).to_dict()}, skew {y.skew():.2f}")
    report.add(f"Target: {target}", lines)

    features = [c for c in data.columns if c != target and c not in ids]
    leaks = []
    codes = y if kinds[target] == "numeric" else None
    if codes is None and y.nunique() == 2:
        codes = pd.Series(pd.factorize(y)[0], index=y.index).where(y.notna())
    for c in features:
        if codes is not None and kinds[c] == "numeric":
            r = data[c].corr(codes)
            if abs(r) >= 0.98:
                leaks.append(f"{c}: correlation {r:.3f} with target")
        both = data[[c, target]].dropna()
        if classes and len(both) and 1 < both[c].nunique() <= len(both) / 10 \
                and both.groupby(c)[target].nunique().max() == 1:
            leaks.append(f"{c}: every value maps to exactly one class")
    report.add("Possible target leakage (verify, not proof)", leaks)

    if features:
        keys = row_hashes(data[features])
        conflicts = y.groupby(keys.values).nunique()
        report.add("Same features, different target", [f"{(conflicts > 1).sum()} groups"])


def compare(train, kinds, ids, test_path, target, limit, report):
    test, test_kinds, _, _ = profile_table(load(test_path, limit, report))
    lines = [f"only in train: {sorted(set(train) - set(test), key=str)}",
             f"only in test: {sorted(set(test) - set(train), key=str)}"]
    shared = [c for c in train.columns if c in test.columns and c != target and c not in ids]
    if shared:
        overlap = row_hashes(test[shared]).isin(set(row_hashes(train[shared]))).sum()
        lines.append(f"test rows whose features also appear in train: {overlap}")
    for c in shared:
        if kinds[c] != test_kinds[c]:
            lines.append(f"{c}: type differs, train {kinds[c]} vs test {test_kinds[c]}")
            continue
        gap = test[c].isna().mean() - train[c].isna().mean()
        if abs(gap) > 0.1:
            lines.append(f"{c}: missing rate shifts by {gap:+.0%}")
        if kinds[c] == "numeric":
            spread = train[c].quantile(0.75) - train[c].quantile(0.25) or train[c].std()
            shift = (test[c].median() - train[c].median()) / spread if spread else 0
            if abs(shift) > 0.25:
                lines.append(f"{c}: median shifts by {shift:+.2f} IQR")
        elif kinds[c] == "categorical" and train[c].count() and test[c].count():
            unseen = (~test[c].dropna().isin(train[c].dropna().unique())).mean()
            if unseen > 0.01:
                lines.append(f"{c}: {unseen:.0%} of test values never seen in train")
    report.add("Train vs test", lines)
    viz.compare_charts(report, train, test, kinds, [c for c in shared if kinds[c] == test_kinds[c]])


def table(path, args, report):
    df = load(path, args.limit, report)
    report.add("Shape", [f"{len(df)} rows x {df.shape[1]} columns",
                         f"{df.duplicated().sum()} exact duplicate rows"])
    data, kinds, lines, ids = profile_table(df)
    report.add("Columns (name | type | missing | unique | notes)", lines, cap=60)
    report.section("Raw rows")
    report.table(df.head(20), "First 20 rows, as stored")
    report.table(df.sample(min(len(df), 20), random_state=0), "20 random rows")
    if df.duplicated().any():
        report.table(df[df.duplicated(keep=False)].sort_values(list(df.columns)).head(50), "Duplicate rows (up to 50)")
    if ids:
        rest = [c for c in df.columns if c not in ids]
        if rest:
            report.add("Duplicates ignoring ID-like columns", [f"{df[rest].duplicated().sum()} rows"])
    viz.missing_charts(report, data)
    viz.column_charts(report, data, kinds, ids)
    if args.target:
        if args.target not in data.columns:
            sys.exit(f"target {args.target!r} not in columns: {list(data.columns)}")
        check_target(data, kinds, ids, args.target, report)
        viz.target_charts(report, data, kinds, ids, args.target)
    if args.test:
        compare(data, kinds, ids, args.test, args.target, args.limit, report)


def images(root, files, limit, report):
    folders = Counter(str(f.parent.relative_to(root)) for f in files)
    report.add("Images per folder (all files)", [f"{k}: {v}" for k, v in sorted(folders.items())])
    chosen = files
    if limit and len(files) > limit:
        chosen = random.Random(0).sample(files, limit)
        report.add("WARNING", [f"inspected a random {limit} of {len(files)} images (--limit 0 for all)"])
    try:
        import imagehash
    except ImportError:
        imagehash = None
        report.add("WARNING", ["imagehash not installed: near-duplicate check skipped"])
    sizes, modes, bad, good = Counter(), Counter(), [], []
    shapes, light = [], {}
    exact, near = defaultdict(list), defaultdict(list)
    for f in viz.tick(chosen, "reading images"):
        try:
            with Image.open(f) as im:
                im.load()
                sizes[im.size] += 1
                modes[im.mode] += 1
                shapes.append(im.size)
                light[f] = ImageStat.Stat(im.convert("L")).mean[0]
                if imagehash:
                    near[str(imagehash.phash(im))].append(f)
            exact[hashlib.md5(f.read_bytes()).hexdigest()].append(f)
            good.append(f)
        except Exception as e:  # noqa: BLE001 - any decoder error means the file is unusable
            bad.append(f"{f.relative_to(root)}: {type(e).__name__}")
    report.add("Unreadable images", bad)
    viz.progress("finding duplicates and drawing image charts")
    if good:
        widths, heights = zip(*sizes)
        report.add("Sizes and modes", [f"width {min(widths)} to {max(widths)}, height {min(heights)} to {max(heights)}",
                                       f"most common sizes: {sizes.most_common(5)}", f"modes: {dict(modes)}"])
    for name, groups in (("Exact duplicate images", exact), ("Look-alike images (same perceptual hash)", near)):
        dupes = [g for g in groups.values() if len(g) > 1]
        dupes.sort(key=lambda g: len({f.parent for f in g}), reverse=True)  # cross-folder groups first
        crossing = sum(len({f.parent for f in g}) > 1 for g in dupes)
        report.add(name, [f"{len(dupes)} groups, {crossing} span different folders (leak or label conflict)"]
                   + [" = ".join(str(f.relative_to(root)) for f in g) for g in dupes], cap=8)
        viz.gallery(report, f"{name}: one group per row (up to 20)",
                    [(str(g[0].parent.relative_to(root)), g[:6]) for g in dupes[:20]])
    if good:
        report.section("Image charts")
        per_folder = pd.Series(folders).sort_values(ascending=False).head(40)
        fig, ax = viz.plt.subplots(figsize=(10, 1 + 0.3 * len(per_folder)))
        viz.bars(ax, per_folder)
        report.figure(fig, "Images per folder (class balance if folders are labels)")
        fig, (left, right) = viz.plt.subplots(1, 2, figsize=(13, 5))
        left.scatter(*zip(*shapes), s=8)
        left.set(title="Width vs height", xlabel="width", ylabel="height")
        right.hist(list(light.values()), bins=40)
        right.set(title="Mean brightness (0 black, 255 white)")
        report.figure(fig, "Sizes and brightness")
        by_folder = defaultdict(list)
        for f in random.Random(0).sample(good, len(good)):
            by_folder[str(f.parent.relative_to(root))].append(f)
        viz.gallery(report, "Random samples per folder (up to 20 folders)",
                    [(k, v[:8]) for k, v in sorted(by_folder.items())[:20]])
        ranked = sorted(good, key=light.get)
        area = sorted(zip(shapes, good), key=lambda pair: pair[0][0] * pair[0][1])
        viz.gallery(report, "Extremes worth a look", [("darkest", ranked[:8]), ("brightest", ranked[-8:]),
                                                      ("smallest", [f for _, f in area[:8]])])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", type=Path)
    parser.add_argument("--target")
    parser.add_argument("--test", type=Path)
    parser.add_argument("--limit", type=int, help="max rows or images (default 200000 / 5000, 0 = all)")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--open", action="store_true", help="open the HTML report in the browser")
    args = parser.parse_args(argv)
    if not args.path.exists():
        sys.exit(f"not found: {args.path}")
    out = args.out or Path("outputs/eda") / args.path.stem
    report = viz.Report(out)
    if args.path.is_dir():
        viz.progress(f"scanning {args.path}")
        files = sorted(f for f in args.path.rglob("*") if f.is_file())
        report.add("Files by type", [f"{k or '(no extension)'}: {v}" for k, v in
                                     Counter(f.suffix.lower() for f in files).most_common()])
        tables = [f for f in files if f.suffix.lower() in TABLES]
        report.add("Tables (run again on each, with --target)", [str(f) for f in tables])
        pictures = [f for f in files if f.suffix.lower() in IMAGES]
        if pictures:
            images(args.path, pictures, 5000 if args.limit is None else args.limit, report)
    else:
        args.limit = 200_000 if args.limit is None else args.limit
        table(args.path, args, report)
    viz.progress("writing report")
    page = report.save()
    viz.progress("done")
    print(f"\nOPEN IN A BROWSER: {page}\nText summary: {page.with_name('report.md')}\nCharts: {page.parent / 'plots'}")
    if args.open:
        webbrowser.open(page.as_uri())


if __name__ == "__main__":
    main()
