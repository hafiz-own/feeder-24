import eda
import pandas as pd
from PIL import Image


def test_messy_table(tmp_path, capsys):
    rows = ["id;price;city;joined;note;leak;y"]
    for i in range(60):
        price = "?" if i == 0 else "oops" if i == 1 else f"$1,{i:03d}"
        city = "Paris" if i % 2 else " paris "
        rows.append(f"{i};{price};{city};2025-01-{i % 28 + 1:02d};n{i % 3};{i % 2 * 7};{i % 2}")
    rows += [rows[-1], "1;2;3;4;5;6;7;8;9"]  # a duplicate and a malformed line
    train = tmp_path / "train.csv"
    train.write_bytes(("\n".join(rows) + "\ncaf\xe9;1;Lyon;2025-01-01;x;0;0\n").encode("latin-1"))
    test = tmp_path / "test.csv"
    test.write_text("id;price;city;joined;note;leak\n900;5;Oslo;2025-02-01;n1;0\n")

    eda.main([str(train), "--target", "y", "--test", str(test), "--out", str(tmp_path / "out")])
    report = (tmp_path / "out" / "report.md").read_text()
    for expected in ["encoding latin-1, separator ';'", "SKIPPED: 1", "1 exact duplicate rows",
                     "missing written as {'?': 1}", "non-numbers e.g. ['oops']", "differ only by letter case",
                     "extra spaces", "date stored as text", "2 classes", "leak: correlation 1.000",
                     "city: 100% of test values never seen in train"]:
        assert expected in report, expected
    page = (tmp_path / "out" / "report.html").read_text()
    for expected in ["Target charts", "Every column", "Train and test overlaid", "Duplicate rows"]:
        assert expected in page, expected
    assert list((tmp_path / "out" / "plots").glob("*.png"))


def test_bool_infinite_and_excel(tmp_path):
    frame = pd.DataFrame({"flag": [True, False] * 25, "x": [float("inf"), *range(49)]})
    for name in ("edge.parquet", "edge.xlsx"):
        path = tmp_path / name
        frame.to_parquet(path) if path.suffix == ".parquet" else frame.astype(str).to_excel(path, index=False)
        eda.main([str(path), "--target", "flag", "--test", str(path), "--out", str(tmp_path / name[5:])])
        report = (tmp_path / name[5:] / "report.md").read_text()
        assert "1 infinite values" in report
        assert "2 classes" in report


def test_images(tmp_path, capsys):
    data = tmp_path / "data"
    for folder in ("train/cat", "train/dog"):
        (data / folder).mkdir(parents=True)
    picture = Image.effect_noise((64, 48), 50)
    picture.save(data / "train/cat/a.png")
    picture.save(data / "train/dog/b.png")
    (data / "train/dog/broken.jpg").write_bytes(b"not an image")

    eda.main([str(data), "--out", str(tmp_path / "out")])
    report = (tmp_path / "out" / "report.md").read_text()
    for expected in ["train/dog: 2", "broken.jpg: UnidentifiedImageError", "width 64 to 64",
                     "1 groups, 1 span different folders"]:
        assert expected in report, expected
    page = (tmp_path / "out" / "report.html").read_text()
    assert "Random samples per folder" in page and "Extremes worth a look" in page
    progress = capsys.readouterr().err
    assert "reading images: 3/3 (100%)" in progress and "done" in progress


def test_data_cannot_inject_html(tmp_path):
    path = tmp_path / "x.csv"
    path.write_text("<script>a</script>,y\n" + "".join(f"<img src=x>$ {i % 3},{i % 2}\n" for i in range(30)))
    eda.main([str(path), "--target", "y", "--out", str(tmp_path / "out")])
    page = (tmp_path / "out" / "report.html").read_text()
    assert "<script>" not in page and "<img src=x>" not in page
