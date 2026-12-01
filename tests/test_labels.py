from pathlib import Path

from PIL import Image

from src.validate_labels import parse_label_file, validate_image

NC = 3


def make_image(path: Path, size=(64, 48)) -> Path:
    Image.new("RGB", size, "gray").save(path)
    return path


def parse(tmp_path: Path, text: str):
    f = tmp_path / "a.txt"
    f.write_text(text, encoding="utf-8")
    return parse_label_file(f, "a.png", NC)


def kinds(issues):
    return [i.kind for i in issues]


def test_valid_rows_pass_untouched(tmp_path):
    boxes, issues, n = parse(tmp_path, "0 0.5 0.5 0.2 0.2\n2 0.1 0.1 0.2 0.2\n")
    assert n == 2 and len(boxes) == 2 and not issues


def test_unknown_class_dropped(tmp_path):
    boxes, issues, _ = parse(tmp_path, f"{NC} 0.5 0.5 0.2 0.2\n0 0.5 0.5 0.2 0.2\n")
    assert [b.cls for b in boxes] == [0]
    assert kinds(issues) == ["unknown_class"]


def test_box_outside_image_is_clipped(tmp_path):
    boxes, issues, _ = parse(tmp_path, "1 0.5 0.95 0.2 0.2\n")  # y2 = 1.05
    assert kinds(issues) == ["out_of_range"] and issues[0].action == "fixed"
    x1, y1, x2, y2 = boxes[0].xyxy()
    assert 0 <= y1 < y2 <= 1.0 + 1e-9 and abs(y2 - 1.0) < 1e-9


def test_box_fully_outside_is_dropped(tmp_path):
    boxes, issues, _ = parse(tmp_path, "1 0.5 1.5 0.2 0.2\n")
    assert not boxes and kinds(issues) == ["degenerate_box"]


def test_bad_format_rows_dropped(tmp_path):
    boxes, issues, _ = parse(tmp_path, "0 0.5 0.5 0.2\nabc 0.5 0.5 0.2 0.2\n0.5 0.5 0.5 0.2 0.2\n0 nan 0.5 0.2 0.2\n")
    assert not boxes and kinds(issues) == ["bad_format"] * 4


def test_zero_size_and_duplicates(tmp_path):
    boxes, issues, _ = parse(tmp_path, "0 0.5 0.5 0 0.2\n0 0.5 0.5 0.2 0.2\n0 0.5 0.5 0.2 0.2\n")
    assert len(boxes) == 1
    assert sorted(kinds(issues)) == ["degenerate_box", "duplicate_box"]


def test_missing_label_is_unlabeled_not_background(tmp_path):
    img = make_image(tmp_path / "a.png")
    r = validate_image(img, tmp_path / "labels", NC)
    assert r.status == "unlabeled" and not r.usable


def test_empty_label_file_is_background(tmp_path):
    img = make_image(tmp_path / "a.png")
    (tmp_path / "labels").mkdir()
    (tmp_path / "labels" / "a.txt").write_text("")
    r = validate_image(img, tmp_path / "labels", NC)
    assert r.status == "background" and r.usable


def test_all_rows_invalid_needs_review(tmp_path):
    img = make_image(tmp_path / "a.png")
    (tmp_path / "labels").mkdir()
    (tmp_path / "labels" / "a.txt").write_text("9 0.5 0.5 0.2 0.2\n")
    r = validate_image(img, tmp_path / "labels", NC)
    assert r.status == "needs_review" and not r.usable


def test_broken_image_detected(tmp_path):
    img = tmp_path / "a.png"
    img.write_bytes(b"not an image")
    r = validate_image(img, tmp_path / "labels", NC)
    assert r.status == "broken" and r.issues[0].kind == "broken_image"
