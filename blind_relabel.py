"""
blind_relabel.py — the blind re-labelling pass, and the agreement it reports.

Why this exists: every label in labels.csv was assigned by one person, and the
indicator categories were named after the stable/unstable call had been made,
so a category can quietly encode the label it was meant to explain. The fix is
a pass in which annotators see only the photograph.

    python blind_relabel.py prepare --out relabel_2026          # once
    #   give relabel_2026/images/ and a copy of relabel_2026/sheet.csv to each
    #   annotator; they fill the sheet without seeing labels.csv or the key
    python blind_relabel.py score relabel_2026/key.csv alice.csv bob.csv

`prepare` copies every image under a random identifier (the original filename
leaks the label: "unstable_crack_004"), strips all metadata, shuffles the order,
and writes an empty sheet plus a separate key. Keep the key away from the
annotators.

`score` reports Cohen's kappa between annotators for every field, each
annotator's agreement with the existing labels, and lists the disagreements to
adjudicate. Pure stdlib apart from Pillow, which `prepare` needs to re-encode.
"""
import argparse
import csv
import random
import secrets
from collections import Counter
from pathlib import Path

FIELDS = {
    # field: allowed values (empty = free text)
    "label": ["stable", "unstable"],
    "indicator": ["bedrock", "engineered", "vegetation", "crack", "scarp", "debris",
                  "displacement", "erosion", "none_visible"],
    "stage": ["precursor", "erosion", "failed", "not_applicable"],
    "scene": ["engineered", "natural"],
    "confidence": ["high", "medium", "low"],
}
SHEET_COLUMNS = ["blind_id"] + list(FIELDS) + ["notes"]

INSTRUCTIONS = """\
Blind labelling instructions
============================

Open each image in images/ and fill one row of the sheet for it. Do not look at
labels.csv, the key file or the project repository while labelling.

label       unstable if the photo shows at least one visible surface indicator of
            instability: tension crack, scarp, accumulated debris, displacement of
            ground or a structure, or active erosion/undercutting removing support.
            stable if none is visible. This is about what is visible, not whether
            the slope will fail.
indicator   the single most important thing you looked at. For a stable photo,
            what the slope mainly is (bedrock / engineered / vegetation).
stage       unstable photos only: precursor (signs before failure, structure still
            intact: cracks, creep, bulging wall), erosion (material being removed,
            no discrete failure), failed (the slope has moved, including partial
            failure beside an intact structure). stable photos: not_applicable.
scene       engineered (built: cutting, embankment, wall, riprap) or natural.
confidence  high / medium / low.
notes       anything that made the call hard.

Allowed values are listed in allowed_values.txt. Leave nothing blank.
"""


def prepare(out: Path, seed: int | None) -> None:
    from PIL import Image, ImageOps  # only prepare needs Pillow

    rows = list(csv.DictReader(open("labels.csv", encoding="utf-8")))
    images = {p.name: p for p in Path("slope_dataset").glob("*/*/*")}
    rng = random.Random(seed if seed is not None else secrets.randbits(64))
    rng.shuffle(rows)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; refusing to overwrite an earlier pass")
    (out / "images").mkdir(parents=True, exist_ok=True)

    key, sheet = [], []
    used = set()
    for r in rows:
        bid = secrets.token_hex(3)
        while bid in used:
            bid = secrets.token_hex(3)
        used.add(bid)
        # Re-encode rather than copy: the original file can carry EXIF, a
        # filename in XMP, or a PNG text chunk, any of which would unblind it.
        img = ImageOps.exif_transpose(Image.open(images[r["filename"]])).convert("RGB")
        img.save(out / "images" / f"{bid}.jpg", quality=92)
        key.append({"blind_id": bid, "filename": r["filename"]})
        sheet.append({c: (bid if c == "blind_id" else "") for c in SHEET_COLUMNS})

    with open(out / "key.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["blind_id", "filename"]); w.writeheader(); w.writerows(key)
    with open(out / "sheet.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, SHEET_COLUMNS); w.writeheader(); w.writerows(sheet)
    (out / "INSTRUCTIONS.txt").write_text(INSTRUCTIONS, encoding="utf-8")
    (out / "allowed_values.txt").write_text(
        "\n".join(f"{k}: {', '.join(v)}" for k, v in FIELDS.items()) + "\n", encoding="utf-8")
    print(f"wrote {len(sheet)} images, sheet.csv, INSTRUCTIONS.txt to {out}")
    print(f"KEEP {out / 'key.csv'} AWAY FROM THE ANNOTATORS")


def read_sheet(path: Path) -> dict:
    rows = {r["blind_id"]: r for r in csv.DictReader(open(path, encoding="utf-8"))}
    problems = []
    for bid, r in rows.items():
        for field, allowed in FIELDS.items():
            v = (r.get(field) or "").strip().lower()
            r[field] = v
            if v not in allowed:
                problems.append(f"{path.name} {bid}: {field}={v or '<blank>'}")
    if problems:
        raise SystemExit("fix these before scoring:\n  " + "\n  ".join(problems[:30]))
    return rows


def kappa(a: list, b: list) -> float:
    """Cohen's kappa for two raters over the same items."""
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def score(key_path: Path, sheets: list[Path]) -> None:
    key = {r["blind_id"]: r["filename"] for r in csv.DictReader(open(key_path, encoding="utf-8"))}
    truth = {r["filename"]: r for r in csv.DictReader(open("labels.csv", encoding="utf-8"))}
    data = [read_sheet(p) for p in sheets]
    ids = sorted(set(key).intersection(*[set(d) for d in data]))
    print(f"{len(ids)} images scored by {len(sheets)} annotator(s)\n")

    for p, d in zip(sheets, data):
        lab = [d[i]["label"] for i in ids]
        old = [truth[key[i]]["label"] for i in ids]
        agree = sum(x == y for x, y in zip(lab, old)) / len(ids)
        print(f"{p.name}: agrees with labels.csv on {100 * agree:.1f}% "
              f"(kappa {kappa(lab, old):.2f})")

    if len(data) >= 2:
        a, b = data[0], data[1]
        print(f"\nbetween {sheets[0].name} and {sheets[1].name}:")
        for field in FIELDS:
            xs = [a[i][field] for i in ids]; ys = [b[i][field] for i in ids]
            agree = sum(x == y for x, y in zip(xs, ys)) / len(ids)
            print(f"  {field:11} agreement {100 * agree:5.1f}%   kappa {kappa(xs, ys):.2f}")
        dis = [i for i in ids if a[i]["label"] != b[i]["label"]]
        print(f"\n{len(dis)} label disagreements to adjudicate:")
        for i in dis:
            print(f"  {i}  {key[i]:30} {a[i]['label']:9} vs {b[i]['label']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="export shuffled, unlabelled copies and an empty sheet")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=None, help="shuffle seed (default: random)")
    s = sub.add_parser("score", help="agreement between filled sheets and with labels.csv")
    s.add_argument("key", type=Path)
    s.add_argument("sheets", type=Path, nargs="+")
    args = ap.parse_args()
    if args.cmd == "prepare":
        prepare(args.out, args.seed)
    else:
        score(args.key, args.sheets)


if __name__ == "__main__":
    main()
