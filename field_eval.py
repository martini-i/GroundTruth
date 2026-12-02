"""
field_eval.py — score a field test: the evaluation cross-validation cannot do.

Every number in metrics.json comes from curated photographs that the model's own
dataset contains. This measures how the deployed pipeline behaves on new slopes
photographed in the field, by other phones, in other light.

Protocol (paper, Section 10.2):
  1. Pick at least 20 slopes that are not in the dataset, about half showing no
     indicators. Record a label for each ON SITE, where you can see it from
     several angles, not from the photos.
  2. Photograph each slope from 3 positions with 2 phones, on 2 occasions with
     different light.
  3. Run every photo through the web app (select them all at once) and press
     Download CSV. That file is the first input here.
  4. Fill a field sheet, one row per photo:
         file,slope_id,onsite_label,phone,lighting,crop_ok
     crop_ok is yes/no: does "Show crop" still contain the slope? Judge it by eye.

    python field_eval.py groundtruth-results.csv field_sheet.csv

Reports: gate refusal rate on genuine slope photos, crop-failure rate, within-
slope agreement (share of a slope's photos landing in its most common band),
and accuracy and recall against the on-site labels — overall and by phone and
by lighting. Pure stdlib.
"""
import argparse
import csv
from collections import Counter, defaultdict

FLAG = 0.35


def load(results_csv, sheet_csv):
    res = {r["file"]: r for r in csv.DictReader(open(results_csv, encoding="utf-8"))}
    rows = []
    missing = []
    for s in csv.DictReader(open(sheet_csv, encoding="utf-8")):
        r = res.get(s["file"])
        if r is None:
            missing.append(s["file"])
            continue
        rows.append({**s, **r})
    if missing:
        raise SystemExit(f"{len(missing)} photo(s) in the sheet are not in the results: {missing[:5]}")
    return rows


def summarise(rows, title):
    n = len(rows)
    if n == 0:
        return
    refused = [r for r in rows if r["status"] == "refused"]
    failed = [r for r in rows if r["status"] == "error"]
    scored = [r for r in rows if r["status"] == "done"]
    crop_bad = [r for r in scored if r.get("crop_ok", "").strip().lower() == "no"]
    print(f"\n== {title}  ({n} photos, {len({r['slope_id'] for r in rows})} slopes)")
    print(f"  refused by the input gate   {len(refused):4d}  ({100 * len(refused) / n:.1f}%)")
    if failed:
        print(f"  failed (not an image etc.)  {len(failed):4d}")
    if scored:
        print(f"  crop removed the slope      {len(crop_bad):4d}  ({100 * len(crop_bad) / len(scored):.1f}% of scored)")
        flag = lambda r: float(r["p_unstable"]) >= FLAG
        pos = [r for r in scored if r["onsite_label"] == "unstable"]
        neg = [r for r in scored if r["onsite_label"] == "stable"]
        acc = sum(flag(r) == (r["onsite_label"] == "unstable") for r in scored) / len(scored)
        print(f"  agreement with on-site label at {FLAG}: {100 * acc:.1f}%")
        if pos:
            print(f"  unstable recall             {100 * sum(map(flag, pos)) / len(pos):.1f}%  (n={len(pos)})")
        if neg:
            print(f"  stable recall               {100 * sum(not flag(r) for r in neg) / len(neg):.1f}%  (n={len(neg)})")
        by_slope = defaultdict(list)
        for r in scored:
            by_slope[r["slope_id"]].append(r["band"])
        multi = {k: v for k, v in by_slope.items() if len(v) > 1}
        if multi:
            share = [Counter(v).most_common(1)[0][1] / len(v) for v in multi.values()]
            print(f"  within-slope agreement      {100 * sum(share) / len(share):.1f}%  "
                  f"(mean share of a slope's photos in its most common band, {len(multi)} slopes)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results_csv", help="the app's Download CSV export")
    ap.add_argument("field_sheet", help="file,slope_id,onsite_label,phone,lighting,crop_ok")
    args = ap.parse_args()
    rows = load(args.results_csv, args.field_sheet)
    summarise(rows, "all photos")
    for key in ("phone", "lighting"):
        for value in sorted({r[key] for r in rows}):
            summarise([r for r in rows if r[key] == value], f"{key} = {value}")


if __name__ == "__main__":
    main()
