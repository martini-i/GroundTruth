# Dataset licensing

The source code in this repository is under the MIT License (`LICENSE`). The
images in `slope_dataset/` are **not**: each keeps the licence it was published
under, recorded per image in `labels.csv`.

| `source` in labels.csv | Licence | Images | What reuse requires |
|---|---|---|---|
| `field` | CC BY-SA 4.0 | 55 | The author's own photographs. Credit "Martin Nguyen, GroundTruth", share adaptations alike. |
| `commons_ccbysa` | CC BY-SA (2.0–4.0, version in `notes`) | 114 | Credit the photographer named in `notes`, link the licence, share adaptations alike. |
| `commons_ccby` | CC BY (2.0–4.0, version in `notes`) | 10 | Credit the photographer named in `notes`, link the licence. |
| `commons_cc0` | CC0 / public domain | 17 | Nothing; attribution appreciated. |
| `unknown` | **none known** | 6 | No licence is offered. See below. |

The `notes` column holds the author and the Wikimedia Commons address for every
Commons image, which is the provenance the licences require.

Because most images are CC BY-SA, a redistributed copy of the dataset as a whole
should be offered under CC BY-SA 4.0, with the per-image credits above.

`labels.csv` itself (labels, notes, site groups) is released under CC BY-SA 4.0.

Six images (`source` = `unknown`) have no recorded origin. They are kept so that
the published results can be reproduced, but no licence to reuse them is offered,
and they must be left out of any redistributed copy of the dataset. Four of them
show soil creep, which is why they were kept rather than removed. If you know
where one of them came from, open an issue.

Eight further images with identifiable third-party owners (street-level imagery
screenshots and a commercial website photo) were removed in December 2026.
