# Test corpus

## Layout

```
tests/receipts/
├── ground_truth.json     # 44 entries (24 synthetic + 20 real), generated -
│                         # never hand-edited
└── synthetic/            # the 24 rendered receipts (clean + degraded)
```

Real receipts are not redistributable, so the corpus is **synthetic but honest**:
every image is rendered from explicit values by the parent project's
`tools/make_corpus.py`, so the ground truth is exact by construction.
Degradations applied per image are listed in `ground_truth.json`
(`degradations`): `rotate_small`, `blur`, `dim`, `low_contrast`, `noise`,
`shadow`, `perspective`.

Regenerate in the parent project (deterministic for a given seed):

```bash
cd D:/receipt-ocr
env -u PYTHONPATH .venv/Scripts/python.exe tools/make_corpus.py --count 24 --seed 20261008
```

## Ground-truth convention

* `subtotal` - the merchandise amount the receipt settles on: the printed
  `小计` / `Subtotal` / `合计` value when one is printed (merchandise lines only -
  service charge, discount and tax are separate lines), otherwise the
  pre-discount/pre-tax merchandise total. This is the convention the project plan
  uses for the Zara receipt (`shop_name: "ZARA"`, `subtotal: "284.20"`), and
  `subtotal_label_present` records which of the two cases applies.
* `total` - the final amount paid (`items ± service - discount + tax`).
* Money values are strings with two decimals.

## Real receipts

Real images are added by hand under `real/` (gitignored). Each one needs an
entry in `ground_truth.json` with `"synthetic": false`, for example:

```json
"real/zara_2023-06-26.png": {
  "shop_name": "ZARA",
  "subtotal": "284.20",
  "total": "284.20",
  "subtotal_label_present": false,
  "synthetic": false
}
```

`ground_truth.json` already carries the 20 `real/` entries measured in the parent
project; without those images `load_corpus` skips them, so `--eval tests/receipts`
here scores the 24 synthetic. The one real sample that ships is evaluated
separately (`image.png` at the project root, written to `results/image.json`)
because it lives outside the corpus directory.
