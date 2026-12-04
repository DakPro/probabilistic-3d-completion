# SuperFlex pseudo-ground-truth superquadric fits

Superquadric fits for three ShapeNet categories (chair 03001627, table 04379243, car 02958343), train and
val, produced with the pretrained SuperFlex model and then refined per object. They are the pseudo-GT
targets for `multi-head-superflex/configs/robust/train.yaml`.

## Files (`results/`)

| File | Contents |
|---|---|
| `train.npz` | Fits for all train objects of the three categories (15,952 objects) |
| `train_metrics.csv` | One row per train object: IoU, Chamfer, F-score, normals, number of primitives |
| `val.npz` | Fits for all val objects of the three categories (2,276 objects) |
| `val_metrics.csv` | Same columns, for `val.npz` |
| `summary_train.md`, `summary_val.md` | The per-category tables below |

Each `.npz` holds one row per object with the keys `names` (ShapeNet model id), `scale` (16x3),
`exponents` (16x2), `translation` (16x3), `rotation` (16x3x3), `exist` (16x1), `tapering` (16x2) and
`bending` (16x6), i.e. 16 primitives per object. Row `i` of the npz is the row with `index == i` in the
matching `_metrics.csv`; the csv also has a `category` column.

## Using them for training

`configs/robust/train.yaml` expects these exact paths, with each metrics csv next to its npz:

```
multi-head-superflex/data/output_npz/exp3/iou_tb/train.npz
multi-head-superflex/data/output_npz/exp3/iou_tb/train_metrics.csv
multi-head-superflex/data/output_npz/exp3/iou_tb/val.npz
multi-head-superflex/data/output_npz/exp3/iou_tb/val_metrics.csv
```

So copy those four files there unchanged. `data/` is gitignored in `multi-head-superflex`, which is why
the files live here.

The config's filter (`metric: iou`, `threshold: 0.8`) drops every object whose fit has IoU < 0.8, using
the metrics csv. The "kept" columns below show how many objects survive it.

## Quality

train:

| Category | Objects | Mean IoU | Median IoU | Kept (IoU >= 0.8) | Mean primitives |
|---|---|---|---|---|---|
| car | 5,248 | 0.826 | 0.869 | 3,504 (66.8%) | 4.1 |
| chair | 4,746 | 0.839 | 0.861 | 3,318 (69.9%) | 8.0 |
| table | 5,958 | 0.887 | 0.911 | 5,117 (85.9%) | 6.8 |
| all | 15,952 | 0.852 | | 11,939 (74.8%) | 6.3 |

val:

| Category | Objects | Mean IoU | Median IoU | Kept (IoU >= 0.8) | Mean primitives |
|---|---|---|---|---|---|
| car | 749 | 0.822 | 0.858 | 482 (64.4%) | 4.2 |
| chair | 677 | 0.847 | 0.870 | 491 (72.5%) | 7.9 |
| table | 850 | 0.889 | 0.912 | 751 (88.4%) | 6.9 |
| all | 2,276 | 0.854 | | 1,724 (75.7%) | 6.3 |

Car is the weakest category: only about two thirds of car objects pass the 0.8 filter, and car fits use
about 4 primitives on average versus 7-8 for chair and table.

## Things to know

- **10 model ids appear in both the chair and the table train lists** (ShapeNet files some models under both
  categories), so `train.npz` has 20 rows for them, one fit per category. The dataloader maps model id to
  row with a dict, so the later (table) row wins and both copies of the object are trained against the
  table fit. The two fits of each object have very similar IoU (within about 0.02), so this should be
  harmless; drop the 10 ids if you want to be strict. val has no duplicates.

## How they were made

`pipeline/` has the scripts that produced these files. You only need them to regenerate or extend the
results; see `pipeline/README.md`.

Settings differ from upstream SuperFlex to fit the compute budget: 250 refinement steps per object instead
of 1000 (on a car test, mean IoU 0.838 vs 0.845), all 100k occupancy points in the refinement loss, and no
`torch.compile`. Details are in `pipeline/README.md`.
