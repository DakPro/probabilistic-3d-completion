# comparison_results

Output of `model-evaluation-standard/render_compare.py`: every approach on the same chairs, for the
presentation's conclusion slides.

- `chair<idx>/`: one image per approach and chair (`<NAME>_best.png`, `<NAME>_umap.png`), plus `scan.png` and `gt.png`
- `compare_chair<idx>.png`: the merged image per chair. Top row: partial scan, SuperFlex, A to E best guesses.
  Bottom row: ground truth, A to E uncertainty maps.

Chairs picked for the slides, best first: **202, 69, 44, 109, 621, 521, 152**.

```
python model-evaluation-standard/render_compare.py render --cache <val_chair_occluded.pt> --indices 202 69 44 109 621 521 152
python model-evaluation-standard/render_compare.py compose --indices 202 69 44 109 621 521 152
```
