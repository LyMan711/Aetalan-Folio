# Running Folio on an authorized local copy

Start in the `folio` directory with the [README prerequisites](README.md#run-the-synthetic-check). Keep all actual volume, chart and output paths outside your source checkout. The relative paths below are placeholders for local paths. Do not use paths containing `..`. Never use a later revision as the input scan.

## Data contract

- Use an authorized local PHerc0358 chart aligned to native XYZ scan voxels. The source directory needs `meta.json` and three single-channel float32 TIFF planes `x.tif`, `y.tif`, `z.tif`. Missing knots must be `(-1,-1,-1)`. Top-left image origin. Maximum 3 million knots. This version supports the 9.362 µm volume `20250821151737` at scale [0.25, 0.25]. See `h13_io.ALLOWED` for all mandatory metadata.
- Point to an uncompressed Zarr v2 **level 0** with `.zarray`, slash-separated `z/y/x` keys and 128-cubed unsigned-byte chunks in C order. See `h13_io.ARRAY` for the exact contract. A local chunk subset is sufficient. Padded boundary chunks are unsupported. Missing samples stay unknown. Surface processing can still move a knot near an incomplete profile. Do not substitute zero-filled or rescaled chunks.
- An optional `--selection selection.json` maps local chunk keys in `z/y/x` order to lowercase SHA-256 digests. Use it to specify the exact roster if you have extra chunks on disk. The program checks each chunk it uses. Do not change the files while it runs. A new roster can change the proposals.
- Use trusted local directories without links. Choose a fresh output directory whose parent exists, outside both inputs. Never work in a directory that another process is writing. If a run fails, retain the original, investigate and use a new destination.
- The prototype is CPU-only. A complete scan can take tens of minutes. The optional slice viewers can add many megabytes of private data. The program does not transfer data or require an account.

## What a zero count means

A scan can finish without ever checking a window. Read the banner at the top of `index.html` before interpreting the map. A full CT profile means all 49 samples along the source normal were available. Even 100% profile availability can yield **zero windows examined**.

| Result | What to do |
| --- | --- |
| No windows examined | Check the grid size, holes, neighboring knots and CT coverage. Retry with more surrounding surface from the same original chart if available. Never pad or duplicate coordinates to reach a threshold. |
| Initial checks ran but the profiles are fragmented or the windows cannot cross-check | Inspect manually. More passes over the identical crop cannot supply the missing evidence. |
| Windows examined with no proposal | Some candidates may have been withheld. Errors can remain. |
| Sites to review | Inspect each proposal and keep the original until you have chosen specific edits. |

For an empty queue on a chart up to 113 × 113 knots, add `--sections` and choose a fresh output folder to inspect available CT samples. Click the map or use the slider, switch between rows and columns and toggle the original grid line. Indices start at zero. The vertical axis follows each knot's normal from −24 to +24 voxels. Gray values are interpolated and rounded for display. Teal hatching marks missing samples. These read-only profiles cannot establish sheet identity. Keep the resulting HTML private.

### For integrations

Successful scans include `screening` in the JSON printed to stdout and `info.screening` in `manifest.json`. Use `status` and `reason` together. A failed command or missing manifest means the result is unavailable. In an older queue without these fields, treat the diagnosis as unknown. A zero exit code only indicates a completed command.

- `not_examined` reports `narrow_grid`, `too_few_knots` or `incomplete_profiles`. One initial window needs at least 4 rows, 4 columns and 179 existing knots with full profiles.
- `no_proposal` reports `fragmented_profiles`, `too_few_views`, `withheld` or `no_candidate`. The first two prove a shortfall in the current input. The others do not rule out additional limitations. A starting patch needs 179 connected profiles, counting diagonal neighbors. Each supporting group needs at least 90 knots shared with different windows. Folio needs three groups with distinct crop and start pairs. `view_upper_bound` is a ceiling based on overlap and window geometry. It never guarantees that enough groups will agree.
- `review` identifies a nonempty queue. Require human selection before applying any edit.

`examined_windows` counts initial passes including repeats. `examined_profiles` counts distinct complete source profiles covered by those windows. Neither quantity measures correctness. `manual_profiles` indicates a read-only preview in the index. No preview pixels are included in the manifest or terminal output. Scans without `--sections` omit this preview.

## Review, then write a copy

```sh
python -B h13_folio.py scan old.tifxyz level0 review --sections --core
```

Read `review/index.html` locally. Numbers are **specific to that queue**. Open a proposed edit and inspect its changes. If you used `--sections`, compare the same texture position with the native XY, XZ and YZ planes. The texture panel uses four intervals per chart step. Its interpolation adds no scan resolution. Check the sides of the apparent bend, small movements and places where both positions have strong edges. Thin stripes, missing observations and neighboring layers can fool all routes at once. Four in-window controls use regular-depth tracing. They do not repeat the selection, deeper observation or retraction steps. A group count describes the initial vote on a whole window. It provides no calibrated pointwise confidence.

In the following example only item 1 has been accepted. Replace the numbers with those you actually reviewed. To accept items 1 and 3, pass `--only 1 3` to both commands. To leave them all unchanged, stop after review.

```sh
python -B h13_folio.py apply old.tifxyz review trial.tifxyz --only 1
python -B h13_folio.py undo trial.tifxyz review restored.tifxyz --only 1
```

These commands produce new tifxyz directories. Trial metadata includes a new ID, a review receipt and a warning. Reuse only the exact queue, selection and derived chart for undo. Restoration covers the decoded coordinate arrays and original metadata bytes. TIFF file compression can differ. Keep the parent chart, queue, input chunks and original files. Checksums detect changes against the supplied records. Keep a separate trusted original. Checksums provide no authentication.

**Use `h13_folio.py` for all three commands.** Request slice viewers at scan time. Treat every real output, including HTML, as private derived data.

## Review the edited copy

After applying the patches you checked, point a new scan at the edited copy. Use a separate directory for every pass. Keep the flags and selected chunks fixed if you want to isolate the effect of the edit.

```sh
python -B h13_folio.py scan trial.tifxyz level0 second_review --core --sections --rapid
```

On the smoke test, replace `trial.tifxyz` with `first_trial/edited.tifxyz` and `level0` with `first_trial/level0`. With both runs in core mode, we got one proposal, then none after applying it. The original queue was refused on the changed chart. After undo, a fresh scan reproduced the original queue byte for byte on our test machine. The included example auto-accepts only its generated dome.

Each new scan uses the chart you give it. It carries no learned preference from a prior rejection. Keep your notes separately. No new proposal does not establish that the sheet is correct. For multiple edits, retain every intermediate chart and queue and undo in reverse order. Treat any newly generated page as private.

## Optional comparison with a later revision

Use an independently obtained chart only after saving your proposed edits. Verify that the physical volume, coordinate system and row-by-column correspondence agree. The program checks format and dimensions but cannot establish registration. It expects identical valid knots in the before and after charts.

```sh
python -B compare_edits.py old.tifxyz trial.tifxyz later.tifxyz
```

This command reads all three inputs and prints aggregate counts without changing them. It covers every original knot whose ±6-index search window could touch an edit. The rest cannot change this local comparison. At each knot it takes the larger of the two directed vertex-to-surface distances, separately for both uniform diagonals. Missing, clipped and uncertain comparisons do not count as wins.

- A recovery starts above two voxels for both diagonals and finishes within two for both. A loss is the reverse. A severe loss ends above four for both.
- `was_good_now_unsupported` counts formerly good positions missing reliable support. `was_good_now_split` counts formerly good positions where the two diagonals now disagree at the threshold. Treat either as a review flag.
- `net` is recovered minus lost. `change_in_good_count` includes changes to and from unresolved positions, so it may differ. The reference itself can be wrong.

The historical comparison table used a shared domain across many methods. This command checks one user's edited chart against one revision on its affected neighborhood. The stricter two-diagonal rule and different denominator can produce different counts.

## What a vote means

At each of four grid origins, examine four 81-knot tilings. A window needs at least 179 knots with a 49-sample profile. Trace upward crossings of intensity 100 from up to nine starts. Prefer a route that agrees with many old knots. Require 90 large displacements to recur within two scan voxels in another tiling, then consider disjoint windows. Recenter around the original rough center with a maximum width of 113 knots and rerun. Require a proposal and two other groups, each supporting at least 90 corresponding large movements. The supported points may differ between groups. Deduplicate identical crops with identical coarse centers and recheck the count. This is repeated measurement of one scan.

Look a little deeper only near clusters of missing internal tracks. Reassess the edited region after removing two rims. By default, reduce movement near branches with 9 to 89 core knots while preserving the largest core. The core option uses a neighborhood of that largest core alone. Every edited point stays within 22 scan voxels of its parent. Check local seams and both uniform ways of triangulating quads. The program can withdraw an entire proposal. It does not perform a global intersection search on your chart. The CT route flags describe the regular-depth trace. Small moves do not receive the same evidence checks as movements over two voxels.


## Optional acceleration

Add `--rapid` to the end of **scan** to reuse ordinary CT samples in memory during that run. For example, if the inputs below are local PHerc. 0358 data in the supported geometry, use

```sh
python -B h13_folio.py scan old.tifxyz level0 private_review --sections --core --rapid
```

Keep the same `apply` and `undo` commands. Run the sample first. This flag is optional. The standard command still traces every window from scratch. Compare only runs with identical source charts, chunk lists and options.

- This path caches dense rays and crossing depths. Window borders are recalculated. Tracing, group selection, edge checks and which chart changes you can apply are unchanged. It may prefetch rays beyond a window within the specified CT roster. Always restrict the input directory or use `--selection` if you need to limit the roster.
- The 448 MB limit concerns retained arrays in the tile cache only. The scan also needs memory for the chart, volume reader, temporary arrays, candidate tracks and reports. The cache disappears on exit. The Zarr level must use **uncompressed** supported chunks. The tool never downloads or unpacks a missing or compressed chunk.
- Inspect a new queue locally. Three different starting groups can still follow the wrong layer, and damage can occur when only a narrow strip is visible. A short review list does not establish that the remaining surface is correct. Default and `--core` proposals can disagree. Use one queue at a time. No performance claim for another device, scan, surface or operator is implied.

`test_h13_rapid_copy.py` runs both paths on a synthetic surface with a protrusion and compares the actual review files. No reference surface, real CT, compressed dataset or user chart is bundled.
