# Folio · Reversible surface repairs for PHerc. 0358

A surface can look smooth and still cross onto the next sheet. **Folio proposes edits to an existing papyrus surface, lets you inspect them against CT slices, and writes only the patches you select to a new tifxyz chart.** Keep the original and the review queue. You can undo the edits into another copy.

![Cross-section of the synthetic test case. The original grid stays flat while the proposed repair follows the simulated bend.](demo/profile.svg)

## Try it without a CT download

Download the repository ZIP, extract it, and **open [demo/index.html](demo/index.html) in a local browser** with JavaScript enabled. GitHub's file view shows the source. The English and Chinese views run offline.

1. Open **Slice the CT**. Move through the three planes at one location. Toggle the original and proposal to see where the flat chart leaves the simulated bend.
2. Open **Inspect edits** from the queue. Check the boundary as well as the largest move. The pages display a proposal. Saving a chart requires a separate command.
3. To try the entire edit and undo cycle, run the check below. The demo contains a generated dome and a missing knot. All the scan samples in the demo are artificial.

**An empty queue can mean no check ran.** Open [the small synthetic chart](demo/small.html) locally. All 169 profiles are present, but a single window needs at least 179. Try the row and column controls to inspect the CT without applying an edit. [Read the screening results](GUIDE.md#what-a-zero-count-means) before interpreting a zero count. This update changes reporting and read-only inspection. The historical measurements below refer to the original release.

## What happened on a real scroll?

On a historical PHerc. 0358 Site B surface, Folio located **three proposals** from the older chart and a local CT subset. On 31,456 comparable positions, the core option brought 2,322 positions within two voxels of the next revision and moved 11 out of tolerance. The strongest local comparison recovered more positions and also lost more. The largest bend contributed 87% of the core net gain.

**A larger CT subset exposed a failure.** Replaying the same chart with 385 chunks gave five proposals. In a separate, stricter comparison with two revisions, one core proposal accounted for all 284 clear regressions, including 215 severe discrepancies. Folio could not tell the reviewer which patch to refuse. Inspect each one before applying it.

![Core-mode historical replay. Three proposals gained 1871, 212 and 112 positions. One lost 284. The fifth had no clear gains or losses.](patches.svg)

The later revisions are proxies. Sampling favored known changes. See [the full comparison, failures and coverage limits](EVIDENCE.md). We have no independent confirmation of the sheet, additional readable text or time saved.

## Run the synthetic check

Use CPython 3.10+ with NumPy and Pillow. From the extracted directory, use an isolated Python environment.

```sh
cd folio
python -m pip install -r requirements.txt
python -B smoke_folio.py first_trial --core
python -B check_dome.py first_trial
python -B -m unittest discover -s . -p "test_*.py"
```

The smoke test generates its own scan, runs the CLI and accepts one **synthetic** proposal. Expect 1,428 edited knots in this fixture, three refused invalid operations, and `restored` set to `true`. It checks the restored coordinates and original metadata, leaving all outputs in a new directory. To compare modes, omit `--core` and use a different output directory.

The second command checks the edited surface against the equation that generated the simulated edge. It reports 1,192 recoveries and zero losses in this fixture. The number of moved knots can exceed the number of threshold crossings.

## Run on your own authorized inputs

The current adapter accepts a PHerc. 0358 chart at scale 0.25 and its aligned uncompressed, native-resolution Zarr v2 volume. Read [the input contract and workflow](GUIDE.md) before running. From `folio/`, replace these placeholders with local paths outside the checkout. The destination must be new.

```sh
python -B h13_folio.py scan old.tifxyz level0 review --core --sections --rapid
```

Open `review/index.html`. Accept nothing if the proposed layer is unclear. If you have inspected item 1 and choose **only that item**, use the following commands.

```sh
python -B h13_folio.py apply old.tifxyz review trial.tifxyz --only 1
python -B h13_folio.py undo trial.tifxyz review restored.tifxyz --only 1
```

Use identical item numbers and the same queue for undo. Never upload real queues, HTML, charts or input chunks with a bug report. The tool keeps the grid and its holes, has no trained weights and does not detect ink. The proposal votes share one scan. They cannot give a probability of being on the right layer.

You can [scan the edited copy again](GUIDE.md#review-the-edited-copy) or [measure changes against an aligned revision](GUIDE.md#optional-comparison-with-a-later-revision). The scan itself never needs that revision.

## Credits and license

- Scan data for development came from [Vesuvius Challenge – CT Scans of Herculaneum Papyri](https://scrollprize.org/data), Giorgio Angelotti and colleagues. [PHerc. 0358](https://scrollprize.org/data_browser/PHerc0358) uses volume `20250821151737` at 9.362 µm.
- Surface revisions by [The Greek Library Team](https://github.com/l-pommeret/PHerc0358-first-letters/tree/30375c2e46e6e355eb1838dfa915671218f57b49), Jules Deret, Thibault Wagret and Luc Pommeret. Their [tracking work](https://github.com/l-pommeret/PHerc0358-first-letters/blob/30375c2e46e6e355eb1838dfa915671218f57b49/method/scripts/x5b_x5c/tracklib.py) informed the search and local controls. Folio implements its own pipeline.
- [MIT](LICENSE) covers the original software, documentation and synthetic example in this repository. Real scans, meshes, images and other research inputs are excluded. They retain their own [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) terms. See the [source repository's license](https://github.com/l-pommeret/PHerc0358-first-letters#licence). This project is independent of the organizers and the chart authors.
- Developed with assistance from OpenAI Codex. See [Evidence](EVIDENCE.md) for the distinction between executable tests and retrospective measurements.
