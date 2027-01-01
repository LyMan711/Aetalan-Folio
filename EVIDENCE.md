# What the proposals changed

Folio's most useful result so far is a choice. A reviewer can inspect a smaller proposal that sacrifices some potential recoveries to limit damage elsewhere. A single smooth curve or repeated vote cannot settle which sheet is correct.

## PHerc. 0358, Site B, X5 → X5b

We used [The Greek Library Team's published revisions](https://github.com/l-pommeret/PHerc0358-first-letters/tree/30375c2e46e6e355eb1838dfa915671218f57b49/submissions) and the [native CT volume](https://scrollprize.org/data_browser/PHerc0358). The search reads the earlier X5 chart and available CT samples without a mark or a later chart. We compared the proposed edits with X5b afterward. Treat the results as **retrospective development data**.

| Method on the same input | Recovered | Lost | Of those lost, severe | Net |
|---|---:|---:|---:|---:|
| Leave X5 unchanged | 0 | 0 | 0 | 0 |
| Folio, core | 2,322 | 11 | 0 | +2,311 |
| Folio, default | 2,716 | 136 | 14 | +2,580 |
| Local dark-gap voting control with edge processing | 2,882 | 188 | 57 | +2,694 |

**Reading this table.** Compare both directions between a vertex and the other local triangulated surface, using the larger distance. A recovery moves from over two native voxels to at most two. A loss crosses the other way. Severe losses end beyond four voxels. The common evaluation domain retained 31,456 of 32,232 positions after dropping 776 with unreliable comparisons such as a clipped search. Adjacent positions share geometry and are highly dependent. The counts describe geometric agreement. They do not measure letters, independent mistakes, or resolved sheet identities.

**What a reviewer gets.** Three locations, each with a proposed edit. The two modes move 4,374 and 5,186 vertices respectively across the full chart. A moved vertex can change a neighboring distance. An unchanged vertex can still be part of a changed triangle. The number moved and the number crossing a threshold answer different questions.

| Region in this comparison | Core net | Default net |
|---|---:|---:|
| Largest bend | +2,021 | +2,274 |
| Second site | +178 | +185 |
| Third site | +112 | +121 |

The control had the highest net gain among the tested variants. It is our implementation of a dark-gap search with our selection and edge processing, informed by the [authors' tracking work](https://github.com/l-pommeret/PHerc0358-first-letters/blob/30375c2e46e6e355eb1838dfa915671218f57b49/method/scripts/x5b_x5c/tracklib.py). We did not run their full pipeline. All three methods have trade-offs. Default and the control share 2,578 recoveries and 83 losses. Their severe losses occur at **disjoint** positions. Core's 11 losses are shared by both other methods. Removing the largest bend changes which method looks best. No general superiority claim follows.

## What changed when more CT was available?

We replayed the **same X5 chart** with 134 and 385 chunks. Complete profiles increased from 86,991 to 205,785 of the original 560,619 knots. Both rosters reflect development choices. This is a sensitivity check on known material.

Here we evaluated changes on the original grid, including neighboring positions that could be affected. We used both uniform diagonals for each reference, with a ±6-index local search. For each diagonal we took the larger directed distance. A clear gain or loss must cross the two-voxel threshold in the same direction for every comparison in the row. A severe loss ends beyond four for all of them. In the joint rows that means four comparisons across two related references. Missing or split results stay unresolved. These rules and the denominator differ from the shared 31,456-position table above.

| Chunks | Mode | Reference | Gained | Lost | Severe subset | Net | Previously good, now unresolved |
|---:|---|---|---:|---:|---:|---:|---:|
| 134 | Core | Both | 2,325 | 11 | 0 | +2,314 | 0 |
| 385 | Core | X5b | 2,195 | 561 | 442 | +1,634 | 0 |
| 385 | Core | X5c | 2,440 | 284 | 215 | +2,156 | 0 |
| 385 | Core | Both | 2,195 | 284 | 215 | +1,911 | 5 |
| 134 | Default | Both | 2,711 | 136 | 14 | +2,575 | 11 |
| 385 | Default | X5b | 3,118 | 816 | 494 | +2,302 | 10 |
| 385 | Default | X5c | 3,373 | 527 | 261 | +2,846 | 10 |
| 385 | Default | Both | 3,118 | 527 | 261 | +2,591 | 21 |

**Why patch-level review matters.** The expanded core run moved 4,882 vertices across five proposals. The third accounted for all 284 clear joint losses. We only know this after looking at later revisions. Rejecting that specific proposal in hindsight would give an unrealistically favorable score. The default mode also lost positions outside its third proposal.

| Proposal order | Core gained | Core lost | Core severe | Default gained | Default lost | Default severe |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1,871 | 0 | 0 | 2,771 | 74 | 0 |
| 2 | 212 | 0 | 0 | 224 | 2 | 0 |
| 3 | 0 | 284 | 215 | 0 | 449 | 261 |
| 4 | 112 | 0 | 0 | 123 | 2 | 0 |
| 5 | 0 | 0 | 0 | 0 | 0 | 0 |

For core proposal 5, five previously good positions became unresolved. Zero clear losses can hide a disagreement between revisions. Proposal order belongs to this replay. Do not apply those numbers to another queue.

Including transitions to and from unresolved cases, the count of jointly good positions increased by 1,910 for expanded core and 2,575 for expanded default. Among positions lacking a complete profile in the **original** 134-chunk roster, expanded core gained 210 and lost 255. This fails the expectation that the core mode would continue to avoid severe losses with more input.

**Replay details.** An internal accelerated sampler cached additional tiles in memory. It matched the original sampler on a synthetic boundary test and agreed exactly on the visibility mask, edited indices and coordinates in both 134-chunk runs. The original 385-chunk run hit its time limit. The expanded results above come from the accelerated replay alone. We checked all affected baseline distances against the previous grid evaluation. The included comparison command independently reproduced the core counts for each reference from the saved expanded coordinates, using the same distance kernel. The internal acceleration is separate from the released `--rapid` option.

## Where the method can mislead

- **Selection bias.** Complete 49-sample profiles were available at 86,991 of 560,619 original knots with the 134-chunk roster. The roster covered 9,543 of the 12,738 large same-index differences. Two comparison regions and eight additional scan chunks were selected with knowledge of the revision. Even in core mode, 287 moved vertices lacked a complete profile.
- **A different question gives a different score.** Distance to the vertex at the same chart index gives a core net gain of 642 across 560,228 matched indices. That figure and the mesh-distance net gain have different denominators and should never be combined.
- **Misleading agreement.** In a separate stress test using X5b as input and X5c as a proxy, moving the search grid by five columns produced a proposal that passed even an experimental stricter vote. Of 2,441 comparable positions in that region, 160 were lost, including 121 severe losses, with no recovery. This is a reason to inspect every proposed patch. The extra test filter is not a release feature.
- **Same scroll, reused geometry.** We screened an earlier W6 chart for a fully populated 81 × 81 held-out window. Every one of the 235,211 overlapping complete windows contained at least 284 knots within two voxels of a previously used X5, X5b or X5c vertex. No window qualified. This checks separation for the proposed test, not whether Folio can process incomplete windows. No independent-area score is claimed.
- **Scope.** The method preserves the index domain. It fills no holes and adds no newly unrolled region. We have no fresh blind test of this release, external adoption, reading improvement, operator time measurement or global intersection guarantee.

## What you can check

[Run the generated dome](README.md#run-the-synthetic-check) without scroll data. The local check uses the actual scan, apply and undo commands, validates the queue, tries invalid requests, and checks that the source remains intact. We tested on 64-bit Windows with CPython 3.10.11, NumPy 2.2.6 and Pillow 12.3.0. The synthetic curve is a single threshold edge, so this test cannot demonstrate disambiguation between layers.

On the original release (commit `be70339`), **76 tests passed**. Each mode generated one proposal on the same fixture and moved 1,428 knots. Against the analytical dome, the local [two-diagonal comparison](GUIDE.md#optional-comparison-with-a-later-revision) counted 2,556 potentially affected positions, 2,494 with reliable support in both charts, 1,192 recoveries and no losses. Three invalid operations were refused. Undo restored the original coordinate arrays and metadata bytes. These results test the software on known geometry.

For authorized local data, follow the [guide](GUIDE.md). Record the exact chart revision, chunk selection, grid origin, method and option flags before inspecting any reference. For each site, inspect the same location in the surface texture and native CT, including its boundary. Compare against the unedited surface, then a separately generated alternative. Record abstentions, losses, missing support and severe changes alongside any gain. Changing the available chunks can change the queue.

The public package includes the working proposal and editing software, tests, a synthetic review and these aggregate results. The historical scan subset, exact location list, derived charts, experimental control and evaluation archives are excluded. Running the fixture alone will not reproduce the historical table. No historical CT image is represented by the synthetic figure.
