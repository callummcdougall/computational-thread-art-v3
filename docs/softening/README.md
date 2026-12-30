# Softening the portraits: record of attempts

Goal (29 Dec 2026): our Pearl Earring was too sharp, with all-or-nothing bands of one colour (the shadow stopping dead
at the cheek). Abakumova's version of the same painting blends everywhere. Every attempt is listed here. Settings for
each name are in `experiments/soften.py`; run one with `python experiments/soften.py NAME`. Full-size results are in
`outputs/NAME/`. Score = colour error (lower is better) / tone match (higher is better) against the unsharpened source.

Sheets: `soften_round1.jpg`, `soften_round2.jpg`, `soften_best_round2.jpg` (in this folder).

## New method (painter.py), 280 hooks

| Name | What changed | Lines | Score | Verdict |
|---|---|---|---|---|
| sw280_3 | The starting point: sharpen 200, darker-errors x3, 3 sweeps | 16,126 | 9.6 / 0.96 | Accurate but harsh; hard shadow edge |
| s_soft | No sharpening, no contrast boost, dark and light errors equal | 8,562 | 15.0 / 0.95 | Shadow edge gone, but dim and muddy; eyes lost |
| s_soft_td | As s_soft with a little sharpening (60) and darker-errors x1.5 | 8,943 | 13.0 / 0.96 | Slightly clearer, still dull |
| s_thin | s_soft, thread 0.6x as wide, more lines | 13,896 | 14.9 / 0.95 | No real change |
| s_prim | s_soft, six pure colours (white, 2 blues, red, ochre, black) | 7,150 | 16.5 / 0.95 | Mixed texture, dimmer |
| s_prim_cyc | s_prim, colours laid in 16 rounds instead of 6 | 7,285 | 17.5 / 0.95 | No gain |
| s_prim_thin | s_prim with thin thread | 11,732 | 16.1 / 0.95 | No gain |
| _quick_spread | Area of effect, small trial (200 hooks, thick thread, 1 sweep) | 2,985 | n/a | Coarse, but vivid and well mixed; user liked it from a distance |
| a_spread | s_soft + area of effect (blur radii 0, 0.5%, 1.5% of width) | 9,149 | 12.6 / 0.95 | Better than s_soft, still dim without sweeps |
| a_spread_prim | a_spread with six pure colours | 8,295 | 12.7 / 0.96 | Similar; redder lips |
| a_spread_thin | a_spread with thin thread | 14,254 | 13.1 / 0.96 | Similar |
| a_spread_wide | a_spread with wider area (1%, 3%) | 8,328 | 13.1 / 0.95 | Vaguer; a dark bar over the eyes |
| **a_spread_sw** | a_spread + 2 refinement sweeps | 13,917 | 12.5 / 0.95 | **Best soft one so far**: bright face, red lips, shadow blends. Still has dark lines through the eyes and ochre fans from the bottom edge |

## Old method (image_color.py), 400 hooks, 16,000 lines, unsharpened source

| Name | What changed | Score | Verdict |
|---|---|---|---|
| os_plain | Usual seven colours | 18.5 / 0.76 | Washed out, white beams across the face |
| os_prim | Six pure colours | 19.6 / 0.82 | Red lips, but white beams and a blank face |

## What this shows so far

- The hard edges came from our own settings (sharpening the source, and counting darker-than-source errors three times).
- Removing them alone makes the picture muddy. Judging each line by its effect on the blurred picture ("area of
  effect"), together with refinement sweeps, gets softness and brightness together.
- Pure-colour palettes, thinner thread and more interleaving matter much less than those two.
