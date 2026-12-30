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

| a_sw_prim | a_spread_sw with six pure colours | 11,807 | 12.2 / 0.97 | Similar to a_spread_sw |
| a_sw_nofocus | a_spread_sw without the face weighting, sharpen 60 | 12,745 | 12.1 / 0.96 | Similar |
| a_sw_thin, r_* | Stopped unfinished: each took 3+ hours and the plan changed (see round 5) | | | |

## Round 5: her recipe, small quick trials (200 hooks, x=280, about 5,000 lines, 6 minutes each)

Her close-up photos show five pure threads (white, lemon yellow, red, blue, black) on bare wood, with the wood showing
through in the face. Source is now `images/pearl_ring.jpg`: the painting stretched 5% wider and cropped to her circle
(measured by fitting her photo to the painting). Score here = colour error / tone match against HER piece, not the painting.
Sheet: `soften_round5_small.jpg`.

| Name | What changed | Lines | Score vs hers | Verdict |
|---|---|---|---|---|
| h_wood | Five threads, wood board, area of effect, 1 sweep | 4,760 | 11.2 / 0.91 | Red and yellow now run through the face and scarf, as in hers |
| h_wood_imp | + eyes-and-lips importance map | 5,098 | 11.4 / 0.91 | Slightly clearer eye and lips |
| h_wood_imp_mix | + wrong-hue penalty halved (chroma 3) | 5,223 | 11.4 / 0.92 | Best tone match; most mixed |
| h_wood_imp_sharp | + sharpen 80, darker-errors x1.5 | 5,428 | 11.7 / 0.91 | Harsher, no gain |
| h_black_imp | Same five threads on a black board | 5,181 | 11.1 / 0.92 | Works too; face darker and busier |
| h_wood_p7 | Wood board but the old seven colours (with skin, ochre, brown) | 7,151 | 12.0 / 0.92 | Back to one colour per area: confirms the palette is what spreads the red |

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

## Numbers

Every attempt has a number (order tried), set in `ORDER` in `experiments/soften.py`: (1) sw280_3, (2) s_soft,
(3) s_soft_td, (4) s_thin, (5) s_prim, (6) s_prim_cyc, (7) s_prim_thin, (8) _quick_spread, (9) a_spread,
(10) a_spread_prim, (11) a_spread_thin, (12) a_spread_wide, (13) a_spread_sw, (14) os_plain, (15) os_prim,
(16) a_sw_prim, (17) a_sw_nofocus, (18) h_wood, (19) h_wood_imp, (20) h_wood_imp_mix, (21) h_wood_imp_sharp,
(22) h_black_imp, (23) h_wood_p7, then as listed below.

## Round 6: her recipe at full size (280 hooks, x=400, thread 0.00035, 2 sweeps, about 50 minutes each)

Sheets: `full_round6.jpg` (photo-like view), `full_round6_zoom.jpg` (headband close-up beside hers).

| No. | Name | What changed | Lines | Score vs hers | Verdict |
|---|---|---|---|---|---|
| 24 | f_her | (20) at full size | 13,367 | 11.3 / 0.92 | In the photo-like view, the same class as hers. Dark band through the eyes; fan across the collar |
| 25 | f_her_blue | lighter blue thread (70,115,195) | 12,387 | 11.0 / 0.93 | Closest scarf colour |
| 26 | f_her_six | light blue added as a sixth thread | 14,121 | 11.1 / 0.92 | Most variation in the scarf |

Close-up finding: her threads are thicker and fewer than ours, with bright white on top. Ours is a fine even mesh.

## Round 7: small trials (200 hooks unless said), hook jiggle 0.3 and fine-detail weight

| No. | Name | What changed from (19) | Lines | Score vs hers | Verdict |
|---|---|---|---|---|---|
| 27 | j_base | hook jiggle | 5,116 | 11.3 / 0.91 | No visible change; fans from single hooks remain |
| 28 | j_fine | + unblurred comparison weighted 1.0 instead of 0.3 | 6,129 | 11.4 / 0.90 | Far eye a little clearer; teeth and highlights still missing |
| 29 | j_fine_sharp | + sharpen 80 | 6,133 | 11.0 / 0.90 | Slightly crisper mouth |
| 30 | j_fine_black | (28) on black board | 6,386 | 11.3 / 0.90 | Busier, darker face |
| 31 | j_fine_hooks | (28) with 280 hooks, thread 0.00045 | 8,259 | 10.8 / 0.91 | Best of the round: finer texture |
| 32 | j_fine_imp | (28) with importance gain 20 | 6,538 | 12.1 / 0.88 | Worse: crowds the face |

## Round 8: small trials on (31). Sheet `soften_round8_small.jpg` (photo-like view)

| No. | Name | What changed from (31) | Lines | Score vs hers | Verdict |
|---|---|---|---|---|---|
| 33 | w_c24 | colours woven in 24 rounds (was 6) | 11,794 | 11.5 / 0.91 | Uses many more lines; more red in the face; busier, not clearly better |
| 34 | w_c100 | 100 rounds | 13,142 | 11.7 / 0.90 | As (33), slightly messier |
| 35 | w_light | source brightened 1.25x | 9,606 | 14.5 / 0.92 | Clean bright face, closest to hers in the face (score is hurt by overall brightness) |
| 36 | w_darkwood | darker board (150,110,75) | 8,597 | 10.8 / 0.92 | Darker and heavier; no more white in the face |
| 37 | w_c24_light | 24 rounds + brightened | 13,199 | 13.6 / 0.92 | Bright face with more red; busy |
| 38 | w_blue | lighter blue thread | 7,820 | 10.4 / 0.92 | Best score; scarf closer to hers |

How results are shown: `experiments/fairview.py NAME` makes a photo-like view (realistic threads, shrunk to the size
of her web photos) and a headband close-up. The plain previews exaggerate stray lines.
