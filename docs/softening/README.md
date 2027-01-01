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
| 35 | w_light | source brightened 1.25x | 9,606 | 14.5 / 0.92 | Rejected by eye: stark and binary again. Multiplying brightness clips the highlights. Use `gamma` instead |
| 36 | w_darkwood | darker board (150,110,75) | 8,597 | 10.8 / 0.92 | Darker and heavier; no more white in the face |
| 37 | w_c24_light | 24 rounds + brightened | 13,199 | 13.6 / 0.92 | Bright face with more red; busy |
| 38 | w_blue | lighter blue thread | 7,820 | 10.4 / 0.92 | Best score; scarf closer to hers |

How results are shown: `experiments/fairview.py NAME` makes a photo-like view (realistic threads, shrunk to the size
of her web photos) and a headband close-up. The plain previews exaggerate stray lines.

(39)-(41) f2_light, f2_light_c24, f2_light_thick: full-size runs on the brightened source, stopped unfinished after (35) was rejected.

# Mona Lisa (rounds 10 onward)

Switched subject because her web photo of the Pearl Earring is a weaker version of her piece. Source `images/mona_ring.jpg`
(her framing: the painting cropped, no stretch), importance map `mona_ring_w.png`. Small trials: 280 hooks, x=280,
thread 0.00045, her five threads on wood. Scores are against her piece (colour error / tone match); judge by eye first.

## Round 10: the painting as it is. Sheet `mona_round10_small.jpg`

| No. | Name | What changed | Lines | Score | Verdict |
|---|---|---|---|---|---|
| 42 | m_base | (31) recipe on the Mona Lisa | 7,384 | 11.8 / 0.91 | Scratchy |
| 43 | m_c24 | 24 rounds | | 12.3 / 0.91 | Good from a distance, nice gradients |
| 44 | m_c24_blacklast | black goes on last | | 12.7 / 0.91 | As (43) |
| 45 | m_c100 | 100 rounds | | 12.3 / 0.91 | As (43) |
| 46 | m_c24_green | green thread added | | 13.1 / 0.91 | As (43) |
| 47 | m_c24_thick | thicker thread | | 14.5 / 0.85 | Bad |

All far too dark and orange; white thread hardly used (0-7 lines). The painting is too dark and warm for these threads.

## Round 11: lifting mid-tones (`gamma`) and saturation. Sheet `mona_round11_small.jpg`

| No. | Name | What changed from (43) | Score | Verdict |
|---|---|---|---|---|
| 48 | m_g6 | gamma 0.6 | 11.0 / 0.94 | |
| 49 | m_g6_s6 | + saturation 0.6 | 9.5 / 0.94 | |
| 50 | m_g45_s6 | gamma 0.45 | 8.3 / 0.94 | |
| 51 | m_g6_s6_blacklast | black last | 10.6 / 0.94 | |
| 52 | m_g6_s6_thick | thicker thread | 10.9 / 0.91 | |
| 53 | m_g6_s6_c6 | 6 rounds | 7.3 / 0.94 | |

White is used again, but everything goes blue-grey, messy and low contrast.

## Round 12: source colour-edited toward her piece. Sheet `mona_round12_small.jpg`, sources `mona_graded_sources.jpg`

`experiments/grade_source.py` fits a smooth colour mapping from the blurred painting to her blurred photo and applies it
to the sharp painting: `images/mona_ring_graded.jpg` (full strength), `mona_ring_graded70.jpg` (70%).

| No. | Name | What changed | Lines | Score | Verdict |
|---|---|---|---|---|---|
| 54 | g_c24 | (43) on the edited source | 11,183 | 11.0 / 0.94 | Cluttered, too blue |
| 55 | g_c6 | 6 rounds | 8,007 | 7.3 / 0.94 | |
| 56 | g70_c24 | 70% edit | | 9.5 / 0.93 | |
| 57 | g_c24_blacklast | black last | | 11.8 / 0.93 | |
| 58 | g_c24_green | green thread | 16,069 | 9.1 / 0.93 | |
| 59 | g_c24_sharp | sharpen | | 10.9 / 0.94 | |

Black and blue both hit the 4,000-line limit, so blue stood in for black.

## Round 13: best lines on top (`top_down`) and a cut-off for weak lines (`min_gain`). Sheet `mona_round13_small.jpg`

Until here the painter put its first (best) lines at the bottom and its last (weakest) on top, the reverse of the older
method. `top_down` chooses the top thread first; each later line goes under everything chosen so far and is only judged
where the board still shows through. `min_gain` stops a colour's turn when its best line is worth less than that
fraction of the best line it has had.

| No. | Name | What changed from (54) | Lines | Score | Verdict |
|---|---|---|---|---|---|
| 60 | td_c24 | top-down | 13,426 | 13.9 / 0.87 | Clutter gone, clear eyes/nose/mouth. Purple hair, yellow face |
| 61 | td_c6 | top-down, 6 rounds | 11,823 | 10.9 / 0.90 | As (60) |
| 62 | td_c24_min | top-down, cut-off 5% | 3,410 | 13.0 / 0.84 | Stops too early |
| 63 | td_c24_x400 | finer grid | 13,711 | 14.0 / 0.87 | No visible change |
| 64 | td_c24_sharp | sharpen | 13,787 | 14.1 / 0.87 | No visible change |
| 65 | fwd_c24_min | usual order, cut-off 10% | 2,448 | 7.9 / 0.89 | Sparse, clean, pale face, black hair. Thin and scratchy |

## Round 14: enough black allowed (12,000). Sheet `mona_round14_small.jpg`

| No. | Name | What changed | Lines (white, yellow, red, blue, black) | Score | Verdict |
|---|---|---|---|---|---|
| 66 | td_blk | top-down, 24 rounds | 24,100 (3659, 3673, 2446, 2322, 12000) | 9.0 / 0.94 | Still purple hair: short turns let red and blue into the hair before black covers it |
| 67 | td_blk_c6 | top-down, 6 rounds | 21,612 (3608, 3497, 1876, 2397, 10234) | 5.8 / 0.96 | **Best so far.** Black hair, clean face, smooth gradients. Too dark overall |
| 68 | td_blk_min02 | top-down, cut-off 2% | 5,340 | 8.5 / 0.93 | Purple |
| 69 | fwd_blk_min05 | usual order, cut-off 5% | 4,716 | 7.6 / 0.94 | Blurry face |
| 70 | fwd_blk_min03 | usual order, cut-off 3% | 5,189 | 6.8 / 0.95 | Blurry, busy face |
| 71 | td_blk_g70 | top-down on the 70% edit | 22,494 | 10.8 / 0.91 | Orange face returns |

For top-down, fewer rounds is better (the opposite of the usual order).

## Round 15: score lines by average benefit per pixel (`length_power`), as the older method does. Sheet `mona_round15_small.jpg`

| No. | Name | What changed from (66) | Lines | Score | Verdict |
|---|---|---|---|---|---|
| 72 | td_len1 | per-length | 23,483 | 8.7 / 0.94 | Same as (66) |
| 73 | td_len05 | half-way | 23,839 | 8.8 / 0.94 | Same |
| 74 | td_len1_lemon | stronger yellow thread (240,200,30) | 22,328 | 9.3 / 0.94 | Face more yellow. Worse |
| 75 | td_len1_darkwood | darker board (170,130,90) | 22,347 | 6.4 / 0.96 | No purple; white lines appear in hair and background. Heavy |
| 76 | fwd_len1_min03 | usual order, per-length, cut-off 3% | 5,827 | 7.0 / 0.95 | Pale, soft, blurry face |
| 77 | td_len1_c6 | per-length, 6 rounds | 21,736 | 5.7 / 0.96 | Same as (67) |

Per-length scoring makes almost no difference; it is not the cause of the dark scratches across the forehead.

## Round 16: (67) recipe on further edits of the source. Sheet `mona_round16_small.jpg`, sources `mona_edits.jpg`

| No. | Name | Source edit | Lines (white, yellow, red, blue, black) | Score | Verdict |
|---|---|---|---|---|---|
| 78 | e1_light | lighter mid-tones | 18,090 (3996, 3679, 2059, 3333, 5023) | 5.7 / 0.96 | Slightly lighter face than (67), same character |
| 79 | e2_liftdark | darks lifted | 17,522 (3996, 3685, 2070, 3451, 4320) | 5.7 / 0.96 | As (78) |
| 80 | e3_pale | lighter, paler, less yellow | 15,620 (3996, 3612, 1648, 3513, 2851) | 6.6 / 0.96 | Pale face at last, but lilac tint and washed-out features |
| 81 | e4_cool | as (80), cooler shadows | 15,328 (3996, 3447, 1576, 3695, 2614) | 7.9 / 0.95 | Too blue |
| 82 | e3_pale_darkwood | (80) on darker board | 20,738 (3996, 3996, 2687, 3975, 6084) | 6.6 / 0.96 | Best face tone of the round; white and yellow both at their limit |

White now hits its 4,000 limit in every run, and black drops by half or more. Hair and background are still near-black.

# Girl with a Pearl Earring with the new method

## Round 17: (67) recipe on `pearl_ring.jpg`. Sheet `pearl_round17_small.jpg`

| No. | Name | What changed | Lines | Score | Verdict |
|---|---|---|---|---|---|
| 83 | p_td | top-down, 6 rounds, black up to 12,000 | 26,879 | 10.6 / 0.85 | Far cleaner than (31): defined lips, nose, pearl, collar; solid background. Dark band through the eyes; dark lines over the cheek and jaw |
| 84 | p_td_len1 | per-length scoring | 26,729 | 11.1 / 0.87 | As (83) |
| 85 | p_td_c12 | 12 rounds | 27,350 | 12.5 / 0.84 | Red-purple background. Worse |
| 86 | p_td_blue | lighter blue thread | 27,265 | 10.0 / 0.86 | As (83), scarf a little closer |

Scores here are against her weaker web photo and are not a good guide. Black hits its 12,000 limit in all four.

# Rounds 18-21 (30-31 December)

User feedback steering these: (67) has the gradients to keep but is too dark to make; (75), the darker board, is the right
lightness but white lines scratch across the hair; pale sources (80, 82, 87) look washed out; stay under 20,000 lines;
make importance a strong vignette on eyes, nose and mouth. All-candidates sheet: `candidates_31dec.jpg`.

## Round 18: much bolder source edits. Sheet `mona_round18_small.jpg`

| No. | Name | What changed from (67) | Lines (white, yellow, red, blue, black) | Score | Verdict |
|---|---|---|---|---|---|
| 87 | e5_bold | hair aimed at mid-grey | 20,845 (6000, 5022, 2991, 4719, 2113) | 6.3 / 0.96 | As light as hers, but eyes smear and features fade. User: washed out, scratchy hair |
| 88 | e6_warmhair | + darks pushed red-brown | 18,085 | 13.3 / 0.96 | Pink-maroon. Overdone |
| 89 | e6_warmhair_blk5 | (88), black max 5,000 | 17,961 | 13.3 / 0.96 | Same as (88) |
| 90 | e1_light_blk5 | (78) source, black max 5,000 | 22,126 | 8.0 / 0.96 | Blue stands in for black: navy hair |

Lightness comes from the source or the board, not from limiting black. Lightening everything flattens eyes and mouth.

## Round 19: line score = importance-weighted average along the line (`length_weighted`). Sheet `round19_small.jpg`

| No. | Name | What changed | Lines | Score | Verdict |
|---|---|---|---|---|---|
| 91 | wavg | (67) + weighted average | 21,913 | 5.7 / 0.96 | Same as (67), perhaps slightly better |
| 92 | wavg_strong | importance gain 20 | 22,124 | 5.8 / 0.95 | Same |
| 93 | p_wavg | Pearl (83) + weighted average | 26,776 | 11.4 / 0.88 | Clearly better than (83): dark lines over the cheek mostly gone, fuller lips |

Kept on from here.

## Round 20: the eye band; lightening everything except eyes and mouth. Sheet `round20_small.jpg`

| No. | Name | What changed from (91) | Lines | Score | Verdict |
|---|---|---|---|---|---|
| 94 | wa_dark2 | too_dark 2 | 22,011 | 5.6 / 0.96 | No change |
| 95 | wa_dark4 | too_dark 4 | 22,344 | 5.6 / 0.96 | No change |
| 96 | wa_tight | less blur in the comparison | 20,053 | 5.9 / 0.96 | No change |
| 97 | wa_e7 | light source, eyes and mouth kept dark (`mona_e7_keepfeatures.jpg`) | 20,866 | 6.9 / 0.92 | Features survive the lightening; hair thin and grey |
| 98 | wa_e8 | half that lightening (`mona_e8_half.jpg`) | 26,701 | 5.7 / 0.95 | A step lighter than (67), features intact; too many lines |
| 99 | p_wa_dark2 | Pearl (93) + too_dark 2 | 26,952 | 11.6 / 0.87 | Bright clean face; pale streak through the eye line |

The eye band is not caused by over-darkening or by blur. Still open.

## Round 21: darker boards in 6 turns, strong face vignette, limits adding up to 20,000. Sheets `round21_small.jpg`, `round21_pearl.jpg`

Limits per colour: 3000 white, 3500 yellow, 3000 red, 3000 blue, 7500 black. Vignette map `mona_ring_w_vig.png`, gain 30.

| No. | Name | What changed from (91) | Lines (white, yellow, red, blue, black) | Score | Verdict |
|---|---|---|---|---|---|
| 100 | dw | board (170,130,90) | 16,240 (1623, 3002, 1331, 2784, 7500) | 6.0 / 0.96 | Lightness of (75) without the white scratches over the hair |
| 101 | dw_vig | + vignette | 16,399 | 6.0 / 0.96 | As (100), slightly cleaner features |
| 102 | mw_vig | board (188,150,110) + vignette | 16,362 | 6.2 / 0.96 | Between (67) and (101) |
| 103 | dw_vig_light | (101) on the (78) source | 18,571 (3000, 3300, 1776, 2996, 7499) | 5.9 / 0.96 | Lightest face of the round; best tone match so far |
| 104 | w_vig | original board + vignette | 15,497 | 7.0 / 0.95 | Reddish hair (black ran out at 7,500) |
| 105 | p_vig | Pearl + vignette, under 20,000 | 18,781 | 13.0 / 0.88 | Darker and redder than (93); black ran out |

Board darkness is the usable lightness dial. Black hits its 7,500 limit in every run.

## Rounds 22 to 43: free choice, stopping rules, under-or-over, and two new subjects

Sheets: `round23_small.jpg`, `stripe_tests.jpg`, `round30_small.jpg`, `mona_2jan.jpg`, `pearl_2jan.jpg`, `round34_small.jpg`, `round37_small.jpg`, `round39_small.jpg`, `fullsize_2jan.jpg`. Sheets that show the two new subjects (rounds 35, 36, 38, 40, 42, 43) stay in the git-ignored `outputs/comparisons/`, because they contain photographers' images. Scores are colour error / tone match against her piece.

| Round | Numbers | What was tried | Outcome |
|---|---|---|---|
| 22 | 106, 107 | Full size of (103) and (105) | (106) 18,291 lines 5.9 / 0.97. (107) worse than (93) |
| 23 | 108 to 113 | `harm` 2, 4, 8 with fixed turns, to remove the stripe across the eyes | Failed: stripe stays, face empties |
| 24 | 114 to 117 | Redhead and red veil with fixed turns | Failed: white buried under orange and red |
| 25 | 118 to 123 | White first in the order; no importance map; broad importance map | Stripe stays. Its cause is fixed turns laying 1,250 black lines on top first |
| 26 | 124 to 127 | `free` (no fixed turns; the colour with the best line goes next), chroma 6 | Stripe gone, hair navy |
| 27 | 129 to 132 | New subjects with `free` | Gave up at about 5,000 lines |
| 28 | 133 to 136 | Runs of 100; black spread over 30 even turns | Bluish hair, heavy white rays |
| 29 | 137 to 141 | 12,000 limit; cut-off; Pearl low background weight, dark board, tighter crop | Dark board fails. Tighter crop (141) is a good picture |
| 30 | 142 to 145 | `free` 50 with chroma 3, chroma 2, chroma 3 + lum 4 | (143), (144) 5.3 / 0.97: blue hair fixed. All use 19,998 lines |
| 31 | 146 to 148 | New subjects, several hooks per look, board (6,5,5) | Gave up at about 1,600 lines |
| 32 | 149 to 155 | `free_stop` 2%, 5%, 10% | Far too strict: 1,800 to 3,900 lines |
| 33 | 156 to 162 | `free_stop` 0.2%, 0.5%, with `harm` 2 and `free_grow` | Mona 4,000 to 6,900 lines, clean but too sparse (user: "way too small"). Pearl loses all white and yellow |
| 34 | 163 to 169 | `free_stop_own` (each colour against its own best) | Same sparseness; Pearl still has no face |
| 35 | 170 to 175 | Colours with no useful line yet get 40 looks; more patience | Pearl face back but thin. New subjects still about 1,600 lines |
| 36 | 176 to 182 | `ends`: each line goes under or over the pile, whichever helps more | Mona worse (9.0 to 12.3, stray coloured lines). New subjects: first recognisable results (9,800 to 13,900 lines) |
| 37 | 183 to 190 | About 15,000 lines, no stopping; under-only against `ends`; `harm` 2 | (184) under-only + harm 2: 13,532 lines, 5.7 / 0.97. `ends` rejected for Mona and Pearl. Pearl (187) at 15,000 as good as at 20,000 |
| 38 | 191 to 196 | New subjects: paler veil face, less yellow on redhead | Veil face now pale but blurred; redhead skin brown |
| 39 | 197 to 203 | Fewer white rays: harm 3, white limit 1,200, runs of 100, more black | (198) white 1,200: cleanest, 13,903 lines, 5.7 / 0.97. harm 3 stalls at 3,986 lines. Runs of 100 are fine |
| 40 | 204 to 209 | New subjects: limits rebalanced, finer grid, importance doubled | Almost no change |
| 41 | 210 to 212 | Full size of (198) and (201); white limit 800 | (210) Mona 12,771 lines, 5.7 / 0.97: best so far. (211) Pearl 14,419 lines, eye band more visible. White 800 looks like white 1,200 |
| 42 | 213 to 216 | New subjects without the weighted-average line score | Faces appear on both. Corner fan on the redhead stays |
| 43 | 217 to 222 | Redhead with skin-pink thread in place of yellow; veil from a brighter source | Redhead skin paler. Veil cloth bright, face blown out |

Where this leaves the recipes:

- **Round pieces on a wood board (Mona Lisa, Pearl Earring):** `top_down`, `free` 50, `free_grow` 0.5, `harm` 2, chroma 2, weighted-average scoring, about 15,000 lines with white limited to about 1,200 on the Mona Lisa. No stopping rule and no `ends`.
- **Rectangles on a black board (redhead, veil):** the same plus `ends`, and scoring by total benefit (`length_power` 0). Source edits and palette per subject.
- Open: white rays over the Mona Lisa's hair (reduced, not gone); the pale band across the Pearl Earring's eyes; the new subjects' faces; nothing yet checked against a physical piece on a light wood board.
