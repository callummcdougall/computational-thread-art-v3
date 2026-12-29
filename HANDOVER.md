# Handover notes

Written by Claude (Opus 5.5) at the end of a long session, so another model can carry on. Read `CLAUDE.md`
(how to make a piece, key settings, rules) and `README.md` (commands, what's where) first. This file covers
everything else: what was done, what's in progress, lessons learned, and the website project.

## Working with the user

- They describe pieces in chat, often by voice dictation, so wording can be loose. Ask if something is truly ambiguous.
- They want you to judge results **by eye**: look at the PNGs yourself and show only the best few, saying what differs.
  The SSIM score in `tune.py` was tried and is not reliable (it preferred duller pictures).
- Pushing straight to `main` on GitHub is fine, and so is refactoring, but keep code short and close to its current style.
- `outputs/` is not in git and may be the only copy of past pieces. Never delete or overwrite anything there you didn't make.
- Gold-standard pieces: stag, tiger, planets (thread) and the hexagon butterfly (black and white).
- The physical pieces are no longer made on a gantry, so G-code (`gcode.py`) is kept but unused.

## What was done (December 2026)

- Replaced the Jupyter notebooks with `recipes/*.json` plus `make.py`. The notebooks are in `archive/`.
- Fixed many bugs (see the commit "Fix bugs, split out G-code..."); `tests/` has 80 passing tests.
- Added `color_layers.py`, based on Thomas François's email (Tan et al. 2016 layer decomposition).
  - It's an alternative to dithering for splitting the image between thread colours (`args.color_method="layers"` or `"mix"`).
  - It clearly helped the planets piece. Elsewhere it made little difference.
- Added `tune.py` (SSIM on blurred images + Optuna). It works, but by eye it's not useful.
- Added `batch.py`, which makes several variants in parallel and puts them on one comparison sheet. This is the fastest way to iterate.

## Current pieces

### Jellyfish (`recipes/jellyfish_*.json`, images in `images/jellyfish-*.png`)

- **Moon** (`jellyfish_moon`, output `jm_04`): the user likes it.
  - The blues are drawn first and black last, so black goes on top.
  - The source is softened (`jellyfish-moon-soft.png`) so the jellyfish's edge blends into the water.
- **Pink** (`jellyfish_pink` = `jp_21`): the version the user asked to go with, a mix of `jp_15` and `jp_20`.
  - Source `jellyfish-pink-mix.png`: a 50/50 blend of a soft radial vignette (`-soft`) and jp_20's vignette (`-vig2`).
  - Importance map `jellyfish-pink-w-half.png`: half the contrast of `-w`. At full contrast the tail was nicely emphasised
    but the body was too sharp and crisp for the user.
  - Earlier versions (`jp_06`, `jp_15`, `jp_20`) are in `outputs/`, each with its `recipe.json`.
  - Rejected by the user: `jp_13`, where a tight vignette and `neg_penalty_multiplier` made the jellyfish messy and the border boxy.
  - Also failed: drawing the light colours last makes the pink spill across the whole piece. Keep blue and black on top.
  - The blue above the bell stays fairly bright because the bell is mostly translucent blue, and the lines that build it
    continue up to the top edge.
- **Blue** (`jellyfish_blue` = `jb_08`): the weakest; the user found it low-contrast.
  - The source was cropped, given more contrast on brightness only, and vignetted (`jellyfish-blue-con2.png`).
  - The thin tentacles are below what thread can show at this size.

### Portrait of the user's mum (a birthday present: treat it carefully)

The photos and recipes are **deliberately kept out of git** (see `.gitignore`: `images/mum-*`, `recipes/mum_*`). They exist only locally.

- **Brief:** circular, black and white, 1,500-3,500 lines, cropped close around her face. Two photos were offered; the
  one on the rocks is far better (the sunset one is backlit and too small).
- **Current best (black thread on white)**
  - `recipes/mum_rocks.json` (output `mr_52`): 480 hooks, 3,400 lines, darkness 0.06, `n_random_lines=300`,
    `neg_penalty_multiplier=1.0`, `mode="monochrome"`, source `mum-rocks-shirt-l20.png`, weights `mum-rocks-shirt-w.png`.
  - It's the user's pick, `mr_50`, with the left shirt lightened by 20% as they asked. The user called it perfect, then asked to see 3,200 lines instead of
3,400: `mum_rocks_3200` (`mr_60`). Awaiting their choice.
  - In the photo her shirt shows at the bottom right but not the left, so its edge was mirrored onto the left.
    `images/mum-rocks-edit.py` (local only) makes the photo edits and contains the mask coordinates.
  - Alternatives in `outputs/`: `mr_34` (earlier favourite, unedited shirt), `mr_51` (no shirt on either side),
    `mr_53`/`mr_54` (left shirt lightened by 35%/50%: too faint).
  - Rejected: `mr_44`/`mr_45`, where a dark outline all round the face looked like sideburns.
- **Black and white threads on a grey board:** `mum_rocks_grey` (`mr_38`). The user isn't sure a grey board is practical.
- **Image pipeline** (all in `images/mum-rocks-*`):
  1. Crop.
  2. Autocontrast the greyscale (`-bw`), then apply gamma 0.55 to lighten the midtones (`-v1`). Unedited, the skin is mid-grey and the face fills in as a dark block. `-v2` adds local contrast and is harsher.
  3. Remove the rocks with a hand-drawn polygon mask (coordinates are in `images/mum-rocks-edit.py`, local only).
  4. White background (`-v1-cut`). Grey 200 plus an outline (`-v1-bg200-outline`) defined her face but looked like sideburns.
  5. Importance map (`mum-rocks-shirt-w.png`): face highest, hair and shoulders medium, background low.
- **Findings**
  - Removing the background and adding the importance map helped most: the rocks were pulling long dark lines across her face.
  - 260 hooks is only slightly coarser than 480 (fewer near-duplicate lines, so smoother shading), but the user still prefers mr_34 at 480.
  - Darkness 0.06 with 3,400 lines was a bit smoother than 0.07 with 3,000, or 0.09 with 2,600.
### Race photos in pink and black (early trials)

The photos and recipes are **kept out of git** (`images/hyrox-*`, `recipes/hyrox_*`). The user wants a stylised look: pink
sportswear plus black outlines. They may supply redrawn versions from ChatGPT.

- `images/hyrox-cutout.swift` cuts people out with macOS Vision (local, no downloads). `images/hyrox-mockup.py` then makes
  ink, tonal and dark mock-ups. Both are local only, and the cutout works well on any photo of people.
- The user chose the kiss photo and ruled out black backgrounds (black outlines read better than white ones). They supplied a
  ChatGPT ink drawing of it, which `images/hyrox-drawn.py` (local only) prepares for a circle.
- They then supplied two more drawings without the cards: `hatch` (ink hatching) and `soft` (smooth grey shading).
  `images/hyrox-drawings.py` (local only) prepares both, plus importance maps.
- **Plan: make it by hand, then pin the real Hyrox stickers on top, in their hands.** So hands don't need to be perfect, and the two
  sticker areas get almost no importance. The user likes the pink haze behind her shoulder: leave it.
- The user likes `hyrox_final` (`hp_02`, 5,500 lines, white/pink/black 1850/750/2900), made from their last drawing (her fingers and
  his laces removed). They then asked for 5,000 lines (1500/600/2900): `hyrox_final_5000` (`hq_01`), then
  4,800 by dropping white: `hyrox_final_4800` (`hr_01`). They settled on 4,500 (`hyrox_final_4500`, `hr_04`, 1300/600/2600)
  with softer outlines, his abs slightly weaker and hers stronger: `images/hyrox-balance.py` (local only) makes these edits.
  They preferred the softer outlines of `hs_11` to `hyrox_balanced` (`hs_22`), with equal abs and a less "Joker" smile. Latest:
  `hyrox_smile` (`ht_14`), still 4,500 lines. **The user confirmed this as final** (also saved as `hyrox_kiss_FINAL`). The curl came from cheek creases running into the corners of her
  mouth: fade both slightly (about 25-30%), as fading them a lot loses the smile.
  `images/hyrox-final.py` (local only) prepares the drawing. The real stickers are about 1.5x the drawn cards; don't draw them on.
- Line count: 6,500 was "way too many", 3,800 (`hyrox_3800`) probably too few, so they asked for 5,500.
- The user judges by blurring their eyes. Measured on blurred images, dropping white lines darkens the skin and slowly lowers contrast;
  dropping black lines brightens it and keeps contrast, but faces drift from the drawing below about 4,500 lines in total.
- Stomach shading contrast is about 20 (`images/hyrox-calm.py`, local only).
- With few lines, lower `x` (900-1000) and raise darkness (.14/.14/.12). `x` sets how wide the algorithm assumes a thread is, not how
  thick it is drawn (that is `line_width_multiplier`), and a wider assumption spreads lines better and keeps the faces readable.
- The user spotted that dark hair was taking most of the lines. `images/hyrox-hair.py` (local only) fixes it: hair lightened to 75%
  and given importance .25, against 1 for her face, .8 for his, .6 for bodies and .15 for the background.
- Background importance: .5 looks too regular, .15-.25 is best, .07 leaks pink streaks, and exactly 0 breaks (lines pile up at the rim).
- What else helped: a firm body outline,
  slightly thickened brow, eye and mouth on the man's face, and lightening small dark spots that become knots.
- Check what a weight map really covers: soft circles on the faces also covered the hair, so the first maps boosted it.
- Learned: detailed line drawings translate badly, and long dark shapes become bars right across the piece. Big flat shapes,
  large faces and few objects work best. Match the number of pink lines to the pink area, or pink tints the background.

### Before making a piece by hand

- `n_nodes` counts hook **sides**: there are two per hook, so 440 nodes is 220 hooks and 480 is 240.
- Pictures draw thread at 0.0002 x `line_width_multiplier` of the board width. The `instructions.py` defaults (58 cm board, 0.25 mm
  thread) equal a multiplier of 2.155, so the real piece is much denser than a default picture. Preview with
  `paint.line_width_multiplier = thread_mm / board_mm / 0.0002` before settling on a line count.
- At 2.155 the couple portrait still works, but the mum portrait (drawn at 0.7) is far too dark and needs fewer lines.
- Ask the user for board size and thread thickness; the order of hooks itself doesn't depend on them.

### The user's rings, and the bus as a reference (Dec 2026)

- Three rings, all 58 cm: two with 144 hooks (`n_nodes=288`) and one with 108 hooks (`n_nodes=216`). Counted from photos.
- The London bus is the reference for how real thread looks. It was made by gantry in the week of 25 May 2025 on 288
  nodes with 1,300 white / 1,200 red / 3,600 black (6,100 lines), per the notebook committed on 1 June 2025
  (`git show 2e15f6f:thread-art-making.ipynb`). An older page in v3 says 6,900; that was an earlier run. The user finds
  the bus far too dark. `recipes/bus_asmade.json` regenerates it.
- `paint.line_width_multiplier=2.5` makes the preview of `bus_asmade` match the photo
  (`outputs/comparisons/bus_calibration.png`). Use 2.5 for any preview of a piece to be made on these rings, and prefer
  this over computing from the thread's nominal thickness (the user's request).
- With thread this thick, raise `darkness` (about .11 for the mum portrait, .2/.2/.18 for the couple) so lines stop
  piling into dark areas; designs tuned at thin preview widths come out with solid black patches otherwise. Best so
  far on 288 nodes: couple `hk288_30d` (3,000 lines) or `hk288_35d` (3,500); mum `mn_c` (1,800 lines, source
  `mum-rocks-ring-p55.png` with hair and shirt lightened to 55%). On 288 nodes the couple's faces fail below 3,000.
- Couple, latest (21 Dec 2026): `recipes/hyrox_ring288.json` = `hx_2`: 3,000 lines (860/400/1740), darkness
  .15/.15/.13, seed 2, drawing `hyrox-ring-m80c80h.png` from `images/hyrox-ring.py` (his shoulder and arm at 80%, abs
  and chest at 64%, her abs boost 2.16 instead of 1.8). The user set 3,000 as the final count. **Confirmed final by the user (21 Dec 2026).** Seed changes how much
  her smile corners run on into her cheeks ("joker smile"): measured on blurred output, seeds 2 and 1 are cleanest of
  0-7 and seed 4 is worst.
- Mum, **final** (the user left the choice between `mq_1` and `mp_2` to Claude): `recipes/mum_ring288.json` = `mq_1`: 1,900 lines (the user's chosen count), darkness .105, source
  `mum-rocks-ring-p55-whitebg.png`, background importance .22 (`mum-rocks-ring-w-bg22.png`).
- Mum, reopened: the user noticed sharp vertical lines down the sides of her face in `mq_1` (seed 0). Of seeds
  0-11, seed 0 is the worst; seeds 10 and 9 (`mr8_10`, `mr8_9`) are the cleanest but the lines are still faintly
  there, because they follow the straight hair edges in the source. **The user chose `mr8_10` as final (21 Dec 2026)**; `recipes/mum_ring288_FINAL.json`
  is now `mr8_10` (seed 10). Softening those hair edges in the source was not tried.
- The reader has a **Picture** view (button, or the P key): it swaps the hook list for a drawing of how the piece
  should look at the end of the current page, so turning pages gives one picture per page. "Play" runs through every
  page from the start without losing your place; "This page: blue" highlights the lines the current page adds.
  White thread is invisible in the picture except where it crosses other colours (white background, as in the previews).
- Open readers with `python reader.py NAME --open` (serves http://localhost:8770/NAME in the background, this machine
  only; `python reader.py --stop` ends it). Opening the .html as a file makes Chrome ask for the microphone again
  every few seconds, because Chrome doesn't remember that permission for files.
- `args.w_filename_per_color` (list in palette order, None = shared map) gives one colour its own importance map.
  Tried for the couple so pink can cross his chest and fill her bra evenly: `images/hyrox-pink-w-30.png` / `-12.png`
  (everything outside the faces and pink areas scaled to 30% / 12% importance, bra at full). Candidates `hp_b`
  (30%, 520 pink), `hp_d` (12%, 520), `hp_e` (12%, 640); white and black unchanged. **The user chose `hq_1` as the final couple piece
  (replacing `hx_2`):** the 30% pink map, 500 pink lines (3,100 total), black in 4 groups with the last two on top
  (order pink, black, white, pink, black, white, black, black). `recipes/hyrox_ring288_FINAL.json` is now `hq_1`;
  the old final is kept as `recipes/hyrox_ring288_hx_2.json`. The user found `hp_d` and `hp_e` too pink.
- Both finals are also saved as `recipes/*_ring288_FINAL.json`; readers are `outputs/hx_2/reader-hx_2.html` and
  `outputs/mr8_10/reader-mr8_10.html`. Both go on the 144-hook rings.
- Hooks are written tens-units-side, e.g. `12-7-0` = hook 127, side 0, numbered from the right-pointing hook going
  anticlockwise.
- `python reader.py NAME` writes `outputs/NAME/reader-NAME.html`: a Kindle-style page of hooks for threading by hand
  (space or arrows to turn, optional voice "next"/"back" in Chrome, remembers the page). Template: `templates/reader.html`.

## Painterly portraits: the "paint" method (`painter.py`, 28 Dec 2026)

**Why.** The user wants to move from bright animals to elegant portraits like Ani Abakumova's (instagram art.nitka:
Girl with a Pearl Earring, Mona Lisa, on dark boards with muted thread). Her husband writes their algorithm; press
pieces say about 4 km of thread for a small round piece and 10-20 km for large ones, so roughly 6,000 to 30,000 lines.
Nail counts aren't published.

**What was found** (test image `images/pearl.jpg`, public domain, and the tighter crop `images/pearl_tight.jpg`):

- The old method (`image_color.py`) can't do this, even with an image-matched palette and 12,000 lines on 280 hooks
  (`outputs/r1_both`): colour regions land in the right places but the face is blotches. It dithers the image into
  separate one-colour layers and fills each without seeing the others, which works for flat graphic colour, not skin.
- `painter.py` ("kind": "paint" recipes) keeps one running picture of the piece and picks each line by how much closer
  it brings that picture to the source, in the order the threads go on. Details are in the file's docstring. The same
  144 hooks and about 3,900 lines already give a recognisable painting; 280-400 hooks give a good one.
- Things that mattered, most first: (1) the method itself; (2) comparing colours in Oklab with a small floor near
  black: without the floor it smears thread over dark backgrounds; (3) a board-coloured thread in the palette, to cover
  bright lines where they cross dark areas; (4) `too_dark: 3` (being darker than the source counts 3x), which stops
  dark eye and hair lines greying the face; (5) `sharpen: 200` on the source, which is what makes eyes appear at all;
  (6) a tight crop on the face with `focus` weighting; (7) more hooks and thinner thread.
- **Refinement sweeps (`sweeps: 3`, added 29 Dec) are the biggest gain after the method itself.** After the first
  run-through, each group of lines is re-chosen knowing every thread under and over it. At 280 hooks the face goes from
  soft to clearly drawn (`outputs/sw280_3`, 16,126 lines). Slow: about 50 minutes for three sweeps at 280 hooks.
- **The old method, tested fairly** (`experiments/compare_methods.py`: same sharpened crop, importance map, 400 hooks,
  16,000 lines): much better than first thought and more vivid, and `other_colors_weighting` plus
  `neg_penalty_multiplier` help a little, but eyes stay hollow, cream beams cross the face and the background hazes.
  Colour error 17.6 at best against 9.6 to 9.9 for the new method. More lines (24,000) made it worse.
- **Memory:** an old-method run at 400 hooks and x=1200 peaks at 7.4 GB; the new method at 280 hooks 2.3 GB. Nine at
  once crashed the user's 24 GB machine. Run one or two at a time.
- The user asked for a live page explaining the methods and variants: `docs/methods/index.html`, shown to them as the
  artifact "Thread art methods map". Update it as results come in.
- **Realistic preview (in progress, 29 Dec).** The user finds the previews harsh and wants renders that look like
  the real thing. `reference_photos/` holds 15 photos of their finished pieces (fetched from the shop image links in
  `../site/products_*.csv`). True digital/physical pairs, full colour on dark boards: `duck_01`, `stag_01` (rectangular
  patronus), `tiger_01`; the saved lines are read back from `outputs/NAME/NAME.svg`. `realistic.py` renders rounded,
  shiny threads with shadows (`python realistic.py NAME`), and `experiments/calibrate_look.py` fits its `LOOK`
  settings to those pairs, but **the automatic fit was rejected** (two tries both turned everything grey: the user
  said candidate 1 was the right direction but too washed out, and that the duck photo is sun-bleached and physical
  pieces are rougher than the saved designs). `LOOK` is now set by eye (candidate 3: full colour, deep blacks, soft
  rounded threads; sheets in `outputs/comparisons/realistic_vs_photos_3.jpg` and `pearl_realistic.jpg`). Biggest
  remaining mismatch is real thread colours versus the nominal palette, and white top threads covering more. Real pieces
  are darker and less saturated than the old preview. Still to do: apply the fitted look to the paint results
  (`sw280_3`, `sw400_3`, `mona_sw3`), show close-up and from-a-distance versions, add both to the methods page, then
  ease the harshness in the algorithm itself (less sharpening, extra mid-tone threads). The user agreed ideas 1-4
  (renderer, distance view, calibration, a thread swatch card they would wind) and ruled out image generation for now.
- Things that did not help: letting the thread jump to other hooks (`hops`; continuous thread is as good), `power: 1`,
  more passes (`cycles` 12 vs 6), raising `chroma` above 6, a finer pixel grid on its own.
- A second approach, optimising all lines at once with gradient descent and then picking the top N, was tried first.
  It gave a cleaner black-on-white face from about 35% fewer lines on the mum portrait, but in colour it spent 80% of
  lines on black and left streaks. Not kept in the repo (scratch code only); worth another look for monochrome.
- **Still short of the target.** Faces read as faces but eyes and mouths are soft. On a face-on portrait with dark
  hair either side (`recipes/mona_paint*.json`) lines through both eyes merge into a dark bar. Nothing tried fixed it.
  Ideas not tried: choosing among all lines rather than only those from the current hook; a final repair pass that
  removes the worst lines; tilting the face so the eyes aren't level; hooks inside the picture.

**Recipes** (all `python make.py make NAME`; counts are upper limits, `lines.json` has what was used):

| Recipe | Hooks | Thread (of board width) | Lines used | Time |
|---|---|---|---|---|
| `pearl_paint_tight_144hooks` | 144 | 0.0005 | about 3,900 | 35 s |
| `pearl_paint_tight` | 280 | 0.00041 | about 10,000 | 4 min |
| `pearl_paint_tight_fine` (best so far: `outputs/ptf_td3`) | 400 | 0.00028 | 17,500 | 8-12 min |
| `pearl_paint`, `_144hooks`, `_fine` | same | same | full painting, not the tight crop | |
| `mona_paint`, `_144hooks`, `_fine` | same | same | add `--set "args.shape='Ellipse'"` for a ring | |
| `pearl_ring`, `pearl_ring_144hooks` | 280 / 144 | 0.00041 / 0.0005 | 8,700 / 4,400, on a ring (`images/pearl_sq.jpg`; the crop cuts the chin and needs redoing) | |

Recipe keys: `palette` + `background` (board colour; put the same colour last in the palette), `max_lines_per_color`,
`order` (colours counted from 1, first = goes on first in each pass: darkest first works), `cycles`, `thread`,
`x` (pixel grid width: 300 for 144 hooks, 400 for 280, 560 for 400), `boost` [contrast, saturation], `sharpen`,
`focus` [centre x, centre y, radius, strength] as fractions of width, `w_filename` (dark = important), `too_dark`.
`python painter.py IMAGE.jpg 6` suggests thread colours for an image (a starting point: adjust by eye).

**Not done yet for paint recipes:** `reader.py` (the hook-by-hook page for making by hand) and `gcode.py` read the old
`lines.json` layout, not the paint one (`groups: [{color, lines: [[from, to], ...]}]`). No piece has been made
physically with this method, so how the preview compares with real thread is unknown; the mum piece suggests real
thread reads lighter overall with heavier dense spots. Comparison sheets: `outputs/comparisons/pearl_*.png`.

## Gotchas learned the hard way

- **Importance maps: DARK means important** (`w = 1 - pixel/255`). Drawing it the other way round makes the algorithm ignore the face.
- `neg_penalty_multiplier` stops lines from crossing areas that are already as dark as the target. It's essential for faces and for keeping dark backgrounds dark, but it weakens thin bright details.
- Monochrome mode: `mode="monochrome"`, `palette=[[255,255,255],[0,0,0]]`, `n_lines_per_color=[1, N]`, `darkness=[0.0, d]`.
- In `--set`/`batch.py`, quote group orders so they stay a string: `args.group_orders='1,2,1,2'`.
  Unquoted, they parse as a tuple and crash.
- Changing the source image (crop, contrast, vignette, background removal) usually matters more than tuning parameters.
- Speed: about 20-60 seconds per piece, but 2-3 minutes for 10,000+ line rectangles, and slower when 4 run in parallel.

## The website project (next, with another agent)

The user wants to change their personal site, **perfectlynormal.co.uk**, to add animations or interactive elements
based on thread art, the shape-drawing algorithm (`drawing.py`), or something similar.

- **Code:** `~/Documents/Blog/python-getting-started` (Django on Heroku, conda env `blog`). Its `CLAUDE.md`
  covers running it locally and deploying.
- **Only deploy when the user explicitly asks:** pushing to the `heroku` remote publishes the live site.
- **Homepage:** `blog/templates/4-index.html` (view `blog/views.py: index`). Existing thread-art posts:
  `computational-thread-art.html` and `computational-thread-art-api.html`.
- **Ideas the user mentioned:**
  - threads that draw themselves in the background, forming shapes
  - a page you scroll through to watch a piece being made, rather than a static one
- **Things they want kept:**
  - the current look, including the random gradient colours and the fonts
  - the hexagon butterfly header
  - the anxiety chart
  - the three easter eggs
- **Useful pieces in this repo:**
  - Every `make.py` output saves `lines.json`: palette, group order, canvas size, hook positions and the thread
    sequence for each colour. That is enough to animate a piece in the browser thread by thread.
  - `templates/` holds the existing d3 slider animation that `make.py` writes as `outputs/NAME/NAME.html`. It's a good starting point.
  - `drawing.py` makes the curve and hexagon pieces (the butterfly header is one of these).
  - Small pieces (a few hundred to a couple of thousand lines) will animate smoothly; 10,000-line pieces may need canvas rather than SVG.
