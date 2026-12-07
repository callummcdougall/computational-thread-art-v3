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
- **Pink** (`jellyfish_pink` = `jp_06`): the user's favourite version.
  - Outstanding request: make the top darker. They feel the blue just above the bell is too solid and want a smoother black vignette.
  - `jellyfish_pink_dark` (`jp_13`) is the best attempt: a darker vignette (`jellyfish-pink-vig4.png`) plus `neg_penalty_multiplier=0.4`.
  - Cause of the bright patch: the bell itself is mostly translucent blue. The blue lines that build it continue up to hooks on the top edge, so they light the water above.
  - A higher `neg_penalty_multiplier` darkens the top but weakens the crisp red rim the user loves.
  - Untried idea: recolour the bell's blue interior towards pale lavender in the source, so fewer blue lines pass through it.
- **Blue** (`jellyfish_blue` = `jb_08`): the weakest; the user found it low-contrast.
  - The source was cropped, given more contrast on brightness only, and vignetted (`jellyfish-blue-con2.png`).
  - The thin tentacles are below what thread can show at this size.

### Portrait of the user's mum (a birthday present: treat it carefully)

The photos and recipes are **deliberately kept out of git** (see `.gitignore`: `images/mum-*`, `recipes/mum_*`). They exist only locally.

- **Brief:** circular, black and white, 1,500-3,500 lines, cropped close around her face. Two photos were offered; the
  one on the rocks is far better (the sunset one is backlit and too small).
- **Current best (black thread on white)**
  - `recipes/mum_rocks.json` (output `mr_45`): 260 hooks, 3,400 lines, darkness 0.06,
    `n_random_lines=300`, `neg_penalty_multiplier=1.0`, `mode="monochrome"`.
  - `mum_rocks_480` (`mr_44`): the same at 480 hooks.
- **Black and white threads on a grey board:** `mum_rocks_grey` (`mr_38`). The user isn't sure a grey board is practical.
- **Image pipeline** (all in `images/mum-rocks-*`):
  1. Crop.
  2. Autocontrast the greyscale (`-bw`), then apply gamma 0.55 to lighten the midtones (`-v1`). Unedited, the skin is mid-grey and the face fills in as a dark block. `-v2` adds local contrast and is harsher.
  3. Remove the rocks with a hand-drawn polygon mask (coordinates are in this session's code; easy to redo by overlaying a grid on the image).
  4. Fill the background with grey 200 and draw a soft dark band along the mask edge, so her jaw and cheeks have an outline (`-v1-bg200-outline`).
  5. Importance map `mum-rocks-w4.png`: face highest, hair and shoulders medium, background low.
- **Findings**
  - Removing the background and adding the importance map helped most: the rocks were pulling long dark lines across her face.
  - **260 hooks looked as good as or better than 480.** Fewer hooks means fewer near-duplicate lines, so the shading is smoother and the harsh "X" lines over her cheeks are fainter.
  - Darkness 0.06 with 3,400 lines was a bit smoother than 0.07 with 3,000, or 0.09 with 2,600.
- **Next:** the user wants more iteration on the black-only version, particularly clearer edges to her face.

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
