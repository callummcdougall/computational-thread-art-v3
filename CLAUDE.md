# Thread art

The user describes a piece in chat; you make it. They'll name an image in `images/`, or paste one (save it there).

## How to make a piece

1. Run everything with the conda env `thread-art` (`/opt/homebrew/Caskroom/miniconda/base/envs/thread-art/bin/python`).
2. Look at the source image. Crop or simplify it if needed: bold subjects on plain, dark backgrounds work best.
3. Copy the closest recipe in `recipes/` and change it. Save the final one as a new recipe.
4. Make several versions with `make.py make ... --as ...`, and look at each PNG yourself. Compare using `make.py sheet`.
5. Show the user the best three, saying what differs. Don't show them everything.

Gold standard: stag, tiger, planets (thread) and the hexagon butterfly (black and white). The koi and cherry blossom were
failed experiments.

## Settings that matter most

- `palette` + `n_lines_per_color`: 3-6 colors, 5,000-13,000 lines. Include plenty of black for dark pieces.
- `group_orders`: which color is drawn when, e.g. "1,2,3,1,2,3" draws half of each color, twice. The last colors end up on top.
- `darkness` (about 0.12-0.30): how much each thread uses up its part of the image. Lower lets threads pile up in one place.
- `w_filename`: black and white image, where darker parts matter more. Great for eyes and faces.
- `other_colors_weighting`: lets a color be drawn near (positive) or avoid (negative) other colors.
- `color_method`: "dither" by default. Try "layers" for bright subjects on black.
- `paint` settings (line width, backgrounds) only change how it's drawn, not which threads are chosen.

## Rules

- `outputs/` isn't in git and may be the only copy: never overwrite or delete things in it that you didn't just make.
- Judge by eye. The `tune.py` score is only a rough guide.
- Run `python -m pytest tests` after changing code.
