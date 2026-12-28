# Computational Thread Art

Turns images into art made of straight threads (or curves, hexagons and other shapes). For more information, see the associated [blog post](https://www.perfectlynormal.co.uk/blog-computational-thread-art).

## Making pieces

```
conda activate thread-art
python make.py list                                           # every recipe
python make.py make stag_01 --as my_stag                      # saved in outputs/my_stag
python make.py make stag_01 --as my_stag_2 --set args.x=1200  # change any setting
python make.py sheet compare.png my_stag my_stag_2            # compare side by side
```

## What's where

- `make.py`: run everything from here
- `recipes/`: the settings for each piece
- `image_color.py`: thread pieces (`coordinates.py` works out which pixels each thread crosses)
- `painter.py`: a newer way of choosing threads, for painterly portraits in several colours (`"kind": "paint"` recipes, e.g. `pearl_paint_tight`)
- `drawing.py`: pieces drawn with curves and shapes
- `color_layers.py`: other ways of splitting an image between thread colors
- `tune.py`: tries lots of settings and scores them
- `gcode.py`, `instructions.py`: for making pieces physically
- `image_color_classics.py`: the older black and white algorithm
- `archive/`: the original notebooks (no longer needed, and some cells no longer run)
