"""
Generates G-code, for the gantry (thread pieces) and drawing machine (shape pieces). Not needed to make images.
"""

import math
import re
from collections import defaultdict

import numpy as np
from IPython.display import display
from jaxtyping import Float, Int
from numpy import ndarray as Arr
from PIL import Image, ImageDraw, ImageOps

from drawing import _get_min_max_coords, get_closest_point_on_border

# ================ Thread pieces ================


def generate_thread_art_gcode(
    line_dict: dict[tuple[int, int, int], list[tuple[int, int]]],
    n_nodes: int,
    group_orders: str,
    starting_posn: tuple[float, float],
    debug_nodes: list[int] = [],
    feed_rate: int | None = None,
    arc_feed_rate: int | None = None,
    inner_radius: int = 10,
    outer_radius: int = 5,
    test_distance: int = 0,
) -> list[list[str]]:
    """
    Generates full thread art GCode, by breaking down each line dict color according to group orders.

    Args:
        line_dict: Dictionary with color names as keys and lists of lines as values
        n_nodes: Total number of nodes (hook sides) around the circular frame
        group_orders: String representing the order of groups for each color
        starting_posn: Starting position of the arm (x, y) in mm
        debug_nodes: List of noes we'll visit before starting, in order to debug
        feed_rate: Movement speed in mm/min
        inner_radius: How far inside the hook do we go before going outside and looping around it
        outer_radius: How far outside the hook do we go before looping around it (only applies if lines not arcs)
        test_distance: If supplied, we subtract this many mm from radius (so we can test going close to edge, not on it)
    """
    # # Gets the estimated center and radius of the circle, from the `coords` supplied
    # coords_normalized = {index / n_nodes: coord for index, coord in coords.items()}
    # radius, center, starting_angle = estimate_circle_from_coords(coords_normalized)
    # radius -= debug_radius  # Take off the debug radius, if any

    # Get the radius & starting angle (which is the angle of node 1.5, i.e. a gap between nodes)
    x, y = starting_posn
    starting_angle = math.atan2(y, x)
    radius = math.sqrt(x**2 + y**2) - test_distance

    colors = list(line_dict.keys())
    group_orders_list = [int(i) - 1 for i in group_orders.split(",")]

    gcode = []

    # Get the first lines, for debugging
    debug_lines = _generate_thread_art_gcode_single_line_group(
        line_list=[(i, j + (1 if j % 2 == 0 else -1)) for i, j in zip(debug_nodes, debug_nodes[1:])],
        n_nodes=n_nodes,
        radius=radius,
        starting_angle=starting_angle,
        feed_rate=feed_rate,
        arc_feed_rate=arc_feed_rate,
        inner_radius=inner_radius,
        outer_radius=outer_radius,
        use_origin=True,
    )
    gcode.append(debug_lines)

    for i_idx, i in enumerate(group_orders_list):
        lines = line_dict[colors[i]]
        lines = [line[::-1] for line in lines[::-1]]  # Reverse the order of the lines, as well as their directions

        # Count occurrences of this group in total and so far
        total_occurrences = group_orders_list.count(i)
        current_occurrence = group_orders_list[: i_idx + 1].count(i)

        # Calculate lines per occurrence, ensuring all lines are used
        base_lines_per_group = len(lines) // total_occurrences
        remainder = len(lines) % total_occurrences

        # Calculate start and end indices for this occurrence
        start_idx = (base_lines_per_group * (current_occurrence - 1)) + min(current_occurrence - 1, remainder)
        end_idx = (base_lines_per_group * current_occurrence) + min(current_occurrence, remainder)
        # print(colors[i], start_idx, end_idx)

        # Get the lines for this occurrence
        lines = _generate_thread_art_gcode_single_line_group(
            line_list=lines[start_idx:end_idx],
            n_nodes=n_nodes,
            radius=radius,
            starting_angle=starting_angle,
            feed_rate=feed_rate,
            arc_feed_rate=arc_feed_rate,
            inner_radius=inner_radius,
            outer_radius=outer_radius,
        )
        gcode.append(lines)

    return gcode


def _generate_thread_art_gcode_single_line_group(
    line_list: list[tuple[int, int]],
    n_nodes: int,
    radius: float,
    starting_angle: float,
    feed_rate: int | None,
    arc_feed_rate: int | None,
    inner_radius: int = 10,
    outer_radius: int = 5,
    use_origin: bool = False,
) -> list[str]:
    """
    Generate G-code for thread art connecting points around a circular frame.

    It works by going to points exactly on the circumference of the circle with radius `radius` (these will be half way
    in between two hooks) and then loop in a small 180 degree arc around them. The line is designed to have no sharp
    turns, so the path between two hooks forms a smooth arc with the short path looping around the hooks.

    Args:
        line_list: List of tuples, each tuple (a, b) represents a thread line connecting hooks a and b
        n_nodes: Total number of nodes (hook sides) around the circular frame
        radius: Physical diameter of the circular frame in mm
        starting_angle: The angle at which we start, in radians (0 is at the right, 1.5 is at the top)
        feed_rate: Movement speed in mm/min, for the fast lines
        arc_feed_rate: Movement speed in mm/min, for the slower arcs around hooks
        inner_radius: How far inside the hook we move before going outside and looping around it
        outer_radius: How far outside the hook we go before looping around it (only applies if lines not arcs)
        use_origin: If True, we visit origin between each move (for debugging)
    """
    feed_rate_lines = f"F{feed_rate:.0f}" if feed_rate else ""
    feed_rate_arcs = f"F{arc_feed_rate:.0f}" if arc_feed_rate else feed_rate_lines

    # Check if we're flipping parity of the hooks
    if len(line_list) >= 2:
        line_list_diff_0 = line_list[0][1] - line_list[1][0]
        assert abs(line_list_diff_0) <= 1
        flip_hook_parity = line_list_diff_0 == 1
    else:
        flip_hook_parity = True

    # Get unit radius positions of all nodes (i.e. the edges of hooks)
    hook_angles = (np.arange(0, n_nodes) - 1.5) * 2 * math.pi / n_nodes + starting_angle

    # Initialize G-code with setup commands
    gcode = []
    gcode.append("; Thread Art G-code")
    gcode.append("; Generated for {} nodes on a {:.2f}mm radius circle".format(n_nodes, radius))
    gcode.append("; Copy to https://ncviewer.com/")
    gcode.append("M3S250 ; raise")
    gcode.append(f"G1 X0 Y0 {feed_rate_lines} ; Start at center")

    for i, (hA_1, hB_0) in enumerate(line_list):
        hA_0 = hA_1 + 1 if hA_1 % 2 == 0 else hA_1 - 1
        hB_1 = hB_0 + 1 if hB_0 % 2 == 0 else hB_0 - 1

        if not flip_hook_parity:
            if i == 1:
                gcode.append("M3S0 ; lower")  # lower pen after we go from origin -> starting position
            angle = hook_angles[hA_1]
            x, y = radius * math.cos(angle), radius * math.sin(angle)
            gcode.append(f"G1 X{x:.3f} Y{y:.3f} {feed_rate_lines} ; next point")
            continue

        # Notation:
        #   - hA and hB are the start and end hooks
        #   - _0 and _1 are our entry and exit sides for those hooks
        # Assume we're currently at hA_1, having just looped around hA, then the steps are:
        #   (1) Move inside circle, raise pen
        #   (2) Move to next hook (i.e. hB_0), then lower pen
        #   (3) Move outside circle (to perimeter)
        #   (4) Loop around, to outside of hB_1#

        using_arcs = outer_radius == 0

        # (1)
        r = radius - inner_radius
        angle = hook_angles[hA_1] + 0.5 * (hook_angles[hA_1] - hook_angles[hA_0])
        x, y = r * math.cos(angle), r * math.sin(angle)
        gcode.append(f"G1 X{x:.3f} Y{y:.3f} {feed_rate_lines if (i == 0 and use_origin) else feed_rate_arcs} ; move in")
        gcode.append("M3S250 ; raise")

        # Optional debugging: go to the center before moving to the next hook
        if use_origin:
            gcode.append(f"G1 X0 Y0 {feed_rate_lines} ; move to origin")

        # (2)
        angle = hook_angles[hB_0] + 0.5 * (hook_angles[hB_0] - hook_angles[hB_1])
        x, y = r * math.cos(angle), r * math.sin(angle)
        gcode.append(f"G1 X{x:.3f} Y{y:.3f} {feed_rate_lines} ; move to next hook")
        gcode.append("M3S0 ; lower")

        # (3)
        r = radius
        x, y = r * math.cos(angle), r * math.sin(angle)
        gcode.append(f"G1 X{x:.3f} Y{y:.3f} {feed_rate_lines} ; move to perimeter")

        # (4)
        if using_arcs:
            angle_end = hook_angles[hB_1] + 0.5 * (hook_angles[hB_1] - hook_angles[hB_0])
            x_end, y_end = r * math.cos(angle_end), r * math.sin(angle_end)
            angle_mid = 0.5 * (angle + angle_end)
            x_mid, y_mid = r * math.cos(angle_mid), r * math.sin(angle_mid)
            i, j = x_mid - x, y_mid - y
            instruction = "G03" if hB_0 % 2 == 0 else "G02"
            gcode.append(f"{instruction} X{x_end:.3f} Y{y_end:.3f} I{i:.3f} J{j:.3f} {feed_rate_arcs} ; loop around")
        else:
            r = radius + outer_radius
            x, y = r * math.cos(angle), r * math.sin(angle)
            gcode.append(f"G1 X{x:.3f} Y{y:.3f} {feed_rate_arcs} ; move to outside circle")
            angle = hook_angles[hB_1] + 0.5 * (hook_angles[hB_1] - hook_angles[hB_0])
            x, y = r * math.cos(angle), r * math.sin(angle)
            gcode.append(f"G1 X{x:.3f} Y{y:.3f} {feed_rate_arcs} ; loop around")
            r = radius
            x, y = r * math.cos(angle), r * math.sin(angle)
            gcode.append(f"G1 X{x:.3f} Y{y:.3f} {feed_rate_arcs} ; move to inside circle")

    # End at the origin, after raising
    gcode.append("M3S250 ; raise")
    gcode.append(f"G1 X0 Y0 {feed_rate_lines} ; Return to origin to finish")

    return gcode


# ================ Drawn pieces ================


def return_to_origin(
    x: float,
    y: float,
    side: int,  # 0 = right, moving anticlockwise
    include_start: bool = True,
) -> list[tuple[float, float]]:
    """Returns a list of (y, x) tuples which traces a path back to the origin."""
    path = [(x, y), (x, 0) if side % 2 == 0 else (0, y), (0, 0)]
    return path if include_start else path[1:]


def make_gcode(
    all_coords: dict[str, Int[Arr, "n_coords 2"]],
    image_bounding_box: tuple[float, float],  # area we want to place `all_coords` within
    gcode_bounding_box: tuple[float, float],  # drawing area for gcode
    border_lengths: dict[
        str, tuple[int, int]
    ],  # amount of pixels we draw with pen-up from start & end of each colour
    margin: float = 0.0,
    tiling: tuple[int, int] = (1, 1),
    speed: int = 10_000,
    plot_gcode: bool = False,
    rotate: bool = False,
    pen_height: int = 450,
    use_borders: bool = False,
    demo: bool = False,  # turn this on and we only print the first 1000 lines, with all pen up & half speed
) -> dict[str, list[str]]:
    """
    Generates G-code for multiple different copies of the image.
    """
    gcode_all = defaultdict(list)
    times_all = defaultdict(list)

    # We assume bounding box has been zeroed
    gcode_bounding_box = [(0.0, 0.0), gcode_bounding_box]
    (x0, y0), (x1, y1) = gcode_bounding_box

    # Start by changing (y, x) representations to (x, y)
    all_coords = {k: v[:, ::-1] for k, v in all_coords.items()}
    image_bounding_box = tuple(image_bounding_box)[::-1]

    # Optionally rotate (we do this if the bounding box aspect ratio makes this favourable)
    if rotate:
        for color, coords in all_coords.items():
            all_coords[color] = np.array([coords[:, 1], image_bounding_box[0] - coords[:, 0]]).T
        image_bounding_box = tuple(image_bounding_box)[::-1]
    else:
        for color, coords in all_coords.items():
            all_coords[color] = np.array([coords[:, 0], image_bounding_box[1] - coords[:, 1]]).T

    # After the flipping and optional rotations, check our bounds are still valid
    all_coords_max = np.max(np.stack([v.max(axis=0) for v in all_coords.values()]), axis=0)
    assert np.all(all_coords_max <= image_bounding_box), (
        f"Out of bounds: {all_coords_max} > {image_bounding_box}"
    )

    for x_iter in range(tiling[0]):
        for y_iter in range(tiling[1]):
            print(f"{x_iter}, {y_iter}")
            _x0 = x0 + (x1 - x0) * x_iter / tiling[0]
            _y0 = y0 + (y1 - y0) * y_iter / tiling[1]
            _x1 = x0 + (x1 - x0) * (x_iter + 1) / tiling[0]
            _y1 = y0 + (y1 - y0) * (y_iter + 1) / tiling[1]
            _bounding_box = ((_x0, _y0), (_x1 - margin, _y1 - margin))

            gcode, times = make_gcode_single(
                all_coords,
                image_bounding_box=image_bounding_box,
                gcode_bounding_box=_bounding_box,
                border_lengths=border_lengths,
                speed=speed,
                pen_height=pen_height,
            )
            for k in ["bounding_box"] + list(all_coords.keys()):
                gcode_all[k].extend(gcode[k])
                times_all[k].append(times[k])

    print()
    for color, times in times_all.items():
        print(
            f"{color:<13} ... time = sum({', '.join(f'{t:05.2f}' for t in times)}) = {sum(times):.2f} minutes"
        )

    if demo:
        for color, gcode in gcode_all.items():
            gcode_all[color] = gcode[:1000]
            gcode_all[color] = [
                g.replace(f"F{speed}", f"F{int(speed / 2)}")
                for g in gcode_all[color]
                if not g.startswith("M3S0")
            ]

    if plot_gcode:
        output_area = 600 * 600
        output_x = (output_area * (x1 - x0) / (y1 - y0)) ** 0.5
        output_y = (output_area * (y1 - y0) / (x1 - x0)) ** 0.5
        ((x0, y0), (x1, y1)) = gcode_bounding_box
        sf = output_x / (x1 - x0)
        canvas_all = Image.new("RGB", (int(output_x), int(output_y)), (255, 255, 255))
        draw_all = ImageDraw.Draw(canvas_all)
        # for color, all_lines in coords_gcode_scale_all.items():
        for color, gcode in gcode_all.items():
            if color == "bounding_box" and not use_borders:
                continue
            all_lines = _create_coords_from_gcode(gcode)
            canvas = Image.new("RGB", (int(output_x), int(output_y)), (255, 255, 255))
            for lines, pen_up in all_lines:
                draw = ImageDraw.Draw(canvas)
                points = list(zip(sf * (lines[:, 0] - x0), sf * (y1 - lines[:, 1])))
                width = 4 if pen_up else 1
                fill = "#aaa" if pen_up else "black" if color == "bounding_box" else color
                draw.line(points, fill=fill, width=width)
                draw_all.line(points, fill=fill, width=width)
            # Only show individual colors if we had more than one
            if use_borders or (set(gcode_all.keys()) - {"black", "bounding_box"}):
                display(ImageOps.expand(canvas, border=(3, 0, 0, 3), fill="white"))
        display(ImageOps.expand(canvas_all, border=(3, 0, 0, 3), fill="white"))

    return gcode_all


def make_gcode_single(
    all_coords: dict[tuple[int, int, int], Int[Arr, "n_coords 2"]],
    image_bounding_box: tuple[float, float],
    gcode_bounding_box: tuple[tuple[float, float], tuple[float, float]],
    border_lengths: dict[str, tuple[int, int]],
    speed: int = 10_000,
    pen_height: int = 400,
    use_borders: bool = False,
) -> dict[tuple[int, int, int], list[str]]:
    """
    Creates G-code for a single tile image. This gets concatenated for multiple tiles.
    """

    all_coords = {k: v.copy() for k, v in all_coords.items()}

    # Figure out which side each color starts and ends on
    start_end_sides = {}
    for color, coords in all_coords.items():
        start_end_sides[color] = {}
        for side_type, side_idx in zip(("start", "end"), (0, -1)):
            coord = coords[side_idx]
            border, border_coord = get_closest_point_on_border(coord, *image_bounding_box)
            assert np.linalg.norm(coord - border_coord) < 3.0, (
                f"Found unexpected coord: {coord} with diff to border {border_coord} of {np.linalg.norm(coord - border_coord):.3f}"
            )
            start_end_sides[color][side_type] = border % 4

    # Print out the bounding box (in original coordinates), to get a sanity check on how much of the space we're using.
    min_x, min_y, max_x, max_y = _get_min_max_coords(all_coords)
    print(
        f"  Bounding box (orig, outer):  [{0.0:.3f}-{image_bounding_box[0]:.3f}, {0.0:.3f}-{image_bounding_box[1]:.3f}], AR = {(image_bounding_box[1]) / image_bounding_box[0]:.3f}"
    )
    print(
        f"  Bounding box (orig, inner):  [{min_x:.3f}-{max_x:.3f}, {min_y:.3f}-{max_y:.3f}], AR = {(max_y - min_y) / (max_x - min_x):.3f}"
    )

    # Rescale coordinates to fit within GCode bounding box (we scale as large as possible while staying inside it)
    (x0, y0), (x1, y1) = gcode_bounding_box
    sf = min((x1 - x0) / image_bounding_box[0], (y1 - y0) / image_bounding_box[1])
    all_coords_gcode_scale = {
        color: np.array([x0, y0]) + coords * sf for color, coords in all_coords.items()
    }

    # Print new bounding box, in GCode terms (note that we still use the originally provided gcode bounding box
    # rather than cropping further, since we might want the empty space!).
    min_x, min_y, max_x, max_y = _get_min_max_coords(all_coords_gcode_scale)
    all_coords_gcode_scale["bounding_box"] = np.array(
        [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]
    )
    print(
        f"  Bounding box (outer): [{x0:06.2f}-{x1:06.2f}, {y0:06.2f}-{y1:06.2f}], AR = {(y1 - y0) / (x1 - x0):.3f}"
    )
    print(
        f"  Bounding box (inner): [{min_x:06.2f}-{max_x:06.2f}, {min_y:06.2f}-{max_y:06.2f}], AR = {(max_y - min_y) / (max_x - min_x):.3f}"
    )

    # Create dicts to store gcode and time for each colour to be drawn
    gcode = {}
    times = {}

    # Fill in bounding box lines, i.e. just moving around the corners of the bounding box
    gcode["bounding_box"] = ["M3S250 ; raise"]
    # for x, y in [(min_x, min_y), (max_x, min_y), (max_x, max_y), (min_x, max_y)]:
    for x, y in [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]:
        gcode["bounding_box"].append(f"G1 X{x:.3f} Y{y:.3f} F{speed}")

    # For all colors, update the gcode movements so that they follow this pattern:
    #   (1) Raise pen
    #   (2) Move from origin to starting position
    #   (3) Lower pen
    #   (4) Draw (i.e. the coords_list we've already computed for this color)
    #   (5) Raise pen
    #   (6) Move back to origin
    # Note, we don't bother with the intermediate origin step if we're not using borders (since this was only
    # a convoluted way to stop us writing over the same region, but now I can raise to 450!)
    for color, coords_list in all_coords_gcode_scale.items():
        border_start, border_end = border_lengths.get(color, (0, 0))
        border_end = len(coords_list) - 1 - border_end

        # (1, 2) Raise pen & move to starting position
        gcode[color] = [f"M3S{pen_height} ; raise (before moving to starting position)"]
        if use_borders:
            start_xy_seq = return_to_origin(
                x=coords_list[0, 0],
                y=coords_list[0, 1],
                side=2 if color == "bounding_box" else start_end_sides[color]["start"],
                include_start=False,
            )[::-1]
            gcode[color].extend([f"G1 X{x:.3f} Y{y:.3f} F{speed}" for x, y in start_xy_seq])

        # (4) Add all the drawing coordinates (this includes step 3 & 5, lowering & raising)
        x = y = None
        for i, (x, y) in enumerate(coords_list):
            gcode[color].append(f"G1 X{x:.3f} Y{y:.3f} F{speed}")
            if i == border_start:
                gcode[color].append("M3S0 ; lower (to start drawing)")
            elif i == border_end:
                gcode[color].append(f"M3S{pen_height} ; raise (to end drawing)")

        # (6) End the drawing by moving back to the origin
        if use_borders:
            end_xy_seq = return_to_origin(
                x=coords_list[-1, 0],
                y=coords_list[-1, 1],
                side=2 if color == "bounding_box" else start_end_sides[color]["end"],
                include_start=False,
            )
            gcode[color].extend([f"G1 X{x:.3f} Y{y:.3f} F{speed}" for x, y in end_xy_seq])

        # Filter GCode to remove any duplicates which are adjacent to each other
        duplicate_indices = set(
            [i for i, (g0, g1) in enumerate(zip(gcode[color][:-1], gcode[color][1:])) if g0 == g1]
        )
        if duplicate_indices:
            gcode[color] = [g for i, g in enumerate(gcode[color]) if i not in duplicate_indices]

        # Update normalized coords to reflect the journey to & from the origin (including whether some of the
        # start and end coords were actually pen-up)
        if use_borders:
            all_coords_gcode_scale[color] = [
                (False, np.concatenate([np.array(start_xy_seq), coords_list[:border_start]])),
                (True, coords_list[border_start:border_end]),
                (False, np.concatenate([coords_list[border_end:], np.array(end_xy_seq)])),
            ]
        else:
            all_coords_gcode_scale[color] = [
                (False, coords_list[:border_start]),
                (True, coords_list[border_start:border_end]),
                (False, coords_list[border_end:]),
            ]
        # print(color, border_start, border_end, border_lengths, len(coords_list))

        # Print total time this will take
        coords_concatenated = np.concatenate(
            [coords for _, coords in all_coords_gcode_scale[color]]
        )
        distances = np.linalg.norm(np.diff(coords_concatenated, axis=0), axis=1)
        distance_for_one_minute = 1400  # TODO - improve this estimate
        times[color] = distances.sum() / distance_for_one_minute

    return gcode, times


def _create_coords_from_gcode(gcode: list[str]) -> list[tuple[Float[Arr, "length 2"], bool]]:
    """Creates list of coords (and whether pen is up/down) from GCode. Good for sanity checking!"""

    assert gcode[0].startswith("M3S"), "GCode should always start with raise/lower op, to be sure!"

    coords, segments, pen_up = [], [], True

    for cmd in gcode:
        if cmd.startswith("M3S"):
            if coords:
                segments.append((np.array(coords), pen_up))
                coords = [coords[-1]] if coords else []
            pen_up = not cmd.startswith("M3S0")
        elif cmd.startswith("G1"):
            x, y = re.findall(r"X([\d.-]+) Y([\d.-]+)", cmd)[0]
            coords.append([float(x), float(y)])

    if coords:
        segments.append((np.array(coords), pen_up))

    return segments
