# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Make Supplementary Videos 1 and 2 from the simulations pictured in Figs. 3C and 4A.

    uv run --locked --group paper python paper/submission/videos.py [1] [2] [--out DIR] [--work DIR]

Video 1 is the whole replay of Fig. 3C, rendered by the script of that panel. Video 2 shows the 18 simulations of
Fig. 4A side by side, with the render settings and colors of the figure. Every simulation of Video 2 lasts as long as
the video and has its own time below it, because the episodes run from 96 to 512 hours. The camera of Video 2 stays
where the late frame of Fig. 4A puts it, and the script checks that this frame comes out as in the figure. Only the
core–shell group, which drifts across the edge of its periodic world, is followed by its mean position. The figure
enlarges six tasks about their center. The video does so only where no cell ever leaves that view, and otherwise
shows the whole world.

Both are 4K videos, rendered again at that size and not enlarged. Every frame is drawn SHARP times larger than it is
shown, because the renderer draws hard edges, and is then reduced. Video 2 stays within 4096 × 2304, the largest
frame that the H.264 decoders of common players accept.

Both videos replay the released policies where a saved simulation is missing. The results go to paper/submission/build
unless --out names another folder. The rendered frames go to a temporary folder unless --work names one, which a later
run then reuses. The paper uses Metal rendering on macOS, and other backends can produce different pixels.
"""
import argparse
import inspect
import json
import subprocess
import sys
import tempfile
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
PANEL = PAPER / "main_figures/fig3d_contact_v01_rollout"
FIGURE4 = PAPER / "main_figures/figure4"
sys.path[:0] = [str(PAPER / "supplement_analyses/survey_mechanisms"), str(PAPER / "supplement_analyses/survey_task_grid")]

FONT = "/System/Library/Fonts/Helvetica.ttc"
INK = "#202429"

SHARP = 2                            # drawn this many times larger than shown
CLOSE = 3                            # levels of 255 that a frame may differ from the figure on average: only its edges are smoother

# Video 1, in pixels: 10 × 15 units of the world.
TALL = (1440, 2160)

# Video 2, in pixels. Three rows of six tasks keep every group of Fig. 4A together.
ROWS = ((("Mobile assembly", ("001", "002", "003", "004", "109")), ("Threat elimination", ("123",))),
        (("Symmetry breaking", ("009", "017", "014")), ("Positional patterning", ("023", "104", "020"))),
        (("Fate and homeostasis", ("025", "032", "101")), ("Signal dynamics", ("105", "108", "110"))))
TILE, MARGIN, TILE_GAP = 516, 38, 34
WIDTH = 2 * MARGIN + 6 * TILE + 5 * TILE_GAP
GROUP, RULE, NAME, TIME, ROW_GAP, KEY = 59, 9, 63, 56, 24, 80
TOP, BOTTOM = 24, 17
TEXT, SMALL = 42, 37
LARGEST = (4096, 2304)
STEPS, FPS = 512, 30                 # one video frame per hour of the longest episodes
HOLD = 30                            # still frames at the end
FOLLOWED = ("004",)                  # one coherent group that drifts across the edge of its world


def encode(frames, size, fps, target, quality):
    """Write RGB frames as H.264 in the pixel format that every player reads."""
    import imageio_ffmpeg
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(f".new_{target.name}")
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264", "-preset", "slow",
               "-crf", str(quality), "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-pix_fmt", "yuv420p",
               "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart", str(part)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    count = 0
    for frame in frames:
        assert frame.shape == (size[1], size[0], 3) and frame.dtype == np.uint8, (frame.shape, frame.dtype)
        process.stdin.write(frame.tobytes())
        count += 1
    process.stdin.close()
    if process.wait():
        raise SystemExit(f"ffmpeg failed on {target.name}")
    part.replace(target)
    print(f"{target.name}: {size[0]} × {size[1]}, {count / fps:.1f} s, {target.stat().st_size / 1e6:.1f} MB", flush=True)


def allow_large_frames():
    """Let the renderer use all the memory that the GPU offers. Its own limit is a frame of 128 MB."""
    import wgpu
    adapter = type(wgpu.gpu.request_adapter_sync(power_preference="high-performance"))
    ask, names = adapter.request_device_sync, ("max-buffer-size", "max-storage-buffer-binding-size")

    def request(self, *, required_limits=None, **options):
        return ask(self, required_limits={**(required_limits or {}), **{name: self.limits[name] for name in names}}, **options)

    adapter.request_device_sync = request


def clock(hours):
    """The time of a frame, as Fig. 3C prints it."""
    return f"t = {round(hours)} h"


# Video 1 ------------------------------------------------------------------------------------------------------

DUMP = inspect.getsource(allow_large_frames) + """
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from biomarl.viz.renderer import TrajectoryRenderer
script, width, height, sharp = Path(sys.argv[1]), *map(int, sys.argv[2:5])
def dump(self, frames, path, fps):                     # the frames themselves, before any compression
    saved = np.lib.format.open_memmap(path, "w+", np.uint8, (257, height, width, 3))
    count = 0
    for count, frame in enumerate(frames, 1):
        assert frame.shape[:2] == (height * sharp, width * sharp), frame.shape
        saved[count - 1] = Image.fromarray(frame[..., :3]).resize((width, height), Image.LANCZOS)
    saved.flush()
    return count
TrajectoryRenderer.write_movie_stream = dump
allow_large_frames()
size = "config.width, config.height = 480, 1440"       # the script of the panel, with a larger frame of the same world
source = script.read_text()
assert source.count(size) == 1
source = source.replace(size, f"config.width, config.height = {width * sharp}, {2 * height * sharp}")
sys.argv = [str(script), *sys.argv[5:]]
sys.path.insert(0, str(script.parent))
exec(compile(source, str(script), "exec"), {"__name__": "__main__", "__file__": str(script)})
"""


def video1(out, work):
    from PIL import ImageColor
    sys.path.insert(0, str(PANEL))
    import make_panel as panel
    width, height = TALL
    saved, part = work / "video1.npy", work / "video1_part.npy"
    task = PAPER.parent / "tasks/protuberance_formation"
    if not saved.exists():
        colors = {"A": panel.CELL_FILLS["A"], "Base": panel.CELL_FILLS["B"], "secA": panel.SHORT_COLOR, "secD": panel.LONG_COLOR}
        with tempfile.TemporaryDirectory() as frames:
            subprocess.run([sys.executable, "-c", DUMP, PANEL / "render_frames.py", str(width), str(height), str(SHARP),
                            task, panel.SELECTION, frames, "[]",
                            json.dumps({key: ImageColor.getrgb(value) for key, value in colors.items()}),
                            "--tall-world", "--movie", part], cwd=PAPER.parent, check=True)
        part.replace(saved)
    frames = np.load(saved, mmap_mode="r")
    assert frames.shape == (257, height, width, 3), frames.shape
    for path in sorted((PAPER / "main_figures/figure3/frames").glob("*.png")):  # Fig. 3C shows the lower 10 × 10 units
        with Image.open(path) as image:
            pictured = np.asarray(image.convert("RGB")).astype(int)
        shown = Image.fromarray(np.asarray(frames[int(path.stem), -width:])).resize(pictured.shape[1::-1], Image.BOX)
        apart = np.abs(np.asarray(shown).astype(int) - pictured).mean()
        print(f"  hour {path.stem}: {apart:.2f} of 255 levels from Fig. 3C on average", flush=True)
        assert apart < CLOSE, f"hour {path.stem} differs from Fig. 3C by {apart:.2f} of 255 levels"
    font = ImageFont.truetype(FONT, 68)

    def pages():
        for hour in range(len(frames)):
            image = Image.fromarray(np.asarray(frames[hour]))
            ImageDraw.Draw(image).text((48, 44), clock(hour), font=font, fill="white")
            yield np.asarray(image)
        for _ in range(24):
            yield np.asarray(image)

    encode(pages(), TALL, 24, out / "supplementary_video_1.mp4", 16)


# Video 2 ------------------------------------------------------------------------------------------------------

def survey():
    """The panels, frame choices and names of Fig. 4A, from the composer that the figure uses."""
    import survey_figure as s
    source = s.layouts.progression_source(s.grid.read_json(s.layouts.SOURCE))
    source = dict(source, panels=[p for p in source["panels"] if not p.get("placeholder") and p["survey"] in s.ENDPOINTS])
    selection = s.grid.read_json(s.layouts.HERE / "progression_frames.json")
    s.uniform_field_colors(source, selection)
    return s, source, selection


def figure4():
    """The two frames of each task in Fig. 4A and the share of the side that it keeps."""
    sys.path[:0] = [str(FIGURE4), str(PAPER / "main_figures")]
    import survey_drawings
    return survey_drawings.SHOWN, survey_drawings.CROPPED


def render(task, target, shown, kept):
    """Every frame of one simulation as a tile, and the largest difference from the late frame of Fig. 4A."""
    import periodic_view
    from biomarl.viz.renderer import FrameSpec, TrajectoryRenderer
    s, source, selection = survey()
    grid, settings, chosen = s.grid, source["settings"], selection[task]
    panel = next(p for p in source["panels"] if p["survey"] == task)
    pictured = s.layouts.load_frames(dict(source, panels=[panel]), selection)[task][shown]
    record = panel["rollout_provenance"]
    path = panel.get("rollout_cache", s.layouts.HERE / "cache/rollouts") / Path(panel["frame_provenance"]["rollout"]).name
    if "rollout_seed" in chosen:
        row = next(row for row in grid.pinned_runs(source) if row["survey"] == task)
        path = grid.ensure_rollout(row, grid.store.run_folder(row["local_artifact_dir"]).resolve(),
                                   {"seed": chosen["rollout_seed"], "steps": record["steps"]}, s.layouts.HERE / "cache", "auto")
    path = grid.store.rollout(path)
    details = grid.read_json(path.with_suffix(".json"))
    style = grid.merge(settings["render"], settings["tasks"][task].get("render", {}))
    style["extra_args"] = style.get("extra_args", []) + chosen.get("extra_render_args", [])
    experiment = grid.read_json(grid.store.run_folder(panel["selection"]["local_artifact"]) / "configs/experiment.json")
    assert experiment["time"]["step_unit"] == "hour", experiment["time"]
    count = details["frame_count"]
    populations, biochem = [{} for _ in range(count)], [{} for _ in range(count)]
    with np.load(path, allow_pickle=False) as arrays:
        fields = arrays["fields"] if "fields" in arrays else [None] * count
        for name in arrays.files:
            if name != "fields":
                group, cell_type, variable = name.split("/")
                for state, value in zip({"populations": populations, "biochem": biochem}[group], arrays[name], strict=True):
                    state.setdefault(cell_type, {})[variable] = value
    centered = experiment["world"]["boundary"] == "wrap"
    late = chosen["frames"][shown]
    follow = getattr(periodic_view.periodic_center, "follow", periodic_view.periodic_center)
    cameras = [follow(state, details["spec"]["world_size"]) for state in populations]
    if task in FOLLOWED:
        weakest = min(min(camera["resultant_yx"]) for camera in cameras)
        assert weakest > .5, f"{task} is too spread out to follow ({weakest:.2f})"
    else:                                                            # one view for the whole video
        cameras = [cameras[late]] * count
    view = {}

    def center(*_):
        return dict(view)

    center.follow = follow                                           # the next task of this process starts from the original
    periodic_view.periodic_center = center
    if centered and kept < 1:                                        # the closer view, if it holds every cell throughout
        size = np.asarray(details["spec"]["world_size"], float)
        radii = details["spec"]["body_radii"]
        reach = max(float((np.abs((cells["pos"][cells["alive"].astype(bool)] - camera["center_world_yx"] + size / 2) % size
                                  - size / 2) + radii[name]).max(initial=0))
                    for state, camera in zip(populations, cameras) for name, cells in state.items())
        kept = kept if reach <= kept * size.min() / 2 else 1

    def drawing(pixels):
        """A function that draws one frame of the whole world, `pixels` wide."""
        config = grid.render_config(dict(style, pixels=pixels))
        assert not config.layers.trails
        alpha, gamma = config.fields.alpha, config.fields.gamma
        renderer = (periodic_view.PeriodicRenderer if centered else TrajectoryRenderer)(FrameSpec(**details["spec"]), config)
        renderer.config.fields.alpha, renderer.config.fields.gamma = alpha, gamma
        renderer._prepare_field_scale(fields)
        renderer._prepare_signal_scales(populations, biochem)
        contexts = renderer._prepare_frame_contexts(populations)
        trails = {name: deque(maxlen=1) for name in renderer.spec.agent_types}

        def draw(k):
            view.clear()
            view.update(cameras[k])
            state = populations[k], biochem[k], fields[k]
            options = dict(t=k, trail_histories=trails, frame_context=contexts[k])
            image = renderer.render_centered_frame(*state, **options)[0] if centered else renderer.render_frame(*state, **options)
            image = Image.fromarray(image).convert("RGB")
            image = image.crop([round(v * size) for v, size in zip(panel["crop"], image.size * 2)])
            return image.transpose(Image.Transpose.FLIP_TOP_BOTTOM) if panel["flip_vertical"] else image

        return draw

    levels = lambda image: np.asarray(image).astype(int)  # noqa: E731
    apart = np.abs(levels(drawing(style["pixels"])(late)) - levels(pictured)).max()
    large = 2 * round(TILE * SHARP / kept / 2)                       # the part that is shown is then SHARP tiles wide
    draw, cut = drawing(large), (large - TILE * SHARP) // 2
    tiles = np.empty((count, TILE, TILE, 3), np.uint8)
    for k in range(count):
        image = draw(k)
        if k == late:
            blurred = np.abs(levels(image.resize(pictured.size, Image.BOX)) - levels(pictured)).mean()
        tiles[k] = image.crop((cut, cut, image.width - cut, image.height - cut)).resize((TILE, TILE), Image.LANCZOS)
    np.save(target, tiles)
    hours = float(experiment["time"]["step_duration"])
    target.with_suffix(".json").write_text(json.dumps({"task": task, "hours_per_step": hours, "steps": count - 1,
                                                       "camera": "whole world" if not centered else "following" if task in FOLLOWED else "fixed", "late": late,
                                                       "share_of_side_shown": kept, "drawn_at": large, "difference_from_figure": int(apart),
                                                       "mean_difference_of_large_frame": float(blurred)}))
    return task, count - 1, hours, kept, large, int(apart), blurred


def figure_key(width):
    """The key of Fig. 4A, from the PDF of the figure itself."""
    import page_layout as plan
    import pypdfium2
    scale = width / 540                                              # pixels per point of the page
    image = pypdfium2.PdfDocument(FIGURE4 / "figure4.pdf")[0].render(scale=scale).to_pil().convert("RGB")
    top = round(plan.KEY * plan.ZOOM * scale - KEY / 2)
    return image.crop((0, top, width, top + KEY))


def video2(out, work):
    shown, kept = figure4()
    s, source, selection = survey()
    from atlas import PRINTED
    labels = {p["survey"]: selection[p["survey"]].get("label", p["label"]) for p in source["panels"]}
    groups = {c["name"]: c for c in source["settings"]["categories"]}
    tasks = [task for row in ROWS for _, members in row for task in members]
    assert sorted(tasks) == sorted(labels), "the tasks differ from those of Fig. 4A"
    paths = {task: work / f"video2_{task}.npy" for task in tasks}
    todo = [task for task in tasks if not paths[task].with_suffix(".json").exists()]
    with ProcessPoolExecutor(5, initializer=allow_large_frames) as pool:
        jobs = [pool.submit(render, task, paths[task], shown.get(task, (0, 2))[1], kept.get(task, 1)) for task in todo]
        for job in jobs:
            print("  rendered %s: %d steps of %g h, %g of the side shown, drawn at %d px; late frame within %d levels of Fig. 4A, "
                  "%.2f on average when drawn large" % job.result(), flush=True)
    records = {task: json.loads(paths[task].with_suffix(".json").read_text()) for task in tasks}
    for task, record in records.items():
        assert record["difference_from_figure"] <= 2, f"{task} differs from Fig. 4A by {record['difference_from_figure']} levels"
        assert record["mean_difference_of_large_frame"] < CLOSE, f"{task} looks different from Fig. 4A when it is drawn large"
    tiles = {task: np.load(paths[task], mmap_mode="r") for task in tasks}

    pitch = GROUP + RULE + NAME + TILE + TIME + ROW_GAP
    height = TOP + 3 * pitch + KEY + BOTTOM
    assert WIDTH % 2 == height % 2 == 0 and WIDTH <= LARGEST[0] and height <= LARGEST[1], (WIDTH, height)
    ground = Image.new("RGB", (WIDTH, height), "white")
    draw = ImageDraw.Draw(ground)
    font, small = ImageFont.truetype(FONT, TEXT), ImageFont.truetype(FONT, SMALL)
    places = {}
    for r, row in enumerate(ROWS):
        column, top = 0, TOP + r * pitch
        for name, members in row:
            left = MARGIN + column * (TILE + TILE_GAP)
            right = left + len(members) * (TILE + TILE_GAP) - TILE_GAP
            draw.text((left, top + GROUP / 2 - 3), PRINTED.get(name, name), font=font, fill=INK, anchor="lm")
            draw.rectangle((left, top + GROUP, right - 1, top + GROUP + RULE - 1), fill=groups[name]["color"])
            for task in members:
                x = MARGIN + column * (TILE + TILE_GAP)
                assert draw.textlength(labels[task], font=font) <= TILE, labels[task]
                draw.text((x + TILE / 2, top + GROUP + RULE + NAME / 2), labels[task], font=font, fill=INK, anchor="mm")
                places[task] = x, top + GROUP + RULE + NAME
                column += 1
    ground.paste(figure_key(WIDTH - 2 * MARGIN), (MARGIN, TOP + 3 * pitch))

    def pages():
        for k in range(STEPS + 1):
            image = ground.copy()
            write = ImageDraw.Draw(image).text
            for task in tasks:
                record = records[task]
                step = k * record["steps"] // STEPS
                x, y = places[task]
                image.paste(Image.fromarray(np.asarray(tiles[task][step])), (x, y))
                write((x + TILE / 2, y + TILE + TIME / 2 + 2), clock(step * record["hours_per_step"]), font=small, fill=INK, anchor="mm")
            yield np.asarray(image)
        for _ in range(HOLD):
            yield np.asarray(image)

    encode(pages(), (WIDTH, height), FPS, out / "supplementary_video_2.mp4", 20)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("videos", nargs="*", type=int, choices=(1, 2), help="Default: both")
    parser.add_argument("--out", type=Path, default=HERE / "build", help="Folder for the videos, by default paper/submission/build")
    parser.add_argument("--work", type=Path, help="Keep the rendered frames here and reuse them")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as scratch:
        work = (args.work or Path(scratch)).resolve()
        work.mkdir(parents=True, exist_ok=True)
        for number in args.videos or (1, 2):
            {1: video1, 2: video2}[number](args.out.resolve(), work)


if __name__ == "__main__":
    main()
