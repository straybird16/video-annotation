"""A pinned, smoothed sibling for saved manual point and box corrections."""
import csv
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from .publication import _manual_metadata, preferred_tracks
from .smoothing import FIELDS, smooth_rows
from .tapnextpp import contained_path, write_json
from .track_json import _rebase_metadata, export_tracks_json, materialize_tracks
from .workflow import file_digest, archive_files


def smoothed_path(interpolated):
    return interpolated.parent / "smoothed" / interpolated.name


def correction_for(base, name):
    """Do not pick a sibling model's correction when both public formats exist."""
    corrected = preferred_tracks(base, name=name)
    if corrected != base:
        origin = _manual_metadata(corrected)["manual_edits"]["base_tracks"]
        if (corrected.parent / origin).resolve() != base:
            return base
    return corrected


def _belongs(path, corrected, *, current=True):
    try:
        saved = _manual_metadata(path) or {}
    except (OSError, ValueError):
        return False
    source = saved.get("pose_provenance") or {}
    if saved.get("review_version") != "smoothed" or not source.get("source_tracks"):
        return False
    if (path.parent / source["source_tracks"]).resolve() != corrected:
        return False
    return not current or (corrected.is_file() and corrected.with_suffix(".json").is_file() and
        source.get("source_tracks_sha256") == file_digest(corrected) and
        source.get("source_metadata_sha256") == file_digest(corrected.with_suffix(".json")))


def review_versions(model, name):
    """Keep the original model selected when displaying its smoothed derivative."""
    base = model.public_tracks
    current = model.public_input
    if model.output:
        corrected = current
    elif model.metadata.get("review_version") == "smoothed":
        source = model.metadata["pose_provenance"]["source_tracks"]
        corrected = contained_path(model.tracks.parent / source, "data")
        if not _belongs(current, corrected):
            raise ValueError("Smoothed copy is out of date. Open the corrected track and save both versions again.")
        base = contained_path(corrected.parent / _manual_metadata(corrected)["manual_edits"]["base_tracks"], "data")
    else:
        try:
            corrected = correction_for(base, name)
        except (ValueError, OSError):
            corrected = base  # A missing or invalid correction must not block viewing the original.
    versions = {"Original": base}
    if corrected != base:
        versions["Interpolated"] = corrected
        smooth = smoothed_path(corrected)
        if smooth.is_file() and _belongs(smooth, corrected):
            versions["Smoothed"] = smooth
    return versions


def check_smoothed_target(corrected):
    output = contained_path(smoothed_path(corrected), "data")
    if output.exists() or output.with_suffix(".json").exists():
        if not _belongs(output, corrected, current=False):
            raise ValueError("The smoothed destination belongs to another track. Choose a new correction name.")
    return output


def save_smoothed(corrected, identity):
    """Filter saved centers and boxes exactly once, preserving sample columns and gaps."""
    from .comparison_boxes import comparison_boxes
    from .render import _point_categories
    output = check_smoothed_target(corrected)
    source = materialize_tracks(corrected)
    metadata = _manual_metadata(source)
    if not metadata or not metadata.get("manual_edits"):
        raise ValueError("Save manual corrections before smoothing.")
    with source.open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields = list(dict.fromkeys([*reader.fieldnames, *FIELDS]))
        rows = list(reader)
    categories = _point_categories(metadata)
    objects = {i: c for i, c in categories.items() if c == "object_center"}
    if metadata.get("object_geometry") == "axis-aligned box" and not objects:
        objects = dict.fromkeys(categories, "object_center")
    points = [r for r in rows if int(r["point_id"]) not in objects]
    if points:
        if not metadata.get("source_metadata_fps"):
            metadata["source_metadata_fps"] = metadata["track_policy"]["source_fps"]
        smooth_rows(points, metadata, 0., window_frames=7, max_shift_px=2.)
    if objects:
        boxes, report = comparison_boxes(source, dict(metadata, comparison_bbox_policy={"smooth": True}),
                                         objects, *metadata["source_size_px"])
        keys = ("bbox_x", "bbox_y", "bbox_w", "bbox_h")
        fields.extend(k for k in keys if k not in fields)
        for row in rows:
            i = int(row["point_id"])
            if i not in objects or row["visible"] != "1":
                continue
            box = boxes.get(int(row["frame"]), {}).get(i)
            if box is None:
                raise ValueError(f"Visible track {i} at frame {row['frame']} needs a box")
            if not all(row.get(k) for k in keys) or not np.allclose(
                    box, np.array([row[k] for k in keys], float), atol=1e-9, rtol=0):
                row.update(zip(keys, box))
                row.update(x=box[0]+box[2]/2, y=box[1]+box[3]/2, center_smoothed=1)
        metadata.setdefault("trajectory_smoothing", {})["boxes"] = report
    metadata["qa_anchor_provenance"] = {k: v for k, v in metadata.pop("manual_edits").items()
                                         if not k.startswith("base_")}
    metadata.pop("json_source", None)
    metadata.update(tracker="smoothed-points", review_version="smoothed",
                    pose_provenance=dict(source_tracks=os.path.relpath(corrected, source.parent),
                                         source_tracks_sha256=file_digest(corrected),
                                         source_metadata=os.path.relpath(corrected.with_suffix(".json"), source.parent),
                                         source_metadata_sha256=file_digest(corrected.with_suffix(".json"))))
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".smooth-", dir=output.parent) as folder:
        csv_out = Path(folder) / "points.csv"
        is_json = output.suffix.lower() == ".json"
        destination = csv_out if is_json else output
        metadata = _rebase_metadata(metadata, source.parent, destination.parent)
        with csv_out.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                if row.get("mask"):
                    mask = json.loads(row["mask"])
                    mask["path"] = os.path.relpath(source.parent / mask["path"], destination.parent)
                    row["mask"] = json.dumps(mask, separators=(",", ":"))
                writer.writerow(row)
        metadata.update(tracks=destination.name, tracks_bytes=csv_out.stat().st_size,
                        tracks_sha256=file_digest(csv_out))
        write_json(csv_out.with_suffix(".json"), metadata)
        archive_files(list({output, output.with_suffix(".json")}), identity)
        if is_json:
            export_tracks_json(csv_out, output)
        else:
            csv_out.replace(output)
            csv_out.with_suffix(".json").replace(output.with_suffix(".json"))
    return output
