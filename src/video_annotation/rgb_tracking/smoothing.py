"""Optional source-time center smoothing; no fitting or new visibility claims."""

import csv
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np

from .track_pose import flag, WARP_FIELDS

FIELDS = ("raw_x", "raw_y", "center_smoothed", "qa_unsmoothed_x", "qa_unsmoothed_y")


def validate_window(seconds):
    if (
        isinstance(seconds, bool)
        or not isinstance(seconds, (int, float))
        or not math.isfinite(seconds)
        or not 0 <= seconds <= 10
    ):
        raise ValueError(
            "Smoothing window must be source seconds in [0,10]; zero disables it"
        )
    return float(seconds)


def smooth_rows(rows, metadata, seconds, *, window_frames=None, max_shift_px=None):
    """Degree-2 SG within contiguous visible runs; never fill or extend a track.

    Raw position columns retain the measurements. Translating the whole H keeps
    its query mapping and deformation coherent; its fit score still describes
    the raw measurement, not a newly fitted smoothed pose.
    """
    seconds = validate_window(seconds)
    if not seconds and window_frames is None:
        return 0
    if window_frames is not None and (isinstance(window_frames, bool) or not isinstance(window_frames, int)
                                      or window_frames < 5 or window_frames % 2 == 0):
        raise ValueError('Smoothing window must be an odd integer of at least five source frames')
    if max_shift_px is not None and (isinstance(max_shift_px, bool) or
            not np.isfinite(max_shift_px) or max_shift_px <= 0):
        raise ValueError('Smoothing displacement bound must be positive source pixels')
    from scipy.signal import savgol_filter

    fps = float(metadata["source_metadata_fps"])
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Smoothing requires positive source FPS")
    window = window_frames if window_frames is not None else max(5, int(round(seconds * fps)) | 1)
    size = np.asarray(metadata["source_size_px"], float)
    manual = metadata.get('manual_edits') or metadata.get('qa_anchor_provenance') or {}
    anchors = manual.get("anchors", {})
    corrected = bool(manual)
    starts = dict(zip(metadata.get('point_ids', []), metadata.get('query_frames', [])))
    grouped = {}
    for row in rows:
        grouped.setdefault(int(row["point_id"]), []).append(row)
    changed = 0
    for identity, values in grouped.items():
        values.sort(key=lambda row: int(row["frame"]))
        frames = np.asarray([int(row["frame"]) for row in values])
        observed = np.asarray([[float(row["x"]), float(row["y"])] for row in values])
        raw = np.asarray(
            [
                [
                    float(
                        (row['qa_unsmoothed_x'] if row.get('qa_unsmoothed_x') not in ('', None) else row['x']) if corrected else
                        row["raw_x"] if row.get("raw_x") not in ("", None) else row["x"]
                    ),
                    float(
                        (row['qa_unsmoothed_y'] if row.get('qa_unsmoothed_y') not in ('', None) else row['y']) if corrected else
                        row["raw_y"] if row.get("raw_y") not in ("", None) else row["y"]
                    ),
                ]
                for row in values
            ]
        )
        valid = np.asarray([flag(row["visible"]) for row in values]) & np.isfinite(
            raw
        ).all(axis=1)
        valid &= ((raw >= 0) & (raw < size)).all(axis=1)
        cuts = np.flatnonzero(
            np.r_[True, (np.diff(frames) != 1) | ~valid[1:] | ~valid[:-1], True]
        )
        positions = raw.copy()
        pinned = {int(starts.get(identity, metadata["query_frame"]))}
        pinned.update(int(row["frame"]) for row in anchors.get(str(identity), []))
        for start, stop in zip(cuts[:-1], cuts[1:]):
            count = stop - start
            if count < 5 or not valid[start:stop].all():
                continue
            if corrected:
                # Manual labels and visible-run boundaries are fixed segment ends.
                pinned.update((int(frames[start]), int(frames[stop-1])))
                knots = [start, *(i for i in range(start+1, stop-1) if frames[i] in pinned), stop-1]
                segments = [(a, b+1) for a, b in zip(knots, knots[1:])]
            else:
                segments = [(start, stop)]
            for first, last in segments:
                length = last-first
                if length < 5:
                    continue
                width = min(window, length if length % 2 else length-1)
                positions[first:last] = savgol_filter(raw[first:last], width, 2, axis=0, mode='interp')
        for index, row in enumerate(values):
            if corrected:
                row.update(qa_unsmoothed_x=float(raw[index, 0]), qa_unsmoothed_y=float(raw[index, 1]))
                if row.get('raw_x') in ('', None): row['raw_x'] = float(raw[index, 0])
                if row.get('raw_y') in ('', None): row['raw_y'] = float(raw[index, 1])
            else:
                row.update(raw_x=float(raw[index, 0]), raw_y=float(raw[index, 1]))
            row['center_smoothed'] = 0
            if not valid[index] or frames[index] in pinned:
                continue
            xy = np.clip(positions[index], 0, size - 1)
            offset = xy-raw[index]
            if max_shift_px is not None:
                xy = raw[index]+offset*min(1., max_shift_px/max(np.linalg.norm(offset), 1e-12))
            delta = xy - observed[index]
            filtered = bool(np.linalg.norm(xy - raw[index]) >= 1e-9)
            row["center_smoothed"] = int(filtered)
            changed += int(filtered)
            if np.linalg.norm(delta) < 1e-9:
                continue
            for fields in (
                WARP_FIELDS,
                tuple(f"h{y}{x}" for y in range(3) for x in range(3)),
            ):
                if not all(row.get(key) not in ("", None) for key in fields):
                    continue
                matrix = np.asarray([float(row[key]) for key in fields]).reshape(3, 3)
                matrix[:2] += delta[:, None] * matrix[2]
                row.update(zip(fields, map(float, matrix.ravel())))
            row.update(x=float(xy[0]), y=float(xy[1]))
            for xkey, ykey in (
                ("circle_x", "circle_y"),
                ("bbox_x", "bbox_y"),
                ("point_prediction_x", "point_prediction_y"),
            ):
                if row.get(xkey) not in ("", None) and row.get(ykey) not in ("", None):
                    row[xkey], row[ykey] = (
                        float(row[xkey]) + delta[0],
                        float(row[ykey]) + delta[1],
                    )
    metadata["trajectory_smoothing"] = dict(
        method="savitzky_golay",
        polynomial_order=2,
        window_seconds=window/fps if window_frames is not None else seconds,
        nominal_window_frames=window,
        changed_centers=changed,
        raw_columns=list(FIELDS[:2]),
        input_columns=['qa_unsmoothed_x', 'qa_unsmoothed_y'] if corrected else list(FIELDS[:2]),
        maximum_shift_px=max_shift_px,
        fit_scores_refer_to="raw measurements",
        policy="visible contiguous source-frame runs only; no gap filling; query/manual anchors fixed; full H translated",
    )
    return changed


def smooth_csv(path, metadata, seconds):
    """Used on an unpublished exporter temporary, after lifetime cleanup."""
    with Path(path).open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields, rows = list(reader.fieldnames), list(reader)
    changed = smooth_rows(rows, metadata, seconds)
    fields += [key for key in FIELDS if key not in fields]
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    metadata["tracks_bytes"] = Path(path).stat().st_size
    return changed


def smooth_tracks(tracks, output, *, seconds=0.1, window_frames=None, max_shift_px=None):
    """Save a derivative of existing/corrected tracks, retaining source masks."""
    from .tapnextpp import contained_path, write_json
    from .track_pose import read_point_pose_tracks, write_point_pose_tracks
    from ..common.validation import require_no_output_references

    tracks, output = contained_path(tracks, "data"), contained_path(output, "data")
    if tracks == output or output.exists() or output.with_suffix(".json").exists():
        raise ValueError(
            "Smoothing output must be a new CSV; original tracks are preserved"
        )
    seconds = validate_window(seconds)
    if not seconds and window_frames is None:
        raise ValueError("Specify a positive smoothing window")
    data = read_point_pose_tracks(tracks)
    rows = [
        row for frame in data["frames"] for row in data["rows_by_frame"][frame].values()
    ]
    smooth_rows(rows, data["metadata"], seconds, window_frames=window_frames, max_shift_px=max_shift_px)
    from .qa_pose import QA_POSE_FIELDS
    from .track_json import export_tracks_json
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.qa-smooth-', dir=output.parent) as folder:
        csv_output = Path(folder)/'points.csv' if output.suffix.lower() == '.json' else output
        write_point_pose_tracks(csv_output, data, extra_fields=(*FIELDS, *QA_POSE_FIELDS))
        metadata = json.loads(csv_output.with_suffix('.json').read_text())
        metadata.update(tracker='smoothed-points', trajectory_smoothing=data['metadata']['trajectory_smoothing'])
        manual = data['metadata'].get('manual_edits') or data['metadata'].get('qa_anchor_provenance')
        if manual:
            # The smoothed file is a new immutable baseline when opened for editing.
            # Keep anchors as provenance without replaying unsmoothed edits over it.
            metadata['qa_anchor_provenance'] = {key: value for key, value in manual.items()
                                               if key in ('anchors', 'tail', 'join_frame',
                                                          'pose_gap_frames', 'interpolation_gap_frames')}
        require_no_output_references(metadata)
        write_json(csv_output.with_suffix('.json'), metadata)
        if output.suffix.lower() == '.json':
            export_tracks_json(csv_output, output)
    return dict(output=str(output), **metadata['trajectory_smoothing'])
