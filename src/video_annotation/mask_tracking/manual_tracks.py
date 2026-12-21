"""Sparse, reversible corrections of native SAM masks; no model is required.

Masks retain source-frame and object IDs. Signed-distance interpolation is an
explicit shape approximation between manual anchors, never optical flow.
"""
from collections import OrderedDict
from copy import deepcopy
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import cv2
import numpy as np

from ..common.box_geometry import blend_boxes

from video_annotation.common.validation import require_no_output_references
from video_annotation.common.saved_masks import SavedMasks, export_saved_tracks
from video_annotation.common.geometry import box_geometry
from video_annotation.rgb_tracking.tapnextpp import contained_path, write_json
from video_annotation.rgb_tracking.workflow import check_cancel, file_digest
from .render import load_frame_masks
from video_annotation.rgb_tracking.track_json import export_tracks_json


METHODS = ("distance", "frames")


def signed_distance(mask):
    """Positive inside, negative outside, including empty/full-frame masks."""
    mask = np.asarray(mask, bool)
    inside = cv2.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
    outside = cv2.distanceTransform(np.pad((~mask).astype(np.uint8), 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
    return inside-outside


class MaskTrackEdits:
    """Lazy native mask reader plus a small set of manual full-frame masks."""

    def __init__(self, path):
        path = contained_path(path, "data")
        self.opened = path.parent if path.is_file() else path
        opened_meta = json.loads((self.opened/"metadata.json").read_text())
        correction = opened_meta.get("manual_correction")
        self.folder = contained_path(self.opened/correction["base_export"], "data") if correction else self.opened
        self.metadata = json.loads((self.folder/"metadata.json").read_text())
        self.video = contained_path(self.folder/self.metadata["source"], "data")
        self.frames = np.asarray(self.metadata["frames"], np.int64)
        if (not len(self.frames) or self.frames[0] < 0 or
                not np.array_equal(self.frames, np.arange(self.frames[0], self.frames[-1]+1))):
            raise ValueError("Mask review needs a consecutive source-frame interval")
        self.width, self.height = map(int, self.metadata["image_size"])
        if min(self.width, self.height) < 1 or self.metadata["native_format"] not in ("sam2", "sam3"):
            raise ValueError("Unsupported native mask format or dimensions")
        self.object_ids = ([str(self.metadata["roi_id"])] if self.metadata["native_format"] == "sam2"
                           else [str(int(value)) for value in self.metadata["object_ids"]])
        if not self.object_ids or len(set(self.object_ids)) != len(self.object_ids):
            raise ValueError("Mask export must declare distinct object IDs")
        self.reader = SavedMasks(self.folder, format="sam2") if self.metadata["native_format"] == "sam2" else None
        self.anchors, self.box_anchors, self.hidden_intervals = {}, {}, []
        self.history, self._distances, self._original, self._smooth_distances = [], OrderedDict(), OrderedDict(), OrderedDict()
        self.smoothing_radius = correction.get("smoothing_radius", 0) if correction else 0
        self.method = correction.get("interpolation", "distance") if correction else "distance"
        if self.method not in METHODS:
            raise ValueError("Unknown saved mask interpolation method")
        self.last_saved = self.opened if correction else None
        if correction:
            if file_digest(self.folder/"metadata.json") != correction["base_metadata_sha256"]:
                raise ValueError("Original mask metadata changed since this correction was saved")
            for item in correction["anchors"]:
                if item.get("mask") is not None:
                    image = cv2.imread(str(contained_path(self.opened/item["mask"], "data")), cv2.IMREAD_UNCHANGED)
                    self.anchors[self._key(item["object_id"], item["frame"])] = self._checked(item["object_id"], item["frame"], image)
                elif item.get("geometry_type") == "box":
                    self.box_anchors[self._key(item["object_id"], item["frame"])] = self._box(item["bbox_xywh"])
            for item in correction.get("hidden_intervals", []):
                self._key(item["object_id"], item["start"])
                if not item["start"] < item["end"] <= self.frames[-1]+1:
                    raise ValueError("Invalid saved hidden interval")
                self.hidden_intervals.append(deepcopy(item))
        self._saved_signature = self._signature(self.method)

    def _key(self, identity, frame):
        if isinstance(frame, (bool, np.bool_)) or int(frame) != frame or str(identity) not in self.object_ids or not self.frames[0] <= int(frame) <= self.frames[-1]:
            raise ValueError("Correction object/frame must belong to the original export")
        return str(identity), int(frame)

    def _checked(self, identity, frame, mask):
        self._key(identity, frame)
        mask = np.asarray(mask)
        if mask.shape != (self.height, self.width) or mask.dtype.kind not in "bui" or not np.isin(mask, (0, 1, 255)).all():
            raise ValueError("Correction mask must be binary and match the displayed source frame")
        return mask.astype(bool)

    def _box(self, box):
        value = np.asarray(box, float)
        if (value.shape != (4,) or not np.isfinite(value).all() or min(value[:2]) < 0
                or min(value[2:]) <= 0 or value[0]+value[2] > self.width or value[1]+value[3] > self.height):
            raise ValueError("Box must be finite positive xywh inside the displayed frame")
        return value.tolist()

    def _clear_cache(self):
        self._distances.clear()
        self._smooth_distances.clear()

    def _remember(self, keys):
        self.history.append({"anchors": [(key, self.anchors.get(key), self.box_anchors.get(key)) for key in keys]})

    def set_anchor(self, identity, frame, mask):
        mask = self._checked(identity, frame, mask)
        key = self._key(identity, frame)
        if mask.any() and self._hidden(*key):
            raise ValueError("Visible mask conflicts with an explicit hidden interval")
        previous = self.anchors.get(key)
        if previous is not None and np.array_equal(previous, mask) and key not in self.box_anchors:
            return
        self._remember([key])
        self.box_anchors.pop(key, None)
        self.anchors[key] = mask.copy()
        self._clear_cache()

    def set_box_anchor(self, identity, frame, bbox_xywh):
        """Record visible box-only evidence; never manufacture rectangle pixels."""
        key, box = self._key(identity, frame), self._box(bbox_xywh)
        if self._hidden(*key):
            raise ValueError("Visible box conflicts with an explicit hidden interval")
        if self.box_anchors.get(key) == box and key not in self.anchors:
            return
        self._remember([key])
        self.anchors.pop(key, None)
        self.box_anchors[key] = box
        self._clear_cache()

    def set_hidden_interval(self, identity, start, end, *, reason="occluded"):
        """Mark a half-open [start,end) interval; no interpolation crosses it."""
        identity, start = self._key(identity, start)
        if (isinstance(end, (bool, np.bool_)) or int(end) != end
                or not start < int(end) <= self.frames[-1]+1 or not isinstance(reason, str) or not reason.strip()):
            raise ValueError("Hidden interval needs an in-range exclusive end and a reason")
        if any(obj == identity and start <= frame < end and (key in self.box_anchors or self.anchors[key].any())
               for key in set(self.anchors)|set(self.box_anchors) for obj, frame in [key]):
            raise ValueError("Hidden interval conflicts with a visible manual anchor")
        self.history.append({"hidden": deepcopy(self.hidden_intervals)})
        self.hidden_intervals.append({"object_id": identity, "start": start, "end": int(end), "reason": reason.strip()})
        self.hidden_intervals.sort(key=lambda item: (item["object_id"], item["start"], item["end"]))
        self._clear_cache()

    def delete_hidden_interval(self, identity, start, end):
        """Remove a saved or new interval as one undoable correction."""
        identity, start = self._key(identity, start)
        remaining = [item for item in self.hidden_intervals if not
                     (item["object_id"] == identity and item["start"] == start and item["end"] == end)]
        if len(remaining) != len(self.hidden_intervals):
            self.history.append({"hidden": deepcopy(self.hidden_intervals)})
            self.hidden_intervals = remaining
            self._clear_cache()

    def _hidden(self, identity, frame):
        return any(item["object_id"] == str(identity) and item["start"] <= frame < item["end"] for item in self.hidden_intervals)

    def delete_anchor(self, identity, frame):
        self.delete_anchors(identity, [frame])

    def delete_anchors(self, identity, frames):
        keys = [(str(identity), int(frame)) for frame in dict.fromkeys(frames)]
        keys = [key for key in keys if key in self.anchors or key in self.box_anchors]
        if keys:
            self._remember(keys)
            for key in keys:
                self.anchors.pop(key, None)
                self.box_anchors.pop(key, None)
            self._clear_cache()

    def undo(self):
        if self.history:
            changes = self.history.pop()
            if "hidden" in changes:
                self.hidden_intervals = changes["hidden"]
            for key, mask, box in changes.get("anchors", []):
                self.anchors.pop(key, None)
                self.box_anchors.pop(key, None)
                if mask is not None:
                    self.anchors[key] = mask
                if box is not None:
                    self.box_anchors[key] = box
            self._clear_cache()

    def _distance(self, key):
        if key not in self._distances:
            self._distances[key] = signed_distance(self.anchors[key])
            if len(self._distances) > max(4, 2*len(self.object_ids)):
                self._distances.popitem(last=False)
        self._distances.move_to_end(key)
        return self._distances[key]

    def _original_masks(self, frame):
        if frame not in self._original:
            self._original[frame] = load_frame_masks(self.folder, self.metadata, frame, self.reader)
            if len(self._original) > 5:
                self._original.popitem(last=False)
        self._original.move_to_end(frame)
        return self._original[frame]

    def _anchor_box(self, key):
        if key in self.box_anchors:
            return self.box_anchors[key]
        mask = self.anchors[key]
        return list(map(float, cv2.boundingRect(mask.astype(np.uint8)))) if mask.any() else None

    def _correction(self, identity, frame, method):
        key = self._key(identity, frame)
        if method not in METHODS:
            raise ValueError("Interpolation must be distance or frames")
        if self._hidden(*key):
            return "occluded", None, "hidden_interval"
        if key in self.box_anchors:
            return "box", self.box_anchors[key], "manual_box"
        if key in self.anchors:
            mask = self.anchors[key]
            return ("mask", mask, "manual_mask") if mask.any() else ("occluded", None, "hidden_boundary")
        indices = sorted(index for obj, index in set(self.anchors)|set(self.box_anchors) if obj == key[0])
        right = int(np.searchsorted(indices, frame))
        # An empty anchor is a visibility boundary, not a shape that fades into
        # the next mask. Hidden state lasts until the next visible manual label.
        if right and (key[0], indices[right-1]) in self.anchors and not self.anchors[(key[0], indices[right-1])].any():
            return "occluded", None, "hidden_boundary"
        if method == "frames" or right == 0 or right == len(indices):
            return None
        a, b = indices[right-1:right+1]
        left, right_key = (key[0], a), (key[0], b)
        if (self._anchor_box(left) is None or self._anchor_box(right_key) is None
                or any(item["object_id"] == key[0] and item["start"] < b and item["end"] > a for item in self.hidden_intervals)):
            return None
        alpha = (int(frame)-a)/(b-a)
        if left in self.box_anchors or right_key in self.box_anchors:
            box = (np.asarray(self._anchor_box(left))*(1-alpha)+np.asarray(self._anchor_box(right_key))*alpha).tolist()
            return "box", box, "box_interpolation"
        mask = (self._distance(left)*(1-alpha)+self._distance(right_key)*alpha) >= 0
        return ("mask", mask, "mask_interpolation") if mask.any() else ("occluded", None, "mask_interpolation")

    def corrected_mask(self, identity, frame, *, method=None):
        """Mask pixels only; typed box evidence is available through sample()."""
        result = self._correction(identity, frame, method or self.method)
        if result is None or result[0] == "box":
            return None
        return result[1].copy() if result[0] == "mask" else np.zeros((self.height, self.width), bool)

    def _sample(self, identity, frame, method):
        result = self._correction(identity, frame, method)
        if result is None:
            mask = self._original_masks(frame).get(str(identity))
            result = ("mask", mask, "original_mask") if mask is not None and mask.any() else ("occluded", None, "original_mask")
        kind, value, provenance = result
        mask = value if kind == "mask" else None
        box = (list(map(float, cv2.boundingRect(mask.astype(np.uint8)))) if mask is not None else value if kind == "box" else None)
        return dict(geometry_type=kind, visible=kind != "occluded", mask=mask, bbox_xywh=box, provenance=provenance)

    def sample(self, identity, frame, *, method=None, smoothing_radius=None):
        """Typed source sample: mask pixels, box-only evidence, or hidden state."""
        identity, frame = self._key(identity, frame)
        method = method or self.method
        radius = self.smoothing_radius if smoothing_radius is None else smoothing_radius
        if isinstance(radius, bool) or not isinstance(radius, int) or radius not in (0, 1, 2):
            raise ValueError("Mask smoothing radius must be 0, 1 or 2 source frames")
        result = self._sample(identity, frame, method)
        if radius and result["geometry_type"] == "mask" and (identity, frame) not in self.anchors and (identity, frame) not in self.box_anchors:
            indices = range(frame-radius, frame+radius+1)
            if indices.start >= self.frames[0] and indices.stop-1 <= self.frames[-1]:
                neighbors = [self._sample(identity, index, method) for index in indices]
                # Do not filter across hidden or mask/box representation boundaries.
                if all(value["geometry_type"] == "mask" for value in neighbors):
                    distances = []
                    for index, value in zip(indices, neighbors):
                        key = identity, index, method
                        if key not in self._smooth_distances:
                            self._smooth_distances[key] = signed_distance(value["mask"])
                            if len(self._smooth_distances) > max(10, 5*len(self.object_ids)):
                                self._smooth_distances.popitem(last=False)
                        self._smooth_distances.move_to_end(key)
                        distances.append(self._smooth_distances[key])
                    center = distances[radius]
                    candidate = (.75*center + .25*sum(distances)/len(distances)) >= 0
                    mask = result["mask"]
                    union, area = np.count_nonzero(mask|candidate), np.count_nonzero(mask)
                    if (union and np.count_nonzero(mask&candidate)/union >= .9
                            and .9*area <= np.count_nonzero(candidate) <= 1.1*area and not np.array_equal(mask, candidate)):
                        result.update(mask=candidate, bbox_xywh=list(map(float, cv2.boundingRect(candidate.astype(np.uint8)))),
                                      provenance="signed_distance_smoothed")
        if radius and result["geometry_type"] == "box" and (identity, frame) not in self.anchors and (identity, frame) not in self.box_anchors:
            indices = range(frame-radius, frame+radius+1)
            if indices.start >= self.frames[0] and indices.stop-1 <= self.frames[-1]:
                neighbors = [self._sample(identity, index, method) for index in indices]
                if all(value["geometry_type"] == "box" for value in neighbors):
                    box = np.asarray(result["bbox_xywh"], float)
                    mean = np.mean([value["bbox_xywh"] for value in neighbors], axis=0)
                    candidate = blend_boxes(box, mean, [self.width, self.height])
                    if not np.array_equal(candidate, box):
                        result.update(bbox_xywh=self._box(candidate), provenance="bbox_smoothed")
        if result["mask"] is not None:
            result["mask"] = result["mask"].copy()
        return result

    def masks(self, frame, *, method=None, smoothing_radius=None):
        samples = {identity: self.sample(identity, frame, method=method, smoothing_radius=smoothing_radius) for identity in self.object_ids}
        return {identity: value["mask"] if value["mask"] is not None else np.zeros((self.height, self.width), bool)
                for identity, value in samples.items()}

    def _signature(self, method, smoothing_radius=None):
        radius = self.smoothing_radius if smoothing_radius is None else smoothing_radius
        digest = hashlib.sha256(json.dumps([method, radius, sorted(self.box_anchors.items()), self.hidden_intervals], sort_keys=True).encode())
        for key, mask in sorted(self.anchors.items()):
            digest.update(repr(key).encode())
            digest.update(np.packbits(mask).tobytes())
        return digest.hexdigest()

    @property
    def dirty(self):
        return self._signature(self.method) != self._saved_signature

    @property
    def default_output(self):
        return self.last_saved or self.folder.with_name("corrected")

    def save(self, output=None, *, method=None, smoothing_radius=None, progress=None, cancel=None):
        """Stream a separate renderer-compatible native export and geometry."""
        method = method or self.method
        if method not in METHODS:
            raise ValueError("Interpolation must be distance or frames")
        radius = self.smoothing_radius if smoothing_radius is None else smoothing_radius
        if isinstance(radius, bool) or not isinstance(radius, int) or radius not in (0, 1, 2):
            raise ValueError("Mask smoothing radius must be 0, 1 or 2 source frames")
        if not self.anchors and not self.box_anchors and not self.hidden_intervals:
            raise ValueError("Add a manual mask, box or visibility boundary before saving")
        output = contained_path(output or self.default_output, "data")
        if output == self.folder or output in self.folder.parents or output.is_relative_to(self.folder):
            raise ValueError("Corrected export must be separate from the original mask directory")
        if output.exists():
            existing = json.loads((output/"metadata.json").read_text()) if (output/"metadata.json").is_file() else {}
            base = existing.get("manual_correction", {}).get("base_export")
            if base is None or (output/base).resolve() != self.folder:
                raise ValueError("Destination is not an existing correction of these masks; choose another folder")
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".mask-correction-", dir=output.parent) as temporary:
            stage = Path(temporary)/"export"
            stage.mkdir()
            anchors = []
            for (identity, frame), mask in sorted(self.anchors.items()):
                relative = Path("anchors")/f"object_{identity}"/f"{frame:06d}.png"
                (stage/relative).parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(stage/relative), mask.astype(np.uint8)*255):
                    raise OSError("Could not save manual mask anchor")
                # Explicit type preserves empty boundary meaning on reload.
                anchors.append({"object_id": identity, "frame": frame, "mask": relative.as_posix(),
                                "geometry_type": "mask" if mask.any() else "occluded"})
            for (identity, frame), box in sorted(self.box_anchors.items()):
                anchors.append(dict(object_id=identity, frame=frame, mask=None, geometry_type="box", bbox_xywh=box))
            public_ids = ({identity: int(identity) for identity in self.object_ids} if all(identity.isdecimal() for identity in self.object_ids)
                          else {identity: int(self.metadata.get("object_ids", [1])[0]) for identity in self.object_ids})
            # SAM2 has one stable string ROI identity; public integer ID retains
            # its existing native object ID, with an explicit documented alias.
            rows_path = stage/".qa-samples.csv"
            fields = ["frame", "point_id", "x", "y", "visible", "geometry_type", "bbox_x", "bbox_y", "bbox_w", "bbox_h", "mask", "native_object_id"]
            with rows_path.open("w", newline="") as rows_stream:
                writer = csv.DictWriter(rows_stream, fields)
                writer.writeheader()
                box_rows = {}
                for count, frame in enumerate(map(int, self.frames), 1):
                    check_cancel(cancel)
                    samples = {identity: self.sample(identity, frame, method=method, smoothing_radius=radius) for identity in self.object_ids}
                    changed = {identity for identity, value in samples.items() if value["provenance"] != "original_mask"}
                    for identity, value in samples.items():
                        box = value["bbox_xywh"]
                        native_id = public_ids[identity] if self.metadata["native_format"] == "sam2" else int(identity)
                        mask_ref = dict(path=str(output/f"{frame:06d}.npz"), format=self.metadata["native_format"], object_id=native_id)
                        if self.metadata["native_format"] == "sam2":
                            mask_ref["roi_id"] = identity
                        writer.writerow(dict(frame=frame, point_id=public_ids[identity],
                            x=box[0]+box[2]/2 if box else 0., y=box[1]+box[3]/2 if box else 0., visible=int(value["visible"]),
                            geometry_type=value["geometry_type"], **dict(zip(("bbox_x", "bbox_y", "bbox_w", "bbox_h"), box or [None]*4)),
                            mask=json.dumps(mask_ref) if value["geometry_type"] == "mask" else None, native_object_id=identity))
                        if value["geometry_type"] == "box":
                            box_rows[(identity, frame)] = box
                    if not changed:
                        native = self.reader.files[frame] if self.reader is not None else self.folder/f"{frame:06d}.npz"
                        shutil.copy2(native, stage/native.name)
                    else:
                        masks = {identity: value["mask"] if value["mask"] is not None else np.zeros((self.height, self.width), bool)
                                 for identity, value in samples.items()}
                        if self.metadata["native_format"] == "sam2":
                            np.savez_compressed(stage/f"{frame:06d}.npz", frame_index=frame,
                                roi_id=self.metadata["roi_id"], mask=masks[self.object_ids[0]])
                        else:
                            with np.load(self.folder/f"{frame:06d}.npz", allow_pickle=False) as original:
                                archive = {key: original[key].copy() for key in original.files}
                            ids = list(map(int, archive["out_obj_ids"]))
                            archive["out_binary_masks"] = np.stack([masks[str(identity)] for identity in ids])
                            probabilities = archive.get("out_probs", np.full(len(ids), np.nan, np.float32)).astype(np.float32)
                            for identity in changed:
                                if int(identity) in ids:
                                    probabilities[ids.index(int(identity))] = np.nan
                            archive["out_probs"] = probabilities
                            np.savez_compressed(stage/f"{frame:06d}.npz", **archive)
                    if progress and (count % 30 == 0 or count == len(self.frames)):
                        progress(f"Saving corrected masks: {count}/{len(self.frames)}")
            metadata = deepcopy(self.metadata)
            for field in ("source", "reference"):
                if metadata.get(field):
                    metadata[field] = os.path.relpath(self.folder/metadata[field], output)
            for item in metadata.get("object_references", {}).values():
                if item.get("reference"):
                    item["reference"] = os.path.relpath(self.folder/item["reference"], output)
            for temporal in metadata.get("temporal_sessions", []):
                for handoff in temporal.get("handoffs", []):
                    asset = handoff.get("mask_asset", {})
                    if asset.get("path"):
                        asset["path"] = os.path.relpath(self.folder/asset["path"], output)
            metadata.update(manual_correction={"base_export": os.path.relpath(self.folder, output),
                "base_metadata_sha256": file_digest(self.folder/"metadata.json"), "anchors": anchors,
                "hidden_intervals": deepcopy(self.hidden_intervals), "smoothing_radius": radius,
                "smoothing": "short signed-distance blend (0.25); manual masks/boundaries pinned; IoU>=0.9 and area ratio 0.9..1.1",
                "box_smoothing": "0.25 neighbor-mean bbox blend; manual anchors/type/visibility boundaries pinned; component change <= min(2 pixels, 10% corresponding width/height); clipped to source bounds; mask=null",
                "public_id_mapping": {str(value): key for key, value in public_ids.items()},
                "native_box_policy": "box-only samples have mask=null in tracks.json; native arrays carry empty compatibility placeholders, never rectangle masks",
                "interpolation": method, "outside_span": "original masks", "confidence": "manual/interpolated masks have no model score",
                "warning": "Signed-distance interpolation approximates shape; use nearby anchors for motion/topology changes."},
                input_signature=hashlib.sha256((self.metadata["input_signature"]+self._signature(method, radius)).encode()).hexdigest(), public_tracks="tracks.json")
            metadata.pop("cleanup", None)  # Already-cleaned original masks; edited pixels must remain exact.
            metadata["manual_correction"]["postprocessing"] = "Edited masks are stored exactly; source cleanup is not reapplied."
            require_no_output_references(metadata)
            write_json(stage/"metadata.json", metadata)
            # Metadata paths are final-directory-relative; pass the actual source explicitly.
            export_saved_tracks(stage, format=metadata["native_format"], video=self.video)
            for path in (stage/"geometry").glob("*.json"):
                geometry = json.loads(path.read_text())
                identity = str(geometry["object_id"])
                table = path.with_suffix(".csv")
                with table.open(newline="") as stream:
                    reader = csv.DictReader(stream)
                    columns, rows = reader.fieldnames, list(reader)
                for row in rows:
                    box = box_rows.get((identity, int(row["frame"])))
                    if box is not None:
                        row.update(box_geometry(box))
                with table.open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, columns)
                    writer.writeheader()
                    writer.writerows(rows)
                geometry["csv_sha256"] = file_digest(table)
                geometry["counts"] = {"valid": sum(int(row["valid"]) for row in rows), "invalid": sum(not int(row["valid"]) for row in rows)}
                geometry["source_video"] = os.path.relpath(self.video, output/"geometry")
                geometry["native_export"] = ".."
                write_json(path, geometry)
            ids = [public_ids[identity] for identity in self.object_ids]
            starts = [int(self.metadata.get("object_references", {}).get(identity, {}).get("frame", self.metadata.get("reference_frame", self.frames[0]))) for identity in self.object_ids]
            reference_points = []
            for identity, reference_frame in zip(self.object_ids, starts):
                original = self._original_masks(reference_frame).get(identity)
                box = cv2.boundingRect(original.astype(np.uint8)) if original is not None and original.any() else None
                reference_points.append([box[0]+box[2]/2, box[1]+box[3]/2] if box else [0., 0.])
            write_json(rows_path.with_suffix(".json"), dict(source_video=os.path.relpath(self.video, stage),
                source_metadata=os.path.relpath(output/"metadata.json", stage),
                tracker=self.metadata.get("backend", self.metadata["native_format"]), point_ids=ids,
                query_frames=starts, query_frame=min(starts), query_points_xy=reference_points,
                query_patches=[{} for _ in ids], point_labels=[dict(category="object_center", properties=[]) for _ in ids],
                native_object_id_mapping={str(value): key for key, value in public_ids.items()},
                reference_geometry_policy="original native reference-mask bbox center; unavailable references use invalid zero placeholder",
                manual_mask_correction=dict(source_metadata_field="source_metadata", geometry_type="mask/box/occluded", smoothing_radius=radius)))
            export_tracks_json(rows_path, stage/"tracks.json", destination=output/"tracks.json", mask_sources=[])
            rows_path.unlink()
            rows_path.with_suffix(".json").unlink()
            artifacts = {p.relative_to(stage).as_posix(): file_digest(p) for p in stage.rglob("*") if p.is_file()}
            write_json(stage/"manifest.json", {"input_signature": metadata["input_signature"], "artifacts": artifacts})
            check_cancel(cancel)
            # Preserve an existing corrected export until the replacement is complete.
            backup = Path(temporary)/"previous"
            if output.exists():
                output.rename(backup)
            try:
                stage.rename(output)
            except BaseException:
                if backup.exists():
                    backup.rename(output)
                raise
        self.method, self.smoothing_radius, self.last_saved = method, radius, output
        self._saved_signature = self._signature(method)
        return output

    def save_versions(self, output, *, smoothing_radius=1, progress=None, cancel=None):
        """Keep separate interpolated and conservatively smoothed derivatives."""
        output = contained_path(output, "data")
        interpolated = self.save(output/"interpolated", smoothing_radius=0, progress=progress, cancel=cancel)
        smoothed = self.save(output/"smoothed", smoothing_radius=smoothing_radius, progress=progress, cancel=cancel)
        return {"interpolated": interpolated, "smoothed": smoothed}
