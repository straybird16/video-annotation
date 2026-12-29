"""Online BootsTAPIR physical points using DeepMind's causal PyTorch implementation.

The pinned DeepMind tapnet checkout supplies the PyTorch implementation. Its
TAPNextPP directory is shared, but neither the network nor weights are TAPNext++.
"""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np

from ..common.gpu_lifecycle import model_lease, release_model
from ..paths import models_root

REVISION = "730cda1c730877cfedbe01bf87fb1cadb78a565d"
DIGEST = "87c1e752cf5ce56e3e2f7da460aeb4d40fc826d04ef2939bade86a5c7495377f"
CHECKPOINT = "causal_bootstapir_checkpoint.pt"
CHECKPOINT_BYTES = 218887028
LABEL = "Online BootsTAPIR"


def physical_reference(reference):
    """Keep the original IDs, labels and starts even when other features coexist."""
    from .point_categories import category_indices, subset_reference
    indices = category_indices(reference, "physical")
    if not indices:
        raise ValueError("Online BootsTAPIR needs a 3D point reference. Boxes and planar patches are unsupported.")
    return subset_reference(reference, indices)


def checkpoint_path():
    return models_root() / "checkpoints" / "bootstapir" / CHECKPOINT


def verified_snapshot(path):
    """Verify an independent read and the exact in-memory buffer used by torch."""
    if path.stat().st_size != CHECKPOINT_BYTES or sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Online BootsTAPIR checkpoint failed its size or SHA-256 check. No weights loaded.")
    snapshot = BytesIO(path.read_bytes())
    if sha256(snapshot.getbuffer()).hexdigest() != DIGEST:
        raise ValueError("Online BootsTAPIR checkpoint changed while reading. No weights loaded.")
    return snapshot


def _upstream():
    root = models_root()
    repo = root / "TAPNextPP"
    if not (repo / "tapnet/torch/tapir_model.py").is_file():
        raise ValueError("Missing Online BootsTAPIR source. See docs/OPTIONAL_MODELS.md, Online BootsTAPIR.")
    git = ["git", "-C", str(repo)]
    try:
        head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
        changes = subprocess.check_output(
            [*git, "status", "--porcelain", "--untracked-files=all", "--", "tapnet/torch"])
    except (OSError, subprocess.CalledProcessError) as error:
        raise ValueError("Cannot verify the TAPNet checkout. Install Git and check the model folder.") from error
    if head != REVISION or changes:
        raise ValueError(f"Online BootsTAPIR requires unmodified tapnet/torch at {REVISION}")
    sys.path.insert(0, str(repo))
    try:
        from tapnet.torch import tapir_model, utils
    except ImportError as error:
        raise ValueError(f"Online BootsTAPIR requires PyTorch, einshape and dm-tree. {error}") from error
    finally:
        sys.path.remove(str(repo))
    if Path(tapir_model.__file__).resolve() != (repo / "tapnet/torch/tapir_model.py").resolve():
        raise ValueError("A different tapnet checkout is loaded. Restart with the configured models root.")
    return tapir_model, utils


def _size(width, height):
    scale = min(1., 1920 / width, 1080 / height)
    return tuple(max(8, 8 * round(scale * v / 8)) for v in (width, height))


class Tracker:
    name = "bootstapir"
    precision = "float32"
    smoothing_seconds = 0.

    def __init__(self, device="cuda"):
        import torch
        self.torch = torch
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA unavailable for Online BootsTAPIR. Choose cpu in tracker settings.")
        self.model = None
        self.reset()
        with model_lease(self):
            self._ensure_loaded()

    def _ensure_loaded(self):
        if self.model is not None:
            return
        upstream, self.utils = _upstream()
        with verified_snapshot(checkpoint_path()) as stream:
            state = self.torch.load(stream, weights_only=True, map_location="cpu")
        model = upstream.TAPIR(pyramid_level=1, use_casual_conv=True, feature_extractor_chunk_size=0)
        model.load_state_dict(state)
        self.model = model.to(self.device).eval()

    def reset(self):
        self.query = self.state = self.resolution = None

    def _release_gpu_model(self):
        self.reset()
        self.model = None

    def close(self):
        release_model(self)

    def synchronize(self):
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)

    def provenance(self):
        return dict(name=LABEL, checkpoint_file=CHECKPOINT, checkpoint_sha256=DIGEST,
                    repository="https://github.com/google-deepmind/tapnet", revision=REVISION,
                    adapter_sha256=sha256(Path(__file__).read_bytes()).hexdigest())

    def environment(self):
        return dict(torch=self.torch.__version__, device=str(self.device), precision=self.precision,
                    model_size_wh=self.resolution)

    def infer(self, frames_bgr, points_xy=None):
        with model_lease(self), self.torch.inference_mode():
            self._ensure_loaded()
            return self._infer(frames_bgr, points_xy)

    def _infer(self, frames, points):
        started = perf_counter()
        torch = self.torch
        height, width = frames[0].shape[:2]
        size = (width, height)
        if points is not None:
            self.resolution = _size(*size)
        scale = np.asarray(self.resolution, np.float32) / np.asarray(size, np.float32)
        batch = np.stack([cv2.cvtColor(f if size == self.resolution else
                          cv2.resize(f, self.resolution, interpolation=cv2.INTER_AREA),
                          cv2.COLOR_BGR2RGB) for f in frames])
        video = torch.from_numpy(batch).to(self.device, torch.float32).div_(127.5).sub_(1)[None]
        self.synchronize()
        prepared = perf_counter()
        grids = self.model.get_feature_grids(video, is_training=False)
        if points is not None:
            tyx = np.zeros((1, len(points), 3), np.float32)
            tyx[0, :, 1:] = ((np.asarray(points, np.float32) + .5) * scale)[:, ::-1]
            seed = grids._replace(lowres=tuple(g[:, :1] for g in grids.lowres),
                                  hires=tuple(g[:, :1] for g in grids.hires))
            self.query = self.model.get_query_features(
                video[:, :1], False, torch.from_numpy(tyx).to(self.device), seed)
            state = self.model.construct_initial_causal_state(len(points), len(grids.resolutions) - 1)
            self.state = [{k: v.to(self.device) for k, v in block.items()} for block in state]

        # At this revision map_coordinates_2d divides both axes by height.
        sample = self.utils.map_coordinates_2d

        def rectangular(features, yx):
            h, w = features.shape[2:4]
            return sample(features, yx if h == w else yx * yx.new_tensor([1., h / w]))

        with patch.object(self.utils, "map_coordinates_2d", rectangular):
            result = self.model.estimate_trajectories(
                self.resolution[::-1], False, grids, self.query, query_points_in_video=None,
                query_chunk_size=64, causal_context=self.state, get_causal_context=True)
        self.state = result.pop("causal_context")

        def levels(key):
            step = self.model.num_pips_iter
            return torch.stack(result[key][step::step]).mean(0)[0].transpose(0, 1)

        score = torch.sigmoid(-levels("occlusion")) * torch.sigmoid(-levels("expected_dist"))
        logits = torch.logit(score, eps=1e-7)
        xy = levels("tracks")
        self.synchronize()
        inferred = perf_counter()
        native_xy = xy.cpu().numpy() / scale - .5
        logits = logits.cpu().numpy()
        return native_xy, logits, dict(preprocessing_seconds=prepared-started,
                                       inference_seconds=inferred-prepared,
                                       transfer_seconds=perf_counter()-inferred)
