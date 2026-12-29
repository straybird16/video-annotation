"""Lazy point-tracker selection; classical CPU tracking never imports Torch."""
BACKENDS = ("klt", "klt-affine", "klt-template", "tapnextpp", "ostrack", "bootstapir")
NEURAL_POINTS = ("tapnextpp", "bootstapir")
DEFAULT_BACKEND = "klt-template"


def close_tracker(tracker):
    """Release optional model weights, retaining compatibility with CPU adapters."""
    if tracker is not None:
        close = getattr(tracker, 'close', None)
        if close is not None:
            close()
        else:
            tracker.reset()


def validate_backend_options(name, options=None):
    if name not in BACKENDS:
        raise ValueError(f"unknown point tracker {name!r}; choose one of {', '.join(BACKENDS)}")
    if options is None:
        options = {}
    if not isinstance(options, dict):
        raise ValueError("tracker options must be a JSON object")
    if name == "bootstapir":
        if set(options) - {"device"} or options.get("device", "cuda") not in ("cpu", "cuda"):
            raise ValueError("Online BootsTAPIR accepts only device=cuda or cpu")
        return {"device": options.get("device", "cuda")}
    if name == "ostrack":
        from .ostrack import options_for
        return options_for(options)
    if name == "tapnextpp":
        if options:
            raise ValueError("TAPNext++ uses --resolution, --device, --precision and other TAP flags; --tracker-options configures KLT")
        return {}
    from .klt import validate_options
    try:
        return validate_options(name, options)
    except TypeError as error:
        raise ValueError(f"invalid {name} settings: {error}") from error


def make_tracker(name, options=None, **tap_options):
    options = validate_backend_options(name, options)
    if name == "bootstapir":
        from .bootstapir import Tracker
        return Tracker(**options)
    if name == "tapnextpp":
        from .tapnextpp import Tracker
        return Tracker(**tap_options)
    if name == "ostrack":
        raise ValueError("OSTrack uses the box workflow and its named conda environment, not the point tracker factory")
    if tap_options:
        raise ValueError("TAPNext++ runtime options cannot configure a KLT tracker")
    from .klt import KLTTracker
    return KLTTracker(algorithm=name, **options)
