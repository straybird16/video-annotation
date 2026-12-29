"""Desktop point annotation. Tk stays on its main thread; inference is optional."""
from copy import deepcopy
import math
import queue
import threading

from .annotations import DisplayTransform, PointController, reference_path
from .workflow import Cancelled
from .overlay_settings import parse_render_settings


REFERENCE_TYPES = {
    'planar': 'Planar patch', 'physical': '3D point',
    'object_center': 'Object box', 'unassigned': 'Unassigned',
}
REFERENCE_HINTS = {
    'planar': 'Click a textured patch. Select it to edit its radius or mask.',
    'physical': 'Click a fixed landmark on a 3D surface.',
    'object_center': 'Drag a box around one object. Esc cancels the box.',
    'unassigned': 'Select old references and set their type in Properties.',
}


def mask_preview(image_bgr, points, patches, color=None, alpha=.3):
    """Tint custom support pixels while preserving the source frame."""
    import numpy as np
    from .regions import clip_to_circle
    if not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("Mask opacity must be between 0 and 1")
    image = image_bgr.copy()
    colors = ((220, 190, 60), (90, 210, 160), (190, 110, 240))
    if color is not None:
        if not isinstance(color, str) or len(color) != 7 or not color.startswith("#"):
            raise ValueError("Mask color must be #RRGGBB")
        try:
            colors = (tuple(int(color[index:index+2], 16) for index in (5, 3, 1)),)
        except ValueError as error:
            raise ValueError("Mask color must be #RRGGBB") from error
    for index, (point, patch) in enumerate(zip(points, patches)):
        mask = patch.get("mask")
        if mask is None:
            continue
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != image.shape[:2]:
            raise ValueError("Point mask dimensions differ from the displayed frame")
        mask = clip_to_circle(mask, point, patch["radius"])
        image[mask] = (image[mask] * (1-alpha) + np.asarray(colors[index % len(colors)]) * alpha).astype(np.uint8)
    return image


def settings_fields(processor, *, overlay_fps=120, max_width=1280):
    """Return typed, applicable settings without loading a native tracker."""
    backend = processor.backend
    choices = {"motion_model": ("similarity", "affine", "homography", "adaptive"),
               "adaptive_max_model": ("affine", "homography"),
               "template_mode": ("correlation", "legacy_ecc"),
               "tracking_policy": ("combined", "accuracy", "fast"),
               "resolution": (256, 512), "precision": ("auto", "none", "float16", "bfloat16")}
    if backend == 'bootstapir':
        defaults = {"device": "cuda"}
        current = processor.backend_options
        choices["device"] = ("cuda", "cpu")
    elif backend == 'ostrack':
        from .ostrack import options_for
        defaults = options_for()
        current = processor.backend_options
    elif backend == "tapnextpp":
        from inspect import signature
        from .tapnextpp import Tracker
        defaults = {name: parameter.default for name, parameter in signature(Tracker.__init__).parameters.items()
                    if name != "self"}
        current = getattr(processor, "options", {})
    else:
        from dataclasses import asdict
        from .klt import KLTConfig, available_options
        defaults = asdict(KLTConfig())
        current = processor.backend_options
        defaults = {name: defaults[name] for name in available_options(backend, current.get("template_mode", "correlation"))}
    result = {}
    for name, default in defaults.items():
        value = current.get(name, default)
        kind = bool if isinstance(default, bool) else int if isinstance(default, int) else float if isinstance(default, float) else str
        result[name] = {"type": kind, "value": value, "choices": choices.get(name),
                        "optional": default is None, "target": "tap" if backend == "tapnextpp" else "algorithm"}
    for name, kind, value, optional, target in (
            ("batch_size", int, getattr(processor, "_requested_batch_size", None), True, "runtime"),
            ("max_frames", int, getattr(processor, "max_frames", None), True, "runtime"),
            ("reacquire_seconds", float, getattr(processor, "reacquire_seconds", .5), False, "runtime"),
            ("overlay_fps", float, overlay_fps, True, "gui"),
            ("max_width", int, max_width, False, "gui")):
        result[name] = {"type": kind, "value": value, "choices": None, "optional": optional, "target": target}
    # Keep the shared lifetime control visible before the long algorithm list.
    return {"reacquire_seconds": result["reacquire_seconds"], **result}


def parse_settings(fields, values):
    """Convert dialog strings; the Processor remains the validation authority."""
    parsed = {}
    for name, spec in fields.items():
        value = values[name]
        if spec["optional"] and str(value).strip() == "":
            parsed[name] = None
            continue
        try:
            if spec["type"] is bool:
                if not isinstance(value, bool):
                    raise ValueError("use the checkbox")
                parsed[name] = value
            else:
                parsed[name] = spec["type"](value)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{name}: expected {spec['type'].__name__}") from error
        if spec["choices"] and parsed[name] not in spec["choices"]:
            raise ValueError(f"{name}: choose one of {spec['choices']}")
    return parsed


class PointLabeler:
    def __init__(self, controller: PointController, processor=None, *, track=False,
                 overlay=False, overlay_fps=120, max_width=1280, root=None,
                 mask_color="#45b8e8", mask_alpha=.3, mask_visible=True, render_options=None,
                 category_tracking=None):
        try:
            import tkinter as tk
            from tkinter import ttk, messagebox, filedialog, colorchooser
        except ImportError as error:
            raise RuntimeError(
                "Point labeling needs Tk for this Python interpreter. Install matching "
                "python3-tk (Debian/Ubuntu), or run the GUI with "
                "conda run -n video-annotation video-annotate annotate "
                "with the same --source-dir arguments. "
                "The headless process command does not need Tk."
            ) from error
        from PIL import Image, ImageTk
        self.tk, self.ttk, self.messages = tk, ttk, messagebox
        self.files = filedialog
        self.colors = colorchooser
        self.Image, self.ImageTk = Image, ImageTk
        self.controller, self.processor = controller, processor
        self._category_processor = None
        self.overlay_fps, self.max_width = overlay_fps, max_width
        from .render_options import normalize_render_options
        self.render_options = normalize_render_options(render_options)
        self.root = root or tk.Tk()
        self.root.title("Video Annotation")
        self.root.geometry(f"{min(1500, self.root.winfo_screenwidth()-48)}x{min(980, self.root.winfo_screenheight()-80)}")
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        from .ui import configure_style, ScrollableFrame, CollapsibleFrame
        self.point_style = configure_style(self.root)
        from .patch_editor import PatchSession
        self.patch_session = PatchSession()
        self.root.bind("<Destroy>", self._window_destroyed, add="+")
        self.track_var, self.overlay_var = tk.BooleanVar(value=track or overlay), tk.BooleanVar(value=overlay)
        self.frame_var, self.status = tk.StringVar(), tk.StringVar()
        self.events, self.cancel = queue.Queue(), threading.Event()
        self.worker = None
        self.closing = False
        self.backend_options = {}
        current_backend = getattr(processor, "backend", "tapnextpp")
        if processor is not None:
            self.backend_options[current_backend] = deepcopy(getattr(processor, "backend_options", {}))
        self.tracker_var = tk.StringVar(value=current_backend)
        self.motion_var = tk.StringVar()
        self.keyframe_var = tk.StringVar()
        self.motion_status = tk.StringVar()
        self.patch_radius_var, self.patch_status = tk.StringVar(), tk.StringVar()
        self.reference_type_var = tk.StringVar(value='planar')
        self._reference_indices = []
        self._box_start = None
        self.label_category_var = tk.StringVar()
        self.label_properties_var = tk.StringVar()
        self.label_tracker_var = tk.StringVar(value='auto')
        self.category_route_var = tk.BooleanVar()
        self.category_select_vars = {name: tk.BooleanVar(value=True) for name in ('planar', 'physical', 'object_center')}
        self.category_sam_var = tk.StringVar(value='sam31')
        self.category_score_var = tk.StringVar(value='0.85')
        self.restore_category_settings(category_tracking if category_tracking is not None else
                                       {"enabled": current_backend not in ("ostrack", "bootstapir")})
        self.mask_color_var = tk.StringVar(value=mask_color)
        self.mask_alpha_var = tk.DoubleVar(value=mask_alpha)
        self.mask_visible_var = tk.BooleanVar(value=mask_visible)
        self.controls = []
        from .video_browser import VideoToolbar
        mast = ttk.Frame(self.root, style='Mast.TFrame', padding=(14, 7))
        mast.pack(fill='x')
        ttk.Label(mast, text='Video Annotation', style='Mast.TLabel').pack(side='left', padx=(0, 22))
        self.nav = ttk.Frame(mast, style='Mast.TFrame')
        self.nav.pack(side='left')
        self.video_toolbar = VideoToolbar(mast, getattr(controller, 'videos', ()), compact=True,
            current=lambda: self.controller.video, select=lambda video: self.action(lambda: self.select_video(video)),
            batch=lambda mode: self.action(lambda: self.start_active_batch(mode)))
        self.subnav = ttk.Frame(self.root, padding=(12, 5))
        self.subnav.pack(fill='x')
        self.subnav_tabs = ttk.Frame(self.subnav)
        self.subnav_tabs.pack(side='left')
        self.title = ttk.Label(self.subnav, style='Section.TLabel', anchor='e', width=28)
        self.title.pack(side='right', fill='x', expand=True)
        self._timeline_after, self._updating_timeline = None, False
        self.notebook = ttk.Notebook(self.root, style="Workspace.TNotebook")
        self.notebook.pack(fill="both", expand=True)
        self.annotation_frame = ScrollableFrame(self.notebook)
        annotation_parent = self.annotation_frame.body
        self.review_frame = ScrollableFrame(self.notebook)
        self.pose_frame = ScrollableFrame(self.notebook)
        self.sam_frame = ScrollableFrame(self.notebook)
        self.mask_review_frame = ScrollableFrame(self.notebook)
        self.render_frame = ScrollableFrame(self.notebook)
        self.notebook.add(self.annotation_frame, text="Annotate points")
        self.notebook.add(self.review_frame, text="Review tracks")
        self.notebook.add(self.pose_frame, text="Refine pose")
        self.notebook.add(self.sam_frame, text="SAM objects")
        self.notebook.add(self.mask_review_frame, text="Review object track")
        self.notebook.add(self.render_frame, text="Render settings")
        self.comparison_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.comparison_frame, text='Compare versions')
        self.comparison = None
        self.track_frame = ScrollableFrame(self.notebook)
        self.notebook.add(self.track_frame, text="Track")
        self._workspaces = {
            'References': [('Place references', self.annotation_frame), ('SAM masks', self.sam_frame)],
            'Track': [('Model-generated GT', self.track_frame)],
            'Review': [('Point tracks', self.review_frame), ('Object tracks', self.mask_review_frame),
                       ('Refine pose', self.pose_frame)],
            'Render': [('Compare versions', self.comparison_frame)],
            'Settings': [('Tracking & overlays', self.render_frame)],
        }
        self._last_tab = {group: items[0][1] for group, items in self._workspaces.items()}
        self.nav_buttons = {}
        for name in self._workspaces:
            button = ttk.Button(self.nav, text=name, style='Nav.TButton',
                                command=lambda name=name: self.notebook.select(self._last_tab[name]))
            button.pack(side='left', padx=2)
            self.nav_buttons[name] = button
        ttk.Button(self.nav, text="Help · F1", style="Nav.TButton",
                   command=self.quick_start).pack(side="left", padx=2)
        self.root.bind("<F1>", self.quick_start, add="+")
        self._show_navigation(self.annotation_frame)
        self.review = None
        self.mask_labeler = self.mask_review = self.pose_view = None
        self._active_tab, self._changing_tab = str(self.annotation_frame), False
        self.notebook.bind("<<NotebookTabChanged>>", self.tab_changed)
        features = ttk.Frame(annotation_parent, padding=(8, 3))
        features.pack(fill='x')
        self.feature_buttons = {}
        for kind in REFERENCE_TYPES:
            button = ttk.Button(features, style='Sub.TButton',
                                command=lambda k=kind: self.select_reference_type(k))
            self.feature_buttons[kind] = button
            self.controls.append(button)
        self.reference_hint = ttk.Label(features, style='Muted.TLabel', padding=(10, 0))
        self.reference_hint.pack(side='left', fill='x', expand=True)
        timeline = ttk.Frame(annotation_parent, padding=(8, 3))
        timeline.pack(fill='x')
        ttk.Label(timeline, text='Frame').pack(side='left', padx=(0, 5))
        self.frame_entry = ttk.Entry(timeline, textvariable=self.frame_var, width=6)
        self.frame_entry.pack(side='left')
        self.frame_entry.bind('<Return>', lambda _: self.action(self.load_frame))
        self.controls.append(self.frame_entry)
        self._button(timeline, 'Go', self.load_frame).configure(width=3)
        self._button(timeline, '‹ Ref', lambda: self.reference_frame(-1)).configure(width=5)
        self.timeline = ttk.Scale(timeline, from_=0, to=1, command=self.seek_frame)
        self.timeline.pack(side='left', fill='x', expand=True, padx=6)
        self.timeline.bind('<ButtonRelease-1>', self.seek_frame_release)
        self.controls.append(self.timeline)
        self._button(timeline, 'Ref ›', lambda: self.reference_frame(1)).configure(width=5)
        self.reference_status = tk.StringVar()
        ttk.Label(timeline, textvariable=self.reference_status, style='Muted.TLabel').pack(side='left', padx=4)
        body = ttk.Panedwindow(annotation_parent, orient='horizontal')
        self.canvas = tk.Canvas(body, width=480, height=340, background='#19232c', highlightthickness=0)
        body.add(self.canvas, weight=1)
        inspector = ScrollableFrame(body, width=250)
        inspector.canvas.configure(width=265, height=330)
        body.add(inspector, weight=0)
        side = ttk.Frame(inspector.body, padding=(6, 6))
        side.pack(fill='both', expand=True)
        ttk.Label(side, text='On this frame', style='Section.TLabel').pack(anchor='w', pady=(0, 5))
        rows = ttk.Frame(side)
        rows.pack(fill='x')
        self.listbox = tk.Listbox(rows, width=18, height=5, selectmode="extended", exportselection=False)
        scroll = ttk.Scrollbar(rows, command=self.listbox.yview)
        self.listbox.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right', fill='y')
        self.listbox.pack(fill='x', expand=True)
        self.listbox.bind("<<ListboxSelect>>", lambda event: self.redraw())
        point_controls = ttk.Frame(side)
        point_controls.pack(fill="x", pady=6)
        self._button(point_controls, "Remove selected", self.remove, side="top")
        ttk.Label(point_controls, textvariable=self.patch_status, wraplength=222).pack(anchor="w", pady=4)
        self.patch_group = CollapsibleFrame(side, text='Patch & mask')
        self.patch_group.body.configure(padding=4)
        self.patch_group.pack(fill='x', padx=5)
        radius_row = ttk.Frame(self.patch_group.body)
        radius_row.pack(fill='x', pady=4)
        ttk.Label(radius_row, text="Radius px").pack(side="left")
        self.patch_radius_entry = ttk.Entry(radius_row, textvariable=self.patch_radius_var, width=4)
        self.patch_radius_entry.pack(side="left", padx=4)
        self.patch_radius_entry.bind("<Return>", lambda event: self.action(self.apply_patch_radius))
        self.controls.append(self.patch_radius_entry)
        self.patch_apply = self._button(radius_row, "Apply", self.apply_patch_radius)
        self.patch_apply.configure(width=5, padding=(3, 5))
        self.patch_edit = self._button(self.patch_group.body, "Edit patch mask", self.edit_patch_mask, side="top")
        self.patch_clear = self._button(self.patch_group.body, "Clear patch mask", self.clear_patch_mask, side="top")
        self.controls.append(self.listbox)
        self.canvas.bind("<Configure>", lambda event: self.redraw())
        self.canvas.bind("<Button-1>", self.click)
        self.canvas.bind("<B1-Motion>", self.drag_box)
        self.canvas.bind("<ButtonRelease-1>", lambda event: self.action(lambda: self.finish_box(event)))
        self.canvas.bind("<Escape>", self.cancel_box)
        for key, step in (('Left', -10), ('Right', 10), ('comma', -1), ('period', 1)):
            self.canvas.bind(f'<{key}>', lambda event, n=step: self.action(lambda: self.step_frame(n)))
        self.canvas.bind("<Button-3>", self.remove_nearest)
        self.setup_viewport(timeline, hint=False)
        footer = ttk.Frame(annotation_parent)
        footer.pack(side="bottom", fill="x")
        labels = CollapsibleFrame(side, text="Properties", expanded=False)
        labels.pack(fill='x', padx=5, pady=3)
        label_bar = ttk.Frame(labels.body, padding=5)
        label_bar.pack(fill='x')
        ttk.Label(label_bar, text='Feature type').pack(anchor='w')
        self.label_category_selector = ttk.Combobox(label_bar, textvariable=self.label_category_var,
            values=tuple(REFERENCE_TYPES.values()), state='readonly', width=13)
        self.label_category_selector.pack(fill='x')
        self.label_category_selector.bind('<<ComboboxSelected>>', self.sync_label_trackers)
        self.controls.append(self.label_category_selector)
        ttk.Label(label_bar, text='Tags (comma separated)', wraplength=190).pack(anchor='w', pady=(6, 0))
        tags = ttk.Entry(label_bar, textvariable=self.label_properties_var, width=15)
        tags.pack(fill='x')
        self.controls.append(tags)
        ttk.Label(label_bar, text='Preferred tracker').pack(anchor='w', pady=(6, 0))
        self.label_tracker_selector = ttk.Combobox(label_bar, textvariable=self.label_tracker_var,
            state='readonly', width=13)
        self.label_tracker_selector.pack(fill='x')
        self.controls.append(self.label_tracker_selector)
        self._button(label_bar, 'Apply to selected', self.apply_point_labels, side='top')
        settings = self.render_frame.body
        ttk.Label(settings, text='Tracking settings', style='Point.Title.TLabel', padding=12).pack(anchor='w')
        routing = CollapsibleFrame(settings, text='SAM box prompts', expanded=False)
        routing.pack(fill='x', padx=5, pady=3)
        route_bar = ttk.Frame(routing.body, padding=5)
        route_bar.pack(fill='x')
        ttk.Label(route_bar, text='Minimum new mask confidence').pack(side='left', padx=(0, 8))
        confidence = ttk.Entry(route_bar, textvariable=self.category_score_var, width=6)
        confidence.pack(side='left')
        self.controls.append(confidence)
        ttk.Label(route_bar, text='0 to 1. Saved masks bypass this check.',
                  style='Muted.TLabel').pack(side='left', padx=10)
        tracker_group = CollapsibleFrame(settings, text="Model parameters and motion", expanded=False)
        tracker_group.pack(fill="x", padx=5, pady=3)
        tracker_bar = ttk.Frame(tracker_group.body, padding=5)
        tracker_bar.pack(fill="x")
        from .backends import BACKENDS
        ttk.Label(tracker_bar, text="Edit settings for").pack(side="left", padx=(0, 4))
        self.tracker_selector = ttk.Combobox(tracker_bar, textvariable=self.tracker_var,
                                             values=BACKENDS, state="readonly", width=15)
        self.tracker_selector.pack(side="left", padx=(0, 10))
        self.tracker_selector.bind("<<ComboboxSelected>>", lambda event: self.action(self.select_tracker))
        self.controls.append(self.tracker_selector)
        ttk.Label(tracker_bar, text="Motion:").pack(side="left", padx=(0, 4))
        self.motion_selector = ttk.Combobox(tracker_bar, textvariable=self.motion_var,
                                            values=("similarity", "affine", "homography", "adaptive"),
                                            state="readonly", width=13)
        self.motion_selector.pack(side="left", padx=(0, 10))
        self.motion_selector.bind("<<ComboboxSelected>>", lambda event: self.action(self.select_motion))
        self.controls.append(self.motion_selector)
        ttk.Label(tracker_bar, text="Keyframes every (0=off):").pack(side="left", padx=(0, 4))
        self.keyframe_entry = ttk.Entry(tracker_bar, textvariable=self.keyframe_var, width=6)
        self.keyframe_entry.pack(side="left")
        self.keyframe_entry.bind("<Return>", lambda event: self.action(self.select_motion))
        self.controls.append(self.keyframe_entry)
        self.motion_apply = self._button(tracker_bar, "Apply", self.select_motion)
        self.settings_button = self._button(tracker_bar, "Settings…", self.open_settings)
        ttk.Label(tracker_group.body, textvariable=self.motion_status, padding=(5, 0), wraplength=1200).pack(fill="x")
        appearance = CollapsibleFrame(settings, text="Patch mask appearance", expanded=False)
        appearance.pack(fill="x", padx=5, pady=3)
        view = ttk.Frame(appearance.body, padding=5)
        view.pack(fill="x")
        visible = ttk.Checkbutton(view, text="Show masks", variable=self.mask_visible_var, command=self.redraw)
        visible.pack(side="left");self.controls.append(visible)
        self._button(view, "Mask color…", self.choose_mask_color)
        self.mask_color_label = ttk.Label(view, textvariable=self.mask_color_var)
        self.mask_color_label.pack(side="left", padx=6)
        ttk.Label(view, text="Opacity:").pack(side="left", padx=(12, 4))
        opacity = ttk.Scale(view, from_=0, to=1, variable=self.mask_alpha_var, length=200,
                            command=lambda value: self.redraw())
        opacity.pack(side="left");self.controls.append(opacity)
        run_group = CollapsibleFrame(settings, text="Save & next options and session files", expanded=False)
        run_group.pack(fill="x", padx=5, pady=3)
        options = ttk.Frame(run_group.body, padding=5)
        options.pack(fill="x")
        for text, var, changed in (("Track after Save & next", self.track_var, "track"),
                                   ("Also save MP4 overlay (enables tracking)", self.overlay_var, "overlay")):
            box = ttk.Checkbutton(options, text=text, variable=var, command=lambda which=changed: self.sync_options(which))
            box.pack(side="left")
            self.controls.append(box)
        actions = ttk.Frame(footer, padding=5)
        actions.pack(fill="x")
        self._button(actions, "Save references", self.save).configure(style="Primary.TButton")
        self.next_button = self._button(actions, "Save & next", self.save_next)
        self._button(actions, "Track…", lambda: self.notebook.select(self.track_frame))
        self._button(actions, "Previous", lambda: self.navigate(-1))
        self._button(actions, "Skip / next", lambda: self.navigate(1))
        more = ttk.Menubutton(actions, text='More')
        more.pack(side='left', padx=3)
        menu = tk.Menu(more, tearoff=False)
        more.configure(menu=menu)
        for label, command in [('Load saved references', self.load_saved), ('Undo point', self.undo),
                               ('Clear this type on frame', self.clear), ('Tracking settings…', lambda: self.notebook.select(self.render_frame))]:
            menu.add_command(label=label, command=lambda cmd=command: self.action(cmd))
        self.controls.append(more)
        self.cancel_button = ttk.Button(actions, text="Cancel processing", command=self.cancel.set, state="disabled")
        self.cancel_button.pack(side="left", padx=3)
        batch = ttk.Frame(run_group.body, padding=5)
        batch.pack(fill="x")
        self._button(batch, "Quick start · F1", self.quick_start)
        self._button(batch, "KLT parameter guide", self.show_parameter_help)
        self._button(batch, "Save settings", self.save_session)
        self._button(batch, "Load settings", self.load_session)
        ttk.Label(footer, textvariable=self.status, anchor="w", width=1, style="Muted.TLabel", padding=(8, 1)).pack(fill="x")
        body.pack(fill="both", expand=True)
        from .tracking_view import TrackingView
        self.tracking_view = TrackingView(self.track_frame.body, self)
        self.build_render_tab()
        self.sync_default_radius()
        self.show()
        self.root.after(75, self.poll)

    def quick_start(self, event=None):
        from .session import PARAMETER_GUIDE
        from .ui import show_guide
        return show_guide(self.root, PARAMETER_GUIDE.with_name("QUICK_START.md"))

    def build_render_tab(self):
        from .render_options import RENDER_PRESETS
        from .ui import CollapsibleFrame
        ttk, tk = self.ttk, self.tk
        parent = getattr(self.render_frame, 'body', self.render_frame)
        ttk.Label(parent, text="Overlay video settings", style="Point.Title.TLabel", padding=12).pack(anchor="w")
        ttk.Label(parent, text="These settings control tracking and review videos. Render combines all available types at source "
                  "resolution and uses your playback FPS, compression and appearance settings.", wraplength=1050, padding=(12, 0)).pack(anchor="w")
        renders = ttk.Frame(parent, padding=8)
        renders.pack(fill="x")
        self._button(renders, "Choose videos and versions…", lambda: self.notebook.select(self.comparison_frame))
        ttk.Label(parent, text="Use Render to compare saved predictions and corrections or select a batch from the queue.",
                  wraplength=1050, padding=(12, 0)).pack(anchor="w")
        self.render_variables = {}
        def section(text, expanded=True):
            group = CollapsibleFrame(parent, text=text, expanded=expanded)
            group.pack(fill="x", padx=12, pady=6)
            return group.body
        timing = section("Output size and timing", False)
        compression = section("H.264 compression", False)
        categories = section("Category videos and appearance", False)
        trails = section("Point trails", False)
        pose = section("Pose circles, rotation and labels", False)
        def entry(frame, row, name, label):
            ttk.Label(frame, text=label).grid(row=row, column=0, sticky="w", padx=(0, 20), pady=5)
            variable = tk.StringVar()
            self.render_variables[name] = variable
            widget = ttk.Entry(frame, textvariable=variable, width=20)
            widget.grid(row=row, column=1, sticky="w", pady=5)
            self.controls.append(widget)
            widget.bind("<Return>", lambda event: self.action(self.apply_render_settings))
        def checkbox(frame, row, name, label):
            variable = tk.BooleanVar()
            self.render_variables[name] = variable
            widget = ttk.Checkbutton(frame, text=label, variable=variable)
            widget.grid(row=row, column=0, columnspan=2, sticky="w", pady=4)
            self.controls.append(widget)
        entry(timing, 0, "overlay_fps", "Overlay FPS (blank = source FPS)")
        checkbox(timing, 1, "source_resolution", "Use source resolution (ignore maximum width)")
        entry(timing, 2, "max_width", "Maximum output width (when source resolution is off)")
        entry(timing, 3, "max_frames", "Maximum rendered frames (blank = all)")
        ttk.Label(timing, text="The rendering frame limit is independent of the tracking max_frames setting.",
                  wraplength=1000).grid(row=4, column=0, columnspan=2, sticky="w", pady=(8, 0))
        entry(compression, 0, "crf", "CRF quality (0–51; lower = better, default 18)")
        ttk.Label(compression, text="Encoder preset").grid(row=1, column=0, sticky="w", padx=(0, 20), pady=5)
        preset = tk.StringVar()
        self.render_variables["preset"] = preset
        self.render_preset = ttk.Combobox(compression, textvariable=preset, state="readonly", width=18,
                                         values=RENDER_PRESETS)
        self.render_preset.grid(row=1, column=1, sticky="w", pady=5)
        self.controls.append(self.render_preset)
        checkbox(compression, 2, "fast_decode", "Tune H.264 for fast decoding")
        checkbox(categories, 0, "category_videos", "Save planar, physical and objects videos alongside the combined video")
        ttk.Label(categories, text="Planar tracks use the saved pose settings below. Physical tracks use points only; "
                  "objects use visible bounding boxes.", wraplength=1000).grid(
                      row=1, column=0, columnspan=2, sticky="w", pady=5)
        entry(categories, 2, "physical_point_radius", "Physical point radius (pixels, default 2)")
        entry(categories, 3, "physical_point_alpha", "Physical point opacity (0 < value ≤ 1, default 0.65)")
        entry(categories, 4, "object_line_width", "Object box line width (pixels, default 1)")
        entry(categories, 5, "object_alpha", "Object box opacity (0 < value ≤ 1, default 0.85)")
        checkbox(trails, 0, "trails", "Show point trails")
        entry(trails, 1, "trail_length", "Trail length (frames, default 30)")
        entry(pose, 0, "pose_line_width", "Circle / rotation line width (pixels, default 1)")
        entry(pose, 1, "pose_alpha", "Circle / rotation opacity (0 < value ≤ 1, default 0.7)")
        entry(pose, 2, "pose_font_scale", "Pose label font scale (default 0.4)")
        for row, name, label in ((3, "show_pose", "Show saved patch pose in track videos"),
                                  (4, "pose_halo", "Dark outline around pose lines and labels"),
                                  (5, "pose_labels", "Show pose labels")):
            checkbox(pose, row, name, label)
        actions = ttk.Frame(parent, padding=8)
        actions.pack(fill="x")
        self._button(actions, "Apply render settings", self.apply_render_settings)
        self._button(actions, "Save overlay settings…", self.save_overlay_settings)
        self._button(actions, "Load overlay settings…", self.load_overlay_settings)
        self.render_status = tk.StringVar()
        ttk.Label(parent, textvariable=self.render_status, wraplength=1050, padding=12).pack(anchor="w")
        self.sync_render_settings()

    def sync_render_settings(self):
        if not hasattr(self, "render_variables"):
            return
        values = {**self.render_options, "overlay_fps": self.overlay_fps, "max_width": self.max_width}
        for name, variable in self.render_variables.items():
            value = values[name]
            variable.set(value if isinstance(value, bool) else "" if value is None else str(value))
        maximum = self.render_options["max_frames"]
        size = 'source resolution' if self.render_options['source_resolution'] else f'width {self.max_width}'
        outputs = 'planar / physical / objects + combined' if self.render_options['category_videos'] else 'combined video'
        self.render_status.set(f"Applied: FPS {self.overlay_fps or 'source'}, {size}, "
                               f"render limit {maximum if maximum is not None else 'all'}, "
                               f"CRF {self.render_options['crf']}, {self.render_options['preset']}, {outputs}. "
                               "Render buttons use the current fields.")

    def capture_render_settings(self):
        """Validate the fields currently shown, including changes not yet applied."""
        values = ({name:variable.get() for name, variable in self.render_variables.items()}
                  if hasattr(self, 'render_variables') else
                  dict(self.render_options, overlay_fps=self.overlay_fps, max_width=self.max_width))
        fps, width, options = parse_render_settings(values)
        return dict(kind='rgb_overlay_settings', schema_version=1,
                    overlay_fps=fps, max_width=width, render_options=options)

    def apply_render_settings(self, value=None):
        if self.controller.busy:
            raise ValueError("wait for processing to finish before changing render settings")
        from .overlay_settings import normalize_overlay_settings
        # Review workers snapshot these settings when starting; do not alter them.
        value = self.capture_render_settings() if value is None else normalize_overlay_settings(value)
        self.overlay_fps, self.max_width, self.render_options = value['overlay_fps'], value['max_width'], value['render_options']
        sam = getattr(self, "mask_labeler", None)
        if sam is not None:
            sam.overlay_fps, sam.max_width = self.overlay_fps, self.max_width
        self.sync_render_settings()

    def save_overlay_settings(self):
        from .overlay_settings import save_overlay_settings
        value = self.capture_render_settings()
        path = self.files.asksaveasfilename(parent=self.root, title='Save overlay settings',
            defaultextension='.json', initialfile='overlay-settings.json', filetypes=[('JSON settings', '*.json')])
        if path:
            save_overlay_settings(path, value)
            self.render_status.set(f'Saved overlay settings to {path}.')

    def load_overlay_settings(self):
        from .overlay_settings import load_overlay_settings
        if self.controller.busy:
            raise ValueError('wait for processing to finish before changing render settings')
        path = self.files.askopenfilename(parent=self.root, title='Load overlay settings', filetypes=[('JSON settings', '*.json')])
        if path:
            self.apply_render_settings(load_overlay_settings(path))
            self.render_status.set(f'Loaded overlay settings from {path}.')

    def _show_navigation(self, frame):
        for group, items in self._workspaces.items():
            if any(str(tab) == str(frame) for _, tab in items):
                break
        self._last_tab[group] = frame
        for name, button in self.nav_buttons.items():
            button.configure(style='Active.Nav.TButton' if name == group else 'Nav.TButton')
        for widget in self.subnav_tabs.winfo_children():
            widget.destroy()
        if len(items) == 1:
            self.subnav.pack_forget()
            return
        self.subnav.pack(fill="x", before=self.notebook)
        for label, tab in items:
            selected = str(tab) == str(frame)
            ttk_button = self.ttk.Button(self.subnav_tabs, text=label, style='Active.Sub.TButton' if selected else 'Sub.TButton',
                                         command=lambda target=tab: self.notebook.select(target))
            ttk_button.pack(side='left', padx=(0, 4))

    def tab_changed(self, event=None):
        if self._changing_tab:
            return
        selected = self.notebook.select()
        if selected == self._active_tab:
            return
        allowed = True
        if self.controller.busy:
            self.status.set("Cancel or finish tracking before switching views.")
            allowed = False
        elif self._active_tab == str(self.review_frame) and self.review is not None:
            allowed = self.review.can_leave()
        elif self._active_tab == str(getattr(self, "pose_frame", None)) and self.pose_view is not None:
            allowed = self.pose_view.can_leave()
        elif self._active_tab == str(getattr(self, "sam_frame", None)) and self.mask_labeler is not None:
            if self.mask_labeler.controller.busy:
                self.status.set("Cancel or finish SAM processing before switching views.")
                allowed = False
        elif self._active_tab == str(getattr(self, "mask_review_frame", None)) and self.mask_review is not None:
            allowed = self.mask_review.can_leave()
        if not allowed:
            self._changing_tab = True
            self.notebook.select(self._active_tab)
            self._changing_tab = False
            return
        if selected == str(self.review_frame) and self.review is None:
            try:
                from .review_gui import TrackReview
                review = TrackReview(getattr(self.review_frame, 'body', self.review_frame), self)
                review.pack(fill="both", expand=True)
                review.video_selected(self.controller.video)
                self.review = review
            except Exception as error:
                self._changing_tab = True
                self.notebook.select(self._active_tab)
                self._changing_tab = False
                self.status.set(f"Could not open track review: {error}. Annotation tab retained.")
                self.messages.showerror("Track review unavailable", str(error), parent=self.root)
                return
        try:
            if selected == str(getattr(self, 'track_frame', None)):
                self.tracking_view.refresh()
            elif selected == str(getattr(self, 'comparison_frame', None)):
                if self.comparison is None:
                    from .comparison_gui import ComparisonView
                    self.comparison = ComparisonView(self.comparison_frame, self)
                    self.comparison.pack(fill='both', expand=True)
                elif not self.comparison.busy:
                    self.comparison.scan()
            elif selected == str(getattr(self, "pose_frame", None)) and self.pose_view is None:
                from .pose_gui import PoseRefinementTab
                self.pose_view = PoseRefinementTab(getattr(self.pose_frame, 'body', self.pose_frame), self)
                self.pose_view.pack(fill="both", expand=True)
            elif selected == str(getattr(self, "sam_frame", None)) and self.mask_labeler is None:
                self.ensure_mask_labeler()
            elif selected == str(getattr(self, "mask_review_frame", None)) and self.mask_review is None:
                from video_annotation.mask_tracking.object_review import ObjectTrackReview
                self.mask_review = ObjectTrackReview(getattr(self.mask_review_frame, 'body', self.mask_review_frame), owner=self,
                    status_callback=self.status.set, patch_session=self.patch_session)
                self.mask_review.pack(fill="both", expand=True)
                self.mask_review.video_selected(self.controller.video)
        except Exception as error:
            self._changing_tab = True
            self.notebook.select(self._active_tab)
            self._changing_tab = False
            title = "Pose refinement unavailable" if selected == str(getattr(self, "pose_frame", None)) else "Mask view unavailable"
            self.messages.showerror(title, str(error), parent=self.root)
            return
        self._active_tab = selected
        if hasattr(self, "_workspaces"):
            self._show_navigation(selected)

    def ensure_mask_labeler(self):
        if self.mask_labeler is None:
            from video_annotation.mask_tracking.annotations import MaskController
            from video_annotation.mask_tracking.labeler import MaskLabeler
            from video_annotation.mask_tracking.workflow import Processor as MaskProcessor
            c = self.controller
            source_root = getattr(c, "source_root", c.source_dir)
            processor = MaskProcessor("sam31", source_root=source_root,
                                      max_frames=getattr(self.processor, "max_frames", None))
            controller = MaskController(c.videos, c.default_frame, source_root=source_root)
            if c.index:
                controller.load(c.index)
            self.mask_labeler = MaskLabeler(controller, processor,
                root=getattr(self.sam_frame, 'body', self.sam_frame), embedded=True,
                overlay_fps=self.overlay_fps, max_width=self.max_width, owner=self)
        return self.mask_labeler

    def start_active_batch(self, mode):
        active = self.notebook.select()
        reviewing_masks = (active == str(self.mask_review_frame) and self.mask_review is not None
                           and self.mask_review.notebook.select() == str(self.mask_review.masks))
        if active == str(self.sam_frame) or reviewing_masks:
            self.ensure_mask_labeler().start_batch(mode)
        elif active == str(self.pose_frame):
            if self.pose_view is None:
                self.tab_changed()
            if self.pose_view is None:
                raise ValueError("Open Refine pose before processing poses")
            self.pose_view.run_batch(render_only=mode == 'render', overlay=mode == 'both')
        elif mode == "render":
            self.notebook.select(self.comparison_frame)
        else:
            self.tracking_view.scope.set("Queue" if self.video_toolbar.selection.scope == "queue" else "All videos")
            self.notebook.select(self.track_frame)

    def choose_mask_color(self):
        if self.controller.busy:
            return
        _, color = self.colors.askcolor(self.mask_color_var.get(), parent=self.root, title="Point mask color")
        if color:
            self.mask_color_var.set(color)
            self.redraw()

    def select_tracker(self):
        """Switch an idle processor; annotations and current source stay untouched."""
        previous = getattr(self.processor, "backend", "tapnextpp")
        if self.controller.busy:
            self.tracker_var.set(previous)
            self.sync_motion_controls()
            return
        selected = self.tracker_var.get()
        if self.processor is None:
            self.tracker_var.set(previous)
            raise ValueError("no tracker processor configured")
        if selected == previous:
            return
        try:
            self.select_motion(announce=False)
            self.backend_options[previous] = deepcopy(getattr(self.processor, "backend_options", {}))
            self.processor.set_backend(selected, self.backend_options.get(selected))
        except Exception:
            self.tracker_var.set(previous)
            self.sync_motion_controls()
            raise
        self.backend_options[selected] = deepcopy(getattr(self.processor, "backend_options", {}))
        self.sync_default_radius()
        self.sync_motion_controls()
        self.status.set(f"Selected {self.tracker_description()}. Points and frame retained; tracking starts only when requested.")

    def tracker_description(self):
        backend = getattr(self.processor, "backend", "tapnextpp")
        options = getattr(self.processor, "backend_options", {})
        if backend in ("klt-affine", "klt-template"):
            return f"{backend} ({options.get('motion_model', 'similarity')})"
        return "Online BootsTAPIR" if backend == "bootstapir" else backend

    def sync_motion_controls(self):
        """Show applied backend settings and restore only applicable idle controls."""
        backend = getattr(self.processor, "backend", "tapnextpp")
        options = getattr(self.processor, "backend_options", {})
        local = backend in ("klt-affine", "klt-template")
        template = backend == "klt-template"
        busy = self.controller.busy
        if hasattr(self, "settings_button"):
            self.settings_button.configure(state="disabled" if busy or self.processor is None else "normal")
        if hasattr(self, "render_preset"):
            self.render_preset.configure(state="disabled" if busy else "readonly")
        if hasattr(self, "patch_radius_var"):
            self.sync_patch_controls()
        self.motion_var.set(options.get("motion_model", "similarity") if local else "n/a")
        self.keyframe_var.set(str(options.get("keyframe_interval", 0)) if template else "0")
        self.motion_selector.configure(state="readonly" if local and not busy else "disabled")
        self.keyframe_entry.configure(state="normal" if template and not busy else "disabled")
        self.motion_apply.configure(state="normal" if local and not busy else "disabled")
        if local:
            ceiling = f"; adaptive ceiling: {options.get('adaptive_max_model', 'homography')}" if self.motion_var.get() == "adaptive" else ""
            interval = options.get("keyframe_interval", 0) if template else 0
            bank = f"; keyframes every {interval}, bank max {options.get('max_keyframes', 3)} incl. original" if interval else "; keyframes off"
            self.motion_status.set(f"Applied: {self.tracker_description()}{ceiling}{bank}. Settings apply without changing point references.")
        else:
            self.motion_status.set("Geometric motion models and reference keyframes do not apply to this tracker.")

    def select_motion(self, announce=True):
        """Apply local motion settings while preserving every annotation field."""
        if self.controller.busy:
            self.sync_motion_controls()
            return
        backend = getattr(self.processor, "backend", "tapnextpp")
        if backend not in ("klt-affine", "klt-template"):
            return
        previous = deepcopy(getattr(self.processor, "backend_options", {}))
        updated = deepcopy(previous)
        try:
            model = self.motion_var.get()
            if model not in ("similarity", "affine", "homography", "adaptive"):
                raise ValueError("choose similarity, affine, homography or adaptive motion")
            interval = int(self.keyframe_var.get()) if backend == "klt-template" else None
            if interval is not None and interval < 0:
                raise ValueError("keyframe interval must be zero or positive")
            changed = model != previous.get("motion_model", "similarity")
            changed |= interval is not None and interval != previous.get("keyframe_interval", 0)
            if not changed:
                return
            updated["motion_model"] = model
            if interval is not None:
                updated["keyframe_interval"] = interval
            self.processor.set_backend(backend, updated)
        except Exception:
            self.sync_motion_controls()
            raise
        self.backend_options[backend] = deepcopy(getattr(self.processor, "backend_options", {}))
        self.sync_motion_controls()
        if announce:
            self.status.set(f"Applied {self.tracker_description()}; points/frame retained. Tracking starts only when requested.")

    def sync_options(self, changed):
        if changed == "overlay" and self.overlay_var.get():
            self.track_var.set(True)
        elif changed == "track" and not self.track_var.get():
            self.overlay_var.set(False)

    def sync_default_radius(self):
        """Settings affect future points; existing per-point regions stay intact."""
        if (getattr(self.processor, "backend", "") != "tapnextpp"
                and hasattr(self.controller, "default_radius")):
            self.controller.default_radius = getattr(self.processor, "backend_options", {}).get("patch_radius", 32)

    def apply_settings(self, fields, values):
        if self.controller.busy:
            raise ValueError("wait for processing to finish before changing settings")
        options = parse_settings(fields, values)
        backend = self.processor.backend
        for name in ("batch_size", "max_frames", "overlay_fps", "max_width"):
            value = options.get(name)
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be positive (leave optional limits blank for default)")
        algorithm = {name: value for name, value in options.items() if fields[name]["target"] == "algorithm"}
        tap = {name: value for name, value in options.items() if fields[name]["target"] == "tap"}
        from .backends import validate_backend_options
        validate_backend_options(backend, algorithm)
        self.processor.set_runtime_options(tap_options=tap or None,
                                            batch_size=options.get("batch_size"), max_frames=options.get("max_frames"),
                                            reacquire_seconds=options.get("reacquire_seconds", .5))
        self.processor.set_backend(backend, algorithm)
        self.overlay_fps, self.max_width = options["overlay_fps"], options["max_width"]
        self.sync_render_settings()
        self.backend_options[backend] = deepcopy(self.processor.backend_options)
        self.sync_default_radius()
        self.sync_motion_controls()
        self.status.set(f"Applied {self.tracker_description()} settings. Existing point patches and frame retained.")

    def open_settings(self):
        if self.controller.busy:
            return
        fields = settings_fields(self.processor, overlay_fps=self.overlay_fps, max_width=self.max_width)
        tk, ttk = self.tk, self.ttk
        window = tk.Toplevel(self.root)
        window.title(f"{self.processor.backend} settings")
        window.geometry("620x620")
        window.transient(self.root)
        window.grab_set()
        ttk.Label(window, text="Hover over a parameter name for help. Apply saves all changes together.",
                  padding=8, wraplength=580).pack(fill="x")
        body = ttk.Frame(window)
        body.pack(fill="both", expand=True)
        canvas = tk.Canvas(body, highlightthickness=0)
        scroll = ttk.Scrollbar(body, orient="vertical", command=canvas.yview)
        scroll.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        canvas.configure(yscrollcommand=scroll.set)
        form = ttk.Frame(canvas, padding=8)
        embedded = canvas.create_window(0, 0, window=form, anchor="nw")
        form.bind("<Configure>", lambda event: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda event: canvas.itemconfigure(embedded, width=event.width))
        window.bind("<MouseWheel>", lambda event: canvas.yview_scroll(-1 if event.delta > 0 else 1, "units"))
        window.bind("<Button-4>", lambda event: canvas.yview_scroll(-1, "units"))
        window.bind("<Button-5>", lambda event: canvas.yview_scroll(1, "units"))
        variables = {}
        for row, (name, spec) in enumerate(fields.items()):
            label = ttk.Label(form, text="Reacquisition grace (seconds)" if name == "reacquire_seconds" else name)
            label.grid(row=row, column=0, sticky="w", padx=(0, 12), pady=3)
            self.parameter_tooltip(label, name)
            value = spec["value"]
            variable = tk.BooleanVar(value=value) if spec["type"] is bool else tk.StringVar(value="" if value is None else str(value))
            variables[name] = variable
            if spec["type"] is bool:
                widget = ttk.Checkbutton(form, variable=variable)
            elif spec["choices"]:
                widget = ttk.Combobox(form, textvariable=variable, values=spec["choices"], state="readonly")
            else:
                widget = ttk.Entry(form, textvariable=variable)
            widget.grid(row=row, column=1, sticky="ew", pady=3)
        form.columnconfigure(1, weight=1)
        message = tk.StringVar()
        ttk.Label(window, textvariable=message, foreground="#b02020", wraplength=580, padding=8).pack(fill="x")
        buttons = ttk.Frame(window, padding=8)
        buttons.pack(fill="x")
        def apply():
            try:
                self.apply_settings(fields, {name: variable.get() for name, variable in variables.items()})
            except Exception as error:
                message.set(str(error))
                return
            window.destroy()
        ttk.Button(buttons, text="Apply", command=apply).pack(side="right")
        ttk.Button(buttons, text="Cancel", command=window.destroy).pack(side="right", padx=6)
        ttk.Button(buttons, text="Help / parameters", command=lambda: self.show_parameter_help(window)).pack(side="left")

    def parameter_tooltip(self, widget, name, *, help_text=None):
        """Keep hover help local to the settings window, without global binds."""
        from .session import parameter_help
        state = {"timer": None, "window": None}
        def hide(event=None):
            if state["timer"] is not None:
                try:
                    widget.after_cancel(state["timer"])
                except self.tk.TclError:
                    pass
                state["timer"] = None
            if state["window"] is not None:
                try:
                    state["window"].destroy()
                except self.tk.TclError:
                    pass
                state["window"] = None
        def show():
            state["timer"] = None
            tip = self.tk.Toplevel(widget)
            tip.overrideredirect(True)
            tip.withdraw()
            self.ttk.Label(tip, text=help_text or parameter_help(name), padding=8, wraplength=480,
                           relief="solid").pack()
            tip.update_idletasks()
            x = min(widget.winfo_rootx() + 15, widget.winfo_screenwidth() - tip.winfo_reqwidth())
            y = widget.winfo_rooty() + widget.winfo_height() + 4
            if y + tip.winfo_reqheight() > widget.winfo_screenheight():
                y = widget.winfo_rooty() - tip.winfo_reqheight() - 4
            tip.geometry(f"+{max(0, x)}+{max(0, y)}")
            tip.deiconify()
            state["window"] = tip
        widget.bind("<Enter>", lambda event: state.update(timer=widget.after(450, show)), add="+")
        widget.bind("<Leave>", hide, add="+")
        widget.bind("<ButtonPress>", hide, add="+")
        widget.bind("<Destroy>", hide, add="+")

    def show_parameter_help(self, parent=None):
        from .session import PARAMETER_GUIDE
        from .ui import show_guide
        return show_guide(parent or self.root, PARAMETER_GUIDE)

    def save_session(self):
        if self.controller.busy:
            raise ValueError("wait for processing to finish before saving settings")
        self.select_motion(announce=False)
        from .session import settings_snapshot, save_settings
        rendering = self.capture_render_settings()
        value = settings_snapshot(self.processor, overlay_fps=rendering['overlay_fps'], max_width=rendering['max_width'],
                                  source_dir=getattr(self.controller, "source_dir", None),
                                  recursive=getattr(self.controller, "recursive", True),
                                  frame=getattr(self.controller, "default_frame", 0),
                                  mask_color=self.mask_color_var.get(), mask_alpha=self.mask_alpha_var.get(),
                                  mask_visible=self.mask_visible_var.get(),
                                  render_options=rendering['render_options'],
                                  video_selection=self.video_toolbar.selection.snapshot(),
                                  track_view=self.tracking_view.snapshot() if hasattr(self, "tracking_view") else None,
                                  category_tracking=getattr(self, 'capture_category_settings', lambda: None)())
        path = self.files.asksaveasfilename(parent=self.root, title="Save point tracking settings",
                                           defaultextension=".json", filetypes=(("JSON", "*.json"),))
        if path:
            save_settings(path, value)
            self.status.set(f"Saved settings: {path}. Point annotations unchanged.")

    def load_session(self):
        if self.controller.busy:
            raise ValueError("wait for processing to finish before loading settings")
        path = self.files.askopenfilename(parent=self.root, title="Load point tracking settings",
                                         filetypes=(("JSON", "*.json"),))
        if path:
            self.apply_session(path)

    def apply_session(self, path):
        if self.controller.busy:
            raise ValueError("cannot load settings while processing")
        from .session import load_settings, apply_settings, settings_snapshot
        from pathlib import Path
        from .tapnextpp import ROOT
        def current_settings():
            rendering = self.capture_render_settings()
            return settings_snapshot(self.processor,
                overlay_fps=rendering["overlay_fps"], max_width=rendering["max_width"],
                render_options=rendering["render_options"],
                source_dir=getattr(self.controller, "source_dir", None),
                recursive=getattr(self.controller, "recursive", True),
                frame=getattr(self.controller, "default_frame", 0),
                mask_color=self.mask_color_var.get(), mask_alpha=self.mask_alpha_var.get(),
                mask_visible=self.mask_visible_var.get(),
                video_selection=self.video_toolbar.selection.snapshot() if hasattr(self, "video_toolbar") else None,
                track_view=self.tracking_view.snapshot() if hasattr(self, "tracking_view") else None,
                category_tracking=getattr(self, 'capture_category_settings', lambda: None)())
        loaded = load_settings(path, defaults=current_settings)
        selection = loaded.get("video_selection")
        prepared_selection = None
        if selection is not None and hasattr(self, "video_toolbar"):
            from .video_browser import VideoSelection
            prepared_selection = VideoSelection.from_session(self.controller.videos, selection, ROOT)
        value = apply_settings(self.processor, loaded)
        if hasattr(self, 'restore_category_settings'):
            self.restore_category_settings(value.get('category_tracking'))
        if prepared_selection is not None:
            prepared_selection.selected = Path(self.controller.video).resolve()
            self.video_toolbar.selection = prepared_selection
            self.video_toolbar.refresh()
        self.overlay_fps, self.max_width = value["overlay_fps"], value["max_width"]
        from .render_options import normalize_render_options
        self.render_options = normalize_render_options(value.get("render_options"))
        self.sync_render_settings()
        if hasattr(self, "mask_color_var"):
            self.mask_color_var.set(value.get("mask_color", "#45b8e8"))
            self.mask_alpha_var.set(value.get("mask_alpha", .3))
            self.mask_visible_var.set(value.get("mask_visible", True))
        self.controller.default_frame = value["frame"]
        self.backend_options[self.processor.backend] = deepcopy(self.processor.backend_options)
        self.tracker_var.set(self.processor.backend)
        self.sync_default_radius()
        self.sync_motion_controls()
        if hasattr(self, 'tracking_view'):
            self.tracking_view.restore(value.get("track_view"))
        self.redraw()
        source = value.get("source_dir")
        current = getattr(self.controller, "source_dir", None)
        different_source = source is not None and (current is None or (ROOT / source).resolve() != Path(current).resolve())
        different_scan = value.get("recursive", True) != getattr(self.controller, "recursive", True)
        notice = " Saved source/recursive scan differs; the current video queue is retained." if different_source or different_scan else ""
        self.status.set(f"Loaded settings: {path}. Current frame and points retained; saved processing queue restored when present; new-frame default {value['frame']}.{notice}")

    def selected_points(self):
        return [self._reference_indices[row] for row in self.listbox.curselection()
                if row < len(self._reference_indices)]

    def select_reference_type(self, kind):
        self.reference_type_var.set(kind)
        self.listbox.selection_clear(0, 'end')
        self.canvas.focus_set()
        self.redraw()

    def sync_reference_types(self):
        starts = self.controller.starts_by_type()
        kind = self.reference_type_var.get()
        if kind == 'unassigned' and kind not in starts:
            kind = next(iter(starts), 'planar')
            self.reference_type_var.set(kind)
        for name, button in self.feature_buttons.items():
            count = len(starts.get(name, ()))
            if name == 'unassigned' and not count:
                button.pack_forget()
                continue
            if not button.winfo_manager():
                button.pack(side='left', before=self.reference_hint, padx=(0, 3))
            button.configure(text=f'{REFERENCE_TYPES[name]}  ·  {count}',
                             style='Active.Sub.TButton' if name == kind else 'Sub.TButton')
        self.reference_hint.configure(text=REFERENCE_HINTS[kind])
        frame_count = len(set(starts.get(kind, ())))
        self.reference_status.set(f'{frame_count} start frame' + ('s' if frame_count != 1 else ''))
        if getattr(self, '_last_reference_type', None) != kind:
            self.patch_group.set_expanded(kind == 'planar')
            self._last_reference_type = kind
        return kind

    def capture_category_settings(self):
        from .category_tracking import normalize_options
        klt = (self.processor.backend_options if self.processor is not None and self.processor.backend == 'klt-template'
               else self.backend_options.get('klt-template', getattr(self, 'category_klt_options', None)))
        sam = getattr(getattr(self, 'mask_labeler', None), 'processor', None)
        sam_options = (sam.options if sam is not None and sam.backend == self.category_sam_var.get()
                       else getattr(self, 'category_sam_options', None))
        return normalize_options(dict(enabled=self.category_route_var.get(),
            categories=[name for name, var in self.category_select_vars.items() if var.get()]
                or (['planar'] if getattr(self, 'tracking_view', None) and self.tracking_view.unassigned.get() else []),
            sam_backend=self.category_sam_var.get(), min_sam_score=float(self.category_score_var.get()),
            klt_options=deepcopy(klt), sam_options=deepcopy(sam_options)))

    def restore_category_settings(self, value):
        from .category_tracking import normalize_options
        value = normalize_options(value)
        self.category_route_var.set(value['enabled'])
        for name, var in self.category_select_vars.items():
            var.set(name in value['categories'])
        self.category_sam_var.set(value['sam_backend'])
        self.category_score_var.set(str(value['min_sam_score']))
        self.category_klt_options = value.get('klt_options')
        self.category_sam_options = value.get('sam_options')
        if self.category_klt_options is not None:
            self.backend_options['klt-template'] = deepcopy(self.category_klt_options)

    def tracking_processor(self, *, for_processing=False):
        """Choose routing without replacing the processor used by KLT settings."""
        options = self.capture_category_settings()
        if not options.pop('enabled'):
            return self.processor
        from .category_tracking import CategoryProcessor
        if for_processing:
            previews = [getattr(getattr(self, 'mask_labeler', None), 'processor', None),
                        getattr(getattr(self, 'patch_session', None), '_processor', None)]
            if any(getattr(item, '_busy', False) for item in previews if item is not None):
                raise ValueError('Wait for the active SAM preview before category tracking')
            # The shared model lease evicts idle previews only when a different
            # runtime actually loads; cached annotation wrappers reload lazily.
        # Wrappers carry no persistent model state; processors handle queue reuse.
        self._category_processor = CategoryProcessor(self.processor, **options)
        return self._category_processor

    def current_point_label(self):
        value = self.label_category_var.get()
        kind = next((key for key, title in REFERENCE_TYPES.items() if title == value), value)
        label = dict(category=kind,
            properties=[part.strip() for part in self.label_properties_var.get().split(',') if part.strip()])
        preference = getattr(self, 'label_tracker_var', None)
        if preference is not None and preference.get() != 'auto':
            label['preferred_tracker'] = preference.get()
        return label

    def apply_point_labels(self):
        indices = self._editable_patches()
        label = PointLabeler.current_point_label(self)
        self.controller.set_labels(indices, label)
        if hasattr(self, 'reference_type_var'):
            self.reference_type_var.set(label['category'])
        self.redraw()

    def selected_point(self):
        selected = self.selected_points()
        return selected[0] if selected else None

    def sync_label_trackers(self, event=None):
        category = self.label_category_var.get()
        choices = ('auto', 'klt-template', 'tapnextpp')
        if category == REFERENCE_TYPES['object_center']:
            choices = ('auto', 'sam')
        elif category == REFERENCE_TYPES['unassigned']:
            choices += ('sam',)
        self.label_tracker_selector.configure(values=choices)
        if self.label_tracker_var.get() not in choices:
            self.label_tracker_var.set('auto')

    def sync_patch_controls(self):
        selected = self.selected_points()
        labels = getattr(self.controller, 'point_labels', [])
        if selected and all(index < len(labels) for index in selected):
            chosen = [labels[index] for index in selected]
            self.label_category_var.set(REFERENCE_TYPES[chosen[0]['category']])
            self.label_properties_var.set(', '.join(chosen[0]['properties']) if all(item['properties'] == chosen[0]['properties'] for item in chosen) else '')
            if hasattr(self, 'label_tracker_var'):
                preferences = {item.get('preferred_tracker', 'auto') for item in chosen}
                self.label_tracker_var.set(next(iter(preferences)) if len(preferences) == 1 else 'auto')
        else:
            self.label_category_var.set(REFERENCE_TYPES[self.reference_type_var.get()])
            self.label_properties_var.set('')
            self.label_tracker_var.set('auto')
        if hasattr(self, 'label_category_selector'):
            self.sync_label_trackers()
            state = 'disabled' if self.controller.busy else 'readonly'
            self.label_category_selector.configure(state=state)
            self.label_tracker_selector.configure(state=state)
        patches = getattr(self.controller, "patches", [])
        kind = self.reference_type_var.get()
        enabled = bool(selected) and not self.controller.busy and all(index < len(patches) for index in selected)
        for widget in (self.patch_radius_entry, self.patch_apply):
            widget.configure(state="normal" if enabled else "disabled")
        masked = any(patches[i].get('mask') is not None for i in selected) if enabled else False
        self.patch_clear.configure(state="normal" if masked else "disabled")
        self.patch_edit.configure(state="normal" if enabled and len(selected) == 1 else "disabled")
        radii = {patches[index]["radius"] for index in selected if index < len(patches)}
        self.patch_radius_var.set(str(next(iter(radii))) if len(radii) == 1 else "")
        if not selected:
            self.patch_status.set("Ctrl or Shift to select several.")
        elif len(selected) > 1:
            self.patch_status.set(f"{len(selected)} points selected. Mask editing needs exactly one.")
        else:
            box = patches[selected[0]].get('bbox_xywh')
            if kind == 'object_center' and box:
                detail = 'Mask bounds' if masked else 'Object box'
                self.patch_status.set(f'{detail} · {box[2]:.0f} × {box[3]:.0f} px')
            elif kind == 'physical':
                self.patch_status.set('Online BootsTAPIR and TAPNext++ need only the point.')
            else:
                self.patch_status.set("Masked patch" if masked else "Whole circular patch")

    def _editable_patch(self):
        selected = self._editable_patches()
        if len(selected) != 1:
            raise ValueError("select exactly one point to edit its mask")
        return selected[0]

    def _editable_patches(self):
        if self.controller.busy:
            raise ValueError("cannot edit patches while processing")
        self._frame_matches()
        selected = self.selected_points()
        if not selected:
            raise ValueError("select at least one point first")
        return selected

    def apply_patch_radius(self):
        selected = self._editable_patches()
        try:
            radius = int(self.patch_radius_var.get())
        except ValueError as error:
            raise ValueError("patch radius must be an integer") from error
        self.controller.set_patches(selected, radius=radius)
        self.redraw()

    def edit_patch_mask(self):
        selected = self._editable_patch()
        from .patch_editor import edit_patch_mask
        patch = self.controller.patches[selected]
        result = edit_patch_mask(self.root, self.controller.image, self.controller.points[selected],
                               patch["radius"], mask=deepcopy(patch.get("mask")),
                               session=getattr(self, "patch_session", None), return_geometry=True)
        if result is not None:
            self.controller.set_patch(selected, point_xy=result.point_xy, radius=result.radius, mask=result.mask)
            self.redraw()

    def clear_patch_mask(self):
        self.controller.set_patches(self._editable_patches(), mask=None)
        self.redraw()

    def _button(self, parent, text, command, side="left"):
        options = {"style": "Point.TButton"} if hasattr(self, "point_style") else {}
        button = self.ttk.Button(parent, text=text, command=lambda: self.action(command), **options)
        button.pack(side=side, padx=3, pady=2)
        self.controls.append(button)
        return button

    def action(self, function):
        try:
            return function()
        except Exception as exc:
            self.status.set(f"Could not complete the action. {exc}")
            self.messages.showerror("Video Annotation", str(exc), parent=self.root)
            return False

    def _frame_matches(self):
        if int(self.frame_var.get()) != self.controller.frame:
            raise ValueError("the Frame field changed; press Load frame before saving or tracking")

    def _discard(self):
        return not self.controller.dirty or self.messages.askyesno(
            "Unsaved points", "Discard the current unsaved edits? Saved points remain on disk.", parent=self.root)

    def show(self):
        self.listbox.selection_clear(0, 'end')
        if getattr(self, '_reference_video', None) != self.controller.video:
            self._reference_video = self.controller.video
            labels = self.controller.point_labels
            if labels and not any(label['category'] == self.reference_type_var.get() for label in labels):
                self.reference_type_var.set(labels[0]['category'])
        self.sync_motion_controls()
        c = self.controller
        self.frame_var.set(str(c.frame))
        if hasattr(self, "video_toolbar"):
            self.video_toolbar.set_current(c.video)
        if hasattr(self, "timeline"):
            from video_annotation.common.video import probe_video
            if getattr(self, "_timeline_video", None) != c.video:
                self._timeline_metadata = probe_video(c.video)[0]
                self._timeline_video = c.video
            metadata = self._timeline_metadata
            self._updating_timeline = True
            self.timeline.configure(to=max(0, metadata["number_of_frames"]-1))
            self.timeline.set(c.frame)
            self._updating_timeline = False
        self.title.configure(text=f"{c.video.name}   ·   {c.index + 1} of {len(c.videos)}")
        self.next_button.configure(text="Save & finish" if c.index == len(c.videos) - 1 else "Save & next")
        self.status.set(c.reference_notice or 'On video: ← / → move 10 frames · , / . move 1 · Wheel zooms · Shift-drag pans')
        self.redraw()

    def redraw(self, *, select_new=False):
        c = self.controller
        self.cancel_box()
        kind = self.sync_reference_types()
        selected = [len(c.points)-1] if select_new else self.selected_points()
        self._reference_indices = [i for i, label in enumerate(c.point_labels) if label['category'] == kind]
        self.transform = self.view_transform()
        left, top, dw, dh = self.transform.geometry
        visible = self.mask_visible_var.get() if hasattr(self, "mask_visible_var") else True
        color = self.mask_color_var.get() if hasattr(self, "mask_color_var") else None
        alpha = self.mask_alpha_var.get() if hasattr(self, "mask_alpha_var") else .3
        preview = c.image
        if visible and any(c.patches[i].get('mask') is not None for i in self._reference_indices):
            preview = mask_preview(c.image, [c.points[i] for i in self._reference_indices],
                                   [c.patches[i] for i in self._reference_indices], color=color, alpha=alpha)
        crop = getattr(self.transform, 'slices', (slice(None), slice(None)))
        image = self.Image.fromarray(preview[crop][..., ::-1]).resize((dw, dh), self.Image.Resampling.BILINEAR)
        self.photo = self.ImageTk.PhotoImage(image, master=self.root)
        self.canvas.delete("all")
        self.canvas.create_image(left, top, image=self.photo, anchor="nw")
        from .ui import canvas_label
        rows = []
        for i in self._reference_indices:
            point_id, xy, patch = c.point_ids[i], c.points[i], c.patches[i]
            x, y = self.transform.to_canvas(*xy)
            outline = "#80e0e0" if i in selected else "#ffdc61"
            box = patch.get('bbox_xywh')
            if kind == 'object_center' and box:
                bx, by, bw, bh = box
                bounds = (*self.transform.to_canvas(bx, by), *self.transform.to_canvas(bx+bw, by+bh))
                self.canvas.create_rectangle(*bounds, outline="#112233", width=4)
                self.canvas.create_rectangle(*bounds, outline=outline, width=2)
            elif kind != 'physical':
                rx, ry = patch["radius"] * dw / self.transform.width, patch["radius"] * dh / self.transform.height
                self.canvas.create_oval(x-rx, y-ry, x+rx, y+ry, outline="#112233", width=3)
                self.canvas.create_oval(x-rx, y-ry, x+rx, y+ry, outline=outline, width=1)
            self.canvas.create_oval(x-5, y-5, x+5, y+5, outline="black", width=4)
            self.canvas.create_oval(x-4, y-4, x+4, y+4, outline=outline, width=2)
            canvas_label(self.canvas, x+9, y-9, text=str(point_id), fill=outline, anchor="sw")
            rows.append(f"#{point_id}   ({xy[0]:.0f}, {xy[1]:.0f})" + ("   mask" if patch.get('mask') is not None else ""))
        if tuple(rows) != self.listbox.get(0, 'end'):
            self.listbox.delete(0, 'end')
            if rows:
                self.listbox.insert('end', *rows)
            for row, index in enumerate(self._reference_indices):
                if index in selected:
                    self.listbox.selection_set(row)
                    self.listbox.see(row)
        self.sync_patch_controls()

    def click(self, event):
        if self.controller.busy:
            return
        self.canvas.focus_set()
        point = self.transform.to_source(event.x, event.y)
        kind = self.reference_type_var.get()
        if point is None or kind == 'unassigned':
            return
        if kind == 'object_center':
            self._box_start = point
        else:
            self.controller.add(point, label={'category': kind})
            self.redraw(select_new=True)

    def cancel_box(self, event=None):
        self._box_start = None
        self.canvas.delete('draft_box')

    def box_endpoint(self, event):
        left, top, width, height = self.transform.geometry
        return self.transform.to_source(min(max(event.x, left), left+width-1),
                                        min(max(event.y, top), top+height-1))

    def drag_box(self, event):
        if self._box_start is not None:
            self.canvas.delete('draft_box')
            self.canvas.create_rectangle(*self.transform.to_canvas(*self._box_start),
                *self.transform.to_canvas(*self.box_endpoint(event)), outline='#80e0e0', width=2, tags='draft_box')

    def finish_box(self, event):
        start = self._box_start
        self.cancel_box()
        if start is not None and not self.controller.busy:
            if self.controller.add_box(start, self.box_endpoint(event)):
                self.redraw(select_new=True)
            else:
                self.status.set('Drag between opposite corners to create a box.')

    def setup_viewport(self, toolbar, *, hint=True):
        from .viewport import AnnotationViewport
        self.viewport = AnnotationViewport()
        self.pan_start = None
        for text,command in (('−',lambda:self.zoom_view(1/1.4)),('+',lambda:self.zoom_view(1.4)),('Fit',self.fit_view)):
            self.ttk.Button(toolbar,text=text,command=command,width=4).pack(side='left',padx=2)
        if hint:
            self.ttk.Label(toolbar,text='Wheel to zoom · Shift-drag to pan', style="Muted.TLabel").pack(side='left',padx=6)
        self.canvas.bind('<MouseWheel>',lambda e:self.zoom_view(1.4 if e.delta>0 else 1/1.4,e))
        self.canvas.bind('<Button-4>',lambda e:self.zoom_view(1.4,e))
        self.canvas.bind('<Button-5>',lambda e:self.zoom_view(1/1.4,e))
        for button in ('Button-2','Shift-Button-1'):
            self.canvas.bind('<'+button+'>',self.start_view_pan)
        self.canvas.bind('<B2-Motion>',self.pan_view)
        self.canvas.bind('<Shift-B1-Motion>',self.pan_view)
        for key in ('plus','equal'):
            self.canvas.bind('<'+key+'>',lambda e:self.zoom_view(1.4))
        self.canvas.bind('<minus>',lambda e:self.zoom_view(1/1.4))
        self.canvas.bind('<f>',lambda e:self.fit_view())

    def view_transform(self):
        h,w = self.controller.image.shape[:2]
        cw,ch = max(1,self.canvas.winfo_width()),max(1,self.canvas.winfo_height())
        if hasattr(self,'viewport'):
            return self.viewport.transform(self.controller.image,str(self.controller.video),cw,ch)
        return DisplayTransform(w,h,cw,ch)

    def zoom_view(self,factor,event=None):
        import numpy as np
        anchor = self.transform.to_source(event.x,event.y) if event is not None else None
        self.viewport.zoom = float(np.clip(self.viewport.zoom*factor,1.,64.))
        self.redraw()
        if anchor is not None:
            moved = self.transform.to_source(event.x,event.y)
            if moved is not None:
                self.viewport.center += np.asarray(anchor)-moved
                self.redraw()
        return 'break'

    def fit_view(self):
        self.viewport.key = None
        self.redraw()
        return 'break'

    def start_view_pan(self,event):
        self.canvas.focus_set()
        self.pan_start = (event.x,event.y,self.viewport.center.copy())
        return 'break'

    def pan_view(self,event):
        import numpy as np
        if self.pan_start is not None:
            x,y,center = self.pan_start
            _,_,dw,dh = self.transform.geometry
            self.viewport.center = center-np.array([(event.x-x)*self.transform.width/dw,
                                                    (event.y-y)*self.transform.height/dh])
            self.redraw()
        return 'break'

    def remove_nearest(self, event):
        if self.controller.busy or not self._reference_indices:
            return
        distances = {i: sum((a-b)**2 for a, b in zip(self.transform.to_canvas(*self.controller.points[i]),
                                                     (event.x, event.y))) for i in self._reference_indices}
        selected = min(distances, key=distances.get)
        if distances[selected] <= 15**2:
            self.controller.remove(selected)
            self.listbox.selection_clear(0, 'end')
            self.redraw()

    def remove(self):
        if self.controller.busy:
            return
        selected = self.selected_points()
        if selected:
            self.controller.remove_many(selected)
            self.listbox.selection_clear(0, 'end')
            self.redraw()

    def undo(self):
        self.controller.undo()
        self.show()

    def clear(self):
        if self._reference_indices:
            self.controller.remove_many(self._reference_indices)
            self.redraw()

    def step_frame(self, step):
        if not self.controller.busy:
            last = self._timeline_metadata['number_of_frames'] - 1
            self.frame_var.set(str(max(0, min(last, self.controller.frame + step))))
            self.load_frame()
        return 'break'

    def load_frame(self):
        self.controller.load_frame(int(self.frame_var.get()))
        self.show()

    def seek_frame(self, value):
        if self._updating_timeline or self.controller.busy:
            return
        self.frame_var.set(str(int(round(float(value)))))
        if self._timeline_after is not None:
            self.root.after_cancel(self._timeline_after)
        self._timeline_after = self.root.after(60, self._seek_timeline)

    def _seek_timeline(self):
        self._timeline_after = None
        self.action(self.load_frame)

    def seek_frame_release(self, event=None):
        if self._timeline_after is not None:
            self.root.after_cancel(self._timeline_after)
            self._timeline_after = None
        if not self.controller.busy:
            self._seek_timeline()

    def reference_frame(self, direction):
        frames = self.controller.starts_by_type().get(self.reference_type_var.get(), ())
        choices = [frame for frame in frames if (frame-self.controller.frame)*direction > 0]
        if choices:
            self.frame_var.set(str(min(choices) if direction>0 else max(choices)))
            self.load_frame()

    def processing_videos(self):
        toolbar = getattr(self, "video_toolbar", None)
        return toolbar.processing_videos() if toolbar is not None else tuple(self.controller.videos)

    def select_video(self, video):
        from pathlib import Path
        from numbers import Integral
        index = int(video) if isinstance(video, Integral) else next(
            (i for i, item in enumerate(self.controller.videos) if Path(item).resolve() == Path(video).resolve()), -1)
        if not 0 <= index < len(self.controller.videos):
            raise ValueError("Select a video from the current library")
        if self.controller.busy:
            raise ValueError("Wait for processing to finish before switching videos")
        if index == self.controller.index:
            return True
        for view in (getattr(self, "review", None), getattr(self, "pose_view", None),
                     getattr(self, "mask_review", None)):
            if view is not None and not view.can_leave():
                return False
        sam = getattr(self, "mask_labeler", None)
        if sam is not None and (sam.controller.busy or not sam._discard()):
            return False
        if not self._discard():
            return False
        if getattr(self, "_timeline_after", None) is not None:
            self.root.after_cancel(self._timeline_after)
            self._timeline_after = None
        self.controller.load(index)
        self.show()
        for view in (sam, getattr(self, "review", None), getattr(self, "pose_view", None),
                     getattr(self, "mask_review", None)):
            callback = getattr(view, "video_selected", None)
            if callback is not None:
                if view is sam:
                    callback(self.controller.video, confirm=False)
                else:
                    callback(self.controller.video)
        return True

    def load_saved(self):
        if self._discard():
            self.controller.load(self.controller.index)
            self.show()

    def save(self):
        self._frame_matches()
        reference = self.controller.save()
        from .tapnextpp import ROOT
        path = reference_path(self.controller.video, source_root=getattr(self.controller, 'source_root', None))
        starts = len(set(reference.get('point_frames', [reference['frame']])))
        count = len(reference['points_xy'])
        self.status.set(f"Saved {count} reference{'s' if count != 1 else ''} across {starts} "
                        f"frame{'s' if starts != 1 else ''}  ·  {path.relative_to(ROOT)}")

    def navigate(self, step):
        index = self.controller.index + step
        if hasattr(self, 'video_toolbar') and 0 <= index < len(self.controller.videos):
            return self.select_video(self.controller.videos[index])
        if not self._discard():
            return
        if index == len(self.controller.videos):
            self.controller.finished = True
            self.status.set("Queue complete. Saved references/results remain on disk.")
        elif 0 <= index < len(self.controller.videos):
            self.controller.load(index)
            self.show()

    def save_next(self):
        self.save()
        if self.track_var.get():
            self.start_processing(advance=True)
        else:
            self.advance_video()

    def advance_video(self):
        """Shared completion hook; embedded annotation views may synchronize a host."""
        index = self.controller.index + 1
        if index == len(self.controller.videos):
            self.controller.finished = True
            self.status.set('Saved the final video; queue complete.')
        elif hasattr(self, 'video_toolbar'):
            self.select_video(self.controller.videos[index])
        else:
            self.controller.next()
            self.show()

    def track_saved(self):
        self._frame_matches()
        if self.controller.dirty:
            raise ValueError("save the current point edits before tracking")
        if not reference_path(self.controller.video, source_root=getattr(self.controller, "source_root", None)).is_file():
            raise ValueError("save point references before tracking")
        self.start_processing(advance=False)

    def start_processing(self, advance=False):
        if self.processor is None:
            raise ValueError("no tracker processor configured")
        self._frame_matches()
        self.start_batch("both" if self.overlay_var.get() else "track",
                         videos=(self.controller.video,), advance=advance)

    def render_current_saved(self):
        """Render the displayed video's saved tracks without saving point edits."""
        self.start_batch('render', videos=(self.controller.video,))

    def start_batch(self, mode, *, videos=None, advance=False):
        if self.controller.busy:
            raise ValueError("wait for processing to finish or cancel it first")
        if self.processor is None:
            raise ValueError("no tracker processor configured")
        if mode != 'render' and self.controller.dirty:
            raise ValueError("save the current point edits before processing the saved video queue")
        if mode != 'render':
            self.select_motion(announce=False)
        if mode in ('render', 'both'):
            self.apply_render_settings()
        videos = self.processing_videos() if videos is None else videos
        overlay_fps, max_width = self.overlay_fps, self.max_width
        render_options = deepcopy(getattr(self, "render_options", None))
        processor = self.tracking_processor(for_processing=mode != 'render')
        options = dict(mode=mode, overlay_fps=overlay_fps, max_width=max_width,
                       render_options=render_options, cancel=self.cancel.is_set,
                       progress=lambda message: self.events.put(("progress", message)))
        if mode == "render":
            review = getattr(self, "review", None)
            name = review.track_name.get() if review is not None else 'corrected/points.csv'
            self._launch_job(lambda: processor.process_all(videos, corrected_name=name, **options),
                             message=f"Rendering saved tracks for {len(videos)} video(s).")
            return
        from .model_jobs import plan_tracking, run_tracking
        from .overwrite import confirm_overwrite
        categories = self.tracking_view.selected_categories()
        box_options = (self.processor.backend_options if self.processor.backend == "ostrack"
                       else self.backend_options.get("ostrack"))
        plan = plan_tracking(processor, videos, categories,
                             object_backend=self.tracking_view.objects.get(), ostrack_options=box_options)
        if not plan.jobs:
            raise ValueError("No saved, ready references match these videos and feature types. "
                             "Save references first or change the selection.")
        if not confirm_overwrite(self, plan.conflicts):
            self.status.set("Tracking cancelled. No predictions changed.")
            return
        self._launch_job(lambda: run_tracking(processor, plan, overwrite=bool(plan.conflicts), **options),
                         advance=advance, message=f"Tracking {len(plan.jobs)} job(s) from saved references…")

    def _launch_job(self, function, *, advance=False, message="Processing saved points"):
        if self.controller.busy:
            raise ValueError("processing is already active")
        self.cancel.clear()
        self.controller.busy = True
        for widget in self.controls:
            widget.configure(state="disabled")
        self.cancel_button.configure(state="normal")
        if hasattr(self, "tracking_view"):
            self.tracking_view.cancel.configure(state="normal")
        self.status.set(message)
        def work():
            try:
                self.events.put(("done", (function(), advance)))
            except BaseException as exc:
                message = f"{type(exc).__name__}: {exc}"
                self.events.put(("error", Cancelled(message) if isinstance(exc, Cancelled) else RuntimeError(message)))
        self.worker = threading.Thread(target=work, name="rgb-point-processing", daemon=False)
        self.worker.start()

    def poll(self):
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == "progress":
                    self.status.set(value)
                    continue
                self.controller.busy = False
                for widget in self.controls:
                    widget.configure(state="normal")
                self.tracker_selector.configure(state="readonly")
                self.sync_motion_controls()
                self.cancel_button.configure(state="disabled")
                if hasattr(self, "tracking_view"):
                    self.tracking_view.cancel.configure(state="disabled")
                    self.tracking_view.refresh()
                if self.closing:
                    self._destroy_window()
                    return
                if kind == "done" and self.cancel.is_set():
                    kind, value = "error", Cancelled("cancel requested; current video retained")
                if kind == "error":
                    self.status.set(f"{'Cancelled' if isinstance(value, Cancelled) else 'Failed'}: {value}. Saved references retained; current video unchanged.")
                else:
                    result, advance = value
                    try:
                        self.job_completed(result)
                    except Exception as exc:
                        self.status.set(f"Processing result failed: {exc}. Saved references retained; current video unchanged.")
                        continue
                    if advance:
                        try:
                            self.advance_video()
                        except Exception as exc:
                            self.status.set(f"Processing succeeded, but loading the next video failed: {exc}. Current video retained.")
                            continue
                    self.status.set(f"{'Queue complete. ' if self.controller.finished else ''}Processing finished: {result['output']}")
        except queue.Empty:
            pass
        self.root.after(75, self.poll)

    def job_completed(self, result):
        """Refresh open review pickers after a successful model run."""
        if result.get("results"):
            for view in (self.review, self.mask_review):
                if view is not None and not view.busy and not view.dirty:
                    view.video_selected(self.controller.video)

    def close(self):
        comparison = getattr(self, 'comparison', None)
        if comparison is not None and comparison.busy:
            comparison.cancel_render()
            self.root.after(150, self.close)
            return
        pose = getattr(self, "pose_view", None)
        if pose is not None and pose.busy:
            pose.cancel_processing()
            self.status.set("Cancelling pose refinement before closing; waiting for the active fit/encoder call.")
            self.root.after(100, self.close)
            return
        mask_review = getattr(self, "mask_review", None)
        if mask_review is not None and not mask_review.can_leave():
            return
        sam = getattr(self, "mask_labeler", None)
        if sam is not None:
            if sam.controller.busy:
                sam.cancel.set()
                self.status.set("Cancelling SAM processing before closing; waiting for the active call.")
                self.root.after(100, self.close)
                return
            if not sam.confirm_other_frame_drafts():
                return
            if sam.controller.dirty:
                choice = self.messages.askyesnocancel("Unsaved object mask", "Save the SAM object reference before closing?", parent=self.root)
                if choice is None:
                    return
                if choice:
                    try:
                        sam.save()
                    except Exception as error:
                        self.messages.showerror("Save object mask", str(error), parent=self.root)
                        return
                sam.controller.dirty = False
        review = getattr(self, "review", None)
        if review is not None and not review.can_leave():
            return
        if self.controller.busy:
            self.closing = True
            self.cancel.set()
            self.status.set("Cancelling before closing; waiting for the current tracker/encoder call. Saved references are safe.")
            return
        if self.controller.dirty:
            choice = self.messages.askyesnocancel("Unsaved annotations", "Save current annotation edits before closing?", parent=self.root)
            if choice is None:
                return
            if choice:
                try:
                    self.save()
                except Exception as exc:
                    self.status.set(f"Could not save: {exc}. Window retained.")
                    self.messages.showerror("Save references", str(exc), parent=self.root)
                    return
        self._destroy_window()

    def _destroy_window(self):
        if getattr(self, "_timeline_after", None) is not None:
            self.root.after_cancel(self._timeline_after)
            self._timeline_after = None
        try:
            self._close_point_runtimes()
            pose = getattr(self, "pose_view", None)
            if pose is not None:
                pose.close()
                self.pose_view = None
            mask_review = getattr(self, "mask_review", None)
            if mask_review is not None:
                mask_review.close()
                self.mask_review = None
            sam = getattr(self, "mask_labeler", None)
            if sam is not None:
                tracker = getattr(sam.processor, "tracker", None)
                if tracker is not None:
                    tracker.close()
                    sam.processor.tracker = None
                self.mask_labeler = None
            review = getattr(self, "review", None)
            if review is not None:
                review.close()
                self.review = None
            session = getattr(self, "patch_session", None)
            if session is not None:
                session.close()
                self.patch_session = None
        finally:
            from video_annotation.common.frame_reader import close_frame_readers
            close_frame_readers()
            self.root.destroy()

    def _window_destroyed(self, event):
        if event.widget is self.root:
            self._close_point_runtimes()
            pose = getattr(self, "pose_view", None)
            if pose is not None:
                pose.close()
                self.pose_view = None
            mask_review = getattr(self, "mask_review", None)
            if mask_review is not None:
                mask_review.close()
                self.mask_review = None
            review = getattr(self, "review", None)
            if review is not None:
                review.close()
                self.review = None
            session = getattr(self, "patch_session", None)
            if session is not None:
                session.close()
                self.patch_session = None

    def _close_point_runtimes(self):
        category = getattr(self, '_category_processor', None)
        if category is not None:
            category.close()
        processor = getattr(self, 'processor', None)
        if processor is not None:
            processor.close()

    def run(self):
        self.root.mainloop()
