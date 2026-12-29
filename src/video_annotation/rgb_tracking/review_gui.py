"""Sparse manual point-track correction in the shared annotation notebook."""
from collections import OrderedDict
from copy import deepcopy
from pathlib import Path
import queue
import threading

import numpy as np

try:
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
except ImportError:  # Pure cache/navigation helpers remain usable without Tk.
    tk = ttk = filedialog = messagebox = None

from .annotations import DisplayTransform
from .ui import canvas_label
from .viewport import CanvasNavigation
from .tapnextpp import ROOT, contained_path, video_frames


TAIL_CHOICES = {"Keep original tail": "keep", "Stop track": "stop", "Reconnect to original": "next"}
SAVE_MODES = {"Separate copy": "copy", "Named track": "named"}


def review_sources(folder, boxes=False):
    """Find public model outputs only, excluding correction and materialization trees."""
    if boxes:
        candidates = [folder/"ostrack/tracks.json", *sorted(folder.glob("ostrack/guarded-*/tracks.json")),
                      folder/"categorized/sam31/tracks.json", folder/"categorized/sam21/tracks.json"]
    else:
        candidates = []
        for backend in ("klt-template", "klt-affine", "klt", "tapnextpp", "bootstapir"):
            base = folder/backend
            variants = [base]
            if backend.startswith("klt-"):
                variants.extend(base/model for model in ("adaptive", "homography", "affine", "similarity"))
            for path in variants:
                candidates.extend((path/"points.csv", path/"planar/points.csv", path/"physical/points.csv",
                                   path/"unassigned/points.csv", path/"tracks.json"))
        candidates.extend((folder/"categorized/tracks.json", folder/"categorized/native/planar/points.csv",
                           folder/"categorized/native/physical/points.csv"))
    names = {"klt-template": "KLT template", "klt-affine": "KLT affine", "klt": "KLT",
             "tapnextpp": "TAPNext++", "bootstapir": "Online BootsTAPIR",
             "categorized": "Categorized", "ostrack": "OSTrack"}
    found = {}
    for path in candidates:
        if path.is_file():
            backend, *parts = path.parent.relative_to(folder).parts
            label = " / ".join((names[backend], *parts))
            if backend == "bootstapir" and label in found:
                label += " / " + path.name
            if boxes and backend == "categorized":
                label = "SAM 3.1 boxes" if parts[0] == "sam31" else "SAM 2.1 boxes"
            found[label] = path
    return found


def nearest_frame_index(frames, frame):
    """Find a represented absolute source frame, clamping seeks at the ends."""
    index = int(np.searchsorted(frames, frame))
    if index >= len(frames):
        return len(frames)-1
    if index and frame-frames[index-1] <= frames[index]-frame:
        return index-1
    return index


class FrameCache:
    """Bounded displayed-frame cache; never preload a source video."""

    def __init__(self, video, source, capacity=4, reader=None):
        self.video, self.source = video, source
        self.capacity, self.reader = capacity, reader or video_frames
        self.frames = OrderedDict()
        self.stream, self.next_frame = None, 0
        from ..common.frame_reader import FrameReader
        self.fast_reader = FrameReader(video, source, capacity=capacity) if reader is None else None

    def get(self, frame):
        frame = int(frame)
        if self.fast_reader is not None:
            return self.fast_reader.get(frame)
        if frame not in self.frames:
            if self.stream is None or frame < self.next_frame:
                if self.stream is not None:
                    self.stream.close()
                self.stream = self.reader(self.video, frame, source=self.source)
                self.next_frame = frame
            while self.next_frame <= frame:
                image = next(self.stream, None)
                if image is None:
                    raise ValueError(f"Cannot decode source frame {frame}")
                self.next_frame += 1
            if image.shape[:2] != (self.source["height"], self.source["width"]):
                raise ValueError("Decoded frame differs from the displayed track geometry")
            self.frames[frame] = image
            if len(self.frames) > self.capacity:
                self.frames.popitem(last=False)
        self.frames.move_to_end(frame)
        return self.frames[frame]

    def clear(self):
        self.frames.clear()
        if self.fast_reader is not None:
            self.fast_reader.close()
        if self.stream is not None:
            self.stream.close()
            self.stream = None


class TrackReview(ttk.Frame if ttk is not None else object):
    """Review/correct existing predictions without changing their original CSV."""

    boxes = False
    edit_tip = "Click or drag to place a point. Corrections are saved separately."

    def __init__(self, parent, owner):
        if ttk is None:
            raise RuntimeError("Track review needs the existing Tk annotation runtime")
        super().__init__(parent, padding=6)
        from PIL import Image, ImageTk
        self.owner, self.Image, self.ImageTk = owner, Image, ImageTk
        self.model = self.cache = self.preview_data = self.pose_data = None
        self.last_saved_path = None
        self.frame_index, self.drag_xy = 0, None
        self.busy = self.closed = self.loading = False
        self.controls, self.anchor_frames = [], []
        self.cancel, self.events = threading.Event(), queue.Queue()
        self.worker = self._poll_after = self._seek_after = None
        self.path_var = tk.StringVar(value="Choose a model or browse a saved track file.")
        self.sources, self.feature_ids = {}, {}
        self.source_var, self.feature_var = tk.StringVar(), tk.StringVar()
        self.loaded_source = ""
        self.point_var, self.frame_var = tk.StringVar(), tk.StringVar(value="0")
        self.step_var, self.trail_var = tk.StringVar(value="16"), tk.StringVar(value="30")
        self.x_var, self.y_var = tk.StringVar(), tk.StringVar()
        self.visible_var = tk.BooleanVar(value=True)
        self.show_trail, self.only_selected = tk.BooleanVar(value=True), tk.BooleanVar(value=False)
        self.auto_advance, self.advance_var = tk.BooleanVar(value=False), tk.StringVar(value="1")
        self.show_pose = tk.BooleanVar(value=False)
        self.reacquire_var = tk.StringVar(value=f"{getattr(getattr(owner, 'processor', None), 'reacquire_seconds', .5):g}")
        self.tail_var, self.join_var = tk.StringVar(value="Keep original tail"), tk.StringVar()
        self.save_mode = tk.StringVar(value="Named track")
        self.track_name = tk.StringVar(value="corrected/points.csv")
        self.master_dir = tk.StringVar(value=str(ROOT/"data/pseudo-ground-truths/point_tracks"))
        self.render_dir = tk.StringVar(value=str(ROOT/"outputs/videos/point_tracks"))
        self.ready_dir = tk.StringVar(value=str(ROOT/"data/pseudo-ground-truths/point_tracks_ready"))
        self._shortcut_bindings, self._shortcut_widgets = [], []
        self.status = tk.StringVar(value=self.edit_tip)

        load = ttk.Frame(self)
        load.pack(fill="x")
        ttk.Label(load, text="Model", style="Section.TLabel").pack(side="left")
        self.source_picker = ttk.Combobox(load, textvariable=self.source_var, width=26, state="readonly")
        self.source_picker.pack(side="left", padx=5)
        self.control(self.source_picker, "readonly")
        self.source_picker.bind("<<ComboboxSelected>>", lambda event: self.action(self.load_current))
        self.button(load, "Reload", self.load_current)
        self.version_var = tk.StringVar()
        self.versions = {}
        ttk.Label(load, text="Version", style="Section.TLabel").pack(side="left", padx=(8, 2))
        self.version_picker = ttk.Combobox(load, textvariable=self.version_var, width=14, state="readonly")
        self.version_picker.pack(side="left", padx=4)
        self.control(self.version_picker, "readonly")
        self.version_picker.bind("<<ComboboxSelected>>", lambda event: self.action(self.select_version))
        self.button(load, "Browse…", self.browse)
        self.button(load, "Jump guard…", self.jump_guard)
        self.track_caption = ttk.Label(load, text="Choose saved tracks to review", style="Muted.TLabel",
                                       anchor="e", width=1)
        self.track_caption.pack(side="right", fill="x", expand=True, padx=8)
        from .ui import CollapsibleFrame
        footer = ttk.Frame(self)
        footer.pack(side='bottom', fill='x')
        advanced = CollapsibleFrame(footer, text='Correction, display and export options', expanded=False)
        advanced.pack(fill='x', pady=(2, 5))
        ttk.Label(advanced.body, textvariable=self.path_var, wraplength=980).pack(anchor='w', pady=4)
        policy = ttk.Frame(advanced.body)
        policy.pack(fill="x", pady=4)
        grace_label = ttk.Label(policy, text="Reacquisition grace (seconds):")
        grace_label.pack(side="left")
        self.grace_entry = self.entry(policy, self.reacquire_var, 7, self.apply_reacquisition_policy)
        self.button(policy, "Apply grace", self.apply_reacquisition_policy)
        ttk.Label(policy, text="Bounded tracks only · default 0.5 · TAP keeps reappearances").pack(side="left", padx=7)
        tooltip = getattr(owner, "parameter_tooltip", None)
        if tooltip is not None:
            for widget in (grace_label, self.grace_entry):
                tooltip(widget, "reacquire_seconds", help_text="Grace applies to bounded KLT/planar tracks in source seconds. TAP retains native reappearances; explicit Stop/End still cuts any track. Click the source video to add a manual recovery anchor.")
        seek = ttk.Frame(self)
        seek.pack(fill="x", pady=4)
        if not self.boxes:
            ttk.Label(seek, text="Type", style="Section.TLabel").pack(side="left")
            self.feature_picker = ttk.Combobox(seek, textvariable=self.feature_var, width=17, state="readonly")
            self.feature_picker.pack(side="left", padx=(5, 10))
            self.control(self.feature_picker, "readonly")
            self.feature_picker.bind("<<ComboboxSelected>>", lambda event: self.action(self.select_type))
        ttk.Label(seek, text="Track ID", style="Section.TLabel").pack(side="left")
        self.points = ttk.Combobox(seek, textvariable=self.point_var, width=5, state="readonly")
        self.points.pack(side="left", padx=4)
        self.control(self.points, "readonly")
        self.points.bind("<<ComboboxSelected>>", lambda event: self.action(self.select_track))
        self.button(seek, "Track start", self.track_start)
        ttk.Label(seek, text="Frame").pack(side="left", padx=(10, 0))
        self.entry(seek, self.frame_var, 6, lambda: self.seek(int(self.frame_var.get())))
        self.button(seek, "Go", lambda: self.seek(int(self.frame_var.get())))
        self.button(seek, "← Back", lambda: self.step(-1))
        self.button(seek, "Next →", lambda: self.step(1))
        ttk.Label(seek, text="Step").pack(side="left", padx=(8, 2))
        self.entry(seek, self.step_var, 4)
        navigation = ttk.Frame(self)
        navigation.pack(fill="x", pady=(0, 4))
        self.slider = ttk.Scale(navigation, from_=0, to=1, command=self.slider_changed)
        self.slider.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self.control(self.slider)

        body = ttk.Panedwindow(self, orient="horizontal")
        body.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(body, width=480, height=280, background="#19232c", highlightthickness=0)
        self.canvas.configure(takefocus=True)
        body.add(self.canvas, weight=1)
        self.canvas.bind("<Configure>", lambda event: self.action(self.redraw))
        self.canvas.bind("<Button-1>", lambda event: self.action(lambda: self.press(event)))
        self.canvas.bind("<B1-Motion>", lambda event: self.action(lambda: self.motion(event)))
        self.canvas.bind("<ButtonRelease-1>", lambda event: self.action(lambda: self.release(event)))
        self.navigation = CanvasNavigation(self, navigation)
        from .ui import ScrollableFrame
        inspector = ScrollableFrame(body)
        inspector.canvas.configure(width=310, height=280)
        body.add(inspector, weight=0)
        side = ttk.Frame(inspector.body, padding=(7, 0))
        side.pack(fill="both", expand=True)
        scope = ttk.Frame(side)
        scope.pack(fill="x")
        for text, single in (("All in type", False), ("Single track", True)):
            radio = ttk.Radiobutton(scope, text=text, variable=self.only_selected, value=single,
                                    command=self.view_changed)
            radio.pack(side="left")
            self.control(radio)
        advance = ttk.Frame(side)
        advance.pack(fill="x", pady=(0, 6))
        self.advance_check = ttk.Checkbutton(advance, text="Auto-advance", variable=self.auto_advance,
                                             command=self.update_advance_controls)
        self.advance_check.pack(side="left")
        self.control(self.advance_check)
        self.advance_entry = self.entry(advance, self.advance_var, 4)
        ttk.Label(advance, text="frames").pack(side="left")
        self.update_advance_controls()
        if tooltip is not None:
            tooltip(self.advance_check, "auto_advance", help_text="In Single track, move forward this many source frames after placing a point or box. The last frame stays open.")
        ttk.Label(side, text="Manual anchors", style="Section.TLabel").pack(anchor="w")
        self.anchors = tk.Listbox(side, width=27, height=6, exportselection=False,
                                  selectmode="extended", activestyle="dotbox", takefocus=True)
        self.anchors.pack(fill="both", expand=True, pady=4)
        self.control(self.anchors)
        self.anchors.bind("<<ListboxSelect>>", lambda event: self.action(self.anchor_selected))
        point_controls = ttk.Frame(side)
        point_controls.pack(side='bottom', fill='x')
        row = ttk.Frame(point_controls)
        row.pack(fill="x")
        self.button(row, "Delete anchor", self.delete_anchor)
        self.button(row, "Undo", self.undo)
        visibility = ttk.Frame(point_controls)
        visibility.pack(fill="x")
        self.button(visibility, "Mark visible", lambda: self.mark_anchors_visible(True))
        self.button(visibility, "Mark occluded", lambda: self.mark_anchors_visible(False))
        ttk.Label(point_controls, text="Ctrl or Shift to select several.\nDelete removes selected anchors.", style="Muted.TLabel").pack(anchor="w", pady=4)
        xy = ttk.Frame(point_controls)
        xy.pack(fill="x", pady=6)
        ttk.Label(xy, text="X:").pack(side="left")
        self.entry(xy, self.x_var, 8, self.set_numeric)
        ttk.Label(xy, text="Y:").pack(side="left")
        self.entry(xy, self.y_var, 8, self.set_numeric)
        visible = ttk.Checkbutton(point_controls, text="Visible (unchecked = occluded)", variable=self.visible_var,
                                  command=lambda: self.action(self.set_numeric))
        visible.pack(anchor="w")
        self.control(visible)
        self.button(point_controls, "Set anchor at X/Y", self.set_numeric, side="top")
        ttk.Label(point_controls, text="Cyan original   ·   Amber corrected\nCtrl+S to save   ·   Ctrl+Z to undo", style="Muted.TLabel").pack(anchor="w", pady=8)
        self.button(point_controls, "Delete track", self.delete_track, side="top")
        self.anchors.pack_forget()
        self.anchors.pack(fill='both', expand=True, pady=4)

        tail = ttk.Frame(advanced.body)
        tail.pack(fill="x", pady=5)
        ttk.Label(tail, text="After last manual label:").pack(side="left")
        self.tail = ttk.Combobox(tail, textvariable=self.tail_var, values=tuple(TAIL_CHOICES), state="readonly", width=23)
        self.tail.pack(side="left", padx=4)
        self.control(self.tail, "readonly")
        self.tail.bind("<<ComboboxSelected>>", lambda event: self.action(self.refresh_preview))
        reconnect = ttk.Frame(advanced.body)
        reconnect.pack(fill="x", pady=(0, 3))
        ttk.Label(reconnect, text="Reconnect frame (all points; blank = next valid):").pack(side="left")
        self.entry(reconnect, self.join_var, 8, self.refresh_preview)
        self.button(reconnect, "Suggest last + N", self.suggest_join)
        view = ttk.Frame(advanced.body)
        view.pack(fill="x", pady=4)
        trail = ttk.Checkbutton(view, text="Recent trail", variable=self.show_trail, command=lambda: self.action(self.redraw))
        trail.pack(side="left", padx=(0, 8))
        self.control(trail)
        if not self.boxes:
            pose_view = ttk.Checkbutton(view, text='Patch pose (warped circle + arrow)', variable=self.show_pose,
                                       command=lambda: self.action(self.toggle_pose))
            pose_view.pack(side='left', padx=(0, 8)); self.control(pose_view)
        ttk.Label(view, text="Trail frames:").pack(side="left")
        self.entry(view, self.trail_var, 6, self.redraw)
        self.button(view, "Update view", self.redraw)
        ttk.Label(view, text="← / →  Step    , / .  One frame    Home / End  First or last frame", style="Muted.TLabel").pack(side="left", padx=8)
        save_options = ttk.Frame(advanced.body)
        save_options.pack(fill="x", pady=3)
        ttk.Label(save_options, text="Save mode:").pack(side="left")
        modes = ttk.Combobox(save_options, textvariable=self.save_mode, values=tuple(SAVE_MODES), state="readonly", width=18)
        modes.pack(side="left", padx=4)
        self.control(modes, "readonly")
        ttk.Label(save_options, text="Relative track name:").pack(side="left", padx=(8, 2))
        self.entry(save_options, self.track_name, 29)
        ttk.Label(save_options, text="Used by Named track and batch outputs").pack(side="left", padx=5)
        actions = ttk.Frame(footer)
        actions.pack(fill="x", pady=4)
        both = self.button(actions, "Save both versions", lambda: self.save(both=True))
        both.configure(style="Primary.TButton")
        if tooltip is not None:
            tooltip(both, "save_both", help_text="Save editable corrections between anchors plus a separate copy with less jitter. Manual anchors stay fixed.")
        self.button(actions, "Save corrections", self.save)
        self.button(actions, "Save as…", self.save_as)
        self.button(actions, "Render selected MP4", self.render)
        self.source_speed = tk.BooleanVar(value=True)
        speed = ttk.Checkbutton(actions, text="Source speed", variable=self.source_speed)
        speed.pack(side="left", padx=4)
        self.control(speed)
        self.cancel_button = ttk.Button(actions, text="Cancel task", command=self.cancel.set, state="disabled")
        self.cancel_button.pack(side="left", padx=4)
        ttk.Label(actions, text="← / →   Step     , / .   One frame", style="Muted.TLabel").pack(side="right", padx=6)
        show_batch = tk.BooleanVar(value=False)
        batch_toggle = ttk.Checkbutton(advanced.body, text='Show batch render / export tools', variable=show_batch)
        batch_toggle.pack(anchor='w', pady=3)
        self.control(batch_toggle)
        batch = ttk.LabelFrame(advanced.body, text="Batch named tracks", padding=(5, 2))
        for title, variable in (("Master source:", self.master_dir), ("Render folder (outputs):", self.render_dir),
                                ("Ready dataset (data):", self.ready_dir)):
            row = ttk.Frame(batch)
            row.pack(fill="x")
            ttk.Label(row, text=title, width=24).pack(side="left")
            entry = self.entry(row, variable, 52)
            entry.pack_configure(fill="x", expand=True)
            self.button(row, "Browse…", lambda value=variable, label=title: self.choose_folder(value, label))
        batch_actions = ttk.Frame(batch)
        batch_actions.pack(fill="x")
        self.button(batch_actions, "Render named tracks", lambda: self.batch_output("render"))
        self.button(batch_actions, "Export ready tracks", lambda: self.batch_output("export"))
        ttk.Label(batch_actions, text="Uses saved named tracks").pack(side="left", padx=8)
        status_label = ttk.Label(footer, textvariable=self.status, wraplength=1100)
        status_label.pack(fill="x", pady=4)
        def toggle_batch():
            if show_batch.get():
                batch.pack(fill='x', pady=3)
            else:
                batch.pack_forget()
        batch_toggle.configure(command=toggle_batch)
        # Pack the expanding image last so fixed controls retain their space
        # even when the side panel requests a taller minimum than the window.
        body.pack_forget()
        body.pack(fill="both", expand=True)
        self.install_shortcuts()
        self._poll_after = self.after(75, self.poll)
        self.bind("<Destroy>", lambda event: self.close() if event.widget is self else None, add="+")

    def control(self, widget, state="normal"):
        self.controls.append((widget, state))

    def button(self, parent, text, function, side="left"):
        button = ttk.Button(parent, text=text, width=0, command=lambda: self.action(function))
        button.pack(side=side, padx=3, pady=2)
        self.control(button)
        return button

    def entry(self, parent, variable, width, function=None):
        entry = ttk.Entry(parent, textvariable=variable, width=width)
        entry.pack(side="left", padx=3)
        if function is not None:
            entry.bind("<Return>", lambda event: self.action(function))
        self.control(entry)
        return entry

    def action(self, function):
        try:
            return function()
        except Exception as error:
            self.status.set(f"Failed: {error}.")

    def install_shortcuts(self):
        """A removable per-view tag runs before widget defaults, never bind_all."""
        self._shortcut_tag = f"PointTrackReviewKeys_{id(self)}"
        widgets, pending = [], [self]
        while pending:
            widget = pending.pop()
            widgets.append(widget)
            pending.extend(widget.winfo_children())
        for name in ("notebook", "root"):
            widget = getattr(self.owner, name, None)
            if widget is not None and widget not in widgets:
                widgets.append(widget)
        for widget in widgets:
            widget.bindtags((self._shortcut_tag, *widget.bindtags()))
        self._shortcut_widgets = widgets
        for sequence, command in (("<Left>", "previous"), ("<Right>", "next"),
                                  ("<comma>", "frame_back"), ("<period>", "frame_forward"),
                                  ("<Control-s>", "save"), ("<Control-z>", "undo"),
                                  ("<Delete>", "delete"), ("<BackSpace>", "delete"),
                                  ("<Home>", "first"), ("<End>", "last")):
            identity = self.bind_class(self._shortcut_tag, sequence, lambda event, action=command: self.shortcut(event, action))
            self._shortcut_bindings.append((sequence, identity))

    def shortcut(self, event, command):
        if self.closed or self.busy or self.model is None or getattr(self.owner.controller, "busy", False):
            return None
        notebook = getattr(self.owner, "notebook", None)
        if notebook is not None and notebook.select() != str(getattr(self.owner, getattr(self, 'review_tab_attribute', 'review_frame'))):
            return None
        if not self.winfo_ismapped():
            return None
        if event.widget.winfo_class() in ("Entry", "TEntry", "Text", "Combobox", "TCombobox", "Spinbox", "TSpinbox"):
            return None
        commands = {"previous": lambda: self.step(-1), "next": lambda: self.step(1),
                    "frame_back": lambda: self.seek(int(self.frame_var.get()) - 1),
                    "frame_forward": lambda: self.seek(int(self.frame_var.get()) + 1),
                    "save": self.save, "undo": self.undo,
                    "delete": lambda: self.delete_anchor(current_only=event.widget is not getattr(self, "anchors", None)),
                    "first": lambda: self.seek(int(self.model.frames[0])),
                    "last": lambda: self.seek(int(self.model.frames[-1]))}
        self.action(commands[command])
        return "break"

    def require_idle(self):
        if self.busy or getattr(self.owner.controller, "busy", False):
            raise ValueError("Wait for processing or cancel it first")

    def require_model(self):
        self.require_idle()
        if self.model is None:
            raise ValueError("Load a model track or browse a JSON or CSV file first")
        return self.model

    def tail_options(self):
        tail = TAIL_CHOICES[self.tail_var.get()]
        join = int(self.join_var.get()) if self.join_var.get().strip() and tail == "next" else None
        return tail, join

    @property
    def dirty(self):
        if self.model is None:
            return False
        try:
            tail, join = self.tail_options()
        except ValueError:
            return True
        if hasattr(self, "reacquire_var"):
            try:
                if float(self.reacquire_var.get()) != self.model.reacquire_seconds:
                    return True
            except ValueError:
                return True
        return self.model.dirty or (tail, join) != (self.model.tail, self.model.join_frame)

    def can_leave(self):
        if self.busy:
            self.cancel.set()
            self.status.set("Cancelling output task; wait for it to finish, then retry leaving.")
            return False
        if self.dirty:
            if not messagebox.askyesno("Unsaved track corrections", "Discard unsaved track corrections? Saved tracks remain unchanged.", parent=self, default="no"):
                return False
            self.load_path(self.last_saved_path, confirm=False)
        return True

    def load_current(self):
        self.require_idle()
        requested = self.source_var.get()
        self.source_var.set(self.loaded_source)
        if self.can_leave():
            return self.video_selected(self.owner.controller.video, preferred=requested)

    def select_version(self):
        model = self.require_model()
        requested = self.versions[self.version_var.get()]
        self.version_var.set(next(k for k, p in self.versions.items() if p == self.last_saved_path))
        if requested == self.last_saved_path or not self.can_leave():
            return
        frame, point = int(model.frames[self.frame_index]), self.selected_point()[0]
        # Preserve a browsed or named pair when comparing it with Original.
        family = self.versions if requested == self.versions["Original"] else None
        self.load_path(requested, confirm=False, family=family)
        if point in self.type_ids:
            self.point_var.set(str(point))
        self.seek(frame)

    def video_selected(self, video, *, preferred=None):
        """Follow the shared video browser without leaving stale tracks visible."""
        from ..common.source_paths import video_key
        from .review_versions import correction_for
        folder = ROOT/"data/pseudo-ground-truths/point_tracks"/video_key(video)
        self.versions = {}
        self.version_var.set("")
        self.version_picker.configure(values=())
        self.sources = review_sources(folder, self.boxes)
        self.source_picker.configure(values=tuple(self.sources))
        preferred = preferred or self.loaded_source
        self.loaded_source = preferred if preferred in self.sources else next(iter(self.sources), "")
        self.source_var.set(self.loaded_source)
        if self.cache is not None:
            self.cache.clear()
        self.model = self.cache = self.pose_data = self.preview_data = self.last_saved_path = None
        self.feature_ids = {}
        self.sync_tracks()
        self._anchor_point_id = None
        self.anchor_frames = []
        self.anchors.delete(0, 'end')
        self.canvas.delete('all')
        self.path_var.set(f'Selected: {Path(video).name}')
        self.track_caption.configure(text="Choose saved tracks to review")
        if self.loaded_source:
            base = self.sources[self.loaded_source]
            name = self.track_name.get().strip()
            if not name or name == "corrected/tracks.json":
                name = "corrected/points.csv"
            def load_saved():
                try:
                    path = correction_for(base, name)
                    if path != base:
                        return self.load_path(path, confirm=False)
                except (OSError, ValueError, KeyError) as error:
                    self.load_path(base, confirm=False)
                    self.status.set(f"Showing original. Could not load saved corrections. {error}")
                    return
                self.load_path(base, confirm=False)
            self.action(load_saved)
            return self.model is not None
        kind = "box" if self.boxes else "point"
        self.status.set(f"No {kind} tracks yet. Run tracking for this video, or browse a saved track file.")
        return False

    def jump_guard(self):
        from .jump_guard_gui import show_jump_guard
        show_jump_guard(self)

    def browse(self):
        filename = filedialog.askopenfilename(parent=self, title="Open original or corrected tracks",
            initialdir=ROOT/"data/pseudo-ground-truths/point_tracks", filetypes=[("Tracks", "*.json *.csv")])
        if filename:
            self.load_path(filename)

    def load_path(self, path, *, confirm=True, family=None):
        if self.busy or getattr(self.owner.controller, "busy", False):
            raise ValueError("Wait for processing or cancel it first")
        if confirm and not self.can_leave():
            return
        from .manual_tracks import TrackEdits
        from .labeler import REFERENCE_TYPES
        from .render import _point_categories
        from .video_geometry import display_rotation
        from video_annotation.common.video import probe_video
        path = contained_path(path, "data")
        factory = getattr(self, 'model_factory', TrackEdits)
        model = factory(path)
        if factory is TrackEdits and model.metadata.get('object_geometry') == 'axis-aligned box':
            from video_annotation.mask_tracking.box_manual_tracks import BoxTrackEdits
            model = BoxTrackEdits(path)
        if not model.has_saved_policy:
            model.set_reacquire_seconds(getattr(getattr(self.owner, "processor", None), "reacquire_seconds", .5))
        source = probe_video(model.video)[0]
        if (source["width"], source["height"]) != (model.width, model.height):
            raise ValueError("Track and displayed source-video dimensions differ")
        if display_rotation(source) != display_rotation(model.metadata):
            raise ValueError("Track and source-video display rotations differ")
        groups = {}
        for identity, category in _point_categories(model.metadata).items():
            group = "Object" if self.boxes else REFERENCE_TYPES[category]
            groups.setdefault(group, []).append(identity)
        from .review_versions import review_versions
        name = self.track_name.get().strip() or "corrected/points.csv"
        if name == "corrected/tracks.json" and path.suffix.lower() == ".csv":
            name = "corrected/points.csv"
        versions = family or review_versions(model, name)
        cache = FrameCache(model.video, source)
        try:
            cache.get(int(model.frames[0]))
        except BaseException:
            cache.clear()
            raise
        if self.cache is not None:
            self.cache.clear()
        self.model, self.cache, self.last_saved_path = model, cache, path
        if path.suffix.lower() == '.json' and self.track_name.get() == 'corrected/points.csv':
            self.track_name.set('corrected/tracks.json')
        elif path.suffix.lower() == '.csv' and self.track_name.get() == 'corrected/tracks.json':
            self.track_name.set('corrected/points.csv')
        self.pose_data = None
        if self.show_pose.get():
            self.load_pose_preview()
        self.reacquire_var.set(f"{model.reacquire_seconds:g}")
        if self._seek_after is not None:
            self.after_cancel(self._seek_after)
            self._seek_after = None
        self.loading = True
        self.versions = versions
        self.version_picker.configure(values=tuple(versions))
        version = next(k for k, p in versions.items() if p == path)
        self.version_var.set(version)
        self.loaded_source = next((label for label, base in self.sources.items() if base == versions['Original']), "")
        self.source_var.set(self.loaded_source)
        self.feature_ids = groups
        self.point_var.set("")
        self.sync_tracks()
        self.tail_var.set(next(title for title, value in TAIL_CHOICES.items() if value == model.tail))
        self.join_var.set("" if model.join_frame is None else str(model.join_frame))
        self.slider.configure(from_=int(model.frames[0]), to=int(model.frames[-1]))
        self.loading = False
        def short_path(file):
            return file.relative_to(ROOT) if file.is_relative_to(ROOT) else file.name
        self.path_var.set(f"Opened: {short_path(path)}\nOriginal: {short_path(versions['Original'])}")
        self.track_caption.configure(text=model.video.name)
        self.preview_data = model.preview(tail=model.tail, join_frame=model.join_frame)
        self.track_start()
        tip = "Smoothed preview. Switch to Interpolated to edit anchors." if version == "Smoothed" else self.edit_tip
        if self.boxes and model.metadata.get("tracker") == "categorized":
            tip += " Box edits leave the original masks intact."
        self.status.set(tip + " " + model.status)

    def sync_tracks(self):
        """Filter choices only. Hidden categories stay in the correction model."""
        groups = self.feature_ids
        if not self.boxes:
            self.feature_picker.configure(values=tuple(groups))
        if self.feature_var.get() not in groups:
            self.feature_var.set(next(iter(groups), ""))
        ids = groups.get(self.feature_var.get(), ())
        self.type_ids = [i for i in ids if i not in self.model.deleted_ids] if self.model else []
        choices = tuple(map(str, self.type_ids))
        self.points.configure(values=choices)
        if self.point_var.get() not in choices:
            self.point_var.set(choices[0] if choices else "")

    def select_type(self):
        self.sync_tracks()
        self.select_track()

    def select_track(self):
        self.require_model()
        self.canvas.focus_set()
        _, column = self.selected_point()
        frame = int(self.model.frames[self.frame_index])
        if column is not None:
            frame = max(frame, int(self.model.query_frames[column]))
        self.seek(frame)

    def track_start(self):
        model = self.require_model()
        _, column = self.selected_point()
        self.seek(model.frames[0] if column is None else model.query_frames[column])

    def view_changed(self):
        self.update_advance_controls()
        self.canvas.focus_set()
        self.action(self.redraw)

    def update_advance_controls(self):
        enabled = self.only_selected.get()
        self.advance_check.configure(state="normal" if enabled else "disabled")
        self.advance_entry.configure(state="normal" if enabled and self.auto_advance.get() else "disabled")

    def visible_columns(self):
        if self.only_selected.get():
            _, column = self.selected_point()
            return [] if column is None else [column]
        ids = set(getattr(self, "type_ids", self.model.point_ids))
        return [column for column, identity in enumerate(self.model.point_ids) if identity in ids]

    def selected_point(self):
        if not self.point_var.get():
            return None, None
        identity = int(self.point_var.get())
        return identity, self.model.point_ids.index(identity)

    def positive_int(self, variable, name):
        value = int(variable.get())
        if value < 1:
            raise ValueError(f"{name} must be positive")
        return value

    def seek(self, frame):
        model = self.require_model()
        self.frame_index = nearest_frame_index(model.frames, int(frame))
        self.drag_xy = None
        self.loading = True
        self.frame_var.set(str(int(model.frames[self.frame_index])))
        self.slider.set(int(model.frames[self.frame_index]))
        self.loading = False
        self.point_changed()

    def step(self, direction):
        self.require_model()
        self.seek(int(self.model.frames[self.frame_index]) + direction*self.positive_int(self.step_var, "Step"))

    def slider_changed(self, value):
        if self.loading or self.model is None or self.busy:
            return
        if self._seek_after is not None:
            self.after_cancel(self._seek_after)
        self._seek_after = self.after(60, lambda: self.action(lambda: self.seek(int(round(float(value))))))

    def point_changed(self):
        self.require_model()
        _, column = self.selected_point()
        if column is None:
            self.x_var.set("")
            self.y_var.set("")
            self.sync_anchors()
            self.redraw()
            return
        xy, visible, labels = self.preview_data
        self.x_var.set(f"{xy[self.frame_index, column, 0]:.3f}")
        self.y_var.set(f"{xy[self.frame_index, column, 1]:.3f}")
        self.visible_var.set(bool(visible[self.frame_index, column]))
        self.sync_anchors()
        self.redraw()

    def sync_anchors(self, selected_frames=None, active_frame=None):
        """Retain source-frame selections across preview/list refreshes."""
        identity, _ = self.selected_point()
        if identity is None:
            self.anchor_frames = []
            self.anchors.delete(0, "end")
            return
        same_point = getattr(self, "_anchor_point_id", None) == identity
        old_frames = self.anchor_frames
        if selected_frames is None and same_point:
            selected_frames = [old_frames[int(index)] for index in self.anchors.curselection()
                               if int(index) < len(old_frames)]
        if active_frame is None and same_point and old_frames:
            index = int(self.anchors.index("active"))
            active_frame = old_frames[index] if index < len(old_frames) else None
        selection_anchor = None
        if same_point and old_frames:
            index = int(self.anchors.index("anchor"))
            selection_anchor = old_frames[index] if index < len(old_frames) else None
        self.anchor_frames = sorted(self.model.anchors.get(identity, {}))
        rows = []
        for frame in self.anchor_frames:
            x, y, visible = self.model.anchors[identity][frame]
            rows.append(f"{frame}: ({x:.1f}, {y:.1f})" + ("" if visible else " occluded"))
        if selected_frames is None:
            selected_frames = [int(self.model.frames[self.frame_index])]
        selected = set(selected_frames) & set(self.anchor_frames)
        # Avoid rebuilding an unchanged Listbox: its native Ctrl/Shift/arrow
        # selection state (including the range anchor) should remain intact.
        if same_point and tuple(self.anchors.get(0, "end")) == tuple(rows):
            current = {old_frames[int(index)] for index in self.anchors.curselection()}
            if current == selected:
                self._anchor_selection = selected
                return
        self._syncing_anchors = True
        try:
            self.anchors.delete(0, "end")
            for index, (frame, row) in enumerate(zip(self.anchor_frames, rows)):
                self.anchors.insert("end", row)
                if frame in selected:
                    self.anchors.selection_set(index)
            if active_frame not in self.anchor_frames:
                active_frame = min(selected, key=lambda frame: abs(frame-int(self.model.frames[self.frame_index]))) if selected else None
            if active_frame is not None:
                self.anchors.activate(self.anchor_frames.index(active_frame))
                self.anchors.see(self.anchor_frames.index(active_frame))
            if selection_anchor not in self.anchor_frames:
                selection_anchor = active_frame
            if selection_anchor is not None:
                self.anchors.selection_anchor(self.anchor_frames.index(selection_anchor))
            self._anchor_point_id, self._anchor_selection = identity, selected
        finally:
            self._syncing_anchors = False

    def anchor_selected(self):
        if self.closed or getattr(self, "_syncing_anchors", False):
            return
        self.require_model()
        selected = self.selected_anchor_frames()
        previous = getattr(self, "_anchor_selection", set())
        self._anchor_selection = set(selected)
        if selected:
            active = self.anchor_frames[int(self.anchors.index("active"))]
            added = set(selected)-previous
            if added:
                # A click's active row can lag its selection event; a Shift
                # range ends at the new frame furthest from the current view.
                frame = max(added, key=lambda value: abs(value-int(self.model.frames[self.frame_index])))
            else:
                frame = active if active in selected else min(selected, key=lambda value: abs(value-int(self.model.frames[self.frame_index])))
            if frame != self.model.frames[self.frame_index]:
                self.seek(frame)

    def selected_anchor_frames(self):
        return [self.anchor_frames[int(index)] for index in self.anchors.curselection()
                if int(index) < len(self.anchor_frames)]

    def refresh_preview(self, *, frame=None):
        model = self.require_model()
        tail, join = self.tail_options()
        self.preview_data = model.preview(tail=tail, join_frame=join)
        self.sync_tracks()
        if frame is None:
            self.point_changed()
        else:
            self.seek(frame)
        if model.status:
            self.status.set(model.status)

    def apply_reacquisition_policy(self, *, announce=True):
        model = self.require_model()
        try:
            seconds = float(self.reacquire_var.get())
        except ValueError as error:
            raise ValueError("Reacquisition grace must be a finite nonnegative number of seconds") from error
        if not np.isfinite(seconds) or seconds < 0:
            raise ValueError("Reacquisition grace must be a finite nonnegative number of seconds")
        model.set_reacquire_seconds(seconds)
        processor = getattr(self.owner, "processor", None)
        if processor is not None:
            processor.reacquire_seconds = seconds
        self.reacquire_var.set(f"{seconds:g}")
        self.refresh_preview()
        if announce:
            self.status.set(f"Reacquisition grace: {seconds:g} source-video seconds. Lost points are hidden; save to keep this policy with the corrected track.")

    def press(self, event):
        self.require_model()
        if self.selected_point()[0] is None:
            return
        self.canvas.focus_set()
        self.drag_xy = self.transform.to_source(event.x, event.y)
        self.redraw()

    def motion(self, event):
        if self.drag_xy is not None:
            self.require_model()
            point = self.transform.to_source(event.x, event.y)
            if point is not None:
                self.drag_xy = point
                self.redraw()

    def release(self, event):
        if self.drag_xy is not None:
            point = self.transform.to_source(event.x, event.y) or self.drag_xy
            self.drag_xy = None
            self.set_anchor(point)

    def set_numeric(self):
        self.set_anchor([float(self.x_var.get()), float(self.y_var.get())], visible=self.visible_var.get())

    def set_anchor(self, point, *, visible=True):
        """Clicks recover hidden predictions. Numeric editing can also mark absence."""
        model = self.require_model()
        identity, _ = self.selected_point()
        frame = int(model.frames[self.frame_index])
        advance = self.advance_frames()
        model.set_anchor(identity, frame, point[0], point[1], visible=bool(visible))
        self.anchor_placed(identity, frame, advance)

    def advance_frames(self):
        if self.only_selected.get() and self.auto_advance.get():
            return self.positive_int(self.advance_var, "Auto-advance")
        return 0

    def anchor_placed(self, identity, frame, advance):
        self.sync_anchors(selected_frames=[frame], active_frame=frame)
        self.refresh_preview(frame=frame + advance if advance else None)
        self.status.set(f"Unsaved anchor on track {identity} at frame {frame}. " + self.model.status)

    def delete_anchor(self, *, current_only=False):
        model = self.require_model()
        identity, _ = self.selected_point()
        current = int(model.frames[self.frame_index])
        frames = [] if current_only else self.selected_anchor_frames()
        frames = frames or [current]
        count = model.remove_anchors(identity, frames)
        remaining = sorted(model.anchors.get(identity, {}))
        closest = min(remaining, key=lambda frame: (abs(frame-current), frame)) if remaining else None
        self.refresh_preview()
        self.sync_anchors(selected_frames=[] if closest is None else [closest], active_frame=closest)
        if closest is not None:
            self.seek(closest)
        self.status.set(f"Removed {count} manual anchor(s). Ctrl+Z restores this batch.")

    def delete_track(self):
        model = self.require_model()
        identity, _ = self.selected_point()
        if identity is None:
            return
        model.delete_track(identity)
        self.drag_xy = None
        self.refresh_preview()
        self.status.set(f"Deleted track {identity} from the corrected copy. Ctrl+Z restores it. Save corrections applies this edit.")

    def mark_anchors_visible(self, visible):
        model = self.require_model()
        frames = self.selected_anchor_frames()
        if not frames:
            raise ValueError("Select one or more manual anchors first")
        identity, _ = self.selected_point()
        count = model.set_anchor_visibility(identity, frames, visible)
        self.refresh_preview()
        self.status.set(f"Marked {count} anchor(s) {'visible' if visible else 'occluded'}. Ctrl+Z restores this batch.")

    def undo(self):
        self.require_model().undo()
        self.refresh_preview()

    def suggest_join(self):
        model = self.require_model()
        anchors = [frame for points in model.anchors.values() for frame in points]
        last = max(anchors) if anchors else int(model.frames[self.frame_index])
        index = nearest_frame_index(model.frames, last+self.positive_int(self.step_var, "Step"))
        self.tail_var.set("Reconnect to original")
        self.join_var.set(str(int(model.frames[index])))
        self.refresh_preview()

    def redraw(self):
        if self.model is None or self.preview_data is None or self.closed:
            return
        frame = int(self.model.frames[self.frame_index])
        image = self.cache.get(frame)
        if getattr(self, 'show_pose', None) is not None and self.show_pose.get() and self.pose_data is not None:
            from video_annotation.pose.overlay import draw_point_pose_rows
            rows = self.pose_preview_rows(frame)
            if rows:
                image = image.copy()  # Keep the decoded source-frame cache immutable.
                options = dict(getattr(self.owner, 'render_options', None) or {}, pose_labels=False)
                draw_point_pose_rows(image, rows, frame, supports=self.pose_data['supports'],
                    source_size=(self.model.width, self.model.height), render_options=options)
        navigation = getattr(self, 'navigation', None)
        self.transform = (navigation.transform(image, str(self.model.video)) if navigation is not None else
            DisplayTransform(self.model.width, self.model.height,
                max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())))
        left, top, width, height = self.transform.geometry
        crop = getattr(self.transform, 'slices', (slice(None), slice(None)))
        self.photo = self.ImageTk.PhotoImage(self.Image.fromarray(image[crop][..., ::-1]).resize((width, height), self.Image.Resampling.BILINEAR), master=self)
        self.canvas.delete("all")
        self.canvas.create_image(left, top, image=self.photo, anchor="nw")
        identity, column = self.selected_point()
        if column is None:
            self.canvas.create_text(8, 8, text=f"Source frame {frame} · all tracks deleted in this type · Ctrl+Z to restore",
                fill="white", anchor="nw", font="TkDefaultFont")
            return
        columns = self.visible_columns()
        xy, visible, labels = self.preview_data
        length = self.positive_int(self.trail_var, "Trail length") if self.show_trail.get() else 0
        first = max(0, self.frame_index-length+1)
        for point_column in columns:
            point_id = self.model.point_ids[point_column]
            selected = point_column == column
            native_visible = getattr(self.model, "original_lifecycle_visible", self.model.original_visible)
            original_visible = native_visible[:, point_column] & visible[:, point_column]
            for values, validity, color in ((self.model.original_xy, original_visible, "#55d6ef"), (xy, visible[:, point_column], "#ffbc4a")):
                dragging = values is xy and selected and self.drag_xy is not None
                if not validity[self.frame_index] and not dragging:
                    continue
                if length:
                    gaps = np.flatnonzero(~validity[first:self.frame_index+1])
                    trail_first = first+int(gaps[-1])+1 if len(gaps) else first
                    for index in range(trail_first+1, self.frame_index+1):
                        if validity[index-1] and validity[index]:
                            self.canvas.create_line(*self.transform.to_canvas(*values[index-1, point_column]),
                                *self.transform.to_canvas(*values[index, point_column]), fill=color, width=2 if selected else 1)
                point = self.drag_xy if dragging else values[self.frame_index, point_column]
                px, py = self.transform.to_canvas(*point)
                radius = (7 if selected else 5) if values is self.model.original_xy else (5 if selected else 3)
                self.canvas.create_oval(px-radius, py-radius, px+radius, py+radius, outline=color, width=2,
                    fill=color if (validity[self.frame_index] or dragging) and values is xy else "")
            if visible[self.frame_index, point_column] or (selected and self.drag_xy is not None):
                point = self.drag_xy if selected and self.drag_xy is not None else xy[self.frame_index, point_column]
                px, py = self.transform.to_canvas(*point)
                canvas_label(self.canvas, px+9, py-9, text=str(point_id), fill="#ffffff", anchor="sw", font="TkDefaultFont")
        origin = labels[self.frame_index, column]
        if getattr(self.model, "metadata", {}).get("review_version") == "smoothed":
            origin = "smoothed"
        canvas_label(self.canvas, 8, 8, text=f"Source frame {frame} · track {identity} · {origin}",
            fill="white", anchor="nw", font="TkDefaultFont")

    def load_pose_preview(self):
        from .track_pose import read_point_pose_tracks
        self.pose_data = read_point_pose_tracks(self.last_saved_path,
            video=self.model.video, source=self.cache.source)

    def toggle_pose(self):
        if self.show_pose.get() and self.model is not None and self.pose_data is None:
            self.load_pose_preview()
        self.redraw()

    def pose_preview_rows(self, frame):
        """Never attach an old fitted patch to a manually moved center."""
        xy, visible, _ = self.preview_data
        selected, _ = self.selected_point()
        result = {}
        for column in self.visible_columns():
            identity = self.model.point_ids[column]
            row = self.pose_data['rows_by_frame'].get(frame, {}).get(identity)
            if row is None or not visible[self.frame_index, column]:
                continue
            if identity == selected and self.drag_xy is not None:
                continue
            center = np.array([row.get('x', float('nan')), row.get('y', float('nan'))], float)
            if np.allclose(center, xy[self.frame_index, column], atol=1e-4, rtol=0):
                result[identity] = row
        return result

    def save(self, output=None, *, both=False):
        model = self.require_model()
        if output is None:
            from .publication import _name
            mode = SAVE_MODES[self.save_mode.get()]
            name = self.track_name.get().strip() if mode == "named" else "manual/points.csv"
            base = model.public_tracks
            output = base.parent / _name(name, json_base=base.suffix.lower() == ".json")
        output = Path(output).expanduser().resolve()
        if getattr(model, "metadata", {}).get("review_version") == "smoothed":
            raise ValueError("Switch to Interpolated to edit or save corrections")
        existing = output if output.exists() else output.with_suffix(".json")
        conflicts = [existing] if output != model.public_input and existing.is_file() else []
        if both:
            from .review_versions import check_smoothed_target, save_smoothed
            from .annotations import sequence_id
            smooth = check_smoothed_target(output)
            if smooth.exists():
                conflicts.append(smooth)
        if conflicts:
            if not messagebox.askyesno(
                    "Replace saved corrections?", "These edits will replace saved versions.",
                    detail="\n".join(map(str, conflicts)) + "\n\nChoose No to keep them and use a new track name.",
                    parent=self, icon="warning", default="no"):
                self.status.set("Save cancelled. Your edits are still open.")
                return None
        self.apply_reacquisition_policy(announce=False)
        tail, join = self.tail_options()
        frame, point = int(model.frames[self.frame_index]), self.selected_point()[0]
        output = model.save(output=output, tail=tail, join_frame=join)
        if both:
            try:
                save_smoothed(output, sequence_id(model.video))
            except Exception as error:
                raise ValueError(f"Interpolated saved, smoothing failed: {error}") from error
        # Reopen the saved artifact so the view and the next save share the
        # same immutable base while retaining the selected source frame/point.
        self.load_path(output, confirm=False)
        if point in self.model.active_point_ids:
            self.point_var.set(str(point))
        self.seek(frame)
        self.status.set(("Saved Interpolated and Smoothed. Choose Version to compare or render." if both
                         else "Saved corrections.") + " " + self.model.status)
        return Path(output)

    def save_as(self):
        model = self.require_model()
        use_json = model.public_input.suffix.lower() == '.json'
        filename = filedialog.asksaveasfilename(parent=self, title="Save edited copy under data",
            initialdir=model.public_tracks.parent/"manual", initialfile="tracks.json" if use_json else "points.csv",
            confirmoverwrite=False, defaultextension=".json" if use_json else ".csv", filetypes=[("Tracks", "*.json *.csv")])
        return self.save(filename) if filename else None

    def render(self):
        model = self.require_model()
        settings = self.render_snapshot()
        if hasattr(self, "source_speed"):
            if self.source_speed.get():
                settings["fps"] = None
            # Review renders a single selected file. Batch render handles separate category views.
            settings["render_options"]["category_videos"] = False
        # Unchanged predictions can render directly; saved corrections preserve
        # fitted H on unchanged rows and invalidate only changed geometry.
        tracks = self.save() if self.dirty else Path(self.last_saved_path or model.input_tracks)
        if tracks is None:
            return
        root = ROOT/"data/pseudo-ground-truths/point_tracks"
        relative = tracks.relative_to(root if tracks.is_relative_to(root) else ROOT/"data")
        output = ROOT/"outputs/videos/point_tracks"/relative.with_suffix(".mp4")
        def work():
            from .render import render_tracks
            return render_tracks(tracks, output, **settings,
                cancel=self.cancel.is_set, progress=lambda message: self.events.put(("progress", message)))
        self.launch_output(work, f"Rendering {output.name}…")

    def render_snapshot(self):
        """Validate the current fields on the Tk thread before saving or rendering."""
        fields = self.owner.capture_render_settings()
        options = deepcopy(fields["render_options"])
        switch = getattr(self, 'show_pose', None)
        if switch is not None:
            options['show_pose'] = bool(switch.get())
        return dict(fps=fields["overlay_fps"], max_width=fields["max_width"], render_options=options)

    def choose_folder(self, variable, title):
        self.require_idle()
        selected = filedialog.askdirectory(parent=self, title=title.rstrip(":"), initialdir=variable.get(), mustexist=False)
        if selected:
            variable.set(selected)

    def batch_output(self, kind):
        self.require_idle()
        master, name = self.master_dir.get().strip(), self.track_name.get().strip()
        if not master or not name:
            raise ValueError("Choose a master source folder and relative track name")
        if kind == "render":
            destination = self.render_dir.get().strip()
            settings = self.render_snapshot()
            def work():
                from .publication import render_named_tracks
                return render_named_tracks(master, name, destination or None, **settings, cancel=self.cancel.is_set,
                    progress=lambda message: self.events.put(("progress", message)))
        else:
            destination = self.ready_dir.get().strip()
            if not destination:
                raise ValueError("Choose a data-local destination for ready tracks")
            def work():
                from .publication import export_ready_tracks
                return export_ready_tracks(master, name, destination, cancel=self.cancel.is_set,
                    progress=lambda message: self.events.put(("progress", message)))
        self.launch_output(work, f"{'Rendering named tracks' if kind == 'render' else 'Exporting ready tracks'}: {name}")

    def launch_output(self, function, status):
        self.require_idle()
        self.busy = True
        self.cancel.clear()
        for widget, _ in self.controls:
            widget.configure(state="disabled")
        self.cancel_button.configure(state="normal")
        self.status.set(status)
        def work():
            try:
                result = function()
                self.events.put(("done", result))
            except BaseException as error:
                self.events.put(("error", f"{type(error).__name__}: {error}"))
        self.worker = threading.Thread(target=work, name="point-review-render", daemon=False)
        self.worker.start()

    def poll(self):
        self._poll_after = None
        if self.closed:
            return
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == "progress":
                    self.status.set(value)
                    continue
                self.busy = False
                for widget, state in self.controls:
                    widget.configure(state=state)
                self.update_advance_controls()
                self.cancel_button.configure(state="disabled")
                if kind == 'done' and value.get('correction_proposal') == 'acceleration_jump_guard':
                    self.load_path(value['output'],confirm=False)
                    self.status.set(f"Proposal saved: {value['affected_tracks']} tracks cut, {value['discarded_samples']} samples removed. {value['output']}")
                    continue
                if kind == "done":
                    path = Path(value["output"])
                    self.status.set(f"Completed: {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path.name}")
                else:
                    self.status.set(f"Output task stopped: {value}. Saved tracks are retained.")
        except queue.Empty:
            pass
        self._poll_after = self.after(75, self.poll)

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.cancel.set()
        for widget in self._shortcut_widgets:
            try:
                widget.bindtags(tuple(tag for tag in widget.bindtags() if tag != self._shortcut_tag))
            except tk.TclError:
                pass
        self._shortcut_widgets.clear()
        for sequence, identity in self._shortcut_bindings:
            self.unbind_class(self._shortcut_tag, sequence)
            self._root().deletecommand(identity)
        self._shortcut_bindings.clear()
        for callback in (self._poll_after, self._seek_after):
            if callback is not None:
                self.after_cancel(callback)
        self._poll_after = self._seek_after = None
        if self.cache is not None:
            self.cache.clear()
