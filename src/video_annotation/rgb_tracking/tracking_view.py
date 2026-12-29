"""Tracking workspace. Select the scope and model without touching source data."""
from .backends import BACKENDS


MODELS = {("Online BootsTAPIR" if key == "bootstapir" else key): key for key in BACKENDS}


class TrackingView:
    """Use the same controls for one video, a hand-picked queue or the library."""

    def __init__(self, parent, owner):
        tk, ttk = owner.tk, owner.ttk
        self.owner = owner
        self.scope = tk.StringVar(value="Current video")
        self.library = tk.StringVar()
        self.model = tk.StringVar()
        self.model_hint = tk.StringVar()
        self.objects = tk.StringVar(value="ostrack")
        self.unassigned = tk.BooleanVar()
        self.auto = "By feature type"
        panel = ttk.Frame(parent, padding=(22, 14))
        panel.pack(fill="both", expand=True)
        ttk.Label(panel, text="Generate model tracks", style="Point.Title.TLabel").pack(anchor="w")
        ttk.Label(panel, text="Save references first. Tracking uses the start frame of each reference.",
                  style="Muted.TLabel").pack(anchor="w", pady=(1, 12))
        def section(title):
            box = ttk.LabelFrame(panel, text=title, padding=(12, 6))
            box.pack(fill="x", pady=(0, 10))
            return box
        def row(parent):
            bar = ttk.Frame(parent)
            bar.pack(fill="x")
            return bar
        def control(widget):
            widget.pack(side="left", padx=(0, 12))
            owner.controls.append(widget)
            return widget
        videos = section("Videos")
        bar = row(videos)
        for text in ("Current video", "Queue", "All videos"):
            control(ttk.Radiobutton(bar, text=text, variable=self.scope, value=text))
        control(ttk.Button(bar, text="Choose videos…", command=self.choose))
        ttk.Label(videos, textvariable=self.library, style="Muted.TLabel", anchor="w", width=1).pack(fill="x", pady=3)
        features = section("Features and models")
        bar = row(features)
        self.features = {}
        for key, title in (("planar", "Planar patches"), ("physical", "3D points"), ("object_center", "Object boxes")):
            self.features[key] = control(ttk.Checkbutton(bar, text=title, variable=owner.category_select_vars[key]))
        self.legacy = control(ttk.Checkbutton(bar, text="Unassigned (legacy)", variable=self.unassigned))
        bar = row(features)
        ttk.Label(bar, text="Model").pack(side="left", padx=(0, 8))
        self.selector = control(ttk.Combobox(bar, textvariable=self.model, values=(self.auto, *MODELS),
                                            state="readonly", width=18))
        self.selector.bind("<<ComboboxSelected>>", lambda _: owner.action(self.select))
        self.box_label = ttk.Label(bar, text="Objects")
        self.box_label.pack(side="left", padx=(0, 6))
        self.box_model = control(ttk.Combobox(bar, textvariable=self.objects, state="readonly", width=10,
                                             values=("ostrack", "sam31", "sam21")))
        self.box_model.bind("<<ComboboxSelected>>", lambda _: self.refresh())
        control(ttk.Button(bar, text="Settings…", command=lambda: owner.notebook.select(owner.render_frame)))
        ttk.Label(features, textvariable=self.model_hint, style="Muted.TLabel",
                  wraplength=800).pack(anchor="w", pady=5)
        ttk.Label(panel, text="Saved model estimates", style="Section.TLabel").pack(anchor="w")
        ttk.Label(panel, text="Workspace  /  data  /  pseudo-ground-truths  /  point_tracks",
                  style="Muted.TLabel", wraplength=840).pack(anchor="w", pady=3)
        bar = row(panel)
        for label, mode in (("Start tracking", "track"), ("Track + render", "both")):
            owner._button(bar, label, lambda mode=mode: self.start(mode)).configure(
                style="Primary.TButton" if mode == "track" else "TButton")
        self.cancel = ttk.Button(bar, text="Cancel run", command=owner.cancel.set, state="disabled")
        self.cancel.pack(side="left", padx=5)
        owner._button(bar, "Render saved tracks…", lambda: owner.notebook.select(owner.comparison_frame))
        ttk.Label(panel, textvariable=owner.status, wraplength=850, padding=(0, 8)).pack(anchor="w")
        owner.video_toolbar.changed = self.update_library
        self.refresh()

    def snapshot(self):
        return dict(scope=self.scope.get(), objects=self.objects.get(), unassigned=self.unassigned.get(),
                    legacy_only=not any(v.get() for v in self.owner.category_select_vars.values()))

    def restore(self, view):
        if view:
            self.scope.set(view['scope'])
            self.objects.set(view['objects'])
            self.unassigned.set(view['unassigned'])
            if view['legacy_only']:
                for choice in self.owner.category_select_vars.values():
                    choice.set(False)
        self.refresh()

    def choose(self):
        self.scope.set("Queue")
        self.owner.video_toolbar.open()

    def update_library(self):
        selection = self.owner.video_toolbar.selection
        name = selection.selected.name if selection.selected else "No video"
        self.library.set(f"{name}    ·    {len(selection.queued)} queued    ·    {len(selection.videos)} in library")

    def select(self):
        owner = self.owner
        choice = self.model.get()
        try:
            if choice != self.auto:
                owner.tracker_var.set(MODELS[choice])
                owner.select_tracker()
            owner.category_route_var.set(choice == self.auto)
        finally:
            self.refresh()

    def refresh(self):
        owner = self.owner
        self.update_library()
        auto = owner.category_route_var.get()
        backend = owner.tracker_var.get()
        boots = not auto and backend == "bootstapir"
        self.model.set(self.auto if auto else "Online BootsTAPIR" if boots else backend)
        self.selector.configure(state="readonly")
        self.box_model.configure(state="readonly" if auto else "disabled")
        if self.objects.get().startswith("sam"):
            owner.category_sam_var.set(self.objects.get())
        boxes = self.model.get() == "ostrack"
        for key, check in self.features.items():
            enabled = (key == "physical") if boots else auto or (key == "object_center") == boxes
            check.configure(state="normal" if enabled else "disabled")

        self.legacy.configure(state="disabled" if boxes or boots else "normal")
        self.model_hint.set(
            "KLT-template tracks planar patches and TAPNext++ tracks 3D points. Saved model preferences take priority. "
            "Choose a single model to override these preferences." if auto else
            "Online BootsTAPIR follows 3D points in the image. It estimates positions only. "
            "The model loads when you start tracking." if boots else
            "OSTrack follows boxes. A saved mask can also supply its bounding box." if boxes else
            "Only checked point types will use this model. Choose By feature type to include boxes.")

    def selected_categories(self):
        owner = self.owner
        auto = owner.category_route_var.get()
        if not auto and owner.tracker_var.get() == "bootstapir":
            if not owner.category_select_vars["physical"].get():
                raise ValueError("Check 3D points to use Online BootsTAPIR.")
            return ("physical",)
        boxes = owner.tracker_var.get() == "ostrack"
        selected = [key for key, var in owner.category_select_vars.items()
                    if var.get() and (auto or (key == "object_center") == boxes)]
        if self.unassigned.get() and (auto or not boxes):
            selected.append("unassigned")
        if not selected:
            raise ValueError("Choose at least one feature type supported by the selected model.")
        return tuple(selected)

    def start(self, mode):
        selection = self.owner.video_toolbar.selection
        videos = {"Current video": (self.owner.controller.video,), "Queue": tuple(selection.queued),
                  "All videos": selection.videos}[self.scope.get()]
        if not videos:
            raise ValueError("The queue is empty. Choose videos and add them to the queue first.")
        self.owner.start_batch(mode, videos=videos)
