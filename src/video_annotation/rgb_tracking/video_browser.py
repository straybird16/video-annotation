"""Shared lazy video picker and an explicit processing queue; no tracker imports."""
from collections import OrderedDict
from pathlib import Path
import queue
import threading


class VideoSelection:
    def __init__(self, videos):
        self.videos = tuple(dict.fromkeys(Path(video).resolve() for video in videos))
        self.queued = []
        self.scope = "all"
        self.selected = self.videos[0] if self.videos else None

    def _member(self, video):
        video = Path(video).resolve()
        if video not in self.videos:
            raise ValueError(f"Video is outside the current library: {video}")
        return video

    def add(self, videos):
        additions = [self._member(video) for video in videos]
        self.queued = list(dict.fromkeys([*self.queued, *additions]))

    def remove(self, videos):
        removed = {self._member(video) for video in videos}
        self.queued = [video for video in self.queued if video not in removed]

    def processing_videos(self):
        if self.scope not in ("all", "queue"):
            raise ValueError("Processing scope must be all or queue")
        if self.scope == "queue" and not self.queued:
            raise ValueError("The processing queue is empty. Add videos or choose All videos.")
        return tuple(self.queued) if self.scope == "queue" else self.videos

    def snapshot(self):
        return dict(queued=[str(video) for video in self.queued], scope=self.scope,
                    selected=str(self.selected) if self.selected is not None else None)

    @classmethod
    def from_session(cls, videos, selection, workspace):
        """Resolve portable session paths before checking membership in this library."""
        library = cls(videos)
        library.restore({**selection,
                         "queued": [str(workspace / item) for item in selection["queued"]],
                         "selected": str(workspace / selection["selected"]) if selection.get("selected") else None})
        return library

    def restore(self, value):
        if not isinstance(value, dict) or set(value) - {"queued", "scope", "selected"}:
            raise ValueError("Invalid saved video selection")
        queued, scope, selected = value.get("queued", []), value.get("scope", "all"), value.get("selected")
        if not isinstance(queued, list) or any(not isinstance(video, str) for video in queued):
            raise ValueError("Saved queue must be a list of video paths")
        if scope not in ("all", "queue") or (selected is not None and not isinstance(selected, str)):
            raise ValueError("Invalid saved processing scope or selected video")
        checked = list(dict.fromkeys(self._member(video) for video in queued))
        target = self._member(selected) if selected is not None else self.selected
        self.queued, self.scope, self.selected = checked, scope, target


class VideoToolbar:
    """Persistent toolbar; only the chosen browser item requests a thumbnail."""
    def __init__(self, parent, videos, *, current, select, changed=None, thumbnail_loader=None, batch=None, compact=False):
        import tkinter as tk
        from tkinter import ttk
        self.tk, self.ttk = tk, ttk
        self.current, self.select, self.changed = current, select, changed
        self.selection = VideoSelection(videos)
        self.thumbnail_loader = thumbnail_loader
        self.scope = tk.StringVar(value="All videos")
        self.summary = tk.StringVar()
        if compact:
            self.frame = ttk.Frame(parent, style='Mast.TFrame')
            self.frame.pack(side='right')
            ttk.Button(self.frame, text='Video library…', command=self.open, style='Nav.TButton').pack(side='left')
            actions = ttk.Menubutton(self.frame, text='Queue')
            actions.pack(side='left', padx=(3, 0))
            menu = tk.Menu(actions, tearoff=False)
            actions.configure(menu=menu)
            menu.add_command(label='Add current video', command=self.add_current)
            menu.add_command(label='Edit queue…', command=lambda: self.open(queue_only=True))
            menu.add_separator()
            for scope in ('All videos', 'Queued videos'):
                menu.add_radiobutton(label=scope, value=scope, variable=self.scope, command=self.change_scope)
            if batch:
                menu.add_separator()
                for label, mode in [('Track', 'track'), ('Track + render', 'both'), ('Render', 'render')]:
                    menu.add_command(label=label, command=lambda mode=mode: batch(mode))
        else:
            self.frame = ttk.LabelFrame(parent, text="Video library and processing queue", padding=(6, 4))
            self.frame.pack(fill="x", padx=5, pady=4)
            ttk.Button(self.frame, text="Select video…", command=self.open).pack(side="left", padx=3)
            ttk.Button(self.frame, text="Add video to queue", command=self.add_current).pack(side="left", padx=3)
            ttk.Button(self.frame, text="Edit queue…", command=lambda:self.open(queue_only=True)).pack(side="left", padx=3)
            ttk.Label(self.frame, text="Batch scope:").pack(side="left", padx=(12, 3))
            box = ttk.Combobox(self.frame, textvariable=self.scope, values=("All videos", "Queued videos"),
                               width=15, state="readonly")
            box.pack(side="left", padx=3)
            box.bind("<<ComboboxSelected>>", self.change_scope)
            ttk.Label(self.frame, textvariable=self.summary).pack(side="left", padx=10)
            if batch is not None:
                for text, mode in (("Track", "track"), ("Track + render", "both"), ("Render", "render")):
                    ttk.Button(self.frame, text=text, command=lambda chosen=mode:batch(chosen)).pack(side="right", padx=3)
        self._cache = OrderedDict()
        self.refresh()

    def refresh(self):
        self.scope.set("Queued videos" if self.selection.scope == "queue" else "All videos")
        current = self.selection.selected
        self.summary.set(f"{len(self.selection.queued)} queued · {current.name if current else 'No video'}")
        if self.changed:
            self.changed()

    def set_current(self, video):
        self.selection.selected = self.selection._member(video)
        self.refresh()

    def change_scope(self, event=None):
        self.selection.scope = "queue" if self.scope.get() == "Queued videos" else "all"
        self.refresh()

    def processing_videos(self):
        return self.selection.processing_videos()

    def add_current(self):
        self.selection.add([self.current()])
        self.selection.scope = 'queue'
        self.refresh()

    def open(self, *, queue_only=False):
        from PIL import Image, ImageTk
        tk, ttk = self.tk, self.ttk
        window = tk.Toplevel(self.frame)
        window.title("Select video / edit processing queue")
        window.geometry("920x560")
        window.transient(self.frame.winfo_toplevel())
        header = ttk.Frame(window, padding=8)
        header.pack(fill="x")
        ttk.Label(header, text="Search:").pack(side="left")
        search = tk.StringVar()
        entry = ttk.Entry(header, textvariable=search)
        entry.pack(side="left", fill="x", expand=True, padx=6)
        only_queue = tk.BooleanVar(value=queue_only)
        ttk.Checkbutton(header, text="Queued only", variable=only_queue, command=lambda:update_list()).pack(side="left")
        body = ttk.Frame(window, padding=8)
        body.pack(fill="both", expand=True)
        left = ttk.Frame(body)
        left.pack(side="left", fill="both", expand=True)
        listing = tk.Listbox(left, selectmode="extended", exportselection=False)
        listing.pack(side="left", fill="both", expand=True)
        scrollbar = ttk.Scrollbar(left, command=listing.yview)
        scrollbar.pack(side="right", fill="y")
        listing.configure(yscrollcommand=scrollbar.set)
        right = ttk.Frame(body, padding=(12, 0), width=340)
        right.pack(side="right", fill="y")
        preview = ttk.Label(right, text="Select one video for a first-frame preview", width=38, wraplength=320)
        preview.pack(pady=6)
        details = tk.StringVar()
        ttk.Label(right, textvariable=details, wraplength=320).pack(fill="x")
        bottom = ttk.Frame(window, padding=8)
        bottom.pack(fill="x")
        visible, active, thumbnail_events = [], {"video":None,"token":0,"running":False,"pending":None}, queue.Queue()
        polling = {"id":None}
        def selected():
            return [visible[int(index)] for index in listing.curselection()]
        def update_list(*args):
            retained = set(selected())
            base = self.selection.queued if only_queue.get() else self.selection.videos
            term = search.get().casefold()
            visible[:] = [video for video in base if term in str(video).casefold()]
            listing.delete(0, "end")
            from .tapnextpp import ROOT
            for index, video in enumerate(visible):
                mark = "✓ " if video in self.selection.queued else "   "
                listing.insert("end", mark + str(video.relative_to(ROOT) if video.is_relative_to(ROOT) else video))
                if video in retained or video == self.current():
                    listing.selection_set(index)
            show_thumbnail()
        def add():
            self.selection.add(selected()); self.selection.scope = 'queue'; self.refresh(); update_list()
        def remove():
            self.selection.remove(selected()); self.refresh(); update_list()
        def clear():
            self.selection.queued.clear(); self.refresh(); update_list()
        def jump(event=None):
            choices = selected()
            if not choices:
                return
            if self.select(choices[0]) is not False:
                self.set_current(choices[0])
                close()
        def display(video, array):
            if not window.winfo_exists() or active["video"] != video:
                return
            picture = Image.fromarray(array[..., ::-1])
            picture.thumbnail((320, 240))
            photo = ImageTk.PhotoImage(picture, master=window)
            preview.configure(image=photo, text="")
            preview.image = photo
        def decode(video, token):
            try:
                if self.thumbnail_loader is not None:
                    frame = self.thumbnail_loader(video)
                else:
                    from video_annotation.common.frame_reader import read_video_frame
                    frame = read_video_frame(video, 0)
                import cv2
                height, width = frame.shape[:2]
                scale = min(1., 320/width, 240/height)
                if scale < 1:
                    frame = cv2.resize(frame, (max(1, round(width*scale)), max(1, round(height*scale))),
                                       interpolation=cv2.INTER_AREA)
                thumbnail_events.put((video, token, frame, None))
            except Exception as error:
                thumbnail_events.put((video, token, None, str(error)))
        def launch(video, token):
            active["running"] = True
            threading.Thread(target=decode, args=(video, token), name="video-thumbnail", daemon=True).start()
        def show_thumbnail(event=None):
            choices = selected()
            video = choices[-1] if choices else None
            if video == active["video"]:
                return
            active["video"], active["token"] = video, active["token"]+1
            from .tapnextpp import ROOT
            details.set(str(video.relative_to(ROOT) if video.is_relative_to(ROOT) else video) if video else "")
            preview.configure(image="", text="Loading first frame…" if video else "Select a video")
            preview.image = None
            if video is None:
                active["pending"] = None
                return
            if video in self._cache:
                display(video, self._cache[video]); return
            request = (video, active["token"])
            if active["running"]:
                active["pending"] = request
            else:
                launch(*request)
        def poll():
            try:
                while True:
                    video, token, frame, error = thumbnail_events.get_nowait()
                    active["running"] = False
                    if frame is not None:
                        self._cache[video] = frame
                        while len(self._cache)>12:
                            self._cache.popitem(last=False)
                        if token == active["token"]:
                            display(video, frame)
                    elif token == active["token"]:
                        preview.configure(text=f"Preview unavailable: {error}")
                    pending, active["pending"] = active["pending"], None
                    if pending is not None and pending[0] == active["video"]:
                        launch(*pending)
            except queue.Empty:
                pass
            polling["id"] = window.after(50, poll)
        def close():
            if polling["id"] is not None:
                window.after_cancel(polling["id"])
            window.destroy()
        ttk.Button(bottom, text="Open selected", command=jump).pack(side="left", padx=3)
        ttk.Button(bottom, text="Add selected to queue", command=add).pack(side="left", padx=3)
        ttk.Button(bottom, text="Remove selected from queue", command=remove).pack(side="left", padx=3)
        ttk.Button(bottom, text="Clear queue", command=clear).pack(side="left", padx=3)
        ttk.Button(bottom, text="Close", command=close).pack(side="right", padx=3)
        listing.bind("<<ListboxSelect>>", show_thumbnail)
        listing.bind("<Double-Button-1>", jump)
        window.bind("<Escape>", lambda event:close())
        window.protocol("WM_DELETE_WINDOW", close)
        search.trace_add("write", update_list)
        update_list(); poll(); entry.focus_set()
