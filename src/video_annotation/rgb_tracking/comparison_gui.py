"""Select saved track versions and render comparable overlays in the desktop tool."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import queue
import threading
import webbrowser
import tkinter as tk
from tkinter import ttk

from ..paths import workspace_root


class ComparisonView(ttk.Frame):
    def __init__(self, parent, owner):
        super().__init__(parent, padding=(14, 10))
        self.owner = owner
        self.workspace = workspace_root()
        self.videos = tuple(Path(v).resolve() for v in owner.controller.videos)
        self.output = self.workspace / 'outputs/videos/point_tracks/comparisons'
        self.index = self.output / 'index.html'
        self.entries = {}
        self.checked = {}
        self.busy = False
        self.scanning = False
        self.stop = threading.Event()
        self.closed = threading.Event()
        self.events = queue.Queue()
        self.thumbnails = {}
        self.thumb_jobs = set()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='comparison-preview')
        self.corrected_only = tk.BooleanVar(value=False)
        self.term = tk.StringVar()
        self.state = tk.StringVar()
        self.summary = tk.StringVar(value='Select videos to choose their track versions.')
        self.visible_videos = {}
        self._poll_id = self._thumb_id = None

        heading = ttk.Frame(self)
        heading.pack(fill='x', pady=(0, 8))
        ttk.Label(heading, text='Batch render', style='Point.Title.TLabel').pack(side='left')
        self.rescan = ttk.Button(heading, text='Refresh saved tracks', command=self.scan)
        self.rescan.pack(side='right')
        body = ttk.Panedwindow(self, orient='horizontal')
        body.pack(fill='both', expand=True)
        library = ttk.Frame(body, padding=(0, 0, 10, 0))
        body.add(library, weight=1)
        filters = ttk.Frame(library)
        filters.pack(fill='x', pady=(0, 6))
        ttk.Label(filters, text='Search videos').pack(side='left')
        ttk.Entry(filters, textvariable=self.term, width=16).pack(side='left', fill='x', expand=True, padx=6)
        ttk.Checkbutton(filters, text='Has saved corrections', variable=self.corrected_only,
                        command=self.filter).pack(side='left')
        self.term.trace_add('write', lambda *_: self.filter())
        controls = ttk.Frame(library)
        controls.pack(side='bottom', fill='x', pady=(5, 0))
        ttk.Button(controls, text='Select all shown', command=self.select_all).pack(side='left')
        ttk.Button(controls, text='Select queued', command=self.select_queued).pack(side='left', padx=4)
        self.count = ttk.Label(controls, style='Muted.TLabel')
        self.count.pack(side='right')
        self.tree = ttk.Treeview(library, columns=('versions',), show='tree headings',
                                 selectmode='extended', style='Compare.Treeview', height=6)
        self.tree.heading('#0', text='Source video', anchor='w')
        self.tree.heading('versions', text='Versions', anchor='center')
        self.tree.column('#0', width=370, minwidth=140)
        self.tree.column('versions', width=98, stretch=False, anchor='center')
        scroll = ttk.Scrollbar(library, orient='vertical', command=self.tree.yview)
        def scrolled(low, high):
            scroll.set(low, high)
            self.schedule_thumbnails()
        self.tree.configure(yscrollcommand=scrolled)
        scroll.pack(side='right', fill='y')
        self.tree.pack(fill='both', expand=True)
        self.tree.bind('<<TreeviewSelect>>', lambda _: self.show_versions())
        self.tree.bind('<Configure>', lambda _: self.schedule_thumbnails())

        panel = ttk.Frame(body, width=375, padding=(12, 5, 0, 0))
        body.add(panel, weight=0)
        ttk.Label(panel, text='Track versions', style='Section.TLabel').pack(anchor='w')
        ttk.Label(panel, text='Full-resolution overlays with all available categories.', style='Muted.TLabel',
                  wraplength=275).pack(anchor='w', pady=(2, 8))
        from .ui import ScrollableFrame
        options = ScrollableFrame(panel)
        options.canvas.configure(width=290, height=110)
        options.pack(fill='both', expand=True)
        self.version_list = options.body
        ttk.Separator(panel).pack(fill='x', pady=10)
        ttk.Label(panel, text='Output', style='Section.TLabel').pack(anchor='w')
        self.output_label = ttk.Label(panel, text='outputs/videos/point_tracks/comparisons',
                                      wraplength=340, style='Muted.TLabel')
        self.output_label.pack(fill='x', pady=4)
        self.output_label.bind('<Configure>', lambda event: self.output_label.configure(wraplength=max(120, event.width - 4)))
        row = ttk.Frame(panel)
        row.pack(fill='x')
        self.browse_dir = ttk.Button(row, text='Change folder…', command=self.choose_folder)
        self.browse_dir.pack(side='left')
        self.open_button = ttk.Button(row, text='Open comparisons', command=self.open_index)
        self.open_button.pack(side='left', padx=4)
        self.open_button.state(['!disabled'] if self.index.exists() else ['disabled'])
        ttk.Separator(panel).pack(fill='x', pady=10)
        ttk.Label(panel, textvariable=self.summary, wraplength=290, justify='left').pack(anchor='w')
        bar = ttk.Frame(panel)
        bar.pack(fill='x', pady=(8, 0))
        self.render = ttk.Button(bar, text='Render selected', style='Primary.TButton', command=self.start)
        self.render.pack(side='left')
        self.stop_button = ttk.Button(bar, text='Cancel', command=self.cancel_render)
        self.stop_button.pack(side='left', padx=5)
        self.stop_button.state(['disabled'])
        self.render.state(['disabled'])

        status = ttk.Frame(self)
        status.pack(fill='x', pady=(7, 0))
        ttk.Label(status, textvariable=self.state, style='Muted.TLabel', anchor='w', width=1).pack(fill='x', expand=True)
        self.bind('<Destroy>', self.destroyed, add='+')
        self._poll_id = self.after(100, self.poll)
        self.scan()

    def scan(self):
        if self.busy or self.scanning:
            return
        self.scanning = True
        self.rescan.state(['disabled'])
        self.render.state(['disabled'])
        self.state.set(f'Checking saved tracks for {len(self.videos)} videos…')
        def worker():
            try:
                from .comparison_sources import discover
                found, errors = {}, []
                for video in self.videos:
                    if self.closed.is_set():
                        return
                    try:
                        issues = []
                        versions = discover(video, self.workspace, issues=issues)
                        errors.extend(f"{video.name} — {issue['version']} — {issue['reason']}" for issue in issues)
                        if versions:
                            found[video] = versions
                    except (OSError, ValueError, KeyError, RuntimeError) as error:
                        errors.append(f'{video.name} — {error}')
                self.events.put(('scan', (found, errors)))
            except Exception as error:
                self.events.put(('error', f'Could not read saved tracks: {error}'))
        threading.Thread(target=worker, name='comparison-inventory', daemon=True).start()

    def path_label(self, video):
        return str(video.relative_to(self.source_root)) if video.is_relative_to(self.source_root) else video.name

    @property
    def source_root(self):
        return Path(getattr(self.owner.controller, 'source_dir', None) or self.workspace / 'data/videos/rgb')

    def filter(self):
        from .comparison_sources import has_saved_corrections
        keep = set(self.selected())
        term = self.term.get().casefold().strip()
        self.tree.delete(*self.tree.get_children())
        self.visible_videos = {}
        for index, (video, versions) in enumerate(self.entries.items()):
            label = self.path_label(video)
            if term not in label.casefold() or (self.corrected_only.get() and not has_saved_corrections(versions)):
                continue
            row = str(index)
            self.visible_videos[row] = video
            self.tree.insert('', 'end', iid=row, text=label, values=(len(versions),),
                             image=self.thumbnails.get(video, ''))
        current = getattr(self.owner.controller, 'video', None)
        if not keep and current in self.visible_videos.values():
            keep.add(current)
        self.tree.selection_set([idx for idx, video in self.visible_videos.items() if video in keep])
        self.count.configure(text=f'{len(self.visible_videos)} shown')
        self.show_versions()
        self.schedule_thumbnails()

    def selected(self):
        return [self.visible_videos[idx] for idx in self.tree.selection() if idx in self.visible_videos]

    def select_all(self):
        self.tree.selection_set(self.tree.get_children())

    def select_queued(self):
        queued = set(self.owner.video_toolbar.selection.queued)
        if not queued:
            self.state.set('Queue is empty. Use Video library to add videos, or select rows here.')
            return
        self.tree.selection_set([idx for idx, video in self.visible_videos.items() if video in queued])

    def schedule_thumbnails(self):
        if self._thumb_id is None and not self.closed.is_set():
            self._thumb_id = self.after(80, self.load_thumbnails)

    def load_thumbnails(self):
        self._thumb_id = None
        # Decode only visible rows, never the entire source collection.
        rows = {self.tree.identify_row(y) for y in range(0, self.tree.winfo_height(), 20)}
        for idx in rows:
            video = self.visible_videos.get(idx)
            if video and video not in self.thumb_jobs:
                self.thumb_jobs.add(video)
                self.executor.submit(self.thumbnail, video)

    def thumbnail(self, video):
        if self.closed.is_set():
            return
        try:
            import cv2
            from ..common.frame_reader import read_video_frame
            frame = read_video_frame(video, 0)
            h, w = frame.shape[:2]
            scale = min(58 / w, 34 / h)
            rgb = cv2.cvtColor(cv2.resize(frame, (max(1, round(w*scale)), max(1, round(h*scale))),
                                          interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            self.events.put(('thumbnail', (video, rgb)))
        except (OSError, ValueError, RuntimeError, cv2.error):
            pass  # The source can still be selected when its thumbnail is unavailable.

    def show_versions(self):
        videos = self.selected()
        keys = sorted({key for video in videos for key in self.entries[video]}, key=lambda k: (k != 'original', not k.startswith('latest_corrections/'), k))
        for widget in self.version_list.winfo_children():
            widget.destroy()
        if not keys:
            ttk.Label(self.version_list, text='Select one or more source videos.',
                      wraplength=260, style='Muted.TLabel').pack(anchor='w', padx=5)
        for key in keys:
            versions = [self.entries[v][key] for v in videos if key in self.entries[v]]
            count = len(versions)
            latest = key.startswith('latest_corrections/')
            edited = latest and any(version.edits for version in versions)
            if key not in self.checked:
                self.checked[key] = tk.BooleanVar(self, value=key == 'original' or edited)
            folder, _, leaf = key.rpartition('/')
            if key == 'original':
                label = 'Original predictions'
            elif key == 'latest_corrections/interpolated':
                label = 'Latest corrections' if edited else 'Filtered boxes'
            elif key == 'latest_corrections/smoothed':
                label = 'Latest corrections · smoothed' if edited else 'Filtered boxes · smoothed'
            elif key == 'corrected':
                label = 'Saved physical corrections'
            elif folder.startswith('qa_') and leaf in ('interpolated', 'smoothed'):
                label = 'Physical QA edits' if leaf == 'interpolated' else 'Smoothed physical QA edits'
            elif key.startswith('corrected/qa_'):
                label = 'Physical QA edits'
            else:
                label = key
            ttk.Checkbutton(self.version_list, text=f'{label}  ({count})', variable=self.checked[key],
                            command=self.update_plan).pack(anchor='w')
            if key != 'original' and key != label:
                ttk.Label(self.version_list, text=key, style='Muted.TLabel', wraplength=280).pack(anchor='w', padx=25)
        self.update_plan()

    def update_plan(self):
        videos = self.selected()
        keys = {key for key, var in self.checked.items() if var.get()}
        jobs = sum(len(self.entries[v].keys() & keys) for v in videos)
        self.summary.set(f'Selected videos: {len(videos)}   ·   Overlays: {jobs}' if videos else 'Choose videos on the left.')
        self.render.state(['!disabled'] if jobs and not self.busy and not self.scanning else ['disabled'])

    def choose_folder(self):
        directory = self.owner.files.askdirectory(parent=self, title='Comparison output folder',
                                                   initialdir=self.output if self.output.exists() else self.workspace / 'outputs')
        if directory:
            self.output = Path(directory).resolve()
            self.index = self.output / 'index.html'
            self.output_label.configure(text=str(self.output))
            self.open_button.state(['!disabled'] if self.index.exists() else ['disabled'])

    def open_index(self):
        if self.index.is_file():
            webbrowser.open(self.index.resolve().as_uri())

    def start(self):
        if self.busy or self.scanning:
            return
        entries = {video: self.entries[video] for video in self.selected()}
        keys = [key for key, var in self.checked.items() if var.get()]
        if not any(set(versions) & set(keys) for versions in entries.values()):
            return
        try:
            settings = self.owner.capture_render_settings()
        except ValueError as error:
            self.state.set(str(error))
            return
        self.busy = True
        self.stop.clear()
        self.browse_dir.state(['disabled'])
        self.rescan.state(['disabled'])
        self.stop_button.state(['!disabled'])
        self.update_plan()
        self.state.set('Preparing selected overlays…')
        def worker():
            try:
                from .comparison_render import run_batch
                options = dict(settings['render_options'], source_resolution=True)
                result = run_batch(entries, output_dir=self.output, version_keys=keys,
                                   workspace=self.workspace, fps=settings['overlay_fps'],
                                   crf=options['crf'], preset=options['preset'], overlay_options=options,
                                   progress=lambda text: self.events.put(('progress', str(text))),
                                   cancel=self.stop.is_set)
                self.events.put(('done', result))
            except Exception as error:
                self.events.put(('error', str(error)))
        threading.Thread(target=worker, name='comparison-render', daemon=True).start()

    def cancel_render(self):
        self.stop.set()
        self.stop_button.state(['disabled'])
        self.state.set('Cancelling render…')

    def poll(self):
        for _ in range(200):
            try:
                kind, payload = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == 'thumbnail':
                from PIL import Image, ImageTk
                video, rgb = payload
                image = ImageTk.PhotoImage(Image.fromarray(rgb), master=self)
                self.thumbnails[video] = image
                for idx, visible_video in self.visible_videos.items():
                    if video == visible_video:
                        self.tree.item(idx, image=image)
                        break
            elif kind == 'scan':
                self.scanning = False
                self.rescan.state(['!disabled'])
                self.entries, errors = payload
                self.filter()
                status = f'Videos with saved tracks: {len(self.entries)}.'
                if errors:
                    status += f' Skipped {len(errors)}. {errors[0]}'
                self.state.set(status)
            elif kind == 'progress':
                self.state.set(payload)
            else:
                self.busy = self.scanning = False
                self.stop_button.state(['disabled'])
                self.browse_dir.state(['!disabled'])
                self.rescan.state(['!disabled'])
                if kind == 'error':
                    self.state.set(f'Failed: {payload}')
                else:
                    self.index = Path(payload['index'])
                    self.state.set(f"Completed {payload['completed']} · Failed {payload['failed']} · Cancelled {payload['cancelled']}")
                self.open_button.state(['!disabled'] if self.index.is_file() else ['disabled'])
                self.update_plan()
        self._poll_id = self.after(100, self.poll)

    def destroyed(self, event):
        if event.widget is not self:
            return
        self.closed.set()
        self.stop.set()
        for pending in (self._poll_id, self._thumb_id):
            if pending is not None:
                self.after_cancel(pending)
        self.executor.shutdown(wait=False, cancel_futures=True)
