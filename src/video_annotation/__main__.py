"""Standalone command entry points; model libraries load only when requested."""
import sys
from pathlib import Path

from .paths import configure_cli, workspace_root


def _choose_workspace(folder, *, ask, check_videos):
    """Check the default library before any tracker binds its workspace root."""
    from .common.annotations import EXTENSIONS
    import tkinter as tk
    from tkinter import filedialog, messagebox

    def has_videos():
        library = folder / "data/videos"
        return any(path.suffix.lower() in EXTENSIONS and path.is_file()
                   and not any(part.startswith(".") for part in path.relative_to(library).parts)
                   for path in library.rglob("*"))

    if not ask and has_videos():
        return folder
    try:
        window = tk.Tk()
    except tk.TclError as exc:
        raise SystemExit(f"Opening the workspace requires a graphical desktop. "
                         f"Check your videos in {folder / 'data/videos'}.") from exc
    window.withdraw()
    try:
        while True:
            if ask:
                selected = filedialog.askdirectory(parent=window, mustexist=True, initialdir=folder,
                                                   title="Choose the workspace containing data/videos")
                if not selected:
                    return None
                folder = Path(selected)
                if not check_videos or has_videos():
                    return folder
            if not messagebox.askokcancel(
                    "No videos found", f"Add an MP4 or another supported video under\n{folder / 'data/videos'}",
                    detail="Choose OK to select the workspace folder that contains data. "
                           "Choose Cancel to exit.", parent=window):
                return None
            ask = True
    finally:
        window.destroy()


def main(argv=None):
    args = configure_cli(argv)
    choose = "--choose-workspace" in args
    if choose:
        args.remove("--choose-workspace")
    default_library = not args or args == ["annotate"]
    if choose or default_library:
        selected = _choose_workspace(workspace_root(), ask=choose, check_videos=default_library)
        if selected is None:
            return 0
        configure_cli(["--workspace", str(selected)])
    if not args:
        args = ["annotate"]
    if args and args[0] == "masks":
        return masks(args[1:])
    if args and args[0] == "points":
        args = args[1:]
    from .rgb_tracking.__main__ import main as run
    return run(args)


def masks(argv=None):
    args = configure_cli(argv)
    from .mask_tracking.__main__ import main as run
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
