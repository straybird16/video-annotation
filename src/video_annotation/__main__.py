"""Standalone command entry points; model libraries load only when requested."""
import sys

from .paths import configure_cli, workspace_root


def main(argv=None):
    args = configure_cli(argv)
    if "--choose-workspace" in args:
        import tkinter as tk
        from tkinter import filedialog
        window = tk.Tk()
        window.withdraw()
        try:
            selected = filedialog.askdirectory(parent=window, mustexist=True, initialdir=workspace_root(),
                                               title="Choose the workspace containing data/videos")
        finally:
            window.destroy()
        if not selected:
            return 0
        args.remove("--choose-workspace")
        configure_cli(["--workspace", selected])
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
