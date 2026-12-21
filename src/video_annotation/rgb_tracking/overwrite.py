"""Explicit consent before starting a batch that would replace predictions."""
from pathlib import Path


def require_permission(paths, force=False):
    """Unattended commands must opt in with --force."""
    if force:
        return
    for path in paths:
        if path.is_file():
            raise FileExistsError(f"Model-generated GT already exists at {path}. "
                                  "Use --force to allow replacement, or render the saved tracks.")


def confirm_overwrite(owner, paths):
    """Ask once per run, on the Tk thread. Closing the dialog means cancel."""
    paths = list(dict.fromkeys(map(Path, paths)))
    if not paths:
        return True
    from .tapnextpp import ROOT
    names = [str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p) for p in paths[:6]]
    if len(paths) > len(names):
        names.append(f"… and {len(paths) - len(names)} more")
    return owner.messages.askyesno(
        "Replace existing model-generated GT?",
        f"{len(paths)} saved prediction file(s) already exist. Replace these results?",
        detail=("\n".join(names) + "\n\nSaved corrections are kept, but may no longer match "
                "the new predictions. Choose No to cancel the entire run."),
        default="no", icon="warning", parent=owner.root)
