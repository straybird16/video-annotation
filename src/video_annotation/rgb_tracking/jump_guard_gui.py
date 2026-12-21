"""A compact, on-demand proposal dialog shared by point and box review."""


def show_jump_guard(review):
    import math
    from tkinter import Toplevel, StringVar, BooleanVar, ttk, filedialog
    from .jump_guard import default_destination, propose_jump_guard
    review.require_model()
    if review.dirty:
        raise ValueError('Save current corrections before creating a jump-guard proposal')
    tracks=review.last_saved_path or review.model.public_input
    window=Toplevel(review);window.title('Jump guard proposal');window.transient(review.winfo_toplevel())
    body=ttk.Frame(window,padding=14);body.pack(fill='both',expand=True)
    maximum=StringVar(value=getattr(review,'jump_guard_threshold','20'))
    destination=StringVar(value=str(default_destination(tracks)))
    all_tracks=BooleanVar(value=True)
    ttk.Label(body,text='Discard each track from its first acceleration above the limit.\nThree visible consecutive frames are required. Input files stay unchanged.',justify='left').pack(anchor='w')
    row=ttk.Frame(body);row.pack(fill='x',pady=9)
    ttk.Label(row,text='Maximum center acceleration (pixels/frame²):').pack(side='left')
    ttk.Entry(row,textvariable=maximum,width=9).pack(side='left',padx=7)
    ttk.Checkbutton(body,text='Apply to all tracks in this file (otherwise selected ID only)',variable=all_tracks).pack(anchor='w')
    ttk.Label(body,text='New proposal JSON under data:').pack(anchor='w',pady=(10,2))
    row=ttk.Frame(body);row.pack(fill='x')
    ttk.Entry(row,textvariable=destination,width=68).pack(side='left',fill='x',expand=True)
    def browse():
        from pathlib import Path
        path=Path(destination.get())
        value=filedialog.asksaveasfilename(parent=window,title='Save a new correction proposal',
            initialdir=path.parent,initialfile=path.name,defaultextension='.json',filetypes=[('Track JSON','*.json')])
        if value:destination.set(value)
    ttk.Button(row,text='Browse…',command=browse).pack(side='left',padx=6)
    status=StringVar();ttk.Label(body,textvariable=status,wraplength=650).pack(fill='x',pady=5)
    def apply():
        try:
            threshold=float(maximum.get())
            if threshold<=0 or not math.isfinite(threshold):raise ValueError('Enter a positive finite limit')
            output=destination.get().strip()
            if not output:raise ValueError('Choose a proposal destination')
            identities=None if all_tracks.get() else [review.selected_point()[0]]
            review.jump_guard_threshold=maximum.get()
            review.launch_output(lambda:propose_jump_guard(tracks,output,max_acceleration=threshold,point_ids=identities),
                'Creating jump-guard proposal…')
            window.destroy()
        except (ValueError,OSError) as error:status.set(str(error))
    actions=ttk.Frame(body);actions.pack(fill='x',pady=(5,0))
    ttk.Button(actions,text='Save proposal and review',command=apply).pack(side='left')
    ttk.Button(actions,text='Cancel',command=window.destroy).pack(side='right')
    window.grab_set()
