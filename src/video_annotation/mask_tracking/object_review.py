"""One object-review tab: shared box correction and native SAM mask correction."""
import numpy as np

from ..rgb_tracking.review_gui import TrackReview, tk, ttk
from .review_gui import MaskTrackReview
from .box_manual_tracks import BoxTrackEdits


class BoxTrackReview(TrackReview):
    boxes = True
    edit_tip = "Drag to move a box. Enable Draw to replace or resize it."
    model_factory=BoxTrackEdits
    review_tab_attribute='mask_review_frame'
    def __init__(self,parent,owner):
        super().__init__(parent,owner)
        self.track_name.set("corrected/tracks.json")
        self.path_var.set("Open the current video’s OSTrack tracks.json or browse an existing box track.")
        self.box_start=self.box_end=self.box_target=None;self.draw_box_var=tk.BooleanVar(value=False)
        self.box_vars=[tk.StringVar() for _ in range(4)]
        bar=ttk.Frame(self);bar.pack(fill='x',before=self.canvas.master,pady=3)
        for key,var in zip(('Box x','y','width','height'),self.box_vars):
            ttk.Label(bar,text=key).pack(side='left');self.entry(bar,var,8,self.set_box_numeric)
        self.button(bar,'Set box',self.set_box_numeric)
        draw=ttk.Checkbutton(bar,text='Draw / resize box by dragging',variable=self.draw_box_var,command=self.cancel_box_drag)
        draw.pack(side='left',padx=8);self.control(draw)

    def cancel_box_drag(self):
        self.box_start=self.box_end=self.box_target=None
        self.canvas.delete('box_drag')

    def seek(self,frame):
        self.cancel_box_drag()
        return super().seek(frame)

    def commit_box(self,box,visible=True):
        model=self.require_model();identity,_=self.selected_point()
        frame=int(model.frames[self.frame_index])
        advance=self.advance_frames()
        model.set_box_anchor(identity,frame,box,visible)
        self.anchor_placed(identity,frame,advance)

    def set_box_numeric(self):
        self.commit_box([float(v.get()) for v in self.box_vars],self.visible_var.get())

    def drag_point(self,event):
        # Releasing in the letterbox/outside the canvas must commit the clipped
        # rectangle rather than silently keeping the original prediction.
        left,top,width,height=self.transform.geometry
        return self.transform.to_source(float(np.clip(event.x,left,left+width-1)),
                                        float(np.clip(event.y,top,top+height-1)))

    def draw_box_preview(self):
        self.canvas.delete('box_drag')
        if self.box_start is not None and self.box_end is not None:
            self.canvas.create_rectangle(*self.transform.to_canvas(*self.box_start),
                *self.transform.to_canvas(*self.box_end),outline='#ffbc4a',width=1,tags='box_drag')

    def press(self,event):
        self.cancel_box_drag()
        if not self.draw_box_var.get():return super().press(event)
        model=self.require_model();identity,_=self.selected_point()
        if identity is None:return
        self.canvas.focus_set();self.drag_xy=None
        self.box_start=self.transform.to_source(event.x,event.y)
        if self.box_start is not None:
            self.box_end=self.box_start
            self.box_target=(identity,int(model.frames[self.frame_index]))

    def motion(self,event):
        if not self.draw_box_var.get():return super().motion(event)
        if self.box_start is not None:
            self.box_end=self.drag_point(event)
            self.draw_box_preview()

    def release(self,event):
        if not self.draw_box_var.get():return super().release(event)
        start,target=self.box_start,self.box_target
        point=self.drag_point(event) if start is not None else None
        self.cancel_box_drag()
        if start is None or point is None:return
        model=self.require_model();identity,_=self.selected_point()
        if target!=(identity,int(model.frames[self.frame_index])):
            self.status.set('Box drawing cancelled because the selected object or source frame changed.')
            return
        first=np.minimum(start,point);size=np.abs(np.asarray(point)-start)
        if min(size)<1:return
        self.commit_box([*first,*size],True)

    def redraw(self):
        super().redraw()
        if self.model is None or self.preview_data is None or self.closed:return
        identity,column=self.selected_point()
        if column is None:return
        tail,join=self.tail_options();boxes,visible=self.model.box_preview(tail,join)
        for c in self.visible_columns():
            i=self.model.point_ids[c]
            if not visible[self.frame_index,c]:continue
            original=self.model.original_boxes[self.frame_index,c]
            if self.model.original_visible[self.frame_index,c] and np.isfinite(original).all():
                x,y,w,h=original
                self.canvas.create_rectangle(*self.transform.to_canvas(x,y),*self.transform.to_canvas(x+w,y+h),outline='#55d6ef',width=1,dash=(4,2))
            x,y,w,h=boxes[self.frame_index,c]
            if not np.isfinite([x,y,w,h]).all():continue
            bounds = (*self.transform.to_canvas(x, y), *self.transform.to_canvas(x+w, y+h))
            width = 2 if i == identity else 1
            self.canvas.create_rectangle(*bounds, outline='#112233', width=width+2)
            self.canvas.create_rectangle(*bounds, outline='#ffbc4a', width=width)
        box=boxes[self.frame_index,column]
        for var,value in zip(getattr(self,'box_vars',()),box):var.set(f'{value:.2f}' if np.isfinite(value) else '')
        if getattr(self,'box_start',None) is not None:self.draw_box_preview()


class ObjectTrackReview(ttk.Frame):
    def __init__(self,parent,owner=None,*,status_callback=None,patch_session=None):
        super().__init__(parent)
        self.notebook=ttk.Notebook(self);self.notebook.pack(fill='both',expand=True)
        self.boxes=BoxTrackReview(self.notebook,owner)
        self.masks=MaskTrackReview(self.notebook,owner,status_callback=status_callback,patch_session=patch_session)
        self.notebook.add(self.boxes,text='Bounding boxes')
        self.notebook.add(self.masks,text='Masks / SAM')
    @property
    def dirty(self):return self.boxes.dirty or self.masks.dirty
    @property
    def busy(self):return self.boxes.busy or self.masks.busy
    def can_leave(self):return self.boxes.can_leave() and self.masks.can_leave()
    def video_selected(self,video):
        box=self.boxes.video_selected(video);mask=self.masks.video_selected(video)
        if mask and not box:self.notebook.select(self.masks)
        if box and not mask:self.notebook.select(self.boxes)
        return box or mask
    def close(self):self.boxes.close();self.masks.close()
