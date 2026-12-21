"""Box corrections using the point review's visibility, tails and provenance."""
from copy import deepcopy
import csv
import json
from pathlib import Path

import numpy as np

from ..rgb_tracking.manual_tracks import TrackEdits
from ..rgb_tracking.tapnextpp import write_json


class BoxTrackEdits(TrackEdits):
    def __init__(self,path,*args,**kwargs):
        self.box_anchors={};self._box_undo=[];self._saved_boxes={}
        super().__init__(path,*args,**kwargs)
        self.original_boxes=np.full((*self.original_visible.shape,4),np.nan)
        with self.tracks.open(newline='') as stream:
            reader=csv.DictReader(stream)
            if not all('bbox_'+key in reader.fieldnames for key in ('x','y','w','h')):
                raise ValueError('Object review requires bbox_x/y/w/h track columns')
            for row in reader:
                if row.get('bbox_w') in (None,''):continue
                box=np.array([float(row['bbox_'+k]) for k in ('x','y','w','h')])
                if not np.isfinite(box).all() or (box[2:]<=0).any():raise ValueError('Invalid original box')
                self.original_boxes[int(row['frame'])-self.frames[0],self._point_index[int(row['point_id'])]]=box
        self.original_boxes.setflags(write=False)
        self.box_anchors=deepcopy((self.opened_metadata.get('manual_edits') or {}).get('box_anchors',{}))
        self.box_anchors={int(identity):{int(frame):self._checked_box(box) for frame,box in values.items()}
                          for identity,values in self.box_anchors.items()}
        self._saved_boxes=deepcopy(self.box_anchors);self._box_undo=[]

    def _checked_box(self,box):
        value=np.asarray(box,float)
        if (value.shape!=(4,) or not np.isfinite(value).all() or (value[:2]<0).any()
                or (value[2:]<=0).any() or np.any(value[:2]+value[2:]>[self.width,self.height])):
            raise ValueError('Box must be positive XYWH inside the displayed source frame')
        return value.tolist()

    @property
    def dirty(self):
        return super().dirty or self.box_anchors!=self._saved_boxes

    def _checkpoint(self):
        super()._checkpoint();self._box_undo.append(deepcopy(self.box_anchors))

    def undo(self):
        if super().undo():
            self.box_anchors=self._box_undo.pop();return True
        return False

    def set_box_anchor(self,identity,frame,box,visible=True):
        identity,frame=self._location(identity,frame);box=self._checked_box(box)
        if not isinstance(visible,(bool,np.bool_)):raise ValueError('Visibility must be boolean')
        center=(box[0]+box[2]/2,box[1]+box[3]/2,bool(visible))
        if self.box_anchors.get(identity,{}).get(frame)==box and self.anchors[identity].get(frame)==center:return
        self._checkpoint();self.anchors[identity][frame]=center
        self.box_anchors.setdefault(identity,{})[frame]=box

    def remove_anchors(self,identity,frames):
        frames=list(frames);count=super().remove_anchors(identity,frames)
        if count:
            for frame in frames:self.box_anchors.get(identity,{}).pop(int(frame),None)
        return count

    def box_preview(self,tail='keep',join_frame=None):
        xy,visible,_=self.preview(tail,join_frame)
        boxes=self.original_boxes.copy()
        for identity in self.point_ids:
            column=self._point_index[identity]
            # Point-style dragging translates the whole box; its size is kept.
            boxes[:,column,:2]+=xy[:,column]-self.original_xy[:,column]
            sizes={frame:np.asarray(box[2:]) for frame,box in self.box_anchors.get(identity,{}).items()
                   if frame in self.anchors[identity]}
            anchors=sorted(self.anchors[identity].items())
            def size_at(frame):
                if frame in sizes:return sizes[frame]
                index=frame-int(self.frames[0]);size=self.original_boxes[index,column,2:]
                if np.isfinite(size).all():return size
                usable=np.flatnonzero(np.isfinite(self.original_boxes[:,column,2:]).all(axis=1))
                if not len(usable):raise ValueError('No original box size for this object')
                return self.original_boxes[usable[np.argmin(abs(self.frames[usable]-frame))],column,2:]
            pairs=list(zip(anchors,anchors[1:]))
            if tail=='next' and anchors:
                last,value=anchors[-1]
                candidates=np.flatnonzero((self.frames>last)&self.original_visible[:,column])
                if join_frame is not None:candidates=candidates[self.frames[candidates]==join_frame]
                if len(candidates):
                    frame=int(self.frames[candidates[0]])
                    pairs.append(((last,value),(frame,(*self.original_xy[candidates[0],column],True))))
            for (first,a),(last,b) in pairs:
                if not a[2] or not b[2]:continue
                if self.interpolation_gap_frames is not None and last-first>self.interpolation_gap_frames:continue
                region=(self.frames>=first)&(self.frames<=last)
                weight=(self.frames[region]-first)/(last-first)
                boxes[region,column,2:]=size_at(first)+(size_at(last)-size_at(first))*weight[:,None]
                boxes[region,column,:2]=xy[region,column]-boxes[region,column,2:]/2
            for frame,box in self.box_anchors.get(identity,{}).items():
                if frame not in self.anchors[identity]:continue
                index=frame-int(self.frames[0]);boxes[index,column,2:]=box[2:]
                boxes[index,column,:2]=xy[index,column]-np.asarray(box[2:])/2
        return boxes,visible

    def _write_rows(self,pending,xy,visible,labels):
        count=super()._write_rows(pending,xy,visible,labels)
        boxes,_=self.box_preview(*self._box_save_tail)
        temp=pending.with_name(pending.name+'.boxes')
        try:
            with pending.open(newline='') as source,temp.open('w',newline='') as target:
                reader=csv.DictReader(source);writer=csv.DictWriter(target,fieldnames=reader.fieldnames)
                writer.writeheader()
                for row in reader:
                    index=int(row['frame'])-int(self.frames[0]);column=self._point_index[int(row['point_id'])]
                    box=boxes[index,column]
                    if np.isfinite(box).all():row.update(zip(('bbox_x','bbox_y','bbox_w','bbox_h'),box))
                    writer.writerow(row)
            temp.replace(pending)
        finally:temp.unlink(missing_ok=True)
        return count

    def _save_csv(self,output=None,*,tail='keep',join_frame=None):
        self._box_save_tail=(tail,join_frame)
        output=super()._save_csv(output,tail=tail,join_frame=join_frame)
        metadata=json.loads(output.with_suffix('.json').read_text())
        metadata['object_geometry']='axis-aligned box'
        metadata['manual_edits']['box_anchors']=self.box_anchors
        write_json(output.with_suffix('.json'),metadata)
        self._saved_boxes=deepcopy(self.box_anchors)
        return output
