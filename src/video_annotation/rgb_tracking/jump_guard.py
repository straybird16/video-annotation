"""Opt-in, immutable acceleration-cutoff proposals for points and object boxes."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
from uuid import uuid4

import numpy as np

from ..common.validation import require_no_output_references
from .tapnextpp import contained_path, write_json
from .track_json import load_tracks_json, export_tracks_json, _rebase_metadata, _relative


def default_destination(tracks):
    return Path(tracks).parent/'corrected-jump/tracks.json'


def acceleration_cutoff(frames, centers, visible, maximum):
    """First excess Euclidean second difference, in source pixels/frame².

    Three consecutive visible source frames are required; no comparison bridges
    occlusion, absent samples or a query start. The offending third frame is
    excluded. Constant velocity is not penalized.
    """
    if isinstance(maximum, bool) or not np.isfinite(maximum) or maximum <= 0:
        raise ValueError('Maximum acceleration must be finite and positive (pixels/frame²)')
    frames=np.asarray(frames);centers=np.asarray(centers,float);visible=np.asarray(visible,bool)
    if centers.shape!=(len(frames),2) or visible.shape!=(len(frames),):
        raise ValueError('Expected one center and visibility value per frame')
    if len(frames)<3:return None
    valid=visible & np.isfinite(centers).all(axis=1)
    contiguous=(np.diff(frames)==1)
    eligible=valid[:-2]&valid[1:-1]&valid[2:]&contiguous[:-1]&contiguous[1:]
    acceleration=np.linalg.norm(np.diff(centers,n=2,axis=0),axis=1)
    matches=np.flatnonzero(eligible & (acceleration>maximum))
    if not len(matches):return None
    index=int(matches[0])+2
    return dict(index=index,frame=int(frames[index]),acceleration_px_per_frame2=float(acceleration[index-2]))


def propose_jump_guard(tracks, output=None, *, max_acceleration, point_ids=None):
    """Save one independent JSON proposal; never overwrite inputs or destinations.

    A corrected input is evaluated as it currently exists. Its already-applied
    edits become this proposal's baseline, with an exact input hash/path retained
    in provenance. They are not replayed against an older unfiltered base on load.
    """
    source=contained_path(tracks,'data')
    output=contained_path(output or default_destination(source),'data')
    if output.suffix.lower()!='.json' or output in (source,source.with_suffix('.json')):
        raise ValueError('Choose a separate proposal tracks.json destination under data')
    if output.exists():raise ValueError(f'Proposal destination exists; choose a new file: {output}')
    digest=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    hashes={source:digest(source)}
    if source.suffix.lower()=='.json':value=load_tracks_json(source)
    elif source.suffix.lower()=='.csv':
        hashes[source.with_suffix('.json')]=digest(source.with_suffix('.json'))
        with tempfile.TemporaryDirectory(prefix='.jump-input-',dir=source.parent) as folder:
            path=Path(folder)/'tracks.json'
            export_tracks_json(source,path,destination=source.parent/'tracks.json')
            value=load_tracks_json(path)
    else:raise ValueError('Jump guard accepts public track JSON or point/box CSV with metadata')
    ids=[track['point_id'] for track in value['tracks']]
    selected=set(ids if point_ids is None else point_ids)
    if not selected or not selected<=set(ids):raise ValueError('Select existing nonempty track IDs')
    # Validate even a file with no sufficiently long tracks.
    acceleration_cutoff([],np.empty((0,2)),[],max_acceleration)
    cuts=[];removed=0
    for track in value['tracks']:
        columns=track['columns'];rows=track['samples']
        if track['point_id'] not in selected:continue
        position={key:columns.index(key) for key in ('frame','x','y','visible')}
        cutoff=acceleration_cutoff([r[position['frame']] for r in rows],
            np.asarray([[r[position['x']],r[position['y']]] for r in rows]).reshape(-1,2),
            [r[position['visible']] for r in rows],max_acceleration)
        if cutoff is not None:
            removed_here=len(rows)-cutoff['index'];removed+=removed_here
            track['samples']=rows[:cutoff.pop('index')]
            cuts.append(dict(point_id=track['point_id'],discarded_samples=removed_here,**cutoff))
    metadata=value['metadata']
    # Existing manual estimates remain in the kept rows, and all their editable
    # provenance is still in the immutable input. Replaying its anchors here
    # would silently resurrect the removed native tail in the review UI.
    metadata.pop('manual_edits',None)
    metadata=_rebase_metadata(metadata,source.parent,output.parent)
    for key in ('json_source','tracks_sha256','tracks_bytes','input_signature'):
        metadata.pop(key,None)
    metadata.update(tracks=output.name,point_rows=sum(len(t['samples']) for t in value['tracks']),
        correction_proposal=dict(kind='acceleration_jump_guard',approved=False,
            source_tracks=os.path.relpath(source,output.parent),source_tracks_sha256=hashes[source],
            max_acceleration_px_per_frame2=float(max_acceleration),selected_point_ids=sorted(selected),
            rule='first excess Euclidean second difference over three consecutive visible source frames; exclusive cutoff',
            cutoffs=cuts))
    if source.suffix.lower()=='.csv':
        metadata['correction_proposal'].update(source_metadata=os.path.relpath(source.with_suffix('.json'),output.parent),
            source_metadata_sha256=hashes[source.with_suffix('.json')])
    for track in value['tracks']:
        patch=track['reference'].get('patch',{})
        if patch.get('mask'):patch['mask']=_relative(patch['mask'],source.parent,output.parent)
        if 'mask' in track['columns']:
            column=track['columns'].index('mask')
            for row in track['samples']:
                if isinstance(row[column],dict) and row[column].get('path'):
                    row[column]['path']=_relative(row[column]['path'],source.parent,output.parent)
    policy=metadata.setdefault('track_policy',{})
    policy.update(version=2,trimmed_terminal_rows=True)
    for track in value['tracks']:
        identity=str(track['point_id']);cols=track['columns'];rows=track['samples']
        visible=[row[cols.index('frame')] for row in rows if row[cols.index('visible')]]
        policy.setdefault('point_end_frames',{})[identity]=visible[-1] if visible else None
        policy.setdefault('point_storage_end_frames',{})[identity]=rows[-1][cols.index('frame')] if rows else None
    value['metadata']=metadata
    require_no_output_references(value)
    if any(digest(path)!=saved for path,saved in hashes.items()):
        raise ValueError('Input changed while filtering; reload before proposing corrections')
    output.parent.mkdir(parents=True,exist_ok=True)
    pending=output.with_name('.'+output.name+'.partial-'+uuid4().hex)
    try:
        write_json(pending,value)
        load_tracks_json(pending)
        # Atomic no-clobber publication; even a concurrently created manual
        # correction must not be overwritten by this automatic proposal.
        os.link(pending,output)
    finally:pending.unlink(missing_ok=True)
    return dict(output=str(output),affected_tracks=len(cuts),discarded_samples=removed,cutoffs=cuts,
                correction_proposal='acceleration_jump_guard')
