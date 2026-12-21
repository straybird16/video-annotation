"""Mask/box-prompted OSTrack and checked, one-file-per-video box exports."""
from contextlib import ExitStack
from copy import deepcopy
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from uuid import uuid4

import cv2
import numpy as np

from ..common.geometry import mask_bbox
from ..common.source_paths import video_key
from ..common.video import probe_video
from ..paths import models_root
from .annotations import read_reference_file, reference_path
from .tapnextpp import ROOT, contained_path, write_json


def options_for(options=None):
    defaults = dict(repo=str(models_root()/'OSTrack'), parameters='vitb_384_mae_ce_32x4_ep300',
                    conda_env='ostrack', conda_executable='', threads=1, center_acceleration_limit=0.)
    if options is not None and (not isinstance(options,dict) or set(options)-set(defaults)):
        raise ValueError('OSTrack options: repo, parameters, conda_env, conda_executable, threads, center_acceleration_limit')
    value = {**defaults,**(options or {})}
    value['repo'] = str(Path(value['repo']).expanduser().resolve())
    if isinstance(value['threads'],bool) or not isinstance(value['threads'],int) or value['threads'] < 1:
        raise ValueError('OSTrack threads must be positive')
    if not all(isinstance(value[k],str) and value[k].strip() for k in ('parameters','conda_env')):
        raise ValueError('OSTrack parameters and conda_env must be nonempty strings')
    limit=value['center_acceleration_limit']
    if isinstance(limit,bool) or not isinstance(limit,(int,float)) or not np.isfinite(limit) or limit<0:
        raise ValueError('center_acceleration_limit must be nonnegative pixels/frame²; 0 disables')
    return value


def paths_for(video, options=None):
    key=video_key(video)
    variant=Path('ostrack')
    limit=(options or {}).get('center_acceleration_limit',0.)
    if limit:variant=variant/('guarded-accel'+format(limit,'g'))
    return dict(tracks=ROOT/'data/pseudo-ground-truths/point_tracks'/key/variant/'tracks.json',
                overlay=ROOT/'outputs/videos/point_tracks'/key/variant/'boxes.mp4',
                profile=ROOT/'outputs/runs/point_tracks'/key/variant/'profile.json')


def _box(box, size):
    value=np.asarray(box,float)
    if (value.shape!=(4,) or not np.isfinite(value).all() or min(value[:2])<0
            or min(value[2:])<=0 or np.any(value[:2]+value[2:]>size)):
        raise ValueError('Reference box must be finite positive in-frame XYWH')
    return value.tolist()


def collect_queries(video, reference=None, *, include_sam=True):
    """Keep source point IDs; standalone SAM ROIs retain their IDs in provenance.

    Canonical point_<ID> SAM copies are not separate annotation identities.
    Numeric SAM ROI IDs occupy a separate namespace: allocate unused output IDs
    deterministically, retaining the original ROI ID and reference-file pointer.
    """
    video=contained_path(video,'data'); source=probe_video(video)[0]
    size=np.array([source['width'],source['height']])
    queries=[]; skipped=[]; fingerprints=set()
    path=reference_path(video)
    value=reference
    if value is None and path.is_file(): value=read_reference_file(path)
    if value:
        path=Path(value.get('_reference_path') or path)
        labels=value.get('point_labels',[{} for _ in value['points_xy']])
        for i,point in enumerate(value['points_xy']):
            identity=int(value.get('point_ids',list(range(len(value['points_xy']))))[i])
            patch=deepcopy(value.get('patches',[{} for _ in value['points_xy']])[i])
            start=int(value.get('point_frames',[value['frame']]*len(value['points_xy']))[i])
            box=patch.get('bbox_xywh'); mask=patch.get('mask')
            try:
                if box is None and mask is not None:
                    array=(cv2.imread(str(contained_path(path.parent/mask,'data')),cv2.IMREAD_UNCHANGED)
                           if isinstance(mask,str) else np.asarray(mask))
                    if array is None or array.shape!=(size[1],size[0]): raise ValueError('Invalid initial mask')
                    box=mask_bbox(array)
                if box is None:
                    skipped.append(dict(point_id=identity,reason='No box or mask prompt'));continue
                box=_box(box,size)
                if not 0<=start<source['number_of_frames']: raise ValueError('Invalid reference frame')
                if isinstance(mask,str): patch['mask']=str(contained_path(path.parent/mask,'data'))
                else: patch.pop('mask',None)
                patch['bbox_xywh']=box
                queries.append(dict(point_id=identity,frame=start,bbox_xywh=box,
                    patch=patch,label=labels[i],reference_file=str(path),reference_id=str(identity)))
                fingerprints.add((start,tuple(box)))
            except (OSError,ValueError,TypeError) as error:
                skipped.append(dict(point_id=identity,reason=str(error)))
    used={q['point_id'] for q in queries}
    all_point_ids=set((value or {}).get('point_ids',[]))
    if include_sam and reference is None:
        from ..mask_tracking.annotations import saved_references
        for roi,path in saved_references(video).items():
            # Routed point copies share identity even when their old preview
            # differs slightly from the current reviewed reference mask.
            if roi.startswith('point_') and roi[6:].isdigit() and int(roi[6:]) in all_point_ids: continue
            try:
                item=json.loads(path.read_text());prompt=item.get('prompt',{})
                box=item.get('bbox_xywh') or prompt.get('bbox_xywh')
                if box is None and prompt.get('mask'):
                    array=cv2.imread(str(contained_path(path.parent/prompt['mask'],'data')),cv2.IMREAD_UNCHANGED)
                    if array is None or array.shape!=(size[1],size[0]): raise ValueError('Invalid SAM reference mask')
                    box=mask_bbox(array)
                if box is None: continue
                box=_box(box,size);start=int(item['frame'])
                if (start,tuple(box)) in fingerprints: continue
                if not 0<=start<source['number_of_frames']: raise ValueError('Invalid SAM reference frame')
                identity=0
                while identity in used or identity in all_point_ids: identity+=1
                used.add(identity);fingerprints.add((start,tuple(box)))
                patch=dict(bbox_xywh=box,radius=max(4,int(np.ceil(np.hypot(box[2],box[3])/2))))
                if prompt.get('mask'):patch['mask']=str(contained_path(path.parent/prompt['mask'],'data'))
                queries.append(dict(point_id=identity,frame=start,bbox_xywh=box,patch=patch,
                    label=dict(category='object_center',properties=[]),reference_file=str(path),reference_id=roi))
            except (OSError,ValueError,KeyError,TypeError) as error:
                skipped.append(dict(roi_id=roi,reason=str(error)))
    return source,sorted(queries,key=lambda q:q['point_id']),skipped


def merge_box_tracks(manifest, output=None, *, delete_parts=True):
    """Merge native frame,XYWH text files; verify public JSON before unlinking.

    Only explicitly listed part files are removed, never masks/references or
    unrelated predictions. A failed/changed part or failed publication retains
    all inputs. Query starts and one-row-per-frame coverage are checked exactly.
    """
    manifest=Path(manifest);job=json.loads(manifest.read_text())
    output=contained_path(output or job['output'],'data')
    video=contained_path(job['video'],'data');source=job['source']
    queries=job['queries'];arrays={};hashes={}
    cutoffs={int(item['point_id']):item for item in job.get('guard_cutoffs',[])}
    ends={q['point_id']:cutoffs.get(q['point_id'],{}).get('frame',job['frame_count']) for q in queries}
    for q in queries:
        if not q['frame']<ends[q['point_id']]<=job['frame_count']:
            raise ValueError('Invalid guarded track ending')
    for q in queries:
        path=contained_path(q['output'],'data')
        if path.suffix.lower() != '.txt' or path == video or path == output:
            raise ValueError('Only explicit native .txt parts may be retired')
        raw=path.read_bytes();hashes[path]=hashlib.sha256(raw).hexdigest()
        a=np.loadtxt(io.BytesIO(raw),ndmin=2)
        if a.shape[1] == 4:  # Legacy native OSTrack xywh rows.
            a=np.column_stack([np.arange(q['frame'],q['frame']+len(a)),a])
        expected=np.arange(q['frame'],ends[q['point_id']])
        if (a.shape!=(len(expected),5) or not np.array_equal(a[:,0],expected)
                or not np.isfinite(a).all() or (a[:,3:]<=0).any()):
            raise ValueError(f'Incomplete or invalid part: {path}; inputs retained')
        if not np.allclose(a[0,1:],q['bbox_xywh'],rtol=0,atol=1e-5):
            raise ValueError(f'Initializer differs from reference: {path}')
        arrays[q['point_id']]=a
    if not arrays or len(arrays)!=len(queries): raise ValueError('Need unique nonempty track IDs')
    output.parent.mkdir(parents=True,exist_ok=True)
    from .track_json import export_tracks_json
    from ..common.validation import require_no_output_references
    ids=[q['point_id'] for q in queries];first=min(q['frame'] for q in queries)
    with tempfile.TemporaryDirectory(prefix='.box-merge-',dir=output.parent) as folder:
        path=Path(folder)/'points.csv'
        with path.open('w',newline='') as stream:
            writer=csv.writer(stream);writer.writerow(['frame','point_id','x','y','visible','quality_score',
                'bbox_x','bbox_y','bbox_w','bbox_h','category','backend'])
            for frame in range(first,job['frame_count']):
                for q in queries:
                    if frame<q['frame'] or frame>=ends[q['point_id']]:continue
                    x,y,w,h=arrays[q['point_id']][frame-q['frame'],1:]
                    writer.writerow([frame,q['point_id'],x+w/2,y+h/2,1,1,x,y,w,h,q['label'].get('category','unassigned'),'ostrack'])
        patches=[]
        for q in queries:
            patch=deepcopy(q['patch'])
            if patch.get('mask'):patch['mask']=os.path.relpath(patch['mask'],path.parent)
            patches.append(patch)
        meta=dict(schema_version=1,kind='rgb_point_tracks',tracker='ostrack',tracks=path.name,
            source_video=os.path.relpath(video,path.parent),source_size_px=[source['width'],source['height']],
            source_file_stat=[video.stat().st_size,video.stat().st_mtime_ns],source_metadata_fps=source['fps'],
            coordinate_space='displayed_video_pixels_xy',display_rotation_degrees=source['display_rotation_degrees'],
            point_ids=ids,query_frame=first,query_frames=[q['frame'] for q in queries],
            query_points_xy=[[q['bbox_xywh'][0]+q['bbox_xywh'][2]/2,q['bbox_xywh'][1]+q['bbox_xywh'][3]/2] for q in queries],
            query_patches=patches,point_labels=[q['label'] for q in queries],frames=job['frame_count']-first,
            score_semantics='Finite box presence only; no calibrated confidence or physical visibility measurement',
            object_geometry='axis-aligned box',input_signature=job.get('signature'),ostrack_options=job.get('options'),
            inference_jump_guard=dict(enabled=bool((job.get('options') or {}).get('center_acceleration_limit',0)),
                max_acceleration_px_per_frame2=(job.get('options') or {}).get('center_acceleration_limit',0),cutoffs=list(cutoffs.values())),
            reference_ids=[dict(point_id=q['point_id'],reference_id=q['reference_id'],
                reference_file=os.path.relpath(q['reference_file'],path.parent)) for q in queries],
            track_policy=dict(version=2, trimmed_terminal_rows=True, source_fps=source['fps'], reacquire_seconds=.5,
                point_modes={str(i):'retain_native' for i in ids},
                point_start_frames={str(q['point_id']):q['frame'] for q in queries},
                point_end_frames={str(i):ends[i]-1 for i in ids},
                point_storage_end_frames={str(i):ends[i]-1 for i in ids}))
        require_no_output_references(meta);write_json(path.with_suffix('.json'),meta)
        staged=Path(folder)/'tracks.json'
        export_tracks_json(path,staged,destination=output)
        value=json.loads(staged.read_text())
        for track in value['tracks']:
            a=arrays[track['point_id']];cols=track['columns']
            actual=np.asarray([[row[cols.index(k)] for k in ('frame','bbox_x','bbox_y','bbox_w','bbox_h')] for row in track['samples']],float)
            if not np.array_equal(a,actual):raise ValueError('Merged data differs from native parts')
        if any(hashlib.sha256(p.read_bytes()).hexdigest()!=digest for p,digest in hashes.items()):
            raise ValueError('A native part changed during merge; inputs retained')
        staged.replace(output)
    # Publication succeeded; only now retire listed intermediates.
    if delete_parts:
        for path in hashes:path.unlink()
    return dict(output=str(output),tracks=len(queries),samples=sum(len(a) for a in arrays.values()),
                deleted_parts=len(hashes) if delete_parts else 0)


class Processor:
    device='cuda'
    def __init__(self, options=None, *, max_frames=None):
        self.options=options_for(options);self.max_frames=max_frames;self.child=None
    def _release_gpu_model(self):
        if self.child is not None and self.child.poll() is None:
            self.child.terminate();self.child.wait()
        self.child=None
    def close(self):self._release_gpu_model()
    def process(self,video,reference=None,*,overlay=False,force=False,overlay_fps=120,max_width=1280,
                progress=None,cancel=None,render_options=None,output=None):
        from .workflow import check_cancel
        from ..common.gpu_lifecycle import model_lease
        source,queries,skipped=collect_queries(video,reference)
        if not queries:return dict(output=None,skipped=skipped,tracks=0)
        count=source['number_of_frames'] if self.max_frames is None else min(source['number_of_frames'],min(q['frame'] for q in queries)+self.max_frames)
        queries=[q for q in queries if q['frame']<count]
        paths=paths_for(video,self.options)
        if output is not None:paths['tracks']=contained_path(output,'data')
        output=paths['tracks']
        if output.suffix.lower()!='.json':raise ValueError('OSTrack output must be one tracks.json file')
        signature_options=dict(self.options)
        if not signature_options.get('center_acceleration_limit'):
            signature_options.pop('center_acceleration_limit',None)  # Reuse pre-guard baseline exports.
        signature=hashlib.sha256(json.dumps(dict(queries=queries,source=[Path(video).stat().st_size,Path(video).stat().st_mtime_ns],
             options=signature_options,frames=count),sort_keys=True).encode()).hexdigest()
        if output.is_file() and not force:
            saved=json.loads(output.read_text())
            if saved.get('metadata',{}).get('input_signature')==signature:
                result=dict(output=str(output),reused=True,tracks=len(queries),skipped=skipped)
                if overlay:result['overlay']=self.render(video,**dict(overlay_fps=overlay_fps,max_width=max_width,progress=progress,cancel=cancel,render_options=render_options))
                return result
            raise ValueError(f'OSTrack inputs/settings changed for {Path(video).name}; use --force to archive and rebuild')
        output.parent.mkdir(parents=True,exist_ok=True)
        parts=output.parent/('.ostrack-'+signature[:12]);parts.mkdir(exist_ok=True)
        job=dict(video=str(Path(video).resolve()),ffmpeg=shutil.which('ffmpeg') or '/usr/bin/ffmpeg',source=source,width=source['width'],height=source['height'],
            frame_count=count,queries=queries,options=self.options,output=str(output),signature=signature,
            receipt=str(parts/'receipt.json'))
        for q in queries:q['output']=str(parts/f"point_{q['point_id']}.txt")
        manifest=parts/'job.json';write_json(manifest,job)
        paths['profile'].parent.mkdir(parents=True,exist_ok=True)
        log=paths['profile'].parent/'worker.log'
        executable=self.options['conda_executable'] or shutil.which('conda') or str(Path.home()/'miniforge3/bin/conda')
        hook=Path(executable).absolute().parent.parent/'etc/profile.d/conda.sh'
        if not hook.is_file():raise ValueError('Set OSTrack conda_executable to locate conda.sh')
        env=dict(os.environ)
        for k in list(env):
            if k.startswith(('CONDA_','_CONDA_','_CE_')) or k in ('PYTHONPATH','PYTHONHOME','VIRTUAL_ENV','VIRTUAL_ENV_PROMPT'):
                env.pop(k,None)
        env.update(PYTHONNOUSERSITE='1',OMP_NUM_THREADS=str(self.options['threads']),OPENBLAS_NUM_THREADS=str(self.options['threads']))
        command=['bash','--noprofile','--norc','-c','set -e\nsource "$1"\nconda activate "$2"\nshift 2\nexec "$@"',
                 'annotation-ostrack',str(hook),self.options['conda_env'],'python',str(Path(__file__).with_name('_ostrack_worker.py')),str(manifest)]
        if progress:progress(f'OSTrack: {Path(video).name}, {len(queries)} boxes, {count} source frames; {log}')
        with model_lease(self),log.open('w') as stream:
            self.child=subprocess.Popen(command,env=env,stdout=stream,stderr=subprocess.STDOUT)
            try:
                last=None
                while self.child.poll() is None:
                    check_cancel(cancel)
                    lines=log.read_text().splitlines()
                    if lines and lines[-1]!=last:
                        last=lines[-1]
                        if progress:progress(last)
                    time.sleep(.2)
                if self.child.returncode:raise RuntimeError(f'OSTrack worker exited {self.child.returncode}: {log.read_text()[-2500:]}')
            finally:
                self.close()
        receipt=json.loads(Path(job['receipt']).read_text())
        if receipt['errors']:raise ValueError(f'OSTrack object failures; partial files retained: {receipt["errors"]}')
        if receipt.get('guard_cutoffs'):
            job['guard_cutoffs']=receipt['guard_cutoffs'];write_json(manifest,job)
        if output.exists():
            from .workflow import archive_files
            archive_files([output],video_key(video).as_posix())
        result=merge_box_tracks(manifest)
        # Job references are runtime bookkeeping, not a public data dependency.
        shutil.rmtree(parts)
        result.update(reused=False,skipped=skipped,elapsed_seconds=receipt['elapsed_seconds'])
        write_json(paths['profile'],result)
        if overlay:result['overlay']=self.render(video,overlay_fps=overlay_fps,max_width=max_width,progress=progress,cancel=cancel,render_options=render_options)
        return result
    def process_all(self,videos,*,mode='track',overlay_fps=120,max_width=1280,progress=None,
                    cancel=None,force=False,render_options=None,corrected_name='corrected/tracks.json'):
        from .workflow import check_cancel, Cancelled
        results=[];errors=[]
        for index,video in enumerate(videos):
            check_cancel(cancel)
            if progress:progress(f'[{index+1}/{len(videos)}] OSTrack: {Path(video).name}')
            try:
                if mode=='render':
                    from .publication import preferred_tracks
                    from .render import render_tracks
                    paths=paths_for(video,self.options);path=preferred_tracks(paths['tracks'],name=corrected_name)
                    if not path.is_file():continue
                    result=render_tracks(path,paths['overlay'],fps=overlay_fps,max_width=max_width,
                        progress=progress,cancel=cancel,render_options=render_options)
                else:
                    result=self.process(video,overlay=mode=='both',force=force,overlay_fps=overlay_fps,
                        max_width=max_width,progress=progress,cancel=cancel,render_options=render_options)
                results.append(dict(video=str(video),**result))
            except Cancelled:raise
            except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as error:
                item=dict(video=str(video),error=str(error));errors.append(item)
                if progress:progress(f'OSTrack item failed; continuing: {item}')
        return dict(output=f'{len(results)} videos processed; {len(errors)} errors',results=results,errors=errors)
    def render(self,video,*,overlay_fps=120,max_width=1280,progress=None,cancel=None,render_options=None):
        from .render import render_tracks
        p=paths_for(video,self.options)
        return render_tracks(p['tracks'],p['overlay'],fps=overlay_fps,max_width=max_width,
            progress=progress,cancel=cancel,render_options=render_options)
