"""Batch render frame-matched original and corrected point/object overlays."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import csv
from fractions import Fraction
from io import StringIO
from hashlib import sha256
from html import escape
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import subprocess
import time
from urllib.parse import quote
from uuid import uuid4

from ..common.video import h264_encoding_args, probe_video
from ..paths import workspace_root
from . import comparison_draw
from .render_options import normalize_render_options


def add_arguments(parser):
    parser.add_argument('--video', action='append', type=Path, help='select a video; repeat for a queue')
    parser.add_argument('--source-dir', type=Path, help='limit discovery to this video folder')
    parser.add_argument('--version', action='append', help='exact saved version key; repeat for multiple versions')
    parser.add_argument('--output-dir', type=Path, help='default: outputs/videos/point_tracks/comparisons')
    parser.add_argument('--jobs', type=int, default=1, help='videos encoded concurrently')
    parser.add_argument('--fps', type=float, default=120.)
    parser.add_argument('--source-time', action='store_true',
                        help='sample source time at --fps (Android capture FPS, video_metadata.json FPS or source PTS)')
    parser.add_argument('--crf', type=int, default=18)
    parser.add_argument('--preset', default='ultrafast')
    parser.add_argument('--overlay-scale', type=float, default=1.,
                        help='scale marker radii, label size and stroke widths (e.g. 2)')
    parser.add_argument('--bold-labels', action='store_true', help='draw track IDs in bold')
    parser.add_argument('--list', action='store_true', help='list available versions without encoding')


def _write(path, value):
    pending = path.with_name('.'+path.name+'.'+uuid4().hex)
    try:
        pending.write_text(value, encoding='utf-8')
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def _stat(path):
    st = path.stat()
    return [str(path), st.st_size, st.st_mtime_ns]


def _version_inputs(version):
    # JSON collections are canonical. Legacy CSVs have a separate metadata sidecar.
    paths = []
    for p in version.input_paths:
        paths.append(_stat(p))
        if p.suffix.lower()=='.csv' and p.with_suffix('.json').is_file():
            paths.append(_stat(p.with_suffix('.json')))
    return paths


def _edit_sources(version):
    return [dict(source=str(e.path), base=str(e.base), category=e.category,
                 point_ids=sorted(e.point_ids), deleted_ids=sorted(e.deleted_ids),
                 derive_smoothing=e.derive_smoothing) for e in version.edits]


def _box_table(layers):
    # Preserve the full source clock independently of the overlay frame rate.
    output = StringIO(newline='')
    writer = csv.writer(output, lineterminator='\n')
    writer.writerow(('frame','point_id','bbox_x','bbox_y','bbox_w','bbox_h'))
    by_frame = {}
    for layer in layers:
        for frame, boxes in layer.items():
            dest = by_frame.setdefault(frame, {})
            if dest.keys() & boxes.keys():
                raise ValueError(f'Two box sources claimed the same object at frame {frame}')
            dest.update(boxes)
    for frame, boxes in sorted(by_frame.items()):
        for ident, box in sorted(boxes.items()):
            writer.writerow((frame, ident, *box))
    return output.getvalue()


def _box_file_current(row):
    if 'box_file' not in row:
        return True
    path = Path(row['box_file'])
    return path.is_file() and sha256(path.read_bytes()).hexdigest() == row['box_sha256']


def _url(path):
    return quote(path.as_posix(), safe='/')


def _index(folder, rows, excluded=()):
    groups = {}
    for row in rows:
        groups.setdefault(row['video'],[]).append(row)
    articles = []
    for video, items in sorted(groups.items()):
        cells = []
        for row in items:
            name = escape(row['version'])
            if row.get('state')!='complete':
                cells.append(f'<li><b>{name}</b><small>{escape(row.get("error",row["state"]))}</small></li>')
                continue
            url = _url(Path(row['file']))
            counts = ' · '.join(f'{c.replace("object_center","object")} {row["categories"].get(c,0)}' for c in ('planar','physical','object_center'))
            cells.append(f'<li><a href="{url}">{name}</a><small>{counts}</small>'
                         f'<video controls preload="none" src="{url}" aria-label="{name}"></video></li>')
        fps=next((r['fps'] for r in items if r.get('state')=='complete'),120)
        controls=(''.join(f'<button type="button" data-action="{action}">{label}</button> ' for action,label in
                         [('prev','−1 frame'),('play','Play / pause together'),('next','+1 frame')])
                  if any(r.get('state')=='complete' for r in items) else '')
        articles.append(f'<article data-fps="{fps}"><h2>'+escape(video)+'</h2>'+controls+
                        '<span role="status"></span><ul>'+''.join(cells)+'</ul></article>')
    omissions = ''
    if excluded:
        omissions = ('<details><summary>Unavailable comparisons ('+str(len(excluded))+')</summary><ul>' +
            ''.join('<li>'+escape(str(r['video']))+'<small>'+escape(str(r['reason']))+'</small></li>' for r in excluded)+'</ul></details>')
    html = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Track comparisons</title><style>
body{font:16px system-ui,sans-serif;color:#182d3b;background:#f4f6f6;margin:2rem}article{background:white;padding:1rem 1.25rem;margin:1rem 0;border:1px solid #ccd7d9;border-radius:8px}
h1{font-size:1.65rem}h2{font-size:1rem;overflow-wrap:anywhere}ul{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(260px,100%),1fr));padding:0;list-style:none;gap:1rem}video{width:100%;max-height:48vh;background:#152027}small{display:block;margin:.3rem 0;color:#475a63}a{color:#005c70}button{cursor:pointer;padding:.35rem .7rem}</style>
<h1>Track comparisons</h1>""" + omissions + ''.join(articles) + """<script>
const pendingSeek=new WeakMap();
function ready(v){if(v.readyState>=1)return Promise.resolve();return new Promise((resolve,reject)=>{
  const cleanup=()=>{v.removeEventListener('error',fail);v.removeEventListener('loadedmetadata',done)};
  const done=()=>{cleanup();resolve()},fail=()=>{cleanup();reject(Error('Video could not be opened'))};
  v.addEventListener('error',fail);v.addEventListener('loadedmetadata',done);v.load()})}
for(const group of document.querySelectorAll('article')){
  const vs=[...group.querySelectorAll('video')],fps=+group.dataset.fps;
  const status=group.querySelector('[role=status]');
  const seek=(v,t)=>{if(Math.abs(v.currentTime-t)>.4/fps){pendingSeek.set(v,t);v.currentTime=t}};
  for(const v of vs){
    v.addEventListener('seeking',()=>{const t=v.currentTime;
      if(Math.abs((pendingSeek.get(v)??Infinity)-t)<.5/fps)return;
      for(const x of vs)if(x!==v&&x.readyState>=1)seek(x,t)});
    v.addEventListener('seeked',()=>pendingSeek.delete(v));
    v.addEventListener('pause',()=>vs.forEach(x=>{if(x!==v&&!x.paused)x.pause()}));
  }
  for(const b of group.querySelectorAll('button'))b.onclick=async()=>{
    try{const current=vs.find(v=>v.readyState>=1)||vs[0],action=b.dataset.action;
      if(action==='play'&&vs.some(v=>!v.paused)){vs.forEach(v=>v.pause());return}
      status.textContent='Loading…';await Promise.all(vs.map(ready));
      const step=action==='next'?1:action==='prev'?-1:0;
      const base=current.ended&&action==='play'?0:current.currentTime;
      const t=Math.max(0,Math.min(Math.min(...vs.map(v=>v.duration))-1/fps,
                                (Math.round(base*fps)+step)/fps));
      for(const v of vs){v.pause();seek(v,t)}
      if(action==='play')await Promise.all(vs.map(v=>v.play()));
      status.textContent='Output frame '+Math.round(t*fps);
    }catch(e){status.textContent=e.message}
  }
}
</script></html>"""
    _write(folder/'index.html',html)


def _record(version, video_key, frame_count, fps, opts, video, folder):
    parts = Path(version.name)
    if not parts.parts or parts.is_absolute() or '..' in parts.parts:
        raise ValueError(f'Invalid comparison version {version.name}')
    target = folder/video_key/parts/'combined.mp4'
    box_baselines = [(str(base), sorted(ids)) for base, ids in version.box_baselines]
    signature = sha256(json.dumps([3,_stat(video),_version_inputs(version),_edit_sources(version),box_baselines,version.name,
                                   frame_count,fps,opts], sort_keys=True).encode()).hexdigest()
    return target, dict(video=video_key.as_posix(), version=version.name, state='pending',
                        file=target.relative_to(folder).as_posix(), signature=signature)


def _encode(video, targets, frame_count, fps, size, options, temp, progress, cancel, sampling=None):
    # libass uses centiseconds. Set *temporary* 10 fps PTS so its intervals are
    # frame-exact even on 500 fps/VFR sources, then assign the requested preview PTS.
    rate = Fraction(str(fps)).limit_denominator(100000)
    count = len(targets)
    source_count = frame_count if sampling is None else len(sampling.starts)-1
    source_filter = f'[0:v:0]trim=end_frame={source_count},'
    input_rate = ['-r',str(rate)]
    if sampling is not None:
        if sampling.input_rate is None:
            input_rate = []
            source_filter += 'setpts=PTS-STARTPTS,'
        else:
            acquisition = sampling.input_rate
            input_rate = ['-r',str(acquisition)]
            source_filter += f'settb={acquisition.denominator}/{acquisition.numerator},setpts=N,'
        source_filter += (f'fps=fps={rate}:start_time=0:round=up:eof_action=pass,'
                          f'tpad=stop_mode=clone:stop=-1,trim=end_frame={frame_count},')
    filters = [source_filter+'settb=1/10,setpts=N,setsar=1']
    inputs = [f'v{i}' for i in range(count)]
    if (temp/'common.ass').exists():
        filters[0] += ',ass=common.ass'
    filters[0] += (',split='+str(count) if count>1 else '') + ''.join(f'[{v}]' for v in inputs)
    cmd = ['ffmpeg','-hide_banner','-v','error','-nostdin','-n','-threads','2',*input_rate,'-i',str(video),
           '-filter_complex_threads','1','-progress','pipe:1','-nostats']
    for i,name in enumerate(inputs):
        filters.append(f'[{name}]ass={i}.ass,format=yuv420p,pad=ceil(iw/2)*2:ceil(ih/2)*2,'
                       f'settb={rate.denominator}/{rate.numerator},setpts=N[o{i}]')
    cmd.extend(['-filter_complex',';'.join(filters)])
    encoding = h264_encoding_args(crf=options['crf'],preset=options['preset'],fast_decode=options['fast_decode'])
    # The frame count is known. Reserve the MP4 sample table up front instead
    # of making faststart rewrite every byte of several simultaneous outputs.
    moov = encoding.index('-movflags')
    encoding[moov:moov+2] = ['-moov_size', str(65536+32*frame_count)]
    for i, target in enumerate(targets):
        cmd.extend(['-map',f'[o{i}]','-map_metadata','-1','-an','-frames:v',str(frame_count),'-fps_mode','cfr','-r',str(rate),
                    *encoding, str(target)])
    with (temp/'encode.log').open('w+') as log, (temp/'progress').open('w+') as stats:
        with subprocess.Popen(cmd, cwd=temp, stdout=stats, stderr=log) as proc:
            try:
                last = time.monotonic()
                while proc.poll() is None:
                    if cancel and cancel():
                        raise InterruptedError('Render cancelled')
                    if progress and time.monotonic()-last>=12:
                        with (temp/'progress').open() as lines:
                            frames = [line.strip().split('=')[-1] for line in lines if line.startswith('frame=')]
                        if frames:
                            progress(f'{video.name} · {frames[-1]}/{frame_count} frames')
                        last=time.monotonic()
                    try: proc.wait(timeout=.5)
                    except subprocess.TimeoutExpired: pass
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait()
            if proc.returncode:
                log.seek(0)
                raise RuntimeError('FFmpeg: '+log.read()[-1200:].strip())
    for target in targets:
        check = subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
                                'stream=width,height,nb_frames,avg_frame_rate,start_time,duration','-of','json',str(target)],
                               check=True,capture_output=True,text=True,timeout=30)
        stream = json.loads(check.stdout)['streams'][0]
        if (int(stream['nb_frames']) != frame_count or abs(float(Fraction(stream['avg_frame_rate']))-fps)>.002
                or (stream['width'],stream['height']) != (size[0]+size[0]%2,size[1]+size[1]%2)
                or abs(float(stream['start_time'])) > 1e-5 or abs(float(stream['duration'])-frame_count/fps) > 1e-4):
            raise ValueError(f'Encoded dimensions, frame count or timing differ from request: {target}')


def _render_one(video, versions, folder, key, fps, opts, progress, cancel, workspace=None):
    from .comparison_boxes import comparison_boxes
    from .comparison_sources import source_csvs
    from .video_geometry import display_rotation
    source=probe_video(video)[0]
    fps=source['fps'] if fps is None else fps
    frames=source['number_of_frames']
    if opts['max_frames'] is not None:
        frames=min(frames,opts['max_frames'])
    source_count = frames
    sampling = None
    if opts.get('source_time'):
        from .comparison_timing import source_sampling
        sampling = source_sampling(video,source_count,fps)
        opts = {**opts,'sampling':sampling.receipt()}
        frames = sampling.count
    size=(source['width'],source['height'])
    done, queued = [], []
    for version in versions:
        path,row = _record(version,key,frames,fps,opts,video,folder)
        sidecar=path.with_suffix('.json')
        if path.is_file() and sidecar.is_file():
            old=json.loads(sidecar.read_text())
            if old.get('signature')==row['signature'] and old.get('bytes')==path.stat().st_size and _box_file_current(old):
                done.append(old)
                continue
        queued.append((version,path,row))
    if not queued:
        return done
    with TemporaryDirectory(prefix='trackcompare-') as tmp:
        temp=Path(tmp)
        layers={}
        layers_by_version=[]
        staging=[]
        prepared={}
        exports={}
        try:
            for version,path,row in queued:
                cats = {}
                ids = []
                current_layers=[]
                box_layers=[]
                for csv_path,meta,labels in source_csvs(version,cache_dir=temp):
                    if ((meta.get('source_size_px') and list(size)!=meta['source_size_px']) or
                            (display_rotation(meta)!=display_rotation(source))):
                        raise ValueError(f'Source geometry mismatch for {csv_path}')
                    if meta.get('source_file_stat') and list(meta['source_file_stat'])!=_stat(video)[1:]:
                        raise ValueError(f'Source identity mismatch for {csv_path}')
                    detail = dict(file=str(meta.get('comparison_source', csv_path)),point_categories=labels)
                    ids.append(detail)
                    for cat in labels.values(): cats[cat]=cats.get(cat,0)+1
                    policy = meta.get('comparison_bbox_policy')
                    layer_key=(csv_path,tuple(sorted(labels.items())),json.dumps(policy, sort_keys=True))
                    boxes = None
                    if policy is not None and 'object_center' in labels.values():
                        if layer_key not in prepared:
                            prepared[layer_key] = comparison_boxes(csv_path,meta,labels,*size,limit=source_count,cancel=cancel)
                        boxes, detail['bbox_processing'] = prepared[layer_key]
                        box_layers.append(boxes)
                    if layer_key not in layers:
                        layer=temp/f'layer-{len(layers)}'
                        with layer.open('w') as output:
                            comparison_draw.write_layer(output,csv_path,meta,labels,*size,source_count,opts,cancel=cancel,
                                                        output_ticks=sampling.starts if sampling else None, prepared_boxes=boxes)
                        layers[layer_key]=layer
                    current_layers.append(layers[layer_key])
                layers_by_version.append(current_layers)
                row.update(categories=cats,frames=frames,fps=fps,width=size[0],height=size[1],
                           inputs=[str(s.path) for s in version.sources], source=str(video), tracks=ids,
                           correction=str(version.correction) if version.correction else None,
                           base=str(version.base) if version.base else None)
                row['edits'] = _edit_sources(version)
                row['manual_box_baselines'] = {str(base):list(ids) for base,ids in version.box_baselines}
                row['encoding'] = dict(codec='libx264', crf=opts['crf'], preset=opts['preset'])
                if (version.name.startswith('latest_corrections/') and source_count==source['number_of_frames']
                    and (box_layers or any(e.category=='object_center' for e in version.edits))):
                    table_dir = Path(workspace or workspace_root())/'data/pseudo-ground-truths/point_tracks'/key/version.name
                    table = table_dir/'boxes.csv'
                    contents = _box_table(box_layers)
                    exports[path] = (table,contents)
                    row.update(box_file=str(table),box_sha256=sha256(contents.encode()).hexdigest())
                if sampling is not None:
                    row['sampling'] = opts['sampling']
                path.parent.mkdir(parents=True,exist_ok=True)
                staging.append(path.with_name(f'.combined-{uuid4().hex}.mp4'))
            # Identical planar/object layers are drawn once before splitting the
            # decoded stream. Retain per-version layer order when layers overlap.
            common = set.intersection(*(set(group) for group in layers_by_version)) if len(queued)>1 else set()
            groups = [(temp/f'{i}.ass',[layer for layer in group if layer not in common])
                      for i,group in enumerate(layers_by_version)]
            if common:
                groups.append((temp/'common.ass',[layer for layer in layers_by_version[0] if layer in common]))
            for target,group in groups:
                with target.open('w') as stream:
                    stream.write(comparison_draw.header(size))
                    for layer in group:
                        with layer.open() as data:
                            shutil.copyfileobj(data,stream)
            _encode(video,staging,frames,fps,size,opts,temp,progress,cancel,sampling)
            for (_,path,row),pending in zip(queued,staging):
                if path in exports:
                    table,contents = exports.pop(path)
                    table.parent.mkdir(parents=True,exist_ok=True)
                    _write(table,contents)
                pending.replace(path)
                row.update(state='complete',bytes=path.stat().st_size)
                _write(path.with_suffix('.json'),json.dumps(row,indent=2)+'\n')
                done.append(row)
        finally:
            for pending in staging: pending.unlink(missing_ok=True)
    return done


@contextmanager
def _catalog_writer(folder):
    """The OS releases the lock on exit, including an interrupted encoder job."""
    with (folder / '.render.lock').open('a+b') as handle:
        try:
            if os.name == 'nt':
                import msvcrt
                if handle.tell() == 0:
                    handle.write(b'0')
                    handle.flush()
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f'Another comparison batch is writing {folder}') from exc
        yield


def run_batch(entries, *, output_dir, version_keys=None, workspace=None, jobs=1, progress=print,
              cancel=None, fps=120., crf=18, preset='ultrafast', overlay_options=None, excluded=None,
              overlay_scale=1., bold_labels=False, source_time=False):
    """Render exactly the available requested versions for each selected video."""
    import math
    root=Path(workspace or workspace_root()).resolve()
    folder=Path(output_dir).resolve()
    if not folder.is_relative_to(root/'outputs'):
        raise ValueError('Comparison output must be inside workspace outputs')
    if jobs<1 or (fps is not None and (not math.isfinite(fps) or fps<=0)):
        raise ValueError('Use a positive job count and frame rate')
    opts=normalize_render_options(dict(overlay_options or {},crf=crf,preset=preset))
    if not math.isfinite(overlay_scale) or overlay_scale <= 0:
        raise ValueError('Overlay scale must be finite and positive')
    if overlay_scale != 1. or bold_labels:
        opts.update(overlay_scale=overlay_scale, bold_labels=bold_labels)
    if source_time:
        opts['source_time'] = True
    if not opts['source_resolution']:
        raise ValueError('Track comparisons use source resolution')
    if version_keys is None:
        version_keys = {'original','latest_corrections/interpolated','latest_corrections/smoothed'}
    selection=[]
    for video, versions in entries.items():
        video=Path(video).resolve()
        selected=[v for k,v in versions.items() if k in version_keys]
        if selected:
            key=Path(selected[0].key)
            if key.is_absolute() or '..' in key.parts:
                raise ValueError(f'Invalid output video key: {key}')
            selection.append((video,selected,key))
    if not selection: raise ValueError('No saved versions match the selected videos')
    folder.mkdir(parents=True,exist_ok=True)
    with _catalog_writer(folder):
        return _render_selection(selection, folder, fps, opts, jobs, progress, cancel, excluded, root)


def _render_selection(selection, folder, fps, opts, jobs, progress, cancel, excluded, workspace):
    # A smaller later selection updates its own outputs while keeping other
    # published comparisons visible in the workspace catalog.
    catalog={}
    for receipt in folder.rglob('combined.json'):
        try:
            old=json.loads(receipt.read_text())
            if old.get('state')=='complete' and (folder/old['file']).is_file():
                catalog[(old['video'],old['version'])]=old
        except (OSError,ValueError,KeyError):
            continue
    exclusions_path=folder/'unavailable.json'
    if excluded is not None:
        _write(exclusions_path,json.dumps(excluded,indent=2)+'\n')
    else:
        excluded=json.loads(exclusions_path.read_text()) if exclusions_path.is_file() else []
    rows={(key.as_posix(),v.name):dict(video=key.as_posix(),version=v.name,state='pending')
          for _,vs,key in selection for v in vs}
    def publish():
        data=list(rows.values())
        state={key:sum(r['state']==key for r in data) for key in ('failed','cancelled','pending')}
        state.update(completed=sum(r['state']=='complete' for r in data), videos=len(selection),
                     total=len(data),index=str(folder/'index.html'))
        _index(folder,(catalog | rows).values(),excluded)
        _write(folder/'status.json',json.dumps({**state,'versions':data},indent=2)+'\n')
        return state
    publish()
    def work(video,vs,key):
        if cancel and cancel(): raise InterruptedError('Render cancelled')
        if progress: progress(f'{video.name} · '+', '.join(v.name for v in vs))
        return _render_one(video,vs,folder,key,fps,opts,progress,cancel,workspace)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        tasks={pool.submit(work,*item):item for item in selection}
        for task in as_completed(tasks):
            video,vs,key=tasks[task]
            try:
                for row in task.result(): rows[(row['video'],row['version'])]=row
                if progress: progress(f'Finished {video.name}')
            except Exception as exc:
                state='cancelled' if isinstance(exc,InterruptedError) else 'failed'
                for v in vs: rows[(key.as_posix(),v.name)].update(state=state,error=str(exc))
                if progress: progress(f'{video.name} · {state}: {exc}')
            publish()
    return publish()


def command(args):
    from .comparison_sources import inventory
    root=workspace_root()
    folder=args.source_dir.resolve() if args.source_dir else None
    issues = []
    entries = {video:versions for video,versions in inventory(root,args.video,corrected_only=not(args.video or args.version),issues=issues)
               if folder is None or video.is_relative_to(folder)}
    if args.list:
        for path,versions in entries.items(): print(f'{path}  '+', '.join(versions))
        return
    summary=run_batch(entries,output_dir=args.output_dir or root/'outputs/videos/point_tracks/comparisons',
                      version_keys=args.version,jobs=args.jobs,fps=args.fps,crf=args.crf,preset=args.preset,
                      overlay_scale=args.overlay_scale,bold_labels=args.bold_labels,source_time=args.source_time,
                      excluded=issues if args.video is None and args.source_dir is None else None)
    print(json.dumps(summary,indent=2))
    if summary['failed']: raise ValueError(f'{summary["failed"]} version(s) failed. See {summary["index"]}')
