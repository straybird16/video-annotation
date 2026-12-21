"""Python 3.8-compatible OSTrack worker. Run only in the named ostrack env."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import time


def run(job):
    import cv2
    import numpy as np
    import torch
    cv2.setNumThreads(job['options']['threads'])
    torch.set_num_threads(job['options']['threads'])
    sys.path.insert(0, job['options']['repo'])
    from lib.test.evaluation import Tracker
    wrapper = Tracker('ostrack', job['options']['parameters'], 'video')
    params = wrapper.get_parameters()
    params.debug, params.tracker_name, params.param_name = 0, 'ostrack', job['options']['parameters']
    params.center_acceleration_limit = job['options'].get('center_acceleration_limit',0.)
    base = wrapper.create_tracker(params)
    if params.center_acceleration_limit and getattr(base,'ACCELERATION_GUARD_VERSION',0)<1:
        raise ValueError('Install the documented OSTrack acceleration-guard source patch before enabling the guard')
    # Native instances own state/template; only immutable network/preprocessing
    # weights and the Hann window are shared. No repeated checkpoint loading.
    pending = {q['point_id']: q for q in job['queries']}
    active, files = {}, {}
    for query in job['queries']:
        Path(query['output']).parent.mkdir(parents=True, exist_ok=True)
        files[query['point_id']] = open(query['output'], 'w')
    width, height, count = job['width'], job['height'], job['frame_count']
    command = [job['ffmpeg'],'-v','error','-nostdin','-threads','1','-i',job['video'],
               '-map','0:v:0','-an','-sn','-vsync','0','-filter_threads','1','-threads','1','-f','rawvideo','-pix_fmt','bgr24','-']
    started = time.perf_counter()
    errors, guard_cutoffs = [], []
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=None) as decoder:
        try:
            for frame in range(count):
                pixels = decoder.stdout.read(width*height*3)
                if len(pixels) != width*height*3:
                    raise ValueError('Decoder ended at frame %d of %d' % (frame, count))
                if not active and not any(q['frame'] == frame for q in pending.values()):
                    continue
                image = np.frombuffer(pixels, np.uint8).reshape(height,width,3)
                image = cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
                new = set()
                for identity, query in list(pending.items()):
                    if query['frame'] != frame:
                        continue
                    try:
                        tracker = copy.copy(base)
                        tracker.initialize(image, {'init_bbox':query['bbox_xywh']})
                        active[identity] = tracker
                        new.add(identity)
                    except Exception as error:
                        errors.append(dict(point_id=identity,frame=frame,error=str(error)))
                    del pending[identity]
                for identity, tracker in list(active.items()):
                    try:
                        prediction = {'target_bbox':tracker.state} if identity in new else tracker.track(image)
                        if prediction.get('jump_guard') is not None:
                            guard_cutoffs.append(dict(point_id=identity,frame=frame,**prediction['jump_guard']))
                            del active[identity]
                            print(json.dumps(dict(jump_guard=guard_cutoffs[-1])),flush=True)
                            continue
                        box = prediction['target_bbox']
                        box = np.asarray(box,float)
                        if box.shape != (4,) or not np.isfinite(box).all() or min(box[2:]) <= 0:
                            raise ValueError('Invalid OSTrack box')
                        files[identity].write('%d %.9g %.9g %.9g %.9g\n' % (frame,*box))
                    except Exception as error:
                        if 'out of memory' in str(error).lower(): raise
                        errors.append(dict(point_id=identity,frame=frame,error=str(error)))
                        del active[identity]
                if frame % 100 == 0 or frame == count-1:
                    print(json.dumps(dict(frame=frame+1,frames=count,active_objects=len(active),
                        seconds=time.perf_counter()-started)),flush=True)
                if not active and not pending:break
        finally:
            for stream in files.values(): stream.close()
            decoder.stdout.close()
            if decoder.poll() is None: decoder.terminate()
            decoder.wait()
    Path(job['receipt']).write_text(json.dumps(dict(frames=count,errors=errors,guard_cutoffs=guard_cutoffs,
        elapsed_seconds=time.perf_counter()-started),indent=2)+'\n')


if __name__ == '__main__':
    run(json.loads(Path(sys.argv[1]).read_text()))
