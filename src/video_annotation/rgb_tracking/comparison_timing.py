"""Map displayed source ordinals to a constant-rate acquisition-time preview."""
from dataclasses import dataclass
from fractions import Fraction
import json
from pathlib import Path
import subprocess

import numpy as np


def _rate(value):
    rate = Fraction(str(value)).limit_denominator(1_000_000)
    if rate <= 0:
        raise ValueError('FPS must be positive')
    return rate


@dataclass
class Sampling:
    # Source frame i is visible from output ticks starts[i] to starts[i+1] (exclusive).
    starts: np.ndarray
    clock: str
    input_rate: Fraction | None
    output_rate: Fraction
    duration: Fraction

    @property
    def count(self):
        return int(self.starts[-1])

    def receipt(self):
        result = dict(mode='source-time', clock=self.clock, input_fps=str(self.input_rate) if self.input_rate else None,
                      output_fps=str(self.output_rate), source_frames=len(self.starts)-1,
                      source_duration_seconds=float(self.duration),
                      output_duration_seconds=self.count/float(self.output_rate),
                      rule='At output time k / output_fps show the most recent source frame.')
        if self.input_rate is None:
            # Presentation timestamps may be irregular, so the two frame rates alone
            # cannot reconstruct which original is shown on the k-th output frame.
            result['source_frame_ids'] = np.repeat(np.arange(len(self.starts)-1), np.diff(self.starts)).tolist()
        return result


def _probe(path, fields, *options):
    result = subprocess.run(['ffprobe','-v','error','-select_streams','v:0',*options,'-show_entries',fields,
                             '-of','json', str(path)],check=True,capture_output=True,text=True,timeout=90)
    return json.loads(result.stdout)


def source_sampling(video, frame_count, output_fps):
    """Prefer the native capture clock, then a source-specific FPS sidecar, then PTS."""
    output_rate = _rate(output_fps)
    tags = _probe(video,'format_tags=com.android.capture.fps').get('format',{}).get('tags',{})
    clock = 'com.android.capture.fps'
    rate = tags.get(clock)
    if rate is None:
        sidecar = Path(video).with_name('video_metadata.json')
        if sidecar.is_file():
            meta = json.loads(sidecar.read_text())
            if meta.get('video') == Path(video).name:
                rate = meta.get('fps')
                clock = 'video_metadata.json:fps'
    if rate is not None:
        input_rate = _rate(rate)
        step = output_rate / input_rate
        # Ceil each source PTS onto the CFR grid. This includes frame zero and
        # keeps the final partial output period without the next frame leaking back.
        ticks = (np.arange(frame_count+1)*step.numerator + step.denominator-1)//step.denominator
        return Sampling(ticks,clock,input_rate,output_rate,frame_count/input_rate)

    # In these containers H.264/HEVC video samples are access units. When
    # there is one non-discarded packet per frame, presentation-order packet
    # timestamps give the same clock without decoding a second copy of the video.
    times = None
    if Path(video).suffix.lower() in ('.mov', '.mp4', '.m4v'):
        data = _probe(video,'stream=codec_name,time_base,nb_frames:packet=pts,duration,flags','-show_packets')
        packets = data.get('packets', [])
        stream = data['streams'][0]
        if (stream.get('codec_name') in ('h264','hevc') and
                str(len(packets)) == str(stream.get('nb_frames')) and
                all('D' not in p.get('flags','') and 'pts' in p for p in packets)):
            pts = [int(p['pts']) for p in packets]
            if len(set(pts)) == len(pts):
                times = sorted((dict(best_effort_timestamp=t, duration=p.get('duration'))
                                for t,p in zip(pts,packets)), key=lambda row: row['best_effort_timestamp'])
    if times is None:
        data = _probe(video,'stream=time_base:frame=best_effort_timestamp,pkt_duration,duration','-show_frames')
        times = data['frames']
    if len(times)<frame_count:
        raise ValueError(f'Too few timestamped source frames in {video}')
    pts = np.asarray([int(frame['best_effort_timestamp']) for frame in times[:frame_count]],dtype=np.int64)
    if (np.diff(pts)<=0).any():
        raise ValueError(f'Source needs increasing presentation timestamps: {video}')
    if len(times)>frame_count:
        end = int(times[frame_count]['best_effort_timestamp'])
    else:
        tail = times[-1]
        last_duration = int(tail.get('duration') or tail.get('pkt_duration') or 0)
        if last_duration<=0:
            last_duration = int(pts[-1]-pts[-2]) if frame_count>1 else 1
        end = int(pts[-1])+last_duration
    pts = np.r_[pts, end]-pts[0]
    time_base = Fraction(data['streams'][0]['time_base'])
    step = output_rate * time_base
    ticks = (pts*step.numerator+step.denominator-1)//step.denominator
    return Sampling(ticks,'stream presentation timestamps',None,output_rate,int(pts[-1])*time_base)
