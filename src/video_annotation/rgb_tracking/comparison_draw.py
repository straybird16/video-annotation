"""Compile saved track rows into frame-addressed vector overlays for FFmpeg/libass."""
import csv
from collections import deque
from itertools import groupby
import math

import numpy as np

from ..common.pose_rendering import circle_geometry, projective_geometry
from .render import PALETTE, _object_box_groups
from .track_pose import flag, number, pose_matrix


def _clock(frame):
    # The encoder temporarily assigns every source ordinal exactly 10 centiseconds.
    seconds, tenths = divmod(frame, 10)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f'{hours}:{minutes:02}:{seconds:02}.{tenths}0'


def header(size):
    return f"""[Script Info]
ScriptType: v4.00+
PlayResX: {size[0]}
PlayResY: {size[1]}
ScaledBorderAndShadow: yes
YCbCr Matrix: None
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: label,Arial,14,&H00FFFFFF,&H00FFFFFF,&H00101010,&H00000000,0,0,0,0,100,100,0,0,1,1,0,7,0,0,0,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def _shape(stream, prefix, color, alpha, width, points, *, closed=False, solid=False):
    xy = np.asarray(points, dtype=float)
    if len(xy) < 2 or not np.isfinite(xy).all() or np.abs(xy).max() > 1e6:
        return
    # Local vector coordinates keep the libass glyph small, even near the far image edge.
    origin = np.floor(xy.min(axis=0)).astype(int)
    positions = np.rint((xy-origin)*2).astype(int)
    path = 'm %d %d l ' % tuple(positions[0]) + ' '.join(f'{x} {y}' for x, y in positions[1:])
    if closed:
        path += ' l %d %d' % tuple(positions[0])
    opacity = f'{255-round(alpha*255):02X}'
    ink = fr'\1a&H{opacity if solid else "FF"}&\3a&H{opacity}&\1c&H{color}&\3c&H{color}&'
    # libass closes paths for outlining. For an open line, retrace it so the return
    # segment follows the same line instead of introducing a spurious closing edge.
    if not closed and len(positions)>2:
        path += ' ' + ' '.join(f'{x} {y}' for x,y in positions[-2::-1])
    stream.write(prefix + fr'{{\an7\pos({origin[0]},{origin[1]})\p2\bord{width/2:g}{ink}}}{path}' + '\n')


_UNIT = np.array([(math.cos(t*math.pi/8), math.sin(t*math.pi/8)) for t in range(16)])


def write_layer(stream, path, metadata, categories, width, height, limit, options, *, cancel=None, output_ticks=None, prepared_boxes=None):
    """Only stored visible samples draw. No lifecycle or interpolation is applied on render."""
    scale = options.get('overlay_scale', 1.)
    weight = r'\b1' if options.get('bold_labels') else ''
    pose_width = scale * options['pose_line_width']
    halo_width = pose_width + 2 * scale
    object_width = scale * options['object_line_width']
    geometry = metadata.get('comparison_geometry') is True
    patches = metadata.get('query_patches') or [{} for _ in metadata['point_ids']]
    supports = {i:(query, (patch or {}).get('radius')) for i,query,patch in
                zip(metadata['point_ids'], metadata.get('query_points_xy', []), patches)}
    object_ids = {i for i, cat in categories.items() if cat == 'object_center'}
    colors = {i: ''.join(f'{c:02X}' for c in PALETTE[i % len(PALETTE)]) for i in categories}
    trails = {}
    if prepared_boxes is None and metadata.get('comparison_bbox_policy') and object_ids:
        from .comparison_boxes import comparison_boxes
        prepared_boxes, _ = comparison_boxes(path, metadata, categories, width, height, limit=limit, cancel=cancel)
    if prepared_boxes is None and object_ids and not geometry:
        box_stream = iter(_object_box_groups(path, object_ids))
        boxes = next(box_stream, None)
    else:
        boxes = None
    prior = -1
    with path.open(newline='') as handle:
        for frame, group in groupby(csv.DictReader(handle), lambda row: int(row['frame'])):
            if frame >= limit:
                break
            if prior >= frame or frame < 0:
                raise ValueError(f'Unordered or negative source frame {frame} in {path}')
            prior = frame
            if cancel and cancel():
                raise InterruptedError('Render cancelled')
            start, end = (frame,frame+1) if output_ticks is None else map(int,output_ticks[frame:frame+2])
            if start == end and not options['trails']:
                continue
            while boxes and boxes[0]<frame:
                boxes = next(box_stream, None)
            frame_boxes = (prepared_boxes.get(frame, {}) if prepared_boxes is not None else
                           boxes[1] if boxes and boxes[0]==frame else {})
            prefix = f'Dialogue: 0,{_clock(start)},{_clock(end)},label,,0,0,0,,'
            for row in group:
                ident = next(iter(categories)) if geometry else int(row['point_id'])
                if ident not in categories:
                    continue
                category, color = categories[ident], colors[ident]
                if prepared_boxes is None or category != 'object_center':
                    if geometry and not flag(row.get('valid')):
                        continue
                    x = float(row['center_x' if geometry else 'x'])
                    y = float(row['center_y' if geometry else 'y'])
                    if (not geometry and row['visible'] != '1') or not (0<=x<width and 0<=y<height):
                        trails.pop(ident,None)
                        continue
                    xy = np.array([x,y])
                if category == 'object_center':
                    if start == end:
                        continue
                    if geometry and prepared_boxes is None:
                        left,top,w,h = [number(row.get('bbox_'+key)) for key in 'xywh']
                        if not np.isfinite([left,top,w,h]).all() or min(w,h)<=0:
                            continue
                    elif ident in frame_boxes:
                        left,top,w,h = frame_boxes[ident]
                    else:
                        continue
                    right,bottom = left+w-1,top+h-1
                    _shape(stream,prefix,color,options['object_alpha'],object_width,
                           [(left,top),(right,top),(right,bottom),(left,bottom)],closed=True)
                    tx,ty = left+2*scale,top-15*scale
                else:
                    planar = category == 'planar'
                    opacity = options['pose_alpha'] if planar else options['physical_point_alpha']
                    radius = scale * (3 if planar else options['physical_point_radius'])
                    if options['trails']:
                        last,trail = trails.get(ident, (None, deque(maxlen=options['trail_length'])))
                        if last!=frame-1:
                            trail.clear()
                        trail.append(xy)
                        trails[ident]=frame,trail
                        if start == end:
                            continue
                        if len(trail)>1:
                            _shape(stream,prefix,color,opacity,scale,trail)
                    _shape(stream,prefix,color,opacity,0,xy+radius*_UNIT,closed=True,solid=True)
                    tx,ty = x+4*scale,y-14*scale
                    if planar and options['show_pose'] and flag(row.get('pose_valid') or row.get('valid')):
                        query,r = supports.get(ident,(None,None))
                        angle = number(row.get('rotation_degrees')) if flag(row.get('rotation_valid')) else np.nan
                        H = pose_matrix(row)
                        if H is not None and r is not None:
                            q = [number(row.get('pose_reference_x'),query[0]),number(row.get('pose_reference_y'),query[1])]
                            try:
                                outline,arrow = projective_geometry(H,q,r,vertices=48)
                            except ValueError:
                                continue
                        else:
                            r = number(row.get('circle_radius'),(r or 0)*number(row.get('scale')))
                            if not (np.isfinite(r) and r>0):
                                continue
                            geom = circle_geometry(xy,r,angle-90 if np.isfinite(angle) else None)
                            outline,arrow = geom['outline'],geom['arrow']
                        if options['pose_halo']:
                            _shape(stream,prefix,'111111',opacity,halo_width,outline,closed=True)
                        _shape(stream,prefix,color,opacity,pose_width,outline,closed=True)
                        if np.isfinite(angle):
                            for segment in (arrow[[[0,1],[2,1],[4,3]]] if np.shape(arrow)==(5,2) else arrow):
                                if options['pose_halo']:
                                    _shape(stream,prefix,'111111',opacity,halo_width,segment)
                                _shape(stream,prefix,color,opacity,pose_width,segment)
                if category=='planar' and not options['pose_labels']:
                    continue
                font_size = 14 * scale * (options['pose_font_scale'] / .4 if category == 'planar' else 1.)
                tx,ty = max(0,min(width-round(max(20*scale, .7*font_size*len(str(ident)))),round(tx))), max(0,min(height-round(max(16*scale,font_size)),round(ty)))
                stream.write(prefix + fr'{{\an7\pos({tx},{ty})\fs{font_size:g}{weight}\bord{scale:g}\1c&H{color}&}}{ident}' + '\n')
