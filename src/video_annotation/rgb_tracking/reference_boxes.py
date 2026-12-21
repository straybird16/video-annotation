"""Fit tight XYWH boxes to saved reference masks, without loading a model."""
import csv
import io
import json
from pathlib import Path
import time

import cv2

from video_annotation.common.geometry import mask_bbox
from .annotations import BBOX_COLUMNS, REFERENCE_COLUMNS
from .tapnextpp import ROOT, contained_path


def _read_mask(path, size):
    path = contained_path(path, 'data')
    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if mask is None or mask.shape != (size[1], size[0]):
        raise ValueError(f'Mask must match the reference dimensions: {path}')
    return mask


def fit_reference_boxes(reference_root=None, *, report=None, dry_run=False):
    """Update mask rows in each video's points.csv and saved SAM ROI metadata.

    Existing IDs, centers, frames, circles, labels and mask pixels stay unchanged.
    CSV coordinates remain verbatim. Legacy files stay readable. Failed items are
    reported individually; no partial file is published, and originals are backed
    up before replacing a changed file. Repeated runs make no further changes.
    """
    base = contained_path(reference_root or ROOT/'data/reference/rgb', 'data')
    if not base.is_dir():
        raise ValueError(f'Reference directory does not exist: {base}')
    report = contained_path(report or ROOT/'outputs/runs'/f'reference_boxes_{time.time_ns()}', 'outputs')
    result = dict(dry_run=bool(dry_run), point_files=0, masked_points=0, sam_files=0,
                  changed_files=0, errors=[], report=str(report))
    changes = []

    def publish(path, before, after):
        if after == before:
            return
        result['changed_files'] += 1
        changes.append(str(path.relative_to(ROOT)))
        if dry_run:
            return
        # Do not overwrite a GUI save made after this file was read.
        if path.is_symlink() or path.read_bytes() != before:
            raise ValueError(f'Reference changed concurrently: {path}')
        backup = report/'backup'/path.relative_to(base)
        backup.parent.mkdir(parents=True, exist_ok=True)
        backup.write_bytes(before)
        temporary = path.with_name('.'+path.name+'.bbox.partial')
        try:
            temporary.write_bytes(after)
            if path.read_bytes() != before:
                raise ValueError(f'Reference changed concurrently: {path}')
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    paths = sorted([*base.rglob('points.csv'), *base.rglob('reference.json')])
    for path in paths:
        if any(p.startswith('.') or p in ('alternates', 'history', 'legacy')
               for p in path.relative_to(base).parts):
            continue
        try:
            before = path.read_bytes()
            if path.name == 'points.csv':
                metadata = json.loads(path.with_suffix('.json').read_text())
                reader = csv.DictReader(io.StringIO(before.decode()))
                if reader.fieldnames not in (REFERENCE_COLUMNS, REFERENCE_COLUMNS+BBOX_COLUMNS):
                    raise ValueError(f'Unsupported reference columns: {reader.fieldnames}')
                rows = list(reader)
                masked = [row for row in rows if row['mask']]
                result['point_files'] += 1
                if not masked:
                    continue
                updated = reader.fieldnames == REFERENCE_COLUMNS
                for row in rows:
                    previous = [row.get(key, '') for key in BBOX_COLUMNS]
                    box = (mask_bbox(_read_mask(path.parent/row['mask'],
                        (metadata['width'], metadata['height']))) if row['mask'] else previous)
                    updated |= previous != list(map(str, box))
                    row.update(zip(BBOX_COLUMNS, box))
                result['masked_points'] += len(masked)
                if not updated:
                    continue
                buffer = io.StringIO(newline='')
                writer = csv.DictWriter(buffer, fieldnames=REFERENCE_COLUMNS+BBOX_COLUMNS)
                writer.writeheader(); writer.writerows(rows)
                publish(path, before, buffer.getvalue().encode())
            else:
                value = json.loads(before)
                mask = value.get('prompt', {}).get('mask', value.get('mask'))
                if not isinstance(mask, str):
                    continue
                box = mask_bbox(_read_mask(path.parent/mask, (value['width'], value['height'])))
                result['sam_files'] += 1
                if value.get('bbox_xywh') == box:
                    continue
                value['bbox_xywh'] = box
                publish(path, before, (json.dumps(value, indent=2, allow_nan=False)+'\n').encode())
        except (OSError, ValueError, KeyError, TypeError) as error:
            result['errors'].append(dict(file=str(path), error=str(error)))
    result['changes'] = changes
    report.mkdir(parents=True, exist_ok=True)
    (report/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-root', type=Path)
    parser.add_argument('--report', type=Path)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    print(json.dumps(fit_reference_boxes(args.reference_root, report=args.report,
                                        dry_run=args.dry_run), indent=2))
