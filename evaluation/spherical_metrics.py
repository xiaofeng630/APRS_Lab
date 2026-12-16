"""Metrics for PT localization and relative-action benchmark predictions."""
import json
import math
from numbers import Real

from camera.hikvision import pan_delta


def angular_error(a, b):
    """Great-circle distance in degrees between (pan, tilt) directions."""
    pa, ta, pb, tb = map(math.radians, (a[0], a[1], b[0], b[1]))
    dot = math.sin(ta)*math.sin(tb) + math.cos(ta)*math.cos(tb)*math.cos(pa-pb)
    return math.degrees(math.acos(max(-1., min(1., dot))))


def score(records, relative=False):
    """Score {'prediction': JSON text, 'label': dict, 'start': [pan, tilt]} records.

    MAEs and angular statistics use valid predictions only. All examples,
    including invalid JSON/values, remain in the accuracy denominators.
    """
    yaw_errors, pitch_errors, angular_errors = [], [], []
    records = list(records)
    json_valid = 0
    for row in records:
        try:
            pred = json.loads(row['prediction'], parse_constant=lambda _: (_ for _ in ()).throw(ValueError()))
            json_valid += 1
            keys = ('delta_pan', 'delta_tilt') if relative else ('pan', 'tilt')
            if not isinstance(pred, dict) or set(pred) != set(keys):
                continue
            values = [pred[k] for k in keys]
            if any(isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v) for v in values):
                continue
            if relative:
                start = row['start']
                end = [pan_delta(start[0] + values[0], 0), start[1] + values[1]]
                target = [pan_delta(start[0] + row['label']['delta_pan'], 0), start[1] + row['label']['delta_tilt']]
                if not -180 <= values[0] < 180 or not -90 <= end[1] <= 90:
                    continue
            else:
                end = values
                target = [row['label'][k] for k in keys]
                if not -180 <= end[0] < 180 or not -90 <= end[1] <= 90:
                    continue
            yaw_errors.append(abs(pan_delta(end[0], target[0])))
            pitch_errors.append(abs(end[1] - target[1]))
            angular_errors.append(angular_error(end, target))
        except (ValueError, TypeError, KeyError, OverflowError):
            continue
    n = len(records)
    def mean(xs):
        return sum(xs)/len(xs) if xs else None
    ordered = sorted(angular_errors)
    mid = len(ordered)//2
    median = (ordered[mid] if len(ordered)%2 else (ordered[mid-1]+ordered[mid])/2) if ordered else None
    return {'count': n, 'valid_count': len(ordered), 'invalid_count': n-len(ordered),
            'json_valid_rate': json_valid/n if n else None, 'yaw_mae': mean(yaw_errors),
            'pitch_mae': mean(pitch_errors), 'mean_spherical_angular_error': mean(ordered),
            'median_spherical_angular_error': median,
            **{f'acc_at_{t}': sum(e <= t for e in ordered)/n if n else None for t in (5, 10, 15)}}
