"""Remember calibrated tabletop observations across Fast-RUA real episodes."""

from hashlib import sha256
import json
from pathlib import Path
import tempfile
import time

import cv2
import numpy as np

from .real_trace import DIRECTORY, emit


def match_receptacle(reference, reference_mask, current, current_mask):
    """Match a fixed receptacle when the arm covers part of its outline."""
    if reference.shape != current.shape or reference_mask.shape != current_mask.shape:
        return None
    common = reference_mask & current_mask
    shared = int(common.sum())
    iou = shared / max(1, int((reference_mask | current_mask).sum()))
    if iou >= .85:
        return {'external_match_iou': iou, 'partially_occluded': False}
    visible = shared / max(1, int(reference_mask.sum()))
    contained = shared / max(1, int(current_mask.sum()))
    if shared < 400 or visible < .20 or contained < .94:
        return None
    # Compare the visible rim and walls at their original pixels. Ignore the
    # bin interior, whose appearance changes as an episode adds objects.
    inner = cv2.erode(reference_mask.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    rim = common & ~inner
    if int(rim.sum()) < 120:
        return None
    change = np.abs(reference[rim].astype(np.int16) - current[rim].astype(np.int16)).max(axis=1)
    agreement = float((change < 25).mean())
    if agreement < .70:
        return None
    return {'external_match_iou': iou, 'partially_occluded': True,
            'visible_reference_fraction': visible, 'rim_pixel_agreement': agreement}


class SceneMemory:
    def __init__(self, config):
        self.path = DIRECTORY.parent / 'scene-memory.json' if DIRECTORY is not None else None
        calibration = sha256()
        for key in ('calibration', 'native_geometry', 'realsense_geometry'):
            location = config.get(key)
            if location:
                calibration.update(Path(location).read_bytes())
        calibration.update(repr(config.get('table_z_m')).encode())
        self.scope = calibration.hexdigest()
        self.objects = {}
        if self.path is not None:
            try:
                saved = json.loads(self.path.read_text(encoding='utf-8'))
                if saved.get('scope') == self.scope:
                    self.objects = saved['objects']
            except (OSError, ValueError, KeyError, AttributeError):
                pass

    def observe(self, label, item, frame):
        feedback = frame.metadata.get('robot_feedback')
        previous = self.objects.get(label, {})
        first = previous.get('initial_position_m') if previous.get('state') == 'on_table' else None
        record = {
            'label': label, 'state': 'on_table', 'last_seen_at': time.time(),
            'position_m': item['center'], 'source': 'D405 and SAM3',
            'initial_position_m': first if first is not None else item['center'],
            'view_pulses': [axis[0] for axis in feedback[:5]] if feedback else None,
        }
        self.objects[label] = record
        self._write()
        emit(phase='scene_memory', note='保存目标的三维位置和观测姿态。', target=record)

    def mark(self, label, state, *, destination=None):
        previous = self.objects.get(label, {'label': label})
        # The old tabletop position becomes history once a grasp changes the scene.
        record = {'label': label, 'state': state, 'last_seen_at': previous.get('last_seen_at'),
                  'destination': destination, 'initial_position_m': previous.get('initial_position_m')}
        self.objects[label] = record
        self._write()
        emit(phase='scene_memory', note='更新目标状态，旧桌面坐标已失效。', target=record)

    def position(self, label):
        record = self.objects.get(label, {})
        if record.get('state') == 'on_table' and 0 <= time.time()-record['last_seen_at'] < 1800:
            return record
        return None

    def describe(self):
        return [{**record, 'fresh_measurement': False} for record in self.objects.values()]

    def _write(self):
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=self.path.parent,
                                         prefix='.scene-memory-', delete=False) as stream:
            pending = Path(stream.name)
            json.dump({'scope': self.scope, 'objects': self.objects}, stream, ensure_ascii=False)
        try:
            pending.replace(self.path)
        finally:
            pending.unlink(missing_ok=True)
