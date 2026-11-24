import cv2
import numpy as np
from concurrent.futures import ThreadPoolExecutor

from insegt3d.tools.base_tool import BaseTool
from insegt3d.volume.interp import ERASE

BRUSH_MODES = ('draw', 'erase', 'keep')
MODE_KEYS = {'b': 'draw', 'e': 'erase', 'g': 'mask_fill', 'f': 'flood', 'k': 'keep'}

class AnnotatorTool(BaseTool):

    def __init__(self, state, services, renderer, scheduler, callbacks):
        super().__init__(state, services, renderer, scheduler, callbacks)

        self.ui = state.ui
        self.annot = state.annot
        self.nav = state.nav
        self.camera = state.camera
        self.train = state.train
        self.history = services.history

        self._prev_mode = None
        self._erasing = False
        self._activity = None

        self.strokes = []

        self._cursor_x = 0
        self._cursor_y = 0
        self._overlay_hidden = False

        edits = ThreadPoolExecutor(max_workers=1)
        self.scheduler.register_sync("write_mask", self._do_write_mask, mode="queue", executor=edits)
        self.scheduler.register_sync("undo", self._do_undo, mode="queue", executor=edits)
        self.scheduler.register_sync("redo", self._do_redo, mode="queue", executor=edits)
        self.scheduler.register_async("update_annotation_overlay", self._push_overlay, max_hz=60)

    async def on_pointer(self, e):

        if e.mouse and e.wheel and not e.ctrl:
            factor = 1.1 ** (-1 if e.delta_y > 0 else 1)
            self.annot.brush_size *= factor
            self.callbacks.set_brush_size()

        if not e.ctrl and self.annot.mode in BRUSH_MODES and (e.primary or e.eraser) and e.down and not self.train.changing_level:
            if self._activity is not None:
                self.cancel_annotation('new_gesture')
            self.annot.annotating = True
            self._erasing = e.eraser or self.annot.mode == 'erase'
            self._activity = self.begin_annotation('erase' if self._erasing else self.annot.mode, e)

        if e.canceled:
            self.cancel_annotation('pointer_canceled')
        elif self.annot.annotating and self.annot.mode in BRUSH_MODES:
            self._handle_stroke(e, keeping=self.annot.mode == 'keep' and not self._erasing)

        self._cursor_x, self._cursor_y = e.x, e.y

        # The brush overlay is hidden while ctrl (navigation) is held
        if not e.ctrl or e.ctrl != self._overlay_hidden:
            self.scheduler.request("update_annotation_overlay")
        self._overlay_hidden = bool(e.ctrl)

    async def _push_overlay(self):
        self.renderer.update_svg(self._get_overlay())

    async def on_key(self, e):
        if e.action.repeat:
            return

        if e.action.keydown and e.key == "Shift":
            self._prev_mode = self.annot.mode
            self.callbacks.set_annotation_mode('keep')
            self.cancel_annotation('mode_changed')
        if e.action.keyup and e.key == "Shift" and self._prev_mode is not None:
            self.callbacks.set_annotation_mode(self._prev_mode)
            self.cancel_annotation('mode_changed')
            self._prev_mode = None

        if e.modifiers.ctrl and e.action.keydown:
            if e.key == "z":
                self.scheduler.request("undo")
            elif e.key == "y":
                self.scheduler.request("redo")
            return

        if e.key == "c" and e.action.keydown:
            self.annot.next_color(self.train.num_classes)
            self.callbacks.refresh_button_palette()
        elif e.key.name in MODE_KEYS and e.action.keydown:
            self.callbacks.set_annotation_mode(MODE_KEYS[e.key.name])
            self.cancel_annotation('mode_changed')
        # Keys 1-9 select classes 1-9, 0 selects class 10
        elif e.key.number is not None and e.action.keydown and (e.key.number - 1) % 10 < self.train.num_classes:
            self.callbacks.on_pick_color((e.key.number - 1) % 10)

        if e.key == "d" and e.action.keydown:
            self.callbacks.toggle_live_prediction()

        self.renderer.update_svg(self._get_overlay())

    def _handle_stroke(self, e, keeping):

        drawing = e.primary or e.eraser

        if (drawing and e.down) or ((e.mouse or e.pen) and e.move):
            self._add_point(e.x, e.y)

        elif drawing and e.up:
            self.annot.annotating = False
            self._end_path(keeping=keeping)

    def cancel_annotation(self, reason):
        if self.annot.mode in BRUSH_MODES:
            self.annot.annotating = False
        self.end_annotation(self._activity, 'canceled', reason=reason)
        self._activity = None
        self.strokes.clear()

    def _add_point(self, x, y):
        a = self.annot
        label = ERASE if self._erasing else a.color_idx + 1
        # Start a new segment when brush size or class changes, continuing from the last point
        if not self.strokes or self.strokes[-1][:2] != (a.brush_size, label):
            start = self.strokes[-1][2][-1] if self.strokes else (x, y)
            self.strokes.append((a.brush_size, label, [start]))
        self.strokes[-1][2].append((x, y))

    def _end_path(self, keeping):
        activity, self._activity = self._activity, None
        self.end_annotation(activity)
        try:
            segments = self._slice_segments()
            mask = self._create_mask(segments, keeping=keeping)
        except Exception:
            if activity is not None:
                self.logger.record('annotation_edit', activity=activity, outcome='failed')
            raise
        finally:
            self.strokes.clear()
        prediction = None if keeping or self._erasing else self.comparison_overlay(activity)
        # Finer levels redraw the brush path, but Keep strokes take their pixels from the prediction
        self.scheduler.request("write_mask", mask, self.camera.copy(), None if keeping else segments, activity, prediction)

    def _get_overlay(self):
        if self._overlay_hidden or self.annot.mode == 'regions':
            return ''

        a = self.annot
        opacity = self.ui.annotation.alpha

        stroke = "".join(
            f'<polyline points="{" ".join(f"{x},{y}" for x, y in points)}" fill="none" '
            f'stroke="{"white" if label == ERASE else a.colors[label - 1]}" stroke-width="{size}" stroke-linecap="round" stroke-linejoin="round" />'
            for size, label, points in self.strokes
        )
        color = 'white' if a.mode == 'erase' else a.colors[a.color_idx]
        cursor = (
            f'<circle cx="{self._cursor_x}" cy="{self._cursor_y}" r="{a.brush_size/2}" '
            f'fill="{color}" stroke="{color}" opacity="{opacity}" />'
        )
        return f'<g opacity="{opacity}">{stroke}</g>{cursor}'

    def _do_write_mask(self, mask, camera=None, path=None, activity=None, prediction=None, version=None):
        if mask is None or self.train.changing_classes:
            if activity is not None:
                reason = 'changing_classes' if self.train.changing_classes else 'no_mask'
                self.logger.record('annotation_edit', activity=activity, outcome='no_change', reason=reason)
            return

        if camera is None:
            camera = self.camera.copy()
            if camera.version != version:
                prediction = None

        try:
            annotations = self.history.commit(camera, mask, self.nav.extent, path, activity)
        except Exception:
            if activity is not None:
                self.logger.record('annotation_edit', activity=activity, outcome='failed')
            raise

        if activity is not None and activity[0] == self.logger.session:
            compared = disagreed = None
            if prediction is not None:
                if prediction.shape != mask.shape:
                    prediction = cv2.resize(prediction, mask.shape[::-1], interpolation=cv2.INTER_NEAREST)
                valid = (mask > 0) & (mask != ERASE) & (prediction > 0)
                compared = int(np.count_nonzero(valid))
                disagreed = int(np.count_nonzero(valid & (mask != prediction)))
            self.logger.record('annotation_edit', activity=activity, outcome='changed' if annotations is not None else 'no_change',
                               labels=[a.class_idx for a in annotations or [] if a.class_idx != ERASE],
                               volume_id=self.callbacks.volume_id, compared_pixels=compared, disagreed_pixels=disagreed)

        self.scheduler.request("nav_overlays")
        self.scheduler.request("live_train", self.logger.start('training_requested', reason='annotation',
                                                               edit_id=activity[1] if activity else None))

    def _do_undo(self):
        changed, activity = self.history.undo()
        self.logger.record('undo', changed=changed, edit_id=activity[1] if activity else None)
        self.scheduler.request("nav_overlays")

    def _do_redo(self):
        changed, activity = self.history.redo()
        self.logger.record('redo', changed=changed, edit_id=activity[1] if activity else None)
        self.scheduler.request("nav_overlays")

    def _slice_segments(self):
        """The stroke as (width, label, points) segments in slice pixels."""
        slice_h, slice_w = self.nav.slice_shape
        view_h, view_w = self.ui.viewport_shape

        scale = np.array([slice_w / view_w, slice_h / view_h])

        return [
            (max(1, int(np.rint(brush_size * scale[1]))), label, (np.array(points) * scale).astype(np.int32))
            for brush_size, label, points in self.strokes
        ]

    def _create_mask(self, segments, keeping=False):
        slice_h, slice_w = self.nav.slice_shape

        mask = np.zeros((slice_h, slice_w), np.uint8)

        for width, label, points in segments:
            cv2.polylines(mask, [points], False, label, width)

        # Keep mode paints the chosen prediction under the stroke instead of the class
        if keeping:
            if self.annot.keep_source == 'saved':
                prediction = self.renderer.saved_prediction_in_slice(self.camera.version)
            else:
                prediction = self.renderer.prediction_in_viewport(self.camera.version)
            if prediction is None:
                return None
            if prediction.shape != (slice_h, slice_w):
                prediction = cv2.resize(prediction, (slice_w, slice_h), interpolation=cv2.INTER_NEAREST)
            # Unpredicted pixels stay unchanged, and saved predictions can hold classes removed since
            prediction = np.where(prediction <= self.train.num_classes, prediction, 0)
            mask = (mask > 0) * prediction

        return mask
