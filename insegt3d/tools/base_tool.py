class BaseTool:
    """Interactive tool. InputHandler forwards every pointer and key event to every tool."""

    def __init__(self, state, services, renderer, scheduler, callbacks):
        self.state = state
        self.services = services
        self.renderer = renderer
        self.scheduler = scheduler
        self.callbacks = callbacks
        self.logger = services.logger

    def begin_annotation(self, tool, e):
        if self.logger.enabled:
            return self.logger.start('annotation_started', tool=tool, input=e.pointer_type,
                                     volume_id=self.callbacks.volume_id, level=self.state.train.level,
                                     position=self.callbacks.camera_position() if self.services.slicer.images is not None else None,
                                     label=None if tool in ('keep', 'erase') else self.state.annot.color_idx + 1,
                                     brush_size=self.state.annot.brush_size)

    def end_annotation(self, activity, outcome='submitted', **details):
        if activity is not None:
            self.logger.record('annotation_stopped', activity=activity, outcome=outcome, **details)

    def comparison_overlay(self, activity):
        if activity is not None and activity[0] == self.logger.session:
            return self.renderer.prediction_in_viewport(self.state.camera.version, displayed=True)

    def cancel_annotation(self, reason):
        pass

    async def on_pointer(self, e):
        return None

    async def on_key(self, e):
        return None
