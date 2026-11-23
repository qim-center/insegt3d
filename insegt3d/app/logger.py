import json
import logging
import threading
import time
from datetime import datetime, timezone
from itertools import groupby
from queue import Empty, SimpleQueue
from uuid import uuid4


log = logging.getLogger(__name__)


class Logger:

    def __init__(self, project_path):
        self.directory = project_path / 'logs'
        self.session = None
        self.checkpoints = False
        self._lock = threading.Lock()
        self._queue = SimpleQueue()
        self._writer = None
        self._sequence = 0
        self._dropped = 0

    @property
    def enabled(self):
        return self.session is not None

    def enable(self, **details):
        with self._lock:
            if self.session is not None:
                return
            if self._writer is None:
                self._writer = threading.Thread(target=self._write, name='project-logger', daemon=True)
                self._writer.start()
            self.session = uuid4().hex
            self._sequence = 0
            self._enqueue('logging_started', details)

    def disable(self, reason):
        with self._lock:
            if self.session is not None:
                self._enqueue('logging_stopped', {'reason': reason})
                self.session = None

    def start(self, event, **details):
        session = self.session
        if session is None:
            return None
        activity = (session, uuid4().hex)
        if self.record(event, activity=activity, **details):
            return activity

    def record(self, event, *, activity=None, session=None, required=False, **details):
        if self.session is None:
            return False
        if activity is not None:
            session, details['activity_id'] = activity
        with self._lock:
            if self.session is None or (session is not None and session != self.session):
                return False
            if not required and self._queue.qsize() >= 4096:
                self._dropped += 1
                return False
            self._enqueue(event, details)
            return True

    def _enqueue(self, event, details):
        self._sequence += 1
        row = dict(details, schema_version=1, event=event, session_id=self.session, sequence=self._sequence,
                   timestamp=datetime.now(timezone.utc).isoformat(), monotonic_ns=time.monotonic_ns())
        if self._dropped:
            row['dropped_events'] = self._dropped
            self._dropped = 0
        self._queue.put(row)

    def close(self):
        self.disable('project_closed')
        if self._writer is not None:
            self._queue.put(None)
            self._writer.join()

    def _write(self):
        while (row := self._queue.get()) is not None:
            rows = [row]
            for _ in range(127):
                try:
                    row = self._queue.get_nowait()
                except Empty:
                    break
                if row is None:
                    break
                rows.append(row)
            for session, group in groupby(rows, key=lambda item: item['session_id']):
                try:
                    self.directory.mkdir(parents=True, exist_ok=True)
                    with (self.directory / f'{session}.jsonl').open('a', encoding='utf-8') as stream:
                        for item in group:
                            try:
                                stream.write(json.dumps(item, allow_nan=False) + '\n')
                            except (ValueError, TypeError):
                                log.exception('Invalid project log event %s', item['event'])
                except OSError:
                    log.exception('Could not write project log events for session %s', session)
            if row is None:
                return
