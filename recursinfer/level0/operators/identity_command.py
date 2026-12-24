"""Bounded command reader for an isolated, preloaded graph pair."""

import json


class CommandReader:
    def __init__(self, root):
        self.path = root / "command.json"
        self.last = None

    def read(self):
        try:
            with self.path.open("rb") as stream:
                raw = stream.read(513)
        except FileNotFoundError:
            return None
        if raw == self.last:
            return None
        self.last = raw
        try:
            cmd = json.loads(raw) if len(raw) <= 512 else {}
        except (ValueError, RecursionError):
            return {}
        return cmd if isinstance(cmd, dict) else {}


def annotate(output, reader, mode):
    """All TP workers receive the same envelope via the existing scheduler broadcast."""
    if not output.total_num_scheduled_tokens:
        return
    sizes = list(output.num_scheduled_tokens.values())
    cmd = reader.read() if len(sizes) in (1, 8, 16) and all(n == 1 for n in sizes) else None
    output.identity_control = (mode, cmd)
