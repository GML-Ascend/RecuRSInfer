"""Optional scheduler for isolated graph experiments. Never selected by default."""

import os

from ...records import check
from ...scheduler import ReplayScheduler
from .identity_command import CommandReader, annotate


class IdentityScheduler(ReplayScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        check(
            os.environ.get("RSI_SCHEDULED_IDENTITY") == "1", "Use a dedicated identity test service"
        )
        self.control = self.root / "control"
        self.reader = CommandReader(self.control)
        self.mode = "audit"

    def schedule(self, *args, **kwargs):
        output = super().schedule(*args, **kwargs)
        if output.total_num_scheduled_tokens:
            if any(n > 1 for n in output.num_scheduled_tokens.values()):
                try:
                    self.mode = (self.control / "mode").read_text().strip()
                except FileNotFoundError:
                    self.mode = "audit"
                check(
                    self.mode in ("audit", "quiet", "collective", "raw"),
                    "Invalid instrumentation mode",
                )
            annotate(output, self.reader, self.mode)
        return output
