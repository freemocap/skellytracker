"""The facts of one frame of one camera that a node gets at each call."""
from __future__ import annotations

from dataclasses import dataclass

TIMESTAMP_RULE = "V-node.smooth_keypoints-3"


class TimestampOrderError(ValueError):
    """A node refuses a `timestamp_ms` that does not increase. The run then refuses the call with `TIMESTAMP_RULE`."""


@dataclass(frozen=True)
class FrameContext:
    """One frame of one camera."""

    frame_index: int
    timestamp_ms: float | None
    """The timestamp of the frame, in milliseconds. ``None`` in the running mode ``image``."""
    image_width: int
    """The width of the source image, in pixels."""
    image_height: int
    """The height of the source image, in pixels."""
    running_mode: str
    """``image``, ``video`` or ``live``."""
