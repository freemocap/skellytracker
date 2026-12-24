"""The errors of the sessions of the `Tracker`. An application catches them to show a message to the user."""
from skellytracker.core.errors import (
    InferenceError,
    SessionCreationError,
    SkellytrackerSessionError,
    VRAMExhaustionError,
)


class InferencePipelineError(InferenceError):
    """Raised when the ONNX Runtime pipeline fails during session.run().

    Typical causes: corrupted model weights, unsupported operator, shape
    mismatch between input tensor and model expectations.
    """


__all__ = ["InferenceError", "InferencePipelineError", "SessionCreationError", "SkellytrackerSessionError", "VRAMExhaustionError"]
