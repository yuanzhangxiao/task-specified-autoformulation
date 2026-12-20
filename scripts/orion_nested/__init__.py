"""Choose a single signed oscillator by whole-schedule training omissions."""


def fit(rows, *, checkpoint, outer=None):
    """Optionally reuse exact training-only outer receipts for both model families."""
    from .model import fit as run

    return run(rows, checkpoint=checkpoint, outer=outer)


def predict(bundle, request, *, policy="nested"):
    """Forecast with the one predetermined choice, without event-wise switching."""
    from .model import predict as run

    return run(bundle, request, policy=policy)


__all__ = ["fit", "predict"]
