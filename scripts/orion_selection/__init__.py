"""Nested event selection. Model routing and numerical fallback are distinct."""


def fit(rows, *, checkpoint):
    from .select import fit as run

    return run(rows, checkpoint=checkpoint)


def predict(bundle, request, *, product="ode"):
    from .select import predict as run

    return run(bundle, request, product=product)
