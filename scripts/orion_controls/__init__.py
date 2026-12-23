"""Training-only single-policy controls for the frozen formal study.

Each arm starts from the same committed numerical parent. All activation,
selection and admission use compiled training roles and data only. Every arm
retains the original fallback roster unchanged.
"""

ARMS = ("refit", "unprotected", "extra")

PROTOCOL = {
    "version": "orion-formal-controls-1",
    "refit": {
        "general_blocks": [2, 3, 3, 3, 3, 2, 2],
        "focused": 2,
        "policy": (
            "fresh frozen first eight, then wide/final/first/first with "
            "persistent duplicate protection, then refit-only joint recovery"
        ),
    },
    "unprotected": {
        "caps": [8, 6, 2, 4],
        "policy": (
            "remove only individual feature retention, "
            "including simplification and joint recovery"
        ),
    },
    "extra": {
        "policy": (
            "one ordered pass from joint winner for misses recurring on at "
            "least two events, refit first, at most one change"
        ),
        "slots_per_recurring_group": 3,
        "structural_support": "training gain after best-event deletion on both grids",
    },
    "solver_calls_per_slot": 36,
    "checkpoint_audits_per_slot": 3,
    "attempts": "slots with positive solver calls, empty opportunities remain counted",
    "fallback": "original order, no fallback allowed in training replay",
}
