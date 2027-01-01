# Precision replay correction

1 January 2027 · [Local intervention specification](PHASE_C_INTEGRATED_REVISION_METHOD.md)

The first development training run at 693418cd returned the same seal in both orders, `719458eb3fa969ec120fc6d51201d200074564771038b6d72cf32ab816096e35`. Inspection of the pure mesh failures revealed a vector-binding bug before any forecasts in this comparison. The qualification pass integrated the fitted coefficients correctly. The separate fine-grid interpretation check received the start and compared its replay to the fitted checkpoint. It rejected this mismatch with `Changed refined result`. The ordinary-grid check used the fitted vector in the result.

The only change in the experimental code path is to pass the fitted theta explicitly to that check. The same equality and replay condition remains mandatory. The additional script verifies that reverting the call in memory would produce the registered SHA-256 of that one source. It verifies every other source against the registered method. A synthetic coarse failure tests the entire call chain with a distinct starting vector and an actual refined-grid pass, as well as rejection of a substituted start.

Keep the first study in `late/`. Recheck all 144 assignments from sealed checkpoint files in `rechecked/`. No optimization is allowed. Require the exact old receipt hashes, model starts, every other arm and all inherited decisions. Keep the original solver work with zero incremental fitting. Publish changes to the two sensitivity arms with the old outcomes alongside. The original mesh and comparison of primary interest stay fixed. Use this corrected binding on all remaining packets including the fresh systems. No other extensions of the recovery allowance or changes following scores.
