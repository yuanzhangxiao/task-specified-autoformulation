# Reproduce the mechanism scope comparison

Use the same public development checkout and frozen training pools as the [previous study](PHASE_C_PROCESS_EVIDENCE_REPLAY.md). This is a replay beginning at the public nominations and retained training candidates. The earlier public readers, parent graphs and their fitted parameter vectors are inputs. Construction and refitting in the registered revision stage are repeated. The experiment does not call the original parent proposer again.

The commands assume the project virtual environment and ignored experiment data on the research machine. The Git repository intentionally excludes raw provider replies, local reviewer keys, generated datasets, checkpoints and reports. A separate self-contained archive includes the charts, approved and withheld forecasts, equation evidence, CSV tables and a standard-library verifier. Do not run a new language-model experiment into a directory containing old replies. An independent repeat should use a clean directory and fresh identity records.

## Replay from sealed records

The previous selection is reproduced before any new decisions. The new reader and the earlier control prompts access only public materials. The ordinal arguments are content hashes, verified on read. Each replay writes atomically and rejects a changed record. Use a separate directory to change the method. The comparison task names enter only when binding data and displaying results.

```bash
set -eu
export PATH="$PWD/.venv/bin:$PATH" PYTHONPATH=src:. PYTHONHASHSEED=0
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
mo=output/mechanism-scope-20261227
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/$mo/mpl" XDG_CACHE_HOME="$PWD/$mo/checks/cache"
external=output/orion-obligation-review-20261227
prompts="$external/prompts.json"
exp=../autoformalism-benchmark-expansion-v2.2
sc="$PWD/scripts/joint_construction/validation_packet.py"
target="$PWD/$mo"
pilot="$PWD/output/orion-expansion-pilot-20261226"
test "$(git -C "$exp" rev-parse HEAD)" = 007a92dd3f94c23bd5393f45779125499e8fd039
blind=175b278ebe85010b8c5643cab5489b21d7d8abc1f2afa23cb4f1e0ff15def0f7
rpinq=da7f3c1e3697bea21b9d27fed4f0dddb74d61e8cc43d89364092211f1f53286e
lockscope=24598c21db11ca477bddc8ea9d0450f69657a4499cc559abe30c7d40b1355aff
lockedSel=cfc8c6862fbe3c98417b0a1bd135c35404c30d988474d031772140de6406f5b1
newIDX=6942346fc338cda634f4d4c272eee1099bbfa2be834452f1b7e97ff903ff0626
newLock=06c2fc8cf05367828ea9808d6001b1fb036fa0316fba78dd02c3387fcc029f89
requests2=939d5480f21d88c59ff49a7be20ed71a5d7c949ea14ccadfd1ded41041ede2cc
preds=a540351b9e3561b5e7ea424a050e0fac3067a605f509a7623dc6abf79aa54760
scoredev=65f230415e8b31f06259fb5109579d1bd28309c78ca48106970894fad3ac3140
solver=212e953230bb2fed11b68b0b9fb20b8e4b84efb62c86fd8e9b24a791495c79ec
mask=0ba38e5fc72056d452ca53dad641ee96f6682a938013254e2b37ac84b3278a50
oldSPlan=d612a963a4bc9f8037537086285c89b1875aa444a2156dfb10cd798cd58dd808
rrPlan=c03375d7f423d1bfd0503cf635d54b962507180629f889a045cf3c09b027386b
r_lockscope=e89b5fa2613ca6992512abc572286adf806b4870a406fa7570192c906c569536
r_lockedSel=9bdc1232297e0880ff76b3488bed8a424880c38d15ead8fc1a2113a9e778a5f1
r_newIDX=6942346fc338cda634f4d4c272eee1099bbfa2be834452f1b7e97ff903ff0626
r_newLock=79b5c3bc249cacff77b01a9e7619fea1ee0681cb8a373412cbccf6a9defb17a5
r_requests2=1280a4ef173ae8d511b6e5f57ce3312f66ec8f135a390d0dde182a43cdf4469c
r_preds=410833ee9317407d44b65588c0c83d5be747e99b5fd7297aa45ed40c0492e518
r_scoredev=d93341bcb1d71ba43c363c6cd7b2f331759d3b66100465b3c998b38c7b5beff8
r_solver=dc01e96c5e9e8afc0fa87c334c7ac644f58503774dc0fa0c84724a8ad72f0000
r_mask=39e92fa21be82b81b947eb0be8d3df14008bb14bde78b2046ce7a40225d2ddbb
oldControl=1b7259a901315cc4fface881095d6f22a8a779a26d471df58af541e883a99d02
key=62c3752967e39a0d3f9b81a84c05c2097afef4c73551e6235076d1ba412dd987
compData=e972a39f82016c87a7987ae364a659bd5ecd34b16574ed297e3625ea55d818a4
fixed=641682d93f21c43cb50b2a6e7eef7c8f9ffff07a2f0bac9a60eadd8f6705e38d
langData=329610ee0beb6237b466ae9e327fbcd91f9c0d26bc932d1e4d5a657928fac635
r_compData=3b42215b5763abf23644d1d90870f78bdf35c7594ff5d2c023f6b2e7967eceaa
r_fixed=10a6b0f1d4a85109f16034380faf7cd812f81d08f1e2f17b57028e92125cf3d7
r_langData=4a3f27a12dd344991b5008dea7be3ce6cb33b21c58a6ecdb6b3c0b4ebf4e6e9d
orTxt=e2dfe8332bf744d7630160b2c013e4b78fa5b22c7fd2f5d0a70b6b97a3790b2d
equationReview=5f15bc016d5411bb05b652fc0606a2be79ec9356dda0fe7fc8c0f40e044dde42
gc=691bc7adb5fec54ca43d234bcd6b6923a73eb8912cc0bc6b3e5b44e295f16cc0
stablePin=1ef703f9fb1f25ac14174ab42be4471a33ef29979cd752c4735aaed7958126a5
auditPin=446be8aaa43773630bb921323b38fbe34906318d2c9aabbcea345e17f08ec9a2
orientPin=4b3c3fa6de256ac821c132e65d6ab2e448f08cb22e00726ce670bd30f6b9c669
zipPin=50fd4dc46369f7b5b0f02e8e8f14dd998e9d7ec198c0da2047e4f8b3b559269a

scope_run() {
    stage=$1
    shift
    python -m "scripts.mechanism_scope.$stage" "$@"
}

# Prepare the public-only requests. The registered review never enters inference.
scope_run reading output "$mo" "$prompts" "$blind"
scope_run previous "$mo" "$prompts" "$blind"
# In a fresh reproduction stage the four initial jobs alongside their own plans on ACES.
# For an exact replay use the original sealed calls.jsonl files in jobs/*.
scope_run refit output "$mo" --workers 3
scope_run review output "$mo"
scope_run review output "$mo" --reverse
scope_run graph_controls "$mo"
scope_run witnesses "$mo"
scope_run obligations output "$mo" "$prompts" "$blind" "$rpinq"
scope_run comparison output "$mo" "$lockscope"
scope_run comparison output "$mo" "$lockscope" --reverse
scope_run evaluation freeze output "$mo" "$lockedSel"
scope_run evaluation review output "$mo" "$lockedSel"
scope_run paired output "$mo" "$lockedSel" "$newIDX"
scope_run masked output "$mo" "$lockedSel"

# Request input schedules and observed starts. Only the scoring command reads
# subsequent validation observations. This adapter rejects other releases.
development_packets() (
    cd "$exp"
    export PYTHONPATH="$PWD/src:$PWD"
    action=$1
    shift
    python "$sc" "$action" "$target" "$pilot" "$newLock" "$@"
)
development_packets requests
scope_run evaluation predict output "$mo" "$newLock" --requests "$requests2"
scope_run evaluation predict output "$mo" "$newLock" --requests "$requests2" --reverse
development_packets score --requests "$requests2" --predictions "$preds"
development_packets score --requests "$requests2" --predictions "$preds" --replay
scope_run evaluation check output "$mo" "$preds"
scope_run results output "$mo" "$scoredev" "$solver" "$mask"

# Seal the responses for the earlier readers before opening the answer key.
scope_run previous "$mo" "$prompts" "$blind" --collect "$oldSPlan"

# Read the same statements and properties with the follow-up instructions.
# Use the shared frozen receipts, checked against the original content hashes.
mr=output/mechanism-explicit-20261227
scope_run explicit output "$mr" "$prompts" "$blind"
cmp "$mo/previous.json" "$mr/previous.json"
scope_run refit output "$mr" --workers 3
scope_run review output "$mr" --reverse
scope_run explicit output "$mr" "$prompts" "$blind" --collect "$rrPlan"
scope_run comparison output "$mr" "$r_lockscope"
scope_run comparison output "$mr" "$r_lockscope" --reverse
scope_run evaluation freeze output "$mr" "$r_lockedSel"
scope_run evaluation review output "$mr" "$r_lockedSel"
scope_run paired output "$mr" "$r_lockedSel" "$r_newIDX"
scope_run masked output "$mr" "$r_lockedSel"
target="$PWD/$mr"
newLock=$r_newLock
development_packets requests
scope_run evaluation predict output "$mr" "$newLock" --requests "$r_requests2"
scope_run evaluation predict output "$mr" "$newLock" --requests "$r_requests2" --reverse
development_packets score --requests "$r_requests2" --predictions "$r_preds"
development_packets score --requests "$r_requests2" --predictions "$r_preds" --replay
scope_run evaluation check output "$mr" "$r_preds"
scope_run results output "$mr" "$r_scoredev" "$r_solver" "$r_mask"

# Compare the sealed independent reviews only after both prediction replays.
scope_run controls "$mo" "$external" "$preds" "$oldControl" "$key"
scope_run controls "$mr" "$external" "$r_preds" "$oldControl" "$key"
scope_run audit "$mo" "$mr" "$external" \
    --paired "$compData" "$fixed" "$langData" \
    --direct "$r_compData" "$r_fixed" "$r_langData" \
    --reading "$orTxt" --equations "$equationReview" \
    --graph "$gc" --stable "$stablePin"
scope_run orientation "$mo" "$mr" "$auditPin"
scope_run report "$mo" "$auditPin" --orientation "$orientPin"
python -I -S scripts/process_evidence/verify_package.py \
    "$mo/mechanism-scope.zip" "$zipPin"
```

The registered run used three primary batches, one small earlier-reader control and three follow-up batches. All calls were seeded, cached, and logged. The second study used the same sealed trained pool and the same controls. Replaying the two analyses must leave the training ledger, prompts, score rows and independent judgments unchanged. Add `--verify` to either `refit` command to repeat the numerical optimization instead of verifying existing records. This was done separately for the second study. It verifies equality of receipts and does not count as a second set of statistical observations.

A new study should regenerate all allocations and seals. The direct reader is a development follow-up. Keep it separate from the registered primary reader, including in cases where it performs better. Run a separate anonymous review for any new primary selection. Preserve the historical cohort for comparisons on unchanged equations.

## Supplementary sign checks

The later [local feedback calculation](PHASE_C_MECHANISM_COORDINATES.md) needs only the archived fits, their training Jacobian ranges and the frozen review index. It has no selection role. The evidence archive already includes the coordinate sign sensitivity analysis. The separate local return estimates are in `return_effect.json` in the research directory.

```bash
python -m scripts.mechanism_scope.return_effect output "$mo"
# Expected content seal
# 3d936cc12cac9f7bdbb14f794196f993419891ffcb63a51c806bb44afa7b0ddd
```
