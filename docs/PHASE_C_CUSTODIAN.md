# Guide for the custodian of the private test

You keep the private half of a comparison between methods. **You must not develop, tune
or advise any of the methods.** The work is four commands and takes a few minutes of your
time at each step. You need this repository at the agreed commit and its Python
environment, but no knowledge of the code.

Everything you create lives in one folder outside any Git repository. Do not send it, back
it up to a shared drive or open it on a shared screen. Only three things ever leave it:
two short lists of digests, and the handout.

| Step | When | What you publish or send |
|---|---|---|
| 1. Lock | after the protocol is agreed and before any method is final | `commitment.json` |
| 2. Build | when every method is frozen | the digest that the command prints, then the folder `handout` |
| 3. Collect | when the forecasts arrive | nothing |
| 4. Score | after the last forecast | the folder `results` |

## Before step 1

Open a terminal in the repository and paste this once per session. The second line runs
the whole procedure on throwaway schedules. It takes about three minutes and should end
with `files unchanged`.

```bash
export PYTHONPATH="$PWD/src:$PWD" OMP_NUM_THREADS=1 C="$HOME/custodian/expansion-1"
python -m scripts.benchmark_expansion.custodian rehearse --folder "$HOME/custodian/rehearsal"
```

## 1. Lock

```bash
python -m scripts.benchmark_expansion.lock_schedules --private "$C/private" --commitment "$C/commitment.json"
```

Send `commitment.json` to everybody. It holds digests only. The schedules are drawn from a
random key that nobody has seen. A drawn test is never replaced because it looks easy,
hard or odd. Repeating the command keeps the same key and changes nothing.

## 2. Build

```bash
python -m scripts.benchmark_expansion.custodian build --private "$C/private" --commitment "$C/commitment.json" --study "$C/study" --handout "$C/handout"
```

The command refuses to run if the code has changed since the lock. It prints one digest.
**Publish the digest first, then send the folder `handout` and nothing else.** The digest
commits you to the answers, the roles of the events and the rules before you see a
forecast.

## 3. Collect

Every method returns one file per packet. Save them, unchanged, as
`study/submissions/<name of the method>/<packet>.json`. If a file is missing or broken,
do not repair it and do not ask for a better forecast. The scorer counts it as a failure
and says why.

## 4. Score

```bash
python -m scripts.benchmark_expansion.evaluate score --study "$C/study" --output "$C/results" --design-sha256 "THE DIGEST FROM STEP 2"
```

Send the folder `results`. It holds true event names and readings, so send it only when no
further forecast on the same test is planned. Running the same command again changes
nothing. A folder with other results is refused and never overwritten.

## If something goes wrong

- `nothing was scored, custodian-side fault` means that your files do not fit together.
  Nobody's result is affected. Report the message, do not edit a file.
- An interrupted command can simply be repeated.
- If a schedule, the key or an answer has leaked, say so. The test then has to be locked
  again before any further forecast.
