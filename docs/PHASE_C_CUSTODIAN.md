# Guide for the custodian of the private test

You keep the private half of a comparison between methods. **You must not develop, tune
or advise any of the methods.** The work is five commands and takes a few minutes of your
time at each step. You need a fresh checkout of the agreed commit and its Python
environment, but no knowledge of the code. Somebody else may set these up.

Everything you create lives in one folder outside any Git repository. Do not back it up
to a shared drive or open it on a shared screen. **The table lists everything that leaves
this folder, and when.** The key, the schedules, the answers, the claims and the design
file stay with you until the test is closed.

| Step | When | What leaves your folder |
|---|---|---|
| 1. Lock | after the protocol is agreed and before any method is final | `commitment.json`, which holds digests and names the code |
| 2. Build | when every method is frozen | first the digest that the command prints, then the folder `handout` |
| 3. Receive | after the last forecast has arrived | the digest that the command prints |
| 4. Score | after that digest is published | the tables `scores.csv`, `coverage.csv` and `consequences.csv` |
| 5. Close | only when no further forecast on this test is planned | `scores.json`, which names the private events and gives true readings. If everybody agrees, the whole folder, so that others can recompute the digests and the scores |

"Publish" means a place that everybody can read and that shows a date, such as a commit in
the project's public repository. The scorer can compare digests. It cannot check a date.

## Before step 1

Open a terminal in the checkout and paste this once per session. The second line runs the
whole procedure on throwaway schedules. It takes about three minutes and should end with
`files unchanged`.

```bash
export PYTHONPATH="$PWD/src:$PWD" OMP_NUM_THREADS=1 C="$HOME/custodian/expansion-1"
python -m scripts.benchmark_expansion.custodian rehearse --folder "$HOME/custodian/rehearsal"
```

From step 1 to step 4 the code and the libraries must stay as they are. The commands
compare the commit, the files and the versions, and stop if anything has changed.

## 1. Lock

```bash
python -m scripts.benchmark_expansion.lock_schedules --private "$C/private" --commitment "$C/commitment.json"
```

The command prints a commit. Compare it with the agreed one, then publish
`commitment.json`. The schedules are drawn from a random key that nobody has seen. A drawn
test is never replaced because it looks easy, hard or odd. Repeating the command keeps the
same key and changes nothing.

## 2. Build

List **every** method that will take part. The list becomes part of the study. A method
that hands in nothing stays in all tables with every event missing, and a method that is
not on the list cannot be added later.

```bash
python -m scripts.benchmark_expansion.custodian build --private "$C/private" --commitment "$C/commitment.json" --study "$C/study" --handout "$C/handout" --methods pipeline state_space linear persistence
```

**Publish the printed digest first, then send the folder `handout` and nothing else.** The
digest commits you to the answers, the roles of the events, the list of methods, the code
and the rules before you see a forecast.

## 3. Receive

Every method returns one file per packet. Save them, unchanged, as
`study/submissions/<name of the method>/<packet>.json`; the folders exist already. If a
file is missing or broken, do not repair it and do not ask for a better forecast. The
scorer counts it as a failure and says why. When the last file is there:

```bash
python -m scripts.benchmark_expansion.evaluate receive --study "$C/study" --design-sha256 "THE DIGEST FROM STEP 2"
```

Publish the printed digest before you go on. From now on no file can be exchanged.

## 4. Score

```bash
python -m scripts.benchmark_expansion.evaluate score --study "$C/study" --output "$C/results" --design-sha256 "THE DIGEST FROM STEP 2" --published "WHERE AND WHEN IT WAS PUBLISHED"
```

Send the three `.csv` tables. Running the same command again changes nothing. A folder with
other results is refused and never overwritten. If the command says that a formal score
needs something else, do that step first. Do not use `--development`, which gives a result
that does not count.

## If something goes wrong

- `nothing was scored, custodian-side fault` means that your files do not fit together.
  Nobody's result is affected. Report the message, do not edit a file.
- An interrupted command can simply be repeated.
- **If the code has to be corrected after step 1**, stop and publish the reason. Then run
  step 1 with the corrected code, the same private folder and a new name for the
  commitment, for example `commitment-2.json`. The digests of the schedules have to be the
  same as before, which shows that the test is the same one. Publish the new commitment
  beside the old one and build the study in a new folder.
- If a schedule, the key or an answer has leaked, say so. The test then has to be locked
  again with a new private folder before any further forecast.
