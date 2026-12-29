# Guide to the final test

The final test compares all methods once, on events that nobody has seen. **Nobody has to
be trusted with a secret.** All models are finished and published first. Then a public
random number, which did not exist before, decides the events. Everybody can draw the same
test again and repeat every step with one command.

| Step | When | What gets published |
|---|---|---|
| 1. Freeze | when a developer has finished | the lists with the digests of all final models, the models |
| 2. Announce | when every method is frozen, at least 24 hours before the draw | the announcement and its time stamp |
| 3. Draw | after the announced time | the commitment |
| 4. Build | after the draw | the digest that the command prints |
| 5. Forecast | after the build | – |
| 6. Receive | after the last forecast | the digest that the command prints |
| 7. Score | after that digest is published | the result, the tables and the whole study |
| 8. Repeat | afterwards, by somebody else | what `repeat` prints |

"Publish" means a commit in the project's public repository, in the folder `docs`, which is
pushed at once. **From the announcement on, `docs` is the only folder that may change.** Any
other change counts as changed code and stops the next step.

In the commands and their messages, "custodian" is whoever runs them. Anybody can do that,
also a developer of a method, because everything can be checked afterwards. The statement in
step 7 says who it was.

## At the start of every session

Once, in the folder of a fresh checkout of the agreed branch:

```bash
python3.12 -m venv .venv && .venv/bin/pip install -q -e ".[dev,casadi]"
```

Then in every new terminal, in the same folder. Without these lines a command answers
`No module named …`.

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/src:$PWD" OMP_NUM_THREADS=1 T="$HOME/final-test"
```

**From step 2 to step 7 do not update the checkout, the system, Python or a library.** The
commands compare the code, the versions and the last digits of a few fixed solutions, and
stop if anything has changed.

A rehearsal runs the whole procedure on throwaway schedules. It takes about four minutes and
ends with `files unchanged`.

```bash
python -m scripts.benchmark_expansion.custodian rehearse --folder "$HOME/rehearsal"
```

## 1. Freeze

Every developer writes a CSV list with one line for each packet of a method and the columns
`entry` (or `method`), `packet`, `sha256` and `program`.

- `sha256` is the digest that the method's own forecast program checks before it runs a
  model. A model that a method failed to find has a line as well.
- `program` holds the full commit, 40 characters, and the command with which somebody else
  can forecast. It is as fixed as the model.
- The models themselves are published too, so that others can run them.
- A name with a part `.s0`, `.s1` and so on, such as `pysr.s0.common`, is one repetition of a
  method. The numbers begin at 0 and leave no gap, and every budget has the same number of
  repetitions. Another spelling is refused, because it would hide or double a repetition.

Publish the lists. The next command wants a clean checkout:

```bash
git add docs && git commit -m "Final test: lists of models" && git push
```

## 2. Announce

Give all lists and a time with its zone. Leave more than 24 hours, so that everybody can read
the announcement and the time stamp is complete. `persistence`, which holds the start, is the
only method without a model.

```bash
python -m scripts.benchmark_expansion.announce --models docs/final_models_pipeline.csv docs/final_models_baselines.csv --no-model persistence --at 2027-01-08T20:00Z --announcement docs/final_test_announcement.json
```

The file holds every method with a digest of its models and with its program, the rule that
decides, the code of the benchmark, and one future round of the beacon
[drand](https://drand.love). The command refuses the lists if a method is missing that the
rule compares.

**Stamp it and publish both files at once.** The stamp proves the date without trust in us or
in a hosting service. It sends a digest only, never the file.

```bash
python3 -m venv "$HOME/ots" && "$HOME/ots/bin/pip" install -q opentimestamps-client
"$HOME/ots/bin/ots" stamp docs/final_test_announcement.json
git add docs && git commit -m "Final test: announcement" && git push
```

Some hours later the stamp is part of the Bitcoin chain. Complete it, look at the time, and
publish the longer stamp:

```bash
"$HOME/ots/bin/ots" upgrade docs/final_test_announcement.json.ots; rm -f docs/final_test_announcement.json.ots.bak
python -m scripts.benchmark_expansion.stamp docs/final_test_announcement.json
git add docs && git commit -m "Final test: complete time stamp" && git push
```

The stamp shows that the file existed, not that it was public. For that, enter the address
of the committed file at [web.archive.org/save](https://web.archive.org/save) on the same
day. The archive then holds a copy with its own date.

**There is one announcement.** If two exist for the same test, the first one counts. A method
that is finished later, or a model that is changed, needs a new announcement and a new test.

## 3. Draw

After the announced time:

```bash
python -m scripts.benchmark_expansion.lock_schedules --announcement docs/final_test_announcement.json --private "$T/draw" --commitment "$T/commitment.json"
cp "$T/commitment.json" docs/final_test_commitment.json
git add docs && git commit -m "Final test: commitment" && git push
```

The command asks two independent relays for the round, draws the schedules and writes the
commitment. The value of the round fixes everything, so a repeat gives the same test. **A
drawn test is never replaced** because it looks easy, hard or odd.

If a relay does not answer, wait and repeat the command. The signature of the round can also
be checked without any relay. That needs one more package, in an environment of its own so
that nothing here changes:

```bash
python -m venv "$HOME/pairing" && "$HOME/pairing/bin/pip" install -q -e ".[dev,casadi]" "py_ecc>=8"
"$HOME/pairing/bin/python" -m scripts.benchmark_expansion.check_round docs/final_test_commitment.json
```

## 4. Build

```bash
python -m scripts.benchmark_expansion.custodian build --announcement docs/final_test_announcement.json --private "$T/draw" --commitment "$T/commitment.json" --study "$T/study" --handout "$T/handout"
python -m scripts.benchmark_expansion.evaluate digest "$T/study/design.json" > docs/final_test_design.txt
git add docs && git commit -m "Final test: digest of the study" && git push
```

The first command draws the events once more and compares them with the commitment. The
methods are those of the announcement. One that hands in nothing stays in all tables with
every event missing. The published digest covers the answers, the roles of the events, the
list of methods, the code and the rules.

If the message says that a training packet is not the published one, this computer gives
other last digits. Add `--packets` with a folder that holds the nine published packets.

## 5. Forecast

The announced programs read the announced models and the folder `handout`, and nothing else.
Every program writes one file per packet. Save them, unchanged, as
`study/submissions/<name of the method>/<packet>.json`; the folders exist already.

By now anybody can compute the true answers, because the generator is public. So a forecast
is worth what its repeat is worth: **it has to come out again when somebody else runs the
announced program on the announced model** (step 8).

- A forecast that does not come from the method's own model, for example a start that is held
  because the model diverged, is marked `"fallback": true` and counts as a failed event.
- Equations are solved so accurately that a second, independent accuracy changes nothing by
  more than 0.001 training SD. Otherwise the event is handed in as failed.

## 6. Receive

```bash
python -m scripts.benchmark_expansion.evaluate receive --study "$T/study" --design-sha256 "$(cat docs/final_test_design.txt)"
```

The command first lists what has arrived and how many events are valid. **It seals nothing
as long as a file is missing, lies in the wrong place, cannot be read, holds no event or
names another packet or method.** Put that right and repeat the command. If nothing more will
come, add `--final`. The command then lists what it accepts as it is. What is missing or
cannot be used counts as failed from now on.

Never change the content of a file. **Publish the digest of the hand-ins before the first
score.** From then on no file can be exchanged:

```bash
python -m scripts.benchmark_expansion.evaluate digest "$T/study/received.json" > docs/final_test_received.txt
git add docs && git commit -m "Final test: digest of the hand-ins" && git push
```

## 7. Score

Change the last text: it says who ran the steps, and where and when the announcement and both
digests were published.

```bash
python -m scripts.benchmark_expansion.evaluate score --study "$T/study" --output "$T/results" --design-sha256 "$(cat docs/final_test_design.txt)" --received-sha256 "$(cat docs/final_test_received.txt)" --published "run by NAME; published in docs/ of the public repository on DATES in 2027"
```

The command ends with one line for every baseline, which says whether the pipeline may be
called better, and with `final test: formal result`. `result.json` says what kind of result
this is, from which round it was drawn, and holds the digests of the tables:

- `decision.csv` and `decision_by_system.csv`: the pipeline against every external baseline by
  the announced rule, and the errors behind it. The section "What decides" of the
  [plan](PHASE_C_EXPANSION_VALIDATION_PLAN.md) explains them.
- `scores.csv`: the error of every entry on every system
- `repetitions.csv`: every method over its repetitions
- `paired.csv`: every two methods, first on the events that both forecast validly, after
  averaging the repetitions event by event, then system by system with their median errors
  and a sign test
- `coverage.csv`: requested and valid events. The column `valid_but_constant` counts valid
  events in which nothing ever moves. For a method that should move, this can be a fallback
  that nobody marked, so look at its log.
- `consequences.csv` and `consequences_over_repetitions.csv`: the withheld consequences, of
  every entry and of every method

A mean is withheld if anything in it is missing. A median, a lowest and a highest value count
what is missing as infinite.

A folder with other results is refused and never overwritten. Do not use `--development`,
which gives a result that does not count.

Pack the study and the results into one archive, so that others can repeat the test. This
command leaves out the hidden files that a Mac adds and that would break the check on another
computer:

```bash
COPYFILE_DISABLE=1 tar --no-xattrs -C "$T" -czf "$HOME/final_test.tar.gz" study results
```

**First do step 8 yourself.** If it ends with "the same result", publish the tables with
`result.json` in `docs`, and the archive where everybody can load it, such as a release of
the repository.

## 8. Repeat

Somebody else, on **any Mac or Linux computer**, takes the published archive and a fresh
checkout of the branch. The checkout has to be the commit that published the result or a
later one: the announced commit itself is older than the announcement and does not hold it.
Install and start as described at the top. Then:

```bash
mkdir -p "$HOME/published" && tar -C "$HOME/published" -xzf "$HOME/final_test.tar.gz"
python -m scripts.benchmark_expansion.repeat --announcement docs/final_test_announcement.json --models docs/final_models_pipeline.csv docs/final_models_baselines.csv --commitment docs/final_test_commitment.json --design-sha256 "$(cat docs/final_test_design.txt)" --received-sha256 "$(cat docs/final_test_received.txt)" --study "$HOME/published/study" --results "$HOME/published/results" --folder "$HOME/repeat"
```

It takes some minutes and ends with `the final test was repeated: the same result`. **The
command makes every published file again and compares it as a whole:**

- The announcement follows from the lists of models and is older than the round. Nothing
  outside `docs` has changed since the announced commit.
- The relays give the published value. The code of the announced commit draws the published
  schedules from it.
- Requests, true answers and claims are those that the code computes.
- The hand-ins are the ones whose digest was published before the score.
- A new score of them gives every number in every published file.

On the same kind of computer with the same versions all digests are the same. On another one
the last digits differ, so the command compares numbers: they have to agree to nine digits.
Between a Mac and Linux they agreed to thirteen.

If anything differs, the reason is found and explained before anybody uses the result.

**After the last line the command names what nobody has checked yet:**

- **The forecasts.** Every announced program is run once more on its announced models. It
  reads `published/study/packets` and `published/study/requests`. Save its files as
  `new/<name of the method>/<packet>.json` and repeat the command with
  `--forecasts "$HOME/new"` and a new `--folder`. An event may differ by 0.001 training SD.
  This is the only step that finds a hand-in that was altered before it was sealed.
- **A correction of the code**, if there was one. The command names its reason and how to
  look at it. Only a person can say whether it was fair.

One more look is for a person. This shows when the announcement and the digests were
published, and whether one of them was ever replaced:

```bash
git log --format="%h %ci %s" --stat -- docs/final_test_announcement.json docs/final_test_commitment.json docs/final_test_design.txt docs/final_test_received.txt
```

## If something goes wrong

- `nothing was done, custodian-side fault` means that the files of the study do not fit
  together. Nobody's result is affected. Report the message, do not edit a file.
- An interrupted command can simply be repeated.
- `the checkout differs from its commit` names a file that does not belong there. Commit it,
  move it away or delete it.
- If the draw stops because an event leaves the domain of its system, publish the message and
  announce again. In 540 trial draws this never happened.
- **If the code has to be corrected after the announcement**, publish what is changed and
  why. Then draw with the corrected code, a new name for the commitment, and the options
  `--correction "WHAT AND WHY"` and `--score-known no`, or `yes` if anybody had seen a score
  by then. The events stay the same: the code of the announced commit draws them as well, and
  if the two differ, the command stops. Then only a new announcement helps. The correction
  stands in the commitment and in the result, with every file that has changed. Build with new
  names for both folders. If there was a score, both results are published. The rule that
  decides stands in the announcement, so no correction can change it.
- The same options are needed if the system, Python or a library was updated.
- The digests of the tables are those of `shasum -a 256`. Those of the announcement, the
  commitment, `design.json` and `received.json` come from `evaluate digest`, which looks at
  the content and not at the spaces of a file.

## What this procedure cannot show

- It proves that the models were fixed before the events existed. It does not prove that
  nobody knew the *kind* of events. The generator with its ranges is public, and so is a
  development schedule with the same types.
- A stamp proves that a file existed at a time. It does not prove that no other announcement
  was made. That is why it is published at once, in one place, with a history that everybody
  can read.
- A forecast that was altered, or a fallback that nobody marked, is found only by whoever
  repeats the forecasts and reads the programs.
- The benchmark, the scorer and two of the external baselines come from the same developer,
  who also may run these steps. The paper says so.
