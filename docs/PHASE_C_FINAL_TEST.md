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

"Publish" means a commit in the project's public repository, in the folder `docs`. A commit
that changes `configs`, `scripts` or `src` counts as changed code and stops the next step.

In the commands and their messages, "custodian" is whoever runs them. Anybody can do that,
also a developer of a method, because everything can be checked afterwards. The statement in
step 7 says who it was.

## At the start of every session

Once, in the folder of a fresh checkout of the agreed commit:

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

Commit the lists to the folder `docs`. The next command wants a clean checkout.

## 2. Announce

Give all lists, the methods that need no model, and a time with its zone. Leave more than 24
hours, so that everybody can read the announcement and the time stamp is complete.

```bash
python -m scripts.benchmark_expansion.announce --models docs/final_models_pipeline.csv docs/final_models_baselines.csv --no-model persistence --at 2027-01-08T20:00Z --announcement docs/final_test_announcement.json
```

The file holds every method with a digest of its models and with its program, the code of
the benchmark, and one future round of the beacon [drand](https://drand.love).

**Stamp it, then commit and push both files at once.** The stamp proves the date without
trust in us or in a hosting service. It sends a digest only, never the file.

```bash
python3 -m venv "$HOME/ots" && "$HOME/ots/bin/pip" install -q opentimestamps-client
"$HOME/ots/bin/ots" stamp docs/final_test_announcement.json
```

Some hours later the stamp is part of the Bitcoin chain. Complete it, look at the time, and
commit the longer stamp:

```bash
"$HOME/ots/bin/ots" upgrade docs/final_test_announcement.json.ots; rm -f docs/final_test_announcement.json.ots.bak
python -m scripts.benchmark_expansion.stamp docs/final_test_announcement.json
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
```

The command asks two independent relays for the round, draws the schedules and writes the
commitment. Commit and push it. The value of the round fixes everything, so a repeat gives
the same test. **A drawn test is never replaced** because it looks easy, hard or odd.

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
```

The command draws the events once more and compares them with the commitment. The methods are
those of the announcement. One that hands in nothing stays in all tables with every event
missing. Publish the printed digest. It covers the answers, the roles of the events, the list
of methods, the code and the rules.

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
python -m scripts.benchmark_expansion.evaluate receive --study "$T/study" --design-sha256 "THE DIGEST FROM STEP 4"
```

The command first lists what has arrived and how many events are valid. **It seals nothing
as long as a file is missing, lies in the wrong place, cannot be read, holds no event or
names another packet or method.** Put that right and repeat the command. If nothing more will
come, add `--final`. The command then lists what it accepts as it is. What is missing or
cannot be used counts as failed from now on.

Never change the content of a file. Publish the printed digest before you go on. From now on
no file can be exchanged.

## 7. Score

```bash
python -m scripts.benchmark_expansion.evaluate score --study "$T/study" --output "$T/results" --design-sha256 "THE DIGEST FROM STEP 4" --received-sha256 "THE DIGEST FROM STEP 6" --published "WHO RAN THE STEPS, AND WHERE THE ANNOUNCEMENT AND BOTH DIGESTS WERE PUBLISHED, WITH THE DATES"
```

The command ends with `final test: formal result`. `result.json` says what kind of result
this is, from which round it was drawn, and holds the digests of the tables:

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

Commit `result.json` and the tables. Publish the rest as one archive, so that others can
repeat the test. This command leaves out the hidden files that a Mac adds and that would
break the check on another computer:

```bash
COPYFILE_DISABLE=1 tar --no-xattrs -C "$T" -czf "$HOME/final_test.tar.gz" commitment.json study results
```

## 8. Repeat

Somebody else takes a fresh checkout of the announced commit and the published archive, on
**any computer**:

```bash
mkdir -p "$HOME/published" && tar -C "$HOME/published" -xzf "$HOME/final_test.tar.gz"
python -m scripts.benchmark_expansion.repeat --announcement docs/final_test_announcement.json --models docs/final_models_pipeline.csv docs/final_models_baselines.csv --commitment docs/final_test_commitment.json --study "$HOME/published/study" --results "$HOME/published/results" --folder "$HOME/repeat"
```

It takes some minutes and ends with `the final test was repeated: the same result`. It

- checks that the announcement is older than the round, that the lists of models are the
  announced ones, and that the code is the announced one,
- asks the relays for the round, draws the events and computes the true answers and the
  claims again,
- checks that the hand-ins are the sealed ones, scores them again and compares every table.

On the same kind of computer with the same versions all digests are the same. On another one
the last digits differ, so the command compares numbers: they have to agree to nine digits.
Between a Mac and Linux they agreed to thirteen.

**Then the forecasts.** Every announced program is run once more on its announced models. It
reads `published/study/packets` and `published/study/requests`. Save its files as
`new/<name of the method>/<packet>.json` and add `--forecasts "$HOME/new"` to the command,
with a new `--folder`. An event may differ by 0.001 training SD. This is the only step that
would find a hand-in that was altered before it was sealed.

If anything differs, the reason is found and explained before anybody uses the result.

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
  `--correction "WHAT AND WHY, AND THE NEW COMMIT"` and `--score-known no`, or `yes` if
  anybody had seen a score by then. The events stay the same: code that would draw other
  events is refused and needs a new announcement. The correction stands in the commitment and
  in the result, with every file that has changed. Build with new names for both folders. If
  there was a score, both results are published.
- The same options are needed if the system, Python or a library was updated.
- The digests of the tables are those of `shasum -a 256`. For the announcement, the
  commitment, `design.json` and `received.json` use
  `python -m scripts.benchmark_expansion.evaluate digest FILE`, which looks at the content
  and not at the spaces of a file.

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
