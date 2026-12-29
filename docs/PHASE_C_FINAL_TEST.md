# Guide to the final test

The final test compares all methods once, on events that nobody has seen. **Nobody has to
be trusted with a secret.** All models are finished and published first. Then a public
random number, which did not exist before, decides the events. Everybody can draw the same
test again and repeat every step.

| Step | When | What gets published |
|---|---|---|
| 1. Freeze | when a developer has finished | the list with the digests of all final models |
| 2. Announce | when every method is frozen, at least 24 hours before the draw | `announcement.json`, the lists of models, a public time stamp |
| 3. Draw | after the announced time | `commitment.json` |
| 4. Build | after the draw | the digest that the command prints |
| 5. Forecast | after the build | – |
| 6. Receive | after the last forecast | the digest that the command prints |
| 7. Score | after that digest is published | `result.json` and the tables |
| 8. Repeat | afterwards, by somebody else | whether all digests are the same |

"Publish" means a place that everybody can read and that shows a date, such as a commit in
the project's public repository. Put the files into the folder `docs`. A commit that changes
`configs`, `scripts` or `src` counts as changed code and stops the next step.

In the commands and their messages, "custodian" is whoever runs them. Anybody can do that,
also a developer of a method, because everything can be checked afterwards. The statement in
step 7 says who it was.

## At the start of every session

Open a terminal in the folder of a fresh checkout of the agreed commit and paste this line.
Without it, or without the Python environment, a command answers `No module named …`.

```bash
export PYTHONPATH="$PWD/src:$PWD" OMP_NUM_THREADS=1 T="$HOME/final-test"
```

**From step 2 to step 7 do not update the checkout, Python or a library.** The commands
compare the code and the versions and stop if anything has changed.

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
- `program` says with which commit and command somebody else can forecast with the model. It
  is as fixed as the model.
- The models themselves are kept, so that others can run them later.
- A name with a part `.s0`, `.s1` and so on, such as `pysr.s0.common`, is one repetition of a
  method.

Commit the lists to the folder `docs`. The next command wants a clean checkout.

## 2. Announce

Give all lists, the methods that need no model, and a time with its zone. Leave more than 24
hours, so that everybody can read the announcement and the time stamp is complete.

```bash
python -m scripts.benchmark_expansion.announce --models docs/final_models_pipeline.csv docs/final_models_baselines.csv --no-model persistence --at 2027-01-07T20:00Z --announcement docs/final_test_announcement.json
```

The file holds every method with a digest of its models and with its program, the code of
the benchmark, and one future round of the beacon [drand](https://drand.love). **Stamp it and
publish both files at once.** The stamp proves the date without trust in us or in a hosting
service. It sends a digest only, never the file.

```bash
python3 -m venv "$HOME/ots" && "$HOME/ots/bin/pip" install -q opentimestamps-client
"$HOME/ots/bin/ots" stamp docs/final_test_announcement.json
```

Some hours later the stamp is part of a public block chain. Complete it and publish it again:

```bash
"$HOME/ots/bin/ots" upgrade docs/final_test_announcement.json.ots
```

**There is one announcement.** If two exist for the same test, the first one counts. A method
that is finished later, or a model that is changed, needs a new announcement and a new test.

## 3. Draw

After the announced time:

```bash
python -m scripts.benchmark_expansion.lock_schedules --announcement docs/final_test_announcement.json --private "$T/draw" --commitment "$T/commitment.json"
```

The command asks two independent relays for the round, draws the schedules and writes
`commitment.json`. Publish that file. The value of the round fixes everything, so a repeat
gives the same test. **A drawn test is never replaced** because it looks easy, hard or odd.

If a relay does not answer, wait and repeat the command. The signature of the round can be
checked without any relay, with the package `py_ecc`:

```bash
python -m scripts.benchmark_expansion.check_round "$T/commitment.json"
```

## 4. Build

```bash
python -m scripts.benchmark_expansion.custodian build --announcement docs/final_test_announcement.json --private "$T/draw" --commitment "$T/commitment.json" --study "$T/study" --handout "$T/handout"
```

The methods are those of the announcement. One that hands in nothing stays in all tables
with every event missing. Publish the printed digest. It covers the answers, the roles of
the events, the list of methods, the code and the rules.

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

The command first lists what has arrived. **It seals nothing as long as a file is missing,
lies in the wrong place, cannot be read or names another packet or method.** Put that right
and repeat the command. If nothing more will come, add `--final`. The command then lists what
it accepts as it is. What is missing or cannot be used counts as failed from now on.

Never change the content of a file. Publish the printed digest before you go on. From now on
no file can be exchanged.

## 7. Score

```bash
python -m scripts.benchmark_expansion.evaluate score --study "$T/study" --output "$T/results" --design-sha256 "THE DIGEST FROM STEP 4" --received-sha256 "THE DIGEST FROM STEP 6" --published "WHO RAN THE STEPS, AND WHERE THE ANNOUNCEMENT AND BOTH DIGESTS WERE PUBLISHED, WITH THE DATES"
```

The command ends with `final test: formal result`. Publish `result.json` with the tables:

- `scores.csv`: the error of every entry on every system
- `repetitions.csv`: every method over its repetitions. The mean is withheld if a repetition
  has no complete error. The median counts such a repetition as infinite.
- `paired.csv`: two methods on the events that both forecast validly, after averaging the
  repetitions of a method event by event
- `coverage.csv`: requested and valid events
- `consequences.csv`: the withheld consequences

A folder with other results is refused and never overwritten. Do not use `--development`,
which gives a result that does not count.

## 8. Repeat

Somebody else, on a computer of the same kind and with the same versions, takes the published
files and does the steps 3 to 7 again in a new folder. All digests have to be the same. If
one differs, the difference is found and explained before anybody uses the result.

## If something goes wrong

- `nothing was done, custodian-side fault` means that the files of the study do not fit
  together. Nobody's result is affected. Report the message, do not edit a file.
- An interrupted command can simply be repeated.
- If the draw stops because an event leaves the domain of its system, publish the message and
  announce again. In 540 trial draws this never happened.
- **If the code has to be corrected after the announcement**, publish what is changed and
  why. Then draw with the corrected code, a new name for the commitment and the option
  `--correction "WHAT AND WHY"`. The round and so the events stay the same. The correction
  stands in `commitment.json` and in the result, with every file that has changed. Build with
  new names for both folders.
- The digests of the tables are those of `shasum -a 256`. For `announcement.json`,
  `commitment.json`, `design.json` and `received.json` use
  `python -m scripts.benchmark_expansion.evaluate digest FILE`, which looks at the content
  and not at the spaces of a file.

## What this procedure cannot show

- It proves that the models were fixed before the events existed. It does not prove that
  nobody knew the *kind* of events. The generator with its ranges is public, and so is a
  development schedule with the same types.
- The benchmark, the scorer and two of the external baselines come from the same developer,
  who also may run these steps. The paper says so.
- A stamp proves that a file existed at a time. It does not prove that no other announcement
  was made. That is why it is published at once and in one place.
