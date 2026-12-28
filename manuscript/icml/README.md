# ICML manuscript

The [revision guide](REVISION.md) describes the editorial decisions and the remaining experimental gaps. The files in this directory are the editable manuscript and build tools. The distributed ZIPs include the required ICML files, BibTeX database and figures. They do not need the project checkout or the experimental artifacts.

## Read or edit

Extract one ZIP into its own directory. Use pdfLaTeX with BibTeX. On Overleaf, select the root file under **Main document**.

| Distribution | Root file | Contents |
|---|---|---|
| All three projects | `appendices.tex` | Problem Formulation (H) and Method (I) with only their cited references |
| Author source | `tracked.tex` | Blue additions, red deletions, a linked change map and the earlier pages |
| Author source | `main.tex` | Current paper from the same editable section files |
| Clean source | `main.tex` | Current paper alone, with review markup and superseded pages removed |

Edit `sections/*.tex` in the author source to maintain both versions. `\Add{...}` and `\Del{...}` mark local changes. `\BeginNew` and `\EndNew` color long new passages. `\RevNote{page}{note}` links to an earlier page. Avoid nesting review commands in omitted arguments. The archive of earlier pages is a snapshot of the supplied source. It will not track future edits automatically.

Within the extracted author source, run

```sh
latexmk -norc -pdf -interaction=nonstopmode -halt-on-error main.tex
latexmk -norc -pdf -interaction=nonstopmode -halt-on-error tracked.tex
latexmk -norc -pdf -interaction=nonstopmode -halt-on-error appendices.tex
```

The build with `main.tex` in the clean distribution needs only the first command. The clean source is the appropriate starting point for a separate submission project.

## Build the appendices and full paper from the existing author ZIP

For a text-only revision the December 23 author archive supplies the style,
figures and retired pages. The packager verifies its digest and reads all
editable text from the checkout. Use a new destination directory.

```sh
tools=manuscript/icml/tools
python "$tools/package.py" --from-author \
  output/icml-revision/autoformalism-icml-2027-source.zip output/icml-method-projects
python "$tools/check_tables.py" output/phase-c-paper-20261223/packet \
  output/constructed-assessment-20261223 --appendices \
  output/mechanism-reproduction-20261228 output/competing-hypotheses-20261225 \
  output/physical-evidence-20261228
pytest -q "$tools/test_manuscript.py"
```

The appendix project contains no earlier paper, figures or change markup.
Use the same `sections/formulation.tex` and `sections/method.tex` when moving
the drafts into the main text. Their labels and internal references travel
together. Remove the full-page breaks when reflowing in two columns.
The full editions use `multibib` for three additional references at the end
of Appendix I to preserve the original pagination. Use `latexmk` or run
BibTeX on both the selected root and `extra`, then run pdfLaTeX twice.
Compile `tracked.tex` and `main.tex` sequentially in a shared directory.
The standalone root needs only its own BibTeX pass. When integrating with a
single bibliography, `\citepextra` and `\citetextra` default to `\citep` and
`\citet` without the `\newcites` declaration.

## Regenerate all three distributions from the original archives

This section is for reproducing the revision. The scripts read existing evidence and never run the forecasting or search pipeline. They require the exact two source ZIPs and local research artifacts. Neither dataset nor a conference template is stored here.

Use Python 3.12 with NumPy, SciPy and Matplotlib for the plots. The comparison renderer uses pdfplumber, pypdf and ReportLab. It can use another Python executable. The tested installation has TeX Live 2026 with latexmk and BibTeX, Ghostscript and Poppler. The Matplotlib LaTeX labels use the Helvetica fonts from TeX.

From the repository root set `ICML_ZIP` to the original `icml2027.zip` and `ICLR_ZIP` to `Dynamical_System_Partial_Observability___ICLR_2027.zip`. Set `PDF_PYTHON` if the comparison renderer has a separate environment.

```sh
set -eu
tools=manuscript/icml/tools
packet=output/phase-c-paper-20261223/packet
study=output/constructed-assessment-20261223
comparison=output/formal-ablations-20261223/evaluation
out=output/icml-revision
mkdir -p "$out/figures"
python "$packet/check.py" "$packet/../phase-c-paper-materials.zip"
python "$tools/check_tables.py" "$packet" "$study"
python "$tools/figures.py" "$packet" "$study/REPORT.html" "$out/figures"
python "$tools/training.py" "$comparison" "$out/figures"
"${PDF_PYTHON:-python}" "$tools/package.py" "$ICML_ZIP" "$ICLR_ZIP" "$out/figures" "$out"
pytest -q "$tools/test_manuscript.py"
```

`check_tables.py` recomputes aggregates from event records and assessment decisions, including the comparison with two panels omitted. `training.py` checks the highlighted interventions, integrates the two displayed T1 equations with the archived full-precision coefficients and compares the results with all their saved training forecasts. The printed coefficients are rounded.

`package.py` checks both ZIP digests. It copies the style support files unchanged and compiles the old manuscript with shell escape disabled in an isolated temporary directory. Two ICLR table headings span eight columns in a five-column table. It corrects only those two spans in that temporary copy, leaving the supplied ZIP untouched. The previous figure retains its paths and labels with lettering converted to outlines. `strike.py` checks page count and text anchors before applying editorial marks to that particular 38-page rendering.

## Check the distributed sources

The two clean renderings should have identical extracted text. Run this in the same shell after the builds above.

```sh
dest=$(mktemp -d)
unzip -q "$out/autoformalism-icml-2027-source.zip" -d "$dest/author"
unzip -q "$out/autoformalism-icml-2027-clean-source.zip" -d "$dest/clean"
for project in author clean
do
  (cd "$dest/$project" && latexmk -norc -pdf -interaction=nonstopmode -halt-on-error main.tex)
  pdftotext -layout "$dest/$project/main.pdf" "$dest/$project.txt"
done
cmp "$dest/author.txt" "$dest/clean.txt"
(cd "$dest/author" && latexmk -norc -pdf -interaction=nonstopmode -halt-on-error tracked.tex)
pdffonts "$dest/clean/main.pdf"
```

Inspect the algorithm boxes, equations, figures, tables, review links and marked earlier pages in the final PDFs. The author notes and research scripts are deliberately excluded from both distributed archives.
