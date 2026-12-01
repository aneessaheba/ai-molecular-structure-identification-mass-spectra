# Final report (source)

`report.md` is the source of the final report. It merges Cyril's Nov 29 draft with the results that arrived on Nov 29-30 and the sections for the remaining members. Edit this file, then rebuild.

```bash
python docs/report/final/make_figures.py          # Figs. 12 and 13, from the numbers in Tables II and V
cd docs/report/final
pandoc report.md -f markdown-implicit_figures -o Final_Report.docx --reference-doc=reference.docx --resource-path=.
```

`reference.docx` only supplies the Word styles. Open items are marked `[TODO: ...]` in the text.
