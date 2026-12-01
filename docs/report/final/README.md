# Final report (source)

`report.md` is the source of the final report. It merges Cyril's Nov 29 draft with the results that arrived on Nov 29-30 and the sections for the remaining members. Edit this file, then rebuild.

```bash
python docs/report/final/make_figures.py          # Figs. 12 and 13, from the numbers in Tables II and V
cd docs/report/final
pandoc report.md -f markdown-implicit_figures -o Final_Report.docx --reference-doc=reference.docx --resource-path=.
```

`reference.docx` supplies the Word styles (centered title block, justified body, bordered tables, code font). It is produced by `style_reference.py` from any Word file; rebuild it only to change the look. Open items are marked `[TODO: ...]` in the text.
