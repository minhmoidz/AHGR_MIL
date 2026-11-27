# Anonymous SOICT LaTeX source

Build the submission from this directory with:

```bash
tectonic --keep-intermediates paper.tex
```

Alternatively, use the standard LaTeX/BibTeX sequence supported by the Springer LNCS template.

The entry point is `paper.tex`. It loads:

- `abstract_revised.tex`
- `body_final.tex`
- `theory_final.tex`
- `references.bib`
- `splncs04.bst` (locally adjusted to number references by first citation)
- the required files under `figures/` and `tables/`

Keep `llncs.cls` and the directory structure unchanged. The source is anonymized for review.
