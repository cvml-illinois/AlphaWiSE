# Results

Nothing in this directory is committed. Artifact runs write their outputs here. The
repository distributes the pipeline, not numbers. Regenerate any table or figure and
compare its values with the published paper.

Each artifact writes under its own subdirectory, for example:

```
results/main_comparison/    curves CSV plus the rendered table (csv, md, tex)
results/retention_curves/   retention curves (pdf, png)
results/smoke/              everything the synthetic end-to-end run produces
```

The commands that populate these are declared per artifact in
[`experiments/paper/artifacts/`](../experiments/paper/artifacts) and driven by:

```bash
python experiments/paper/reproduce.py --list-artifacts
python experiments/paper/reproduce.py --artifact main_comparison --verify
```

`--verify` checks that every step produced the files it declares. The default output
root is `./results`. Override it with `ALPHAWISE_RESULTS`.
