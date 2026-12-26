# Synthetic corpus

This corpus is generated and never committed. `make smoke` (or the command below) writes a
tiny corpus here with the same on-disk layout as AudioSet: `train/` and `eval/` splits,
each with `images/`, `audio/`, a `segments.csv`, and a copy of the same `ontology.json`.

```bash
python -m alphawise.data.synthetic --out data/synthetic --classes 16 --per-class 6 --seed 42
```

Generation is deterministic under its seed (the same seed writes byte-identical files),
and the train and eval clip ids are disjoint. Each class carries a signal that a model can
learn, but the smoke run trains for one epoch on a few clips, so its numbers are
meaningless as results. The corpus is regenerated on every smoke run, so `train/` and
`eval/` can be deleted freely. See [../README.md](../README.md) for the layout of a real
AudioSet copy, which this corpus mirrors.
