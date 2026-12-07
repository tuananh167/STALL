# Frozen label-free direction

Run from the repository root with the dependencies in `environment.yml`:

```bash
python experiments/full_protocol_eval.py features --dataset videofeedback --vf-root PATH_TO_VF_CACHE
python experiments/full_protocol_eval.py features --dataset comgenvid
python experiments/full_protocol_eval.py features --dataset genvideo --gv-dir PATH_TO_GV_CACHE
python experiments/full_protocol_eval.py eval
```

The feature stage writes ignored `cache/embeddings/fullproto_*.{pkl,npy}` files;
the evaluation writes ignored `results/full_protocol/` files. The VF and GV
embedding caches are held on the separate `codex/videofeedback-embeddings` and
`genvideo-embeddings` branches. The ComGenVid embeddings come from Hugging Face.
The `agg_features.py` and `sliding_cut_eval.py` helpers provide the input
readers and window indexing.

The direction uses mean whitened spatial embeddings and STALL scores to form
pseudo-real and pseudo-fake groups in an unlabeled reference pool. It
cross-fits three rounds and then freezes the pool normalization and direction.
`dir LOBO` fits on the other two benchmarks; `dir X (in-pool)` is transductive.
The pool must contain enough generated videos; the observed gains may reflect
recording quality or compression differences rather than generation itself.
Seed 42 uses the ComGenVid metadata window; other seeds use freshly drawn
windows.
