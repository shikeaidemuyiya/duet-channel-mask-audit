# Audit artifact: *Neither Dual nor Clustering*

This package contains the instrument, the frozen measurements and the derived tables behind
the manuscript **"Neither Dual nor Clustering: The Channel Mask in Multivariate Forecasting
Is a 1-NN-Dominated Graph with a Density Knob"**.

Nothing here is a curated highlight reel. Every number in the paper can be traced from a
table to the script that produced it and to the frozen file it was read from, and the
`table_index.md` mapping is machine-generated from the manuscript source, not maintained by
hand.

## What is in the package

| Path | Contents |
|---|---|
| `code/coblock/vendor/` | The nine DUET source files the audit ran against, byte-identical to the audited copy, plus `PROVENANCE.md` (upstream commit, date, and the two-line read hook that was added) |
| `code/experiments/` | 62 probe, analysis and figure scripts |
| `results/raw/` | Frozen measurement files (`*.json`) as written by the scripts, plus the three probe reports that are themselves results (`shape_trace.md`, `fig2_identity.md`, `bib_verification.md`) |
| `results/tables/` | The 62 read-out tables quoted in the manuscript and the supplement, in Markdown |
| `figures/` | The five manuscript figures, as rendered PNGs plus the vector PDFs used in the build |
| `table_index.md` | Table number → script → frozen result file, for all 35 tables in the paper |
| `config_ledger.md` | The hyper-parameter ledger: what was actually run, per arm |
| `VERSIONS.md` | Python/torch versions, upstream commit, per-file SHA-256, dataset versions |
| `DATA.md` | Where each dataset comes from and what was done to it |
| `SHA256SUMS.txt` | SHA-256 of each of the 178 files listed, LF byte-exact (this file excluded) |

## Environment

Python 3.14.10, PyTorch 2.15.0+cpu (CPU-only build), float32, no mixed precision, no gradient
accumulation. All five datasets and all arms were trained and evaluated on CPU. `VERSIONS.md`
records the upstream commit and a SHA-256 hash for each vendored file.

**Absolute values are not comparable across torch builds.** With the same code and the same
seeds, moving to a different torch build moved DUET's ETTh1 MSE from 0.37150 to 0.37201 and
ETTh2 from 0.33042 to 0.32650. Only paired differences computed *within* one batch are used
in the paper; this is stated in Section 4.5 of the manuscript and it is the reason the audit
never quotes a cross-batch absolute number.

## Reproducing a specific number

1. Open `table_index.md` and find the table number used in the manuscript.
2. It names the script in `code/experiments/` and the frozen file in `results/raw/` or
   `results/tables/`.
3. The frozen file contains the value that was read; the manuscript quotes it verbatim.
4. To recompute rather than re-read, run the script from `code/` with the datasets placed in
   `../data/` as listed in `DATA.md`. Training runs are single-threaded CPU jobs; the largest
   arm (Electricity, 321 channels) took hours and is included as a single-seed probe only.

## Verify the copy you hold

```sh
sha256sum -c SHA256SUMS.txt
```

The nine vendored files are the only ones with a recorded upstream ancestor, and their hashes
also appear in `VERSIONS.md`; a reader can therefore check that the copy they hold is the copy
the audit ran against, and that it differs from upstream only by the hook described in
`code/coblock/vendor/PROVENANCE.md`.

## What is not here

- **Datasets.** All public and unmodified apart from the standard train/validation/test
  splits; see `DATA.md`. They are not redistributed here.
- **Training logs.** About 350 stdout logs (3.6 MB) were kept locally but are not shipped;
  every number they contain that the paper uses is already in the frozen tables, including the
  per-seed values behind each mean.
- **The manuscript source.** Kept out of this package so the artifact can be versioned
  independently of the submission.

## Licence

Our own code, tables and figures: MIT (see `LICENSE`). The nine files in
`code/coblock/vendor/` are a copy of the public DUET implementation and remain under their
original licence; they are included only so that the audited copy is checkable.

## Citation

If you use the instrument, please cite the manuscript and this package, archived at Zenodo
under DOI **10.5281/zenodo.24920973** and mirrored at
`github.com/shikeaidemuyiya/duet-channel-mask-audit`. That DOI is the concept DOI: it always
resolves to the latest version, so it stays valid if the artifact is revised.
