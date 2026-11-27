
# Data preparation

The [GP-WAITER article](https://doi.org/10.1038/s41467-026-71035-5) identifies the [Zenodo benchmark record](https://zenodo.org/records/18779208) as the source of the genotype and phenotype matrices. The [Zenodo record](https://doi.org/10.5281/zenodo.18779208) records CC BY 4.0 for the benchmark archives. Cite the record and the associated paper. Download individual archives with the commands below, then extract each under its dataset directory. The downloader verifies the published archive checksum. The LoGEP repository distributes code only.

```bash
python scripts/download_data.py wheat406
python scripts/download_data.py soybean14460 --dry-run
```

Arrange each cohort under `data/<dataset>/`. Store a genotype array as `<dataset>_gen.npy` or as `<dataset>_gen.csv` and the traits as `<dataset>_phe.csv`. Rows index samples and columns index markers or traits. For ID-aligned CSV inputs, include a header and a unique `sample_id` in both tables. The reader matches phenotype samples to the genotype order. The upstream positional CSV form uses a headerless genotype matrix and a phenotype header. In this case verify file pairing and row order, then use `--positional`.

The loader retains observed numeric SNP codes as supplied. Missing genotype values are replaced by zero. Supply `--missing-genotype` only for an independently verified missing-value sentinel. Missing phenotypes are excluded from supervised loss and metrics. Trait-environment columns remain separate outputs. Keep annotation and marker order specific to each genotype matrix.
