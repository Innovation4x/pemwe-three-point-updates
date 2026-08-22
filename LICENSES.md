# Licensing and file scope

This release uses separate licences for author-created software and for
author-created secondary or derived data. A licence applies only to rights
that the licensors are legally able to grant. It does not override the
source-specific terms recorded in `THIRD_PARTY_NOTICES.md` and the provenance
ledgers.

## Author-created code

The author-created Python source code in this package is licensed under the
**PolyForm Noncommercial License 1.0.0**. The controlling notice and official
terms URL are in `LICENSE-CODE.txt`.

This code scope consists of files classified as `code` in
`FILE_MANIFEST.csv`, together with `verify_public_package.py`, which is
deliberately excluded from checksum-manifest coverage. It includes:

- the root build, manifest and package-audit scripts;
- `src/**/*.py`;
- `experiments/t23/**/*.py`; and
- author-created figure, table, Supplementary Information and integration
  generators, tests and verification scripts under `results/publication/`.

The code licence does not cover third-party dependencies, upstream code,
datasets, or material merely read, described or referenced by the software.

## Author-created secondary and derived data

To the extent that the licensors own copyright or sui generis database
rights, the author-created secondary and derived numerical data, computed
results, analysis registries, provenance metadata and package inventories are
licensed under the **Creative Commons Attribution-NonCommercial 4.0
International licence (CC BY-NC 4.0)**. The controlling notice and canonical
legal-code URL are in `LICENSE-DATA.txt`.

This data scope consists of:

- files classified in `FILE_MANIFEST.csv` as `secondary/derived data or
  manifest` or `raw-data link/provenance metadata`;
- `FILE_MANIFEST.csv` and `SHA256SUMS.txt`; and
- author-created package documentation and citation metadata at the package
  root, except for the licence terms themselves and third-party notices.

For a file containing values or metadata derived from an upstream source, the
CC BY-NC 4.0 grant covers only the licensors' original selection, arrangement,
annotations, transformations and computed results. It does **not** relicense
source measurements, published values, repository metadata or any other
rights held by upstream providers. Users must comply with both this notice and
the applicable upstream terms identified in `THIRD_PARTY_NOTICES.md`,
`data/raw/RAW_DATA_LINKS.csv`, `data/raw/RAW_DATA_PROVENANCE.csv` and
Supplementary Table S1A.

## Material not licensed by these repository licences

The following material is outside both grants above unless a file carries a
separate express notice:

- manuscript and Supplementary Information prose, bibliography and typeset
  table sources (`results/publication/**/*.tex`);
- the article PDF and rendered publication figures or tables (`*.pdf`,
  `*.png`, `*.svg`);
- figure and Supplementary Information caption documents;
- all third-party raw, curated, published or digitized source material,
  whether linked, described or represented in a mixed-rights derived file;
- third-party software packages and system dependencies; and
- patent, trademark, privacy, publicity and other rights not granted by the
  applicable licence.

Reuse of manuscript and publication artefacts is governed by applicable
copyright and, after publication, by the article and publisher licence.

## Mixed collections and precedence

Some companion collections contain both code and data. Each file retains the
licence assigned by its type: PolyForm Noncommercial 1.0.0 for author-created
Python code and CC BY-NC 4.0 for the authors' rights in covered data and
metadata. In every case, third-party rights and source-specific conditions
take precedence for the upstream component. No repository licence expands an
upstream permission or converts a restricted source into CC BY-NC material.

## Commercial use

The public licences do not grant commercial-use rights. Requests for a
separate commercial licence covering rights held by the authors may be sent
to Yong-Woon Kim at `ywkim@jejunu.ac.kr`; see `COMMERCIAL_USE.md`. Permission
is effective only through a separate written agreement issued by the
applicable rights holder or rights holders. Separate third-party permissions
may also be required.

## Attribution

For covered data and documentation, identify the work and authors using
`CITATION.cff`, link to CC BY-NC 4.0, indicate whether changes were made, and
retain this file and `THIRD_PARTY_NOTICES.md`. For covered software, retain
the PolyForm terms URL and every plain-text `Required Notice:` line supplied
in `LICENSE-CODE.txt`.
