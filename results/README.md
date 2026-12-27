# Results

`results.tar.gz` holds the saved runs of all 14 configs (5,000 seeds each), the derived tables, every
reported number (`paper.csv`, `paper.tex`) and the figures. It is stored with Git LFS.
`results.tar.gz.sha256` is its checksum. The formats are in the [results format](../docs/results.md).

[Download, verify and extract it](../README.md#rebuild-the-numbers-and-figures-from-saved-data).

The runs were made in the private research repository, so the commit in each `manifest.json` is not in
this one. The code is the same: the `fingerprint` in each manifest matches the code here, and the analysis checks
it. The learners were renamed after the runs (`learners_renamed` in each manifest); no number changed.

The data of version 1 is at the tag [`v1.0.0`](https://github.com/har5h1l/social_aif/tree/v1.0.0/results).
