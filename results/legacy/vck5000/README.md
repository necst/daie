# Deprecated VCK5000 application results

The old application CSVs, derived tables/figures, notebook and analysis scripts
have been superseded by the fixed-seed sparse/dense matrix from 2026-10-06.
They are preserved byte-for-byte. `archive_manifest.json` lists the original
paths, archive paths and SHA256 checksums for every moved file.

Historical inputs were not consistently distinguished as sparse or dense.
In particular, reseeding the old image generator before each image could
produce identical images, yielding a sparse joint histogram and much lower
1+1 latency. Historical figures therefore should not be presented as the
current balanced sparse/dense comparison.

Archived scripts and notebook are for historical use only. Their associated
CSV directories are retained alongside them. The old trade-off script also
references an external Downloads directory; that external data was not moved.

Current data: [../../vck5000_sparse_dense/README.md](../../vck5000_sparse_dense/README.md).
