# Dataset and external decoder setup

Original data:https://zenodo.org/records/24318284; DOI10.5281/zenodo.24318284.
That DOI is not a software/results DOI for this project. Dataset download is manual
and separate; no recordings are automatically fetched. Historical metadata declared
CC-BY-4.0, but current Zenodo/API checks were inaccessible during Phase011. Treat this
as a documented verification limit and inspect the actual access/consent terms for any
future use. Internal research and publication-of-findings author permission is already
confirmed; do not reopen general author authorization.

Reference:https://github.com/Soufnex/WorkLiDAR201, revision
4a098f4474320f103f14cdc08a13ac69ea20862f. This revision contains the archive
`WorkLiDAR-201 Collection.zip`; decoder is inside its `src/decoder.js`, not a root src tree.
Obtain that archive separately if permitted and verify SHA256
0996136bffc56703d5f881441d7039e38357ab8775cbb518190838a497a8c20c.
Extract the decoder in a private directory. It must have SHA256
3353a096c1f63963be9842b61c4287fd247b0b98e2f369644a45be2da979ac2f.
Do not execute the acquisition CLI, install arbitrary npm packages or copy the reference
archive into this candidate. The root Apache2.0/embedded unselected-licence discrepancy
is recorded in THIRD_PARTY_NOTICES.md; no blanket redistribution decision is inferred.

On a separate private copy of the software candidate (never the distributable tree):

```sh
python scripts/install_reference.py --decoder PATH_TO_LOCALLY_OBTAINED_DECODER --workspace PRIVATE_WORKSPACE
```

The installer validates the exact source bytes, refuses a different existing file and
installs only the decoder under the historical private output path. Node bridges load
only that source, retain DIFOP and disable acquisition/network modules. Existing
reference tests then operate on synthetic PCAP packets, not recordings. Without the
decoder, affected tests are explicitly skipped, not claimed as passed.

Level3 needs the separately approved original take-to-role manifest and historical
input/gate bundle. `results/manifests/PARTITION_MANIFEST.json` is only aggregate role
counts and a SHA commitment; it cannot replace exact assignments. Input layout is
`data/raw/WorkLiDAR-201/<original-take>/raw.pcap`, calibration.json,session.json and
original annotation/PCD resources as required by historical audits. No raw metadata,
recording identities or credentials are provided. Purged observations remain sealed.
