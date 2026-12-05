# Third-party dependencies and reference provenance

Reference repository:https://github.com/Soufnex/WorkLiDAR201 at
4a098f4474320f103f14cdc08a13ac69ea20862f. Root LICENSE is Apache License2.0
(verified pinned GitHub blob261eeb9e9f8b2b4b0d119366dda99c6fd7d35c64).
The README points instead to an embedded LICENSE_NOTICE.txt. The historically used
`WorkLiDAR-201 Collection.zip` contains a notice stating no distribution licence selected.
We record this scope discrepancy and do not redistribute that archive or its decoder.
Only first-party integration bridges and a local pinned-source installer are included.

Pinned decoder SHA256:3353a096c1f63963be9842b61c4287fd247b0b98e2f369644a45be2da979ac2f.
Archive SHA256:0996136bffc56703d5f881441d7039e38357ab8775cbb518190838a497a8c20c.
Original reference package has no runtime npm dependencies. Internal approved synthetic
reference validation does not grant public redistribution. Read upstream terms for the
specific material before any future external use; general research author permission stays confirmed.

Python runtime dependencies are installed from the pinned uv.lock, not vendored. The
installed dependency metadata/licence notices are inventoried in manifests/DEPENDENCY_LICENCES.json.
NumPy,pandas,SciPy,scikit-learn,PyTorch,Matplotlib,PyYAML,pytest,Ruff,setuptools and their
transitive packages retain their own terms; no blanket licence is applied to them. The
CUDA-enabled Torch distribution can include additional vendor notices, retained in the
installed environment. A metadata inventory is not a full legal clearance of every wheel.
