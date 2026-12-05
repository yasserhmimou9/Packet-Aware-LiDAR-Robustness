# Installation

Use Python3.12 and the pinned dependency specification in pyproject.toml/uv.lock.
Proposed distribution version1.0.0 changes packaging metadata only; the legacy
`lidar_debias` module name and its historical0.0.1 version constant remain unchanged.
`release_tools` is new packaging-only code. No externally pretrained weights are used.

```sh
uv sync --frozen --extra dev
uv run --frozen python -c "import lidar_debias, release_tools; print('imports OK')"
uv run --frozen python -m release_tools.smoke
uv run --frozen python -m release_tools.verify_results
```

The measured validation used uv0.11.7 and Python3.12.10 in a separate private workspace,
not the original project environment. Full installed package versions and wheel hashes
are in manifests/ENVIRONMENT.json and uv.lock. Core pins:NumPy2.3.3,pandas2.3.3,
SciPy1.16.2,scikit-learn1.7.2,PyTorch2.5.1+cu121,Matplotlib3.10.7,PyYAML6.0.3;
dev pytest8.4.2,Ruff0.15.10; build backend setuptools82.0.1 (the installed runtime version may differ and is recorded in the environment manifest). Optional geometry:Open3D0.20.0.
The isolated validation includes the geometry extra to exercise the existing test suite:
`uv sync --frozen --extra dev --extra geometry`. CPU execution does not remove the
CUDA-wheel download dependency. Windows validation is measured; Linux CI is prepared,
not executed remotely. No new public package, repository or release date is assigned.

Node20+ is needed only for external reference tests or full replay; the observed Node
version is recorded in the environment manifest. There are no reference npm dependencies.
Never put an environment, cache, raw dataset or decoder inside a distributable ZIP.
