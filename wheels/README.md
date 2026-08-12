# wheels/

The `tensorflow-2.16.1-cp311*.whl` wheel is **not** committed to this repository
(it is ~560 MB and machine-specific). The Dockerfile installs `tensorflow-cpu==2.16.1`
from PyPI by default and only falls back to a wheel placed here when PyPI is
unreachable — e.g. on the original dev machine, where the Docker VM network to
PyPI is flaky.

If you need the fallback: download
`tensorflow-2.16.1-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl`
into this folder before running `docker compose up --build`. Otherwise leave the
folder empty; the `.gitkeep` just keeps `COPY wheels/ ./wheels/` valid in the build.
