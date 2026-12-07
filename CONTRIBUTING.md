# Contributing

Thanks for looking. The useful change is one that keeps a number honest or removes a way the
fleet gets stuck. [docs/limitations.md](docs/limitations.md) is the list of things this project
already knows it is not.

## Setup

Linux or macOS, `git`, `make`, Node.js ≥ 22.12. Python comes from [uv](https://docs.astral.sh/uv/).

```bash
make install          # uv sync, including the dev group
make test             # pytest (except tests marked slow) and the dashboard tests
make lint             # ruff check and format
```

Dashboard only, from `web/`: `npm ci`, then `npm test` or `npm run dev`. The dev server proxies
to an `openfleet fleet` (or `npm run mock`) on port 8000.

ROS 2 is optional and experimental. See [docs/ros2.md](docs/ros2.md).

## What the tests expect

* Python is 3.12 or 3.13. Ruff's line length is 110. Formatting is `ruff format`.
* A full simulated shift that talks VDA 5050 must stay valid against the vendored v3 schemas.
* The tables in `docs/benchmarks.md` are generated. Do not type a number into the blocks marked
  `fullsim`, `traffic` or `stress`. Change the script, rerun it, and commit the JSON in
  `results/` with that file. Small local runs are not a substitute for the seeded table.
* The checked-in files in `models/` are the ones the demo and the benchmarks run. Retraining
  uses the `train` group (`uv run --group train`). Replacing a model means replacing its eval
  JSON as well, and saying so where the number is quoted if it moved.

## Licences

Runtime dependencies stay permissive. YOLO/Ultralytics (AGPL-3.0) was
left out on purpose. If you add a dependency, check its licence. Third-party material that is
copied into this repository is recorded in [NOTICE](NOTICE).

The CI rejects a commit message that credits Claude or Cursor as a co-author.

## Reports

Bugs go through GitHub issues. A vulnerability goes through [SECURITY.md](SECURITY.md), not a
public issue.
