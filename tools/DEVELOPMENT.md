# Client update checklist

For breaking changes:

* [ ] Create a new branch from the branch of upcoming release.
  * E.g. `git checkout v0.7.0 && git pull && git checkout -b v0.7.0-my-changes`

For fixes:

* [ ] Create a new branch from `dev`

---

* [ ] Create python virtual environment and install dependencies
  * Install uv https://docs.astral.sh/uv/getting-started/installation/
  * `uv sync --python 3.11.4` - install python 3.11.4 (required by the code generation scripts), create `.venv` and install all dependencies
  * `source .venv/bin/activate` - enter venv
* [ ] After changing dependencies or the version in `pyproject.toml`, run `uv lock` and commit `uv.lock`
* [ ] Generate REST code: `bash -x tools/generate_rest_client.sh` - will automatically fetch openapi from `qdrant:dev`.
* [ ] Generate gRPC code: `bash -x tools/generate_grpc_client.sh` - will automatically fetch proto from `qdrant:dev`.
* [ ] Populate inspection cache: `bash -x tools/populate_inspection_cache.sh`

---

* [ ] Check that tests are passing: see `tests/integration-tests.sh`
* [ ] Write new tests, if required
* [ ] Create PR into parent branch
