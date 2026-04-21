# MEDIC Health Insights Agent

`medic-health-insights-agent` is the repository name for the MEDIC prototype:
Multi-agent EHR Discharge Intelligence Compiler.

The repo is scaffolded to follow the PRD phase-by-phase, starting with strict
schemas, tests, and a package layout that supports LangGraph orchestration,
clinical NLP pipelines, evaluation, and a Streamlit UI.

## Repo Name

- Repository slug: `medic-health-insights-agent`
- Product name: `MEDIC`
- Expansion: `Multi-agent EHR Discharge Intelligence Compiler`

## Phase 0 Status

- Project structure created
- Core Pydantic schemas implemented
- Schema validation tests added
- Dependency and tooling config added

## Quickstart

1. Create a Python 3.11+ virtual environment.
2. Install the package with development dependencies:

```bash
pip install -e ".[dev]"
```

3. Run the Phase 0 test suite:

```bash
pytest tests/unit/test_schemas.py
```

4. Run static typing:

```bash
mypy medic/
```

## Notes

- The PRD specifies `uv` as the preferred package manager. This environment
  does not currently have `uv` installed, so the scaffold uses standard
  packaging metadata and remains compatible with `pip` until `uv` is added.
- `# TODO(human-decision):` items should be used when future phases hit product
  choices the PRD explicitly reserves for human review.

