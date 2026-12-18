# Contributing to BioLLM

We welcome bug reports, documentation improvements, and pull requests.

## Development process

Use GitHub issues and pull requests in this repository for public discussion and
review. Maintainers review proposed changes before merging them. Proposals for
new task protocols, dataset adapters, or evaluation metrics should describe the use
case and expected behavior.

## Set up a development environment

Use Python 3.10 or later (the minimum in `pyproject.toml`; CI tests 3.10 and 3.12):

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[api,qa,train]' ruff==0.17.7
```

If you only need dataset construction or saved-response evaluation, install
with `python -m pip install -e .`. The end-to-end test that serves a model
through an OpenAI-compatible endpoint needs the `api` extra, and the training
test needs the `train` extra; each skips when its dependencies are absent.

Run the tests and the linter from the repository root:

```sh
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -v
ruff check . && ruff format --check .
```

Tests are grouped by module (`tests/test_<module>.py`); shared records, cases and scripted
models live in `tests/helpers.py` and `tests/fixtures.py`, and `tests/fake_model.py` is the
scripted command-line model the end-to-end tests run.

CI lints the code with ruff and runs the whole suite on every push and pull request
on Python 3.10 and 3.12, in two profiles: one with every extra except training (`.[api,qa]`) and one that
adds the training extra (`.[api,qa,train]`). A separate job builds the wheel,
installs it outside the source tree and checks the command line and bundled
resources. Install `.[api,qa,train]` to run every test locally. The tests need
no network access or API keys.

`tests/test_spec.py` checks the task specification: the taxonomy labels must
equal the published GISTBench category list, `scripts/group_domains.py` must
reproduce the bundled domains, the configurations must follow the grid rule
with contiguous interface IDs, and every configuration must fill without
leftover placeholders. Prompts, block names, output keys and evidence rendering
live in `biollm/resources/tasks.json` (see "Task resources" in `docs/evaluation.md`);
keep these tests passing when you change them.

## Pull requests

1. Fork the repository and create a branch from its default branch.
2. Keep changes focused and explain the problem and proposed solution.
3. Add or update tests for changes in behavior.
4. Update documentation and examples when changing public interfaces.
5. Run the relevant tests and include the results in your pull request.
6. Complete the Contributor License Agreement if you have not already done so.

Format code with `ruff format` and keep `ruff check .` clean (settings in
`pyproject.toml`); follow the surrounding code style.
Keep optional training dependencies out of imports needed for dataset
construction. Examples and tests should use synthetic data and saved model
responses where possible, so contributors can run them without API keys.

Include only code, documentation, and appropriate synthetic fixtures. Keep
credentials, private user histories, model checkpoints, generated runs, and
internal documents out of contributions. Changes to evidence visibility, source
group splitting, output validation, or reference construction should include
tests for those boundaries.

## Contributor License Agreement

To accept your pull request, we need you to submit a Contributor License
Agreement (CLA). You only need to do this once to contribute to Meta's open source
projects.

Complete your CLA at <https://code.facebook.com/cla>.

## Reporting issues

Use GitHub issues for public bugs and feature requests. For bugs, include the
command or minimal example, expected and actual behavior, Python and package
versions, and steps to reproduce the problem. Remove credentials and private
data from logs before sharing them.

For security vulnerabilities, use Meta's safe disclosure process at
<https://bugbounty.meta.com/> instead of filing a public issue.

## Code of conduct

All participants are expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## License

By contributing to this project, you agree that your contributions will be
licensed under the [LICENSE](LICENSE) file in the repository root. Preserve the
third-party notices described in [NOTICE.md](NOTICE.md).
