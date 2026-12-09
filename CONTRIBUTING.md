# Contributing

Thanks for your interest in Plato's Distillery. Bug reports, fixes,
results on other models and documentation improvements are all welcome.

## Before you start

- For anything bigger than a small fix, open an issue first to discuss it.
- Read [docs/how-it-works.md](docs/how-it-works.md) for how a run works and
  which code does what.

## Development setup

```bash
./setup.sh                                  # Linux/macOS; setup.ps1 on Windows
.venv/bin/python -m unittest discover tests # CPU only, no model download
```

The unit tests run in a few seconds and need no GPU or model weights. Please
run them before you open a pull request, and add a test for new behaviour
where you can.

## Pull requests

- Keep each pull request to one change, with a clear description of what it
  does and why.
- If a change affects results, include the facts file, the command line and
  the benchmark deltas (base vs edited) you measured.
- If you change `viz_server.py` or `index.html`, check the dashboard in a
  browser and mention what you looked at.
- Update the docs when you change flags, file formats or behaviour.

## Reporting bugs

Open an issue with the command you ran, the full error output, your OS, GPU
and the versions of `torch` and `transformers`.

## License

By contributing, you agree that your contributions are licensed under the
[Apache License 2.0](LICENSE).
