# Security policy

## Reporting a vulnerability

Please report security problems privately through GitHub:
[Report a vulnerability](https://github.com/nesnet-llc/platos-distillery/security/advisories/new).
Do not open a public issue for them.

Include what you found, how to reproduce it, and what an attacker could do
with it. You should get a first reply within a week.

## Scope

Plato's Distillery is research code meant to run on your own machine. Things
worth reporting include:

- The dashboard server (`viz_server.py`) letting a request read or write
  files outside the repository, or run commands it should not.
- Unsafe loading of untrusted files (model folders, facts files, run folders).

The dashboard binds to `127.0.0.1` by default and has no authentication.
Exposing it on a public network is not supported.

## Supported versions

Only the latest commit on `main` is supported.
