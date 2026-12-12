# Contributing

Open development changes against `dev`. Include the behavior you changed, how you verified it, and which runtime and architectures you tested. Keep the published source and examples independent of any consuming application.

Run the contract suite in an isolated Python 3.12 environment and the native smoke in a disposable Linux Docker environment. The [validation guide](docs/VALIDATION.md) lists the commands. Changes to the HTTP contract should include updated documentation and the generated OpenAPI file. Use synthetic inputs only in checked-in tests. Keep credentials, uploads, logs, databases and generated checkpoints out of commits.

The engine is AGPL-3.0-only. Both standalone HTTP clients are MIT-licensed.
