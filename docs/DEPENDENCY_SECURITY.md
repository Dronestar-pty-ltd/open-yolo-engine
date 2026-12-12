# Dependency vulnerability assessment

Assessment date 2026-12-12. The versioned PyPI JSON API was checked for unique package and version pairs in both Linux CPU locks. This query covers published Python advisories exposed by PyPI. It excludes Debian packages, embedded binaries and advisories absent from that feed. A second query to OSV did not complete because its TLS connection closed.

| Original audited dependency | Active PyPI entries | CPU lock replacement |
| --- | ---: | --- |
| Pillow 12.3.0 | 58 | 13.0.0 |
| python-multipart 0.0.29 | 6 | 0.0.31 |
| Starlette 0.50.0 | 10 | 1.10.0 through FastAPI 0.168.0 |
| PyTorch 2.7.1 | 11 | 2.13.0+cpu with torchvision 0.28.0+cpu |

The replacement CPU lock check returned zero active entries for 50 unique package/version identities. The PyTorch CPU wheels use the official CPU index and the advisory query uses the corresponding public release versions. Counts describe feed entries, which can include multiple identifiers for the same underlying issue.

See the [licence register](THIRD_PARTY_NOTICES.md) and SBOMs for [Linux ARM64](sbom-cpu-arm64.cdx.json) and [Linux x86-64](sbom-cpu-amd64.cdx.json). The ARM64 SBOM includes the installed Debian package inventory. The [CUDA x86-64 Python lock](sbom-cuda-amd64.cdx.json) contained 69 checked package/version identities with zero active entries in the PyPI feed. An image-level assessment including Debian and bundled native libraries remains a release gate.
