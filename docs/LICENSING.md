# Licensing and corresponding source

- Server, engine, build scripts, server documentation, and examples: AGPL-3.0-only. See the complete `LICENSE` at the repository root.
- `client/` and `clients/php/` contain the independent MIT-licensed HTTP clients. Each directory carries its own licence. The clients use the public HTTP API and have no machine-learning dependencies.
- Ultralytics is a separate upstream dependency used under its AGPL terms. The engine uses `ultralytics==8.3.235` (PyPI, 4 December 2025), tagged at upstream commit `4b884f4a44685f6ea45f4676c1bca50a2d72d443`. The downloaded source archive verified to SHA-256 `33cb607226a4876fe821386aa71c020d865bd2480ddd42847792cf09abd3f456` and the universal wheel verified to `217660541d38b91ded0e9450a84edff1d457386bb357119fec5680db9bf53c03`. The YOLOv8 YAML was identical in the source and wheel and contains definitions for all five detection scales.
- Upstream source: https://github.com/ultralytics/ultralytics/tree/4b884f4a44685f6ea45f4676c1bca50a2d72d443
- Source package: https://pypi.org/project/ultralytics/8.3.235/
- Upstream licensing: https://www.ultralytics.com/license
- AGPL text and section 13: https://www.gnu.org/licenses/agpl-3.0.html
- [Python dependency licence register](THIRD_PARTY_NOTICES.md)

## Operating requirements

Every externally operated version must point `ENGINE_SOURCE_URL` to the exact freely accessible corresponding source for the version being served, including the required build, installation, execution scripts and applicable upstream covered source. Do not point to a mutable branch or to an unrelated source package. A placeholder is acceptable only in disposable synthetic tests. The `/source` endpoint and `Link: <...>; rel="source"` response header provide a source offer. Remote consumers should make the source offer prominent to relevant users. A URL alone is not proof that the offer complies with the AGPL: the operator must ensure all legally required source is available without charge.

Do not publish customer datasets, private labels, uploads, secrets, logs, or arbitrary model artifacts as part of the source tree. However, do not assume that all trained models are exempt from licensing requirements. The scope and treatment of model weights, required source, training configuration, model exports and downstream distribution require explicit review for the deployment concerned. Ultralytics asserts AGPL obligations for its models; scratch training does not establish an exemption. This prototype permits only native scratch training, keeps generated checkpoints within the service, and exposes prediction data and metadata, not weights. No pretrained assets or weight exports are supported. This restriction does not resolve all licensing questions. Do not deploy with private/customer data before the corresponding-source and model-weight policy is cleared.

Separating a program into containers or using HTTP does not automatically establish that a consuming application is a separate copyright work. This engine is designed to operate independently, through a documented general-purpose protocol, without a specific consuming system. Each operator and downstream consumer must assess the actual combination and applicable licence obligations.

## Dependency provenance and release gates

The direct dependencies are pinned as a candidate, not a complete resolved dependency lock. Before publishing a runnable image: verify upstream hashes, resolve and lock all transitive dependencies per target platform, produce an SBOM and third-party licence notices, scan vulnerabilities, record the exact base-image digest, and archive source/build instructions matching the image. Verify licensing of the exact components distributed and the GPU runtime. No claim of legal clearance or production readiness is made by the existence of this repository.
