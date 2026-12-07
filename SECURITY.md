# Security and operational boundaries

FraudShield accepts tokenized events, applies request-schema validation and stores coarse location. Backend and Next.js proxy enforce a 1 MiB mutation body limit, including chunked input. The session endpoint uses a smaller limit. FastAPI requires the administrator key for policy changes. Protected startup refuses shared or short keys and wildcard CORS configuration. The Next.js proxy allows only declared operations, validates mutation origins, and stores signed role claims in a short-lived HTTP-only cookie. API access is designed around a trusted server and private network.

ORM queries use bound values. The generated SQL velocity query constructs column names and numeric window sizes from a fixed internal allowlist. Benchmark datasets, model versions and visualization asset names are validated. Kafka dead letters record source coordinates and an input digest. Routine request logs record route templates and status codes.

## Dependency review

The December 7, 2026 audit reconciled 59 saved entries into 32 unique advisories across MLflow, cryptography, PyArrow and setuptools. Upstream ratings were 8 critical, 15 high, 7 medium and 2 low. The selected versions fall outside all reported affected ranges. [Advisory details, upstream severity and exposure prerequisites](docs/PYTHON_ADVISORIES.md)

| Audit surface | Versions or scope | Result |
|---|---|---|
| Python runtime and lock | MLflow 3.18.0, cryptography 50.0.2, PyArrow 23.0.1, setuptools 84.1.0 | Zero findings against pinned requirements and the installed Windows environment. |
| Optional CPU graph stack | PyTorch 2.13.0+cpu | The PyPI environment scanner does not recognize the vendor's `+cpu` suffix. The separate lookup of the corresponding upstream release 2.13.0 returned zero findings. |
| Frontend | Full npm lock and production-only npm lock | Zero findings in both scans. npm reported that ESLint 9 is unsupported. It is a development-only dependency and npm listed no advisory for the installed version. |

MLflow 3.18.0 declares cryptography below 51.0.0. The compatible 50.0.2 release covers the earlier certificate-verification, PKCS#7 and bundled OpenSSL reports and returned no findings in the fresh scan. Preserve the resolver constraint and repeat the unfiltered audit as advisories change. The migrated registry and artifact loader should be checked against a copy before upgrading a shared installation.

## Publication scope

The 190-file release candidate was scanned locally with checksum-verified Gitleaks, which reported zero credential findings. The review also checked absolute home paths, private-key headers, email patterns, credential URIs, images and report contents. The Compose connection strings use development-only credential defaults. The source export omits live environment files, downloaded data, row-level wallet evaluation examples, trained binaries, databases, MLflow history, logs and local handoff records. Dataset and code rights are documented separately. [Third-party terms](docs/REFERENCES.md)

Treat all joblib, model metadata and source datasets as trusted inputs. The release workflow verifies recorded artifact hashes before loading candidates. Keep MLflow, Redis, brokers and databases private, and replace Compose development credentials before shared use. The full Compose runtime and Redpanda container runtime still require verification in a suitable environment. The patched PyArrow version was checked in the Python environment. The earlier WSL Spark benchmark did not use that version. Hosted image builds and supply-chain checks passed. [Hosted CI run](https://github.com/Vatsal212005/FraudShield/actions/runs/47748407407)

Production use requires identity federation, credential rotation, rate limiting at the edge, TLS, network segmentation, secrets management, data retention policies, incident handling and data governance review. The portfolio demonstrates specific controls. It carries no regulatory certification or authorization guarantee.
