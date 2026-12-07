# Python advisory reconciliation

The saved scan reported 59 entries. Grouping by GitHub advisory ID yields 32 unique vulnerabilities across four packages. GitHub severity and affected ranges below are upstream values. Scores are included when provided. Two reports list an affected range without naming a first patched build. The selected MLflow version is outside both reported ranges. A published first fix can name a prerelease. The lock uses stable releases.

| Package and selected version | Advisory | Original entries | Severity | Affected versions | First listed fix | Exposure prerequisite |
|---|---|---:|---|---|---|---|
| cryptography 50.0.2 | [GHSA-537c-gmf6-5ccf](https://github.com/advisories/GHSA-537c-gmf6-5ccf) | 1 | High (7.5) | `>= 0.5.0, < 48.0.1` | 48.0.1 | Wheels embed affected OpenSSL for TLS or cryptographic processing. |
| cryptography 50.0.2 | [CVE-2026-69247](https://github.com/advisories/GHSA-g6cj-pr64-35w5) | 2 | High | `>= 44.0.0, < 50.0.0` | 50.0.0 | Requires repeated chosen PKCS#7 ciphertext decryption and observable timing or errors. |
| cryptography 50.0.2 | [CVE-2026-69249](https://github.com/advisories/GHSA-jwv3-5hgf-82ww) | 2 | High | `>= 42.0.0, < 49.0.0` | 49.0.0 | Certificate verifier processes attacker-controlled chains with duplicate intermediates. |
| cryptography 50.0.2 | [CVE-2026-69248](https://github.com/advisories/GHSA-m2h6-j472-rp4c) | 2 | Medium | `>= 45.0.0, < 49.0.0` | 49.0.0 | Constrained CA and wildcard SAN are evaluated by the affected certificate verifier. |
| mlflow 3.18.0 | [CVE-2026-8147](https://github.com/advisories/GHSA-2cm6-r77w-6g96) | 2 | High (8.1) | `>= 2.14.0rc0, < 3.13.0rc0` | 3.13.0rc0 | Authenticated tracking deployment exposes trace APIs without sufficient object authorization. |
| mlflow 3.18.0 | [CVE-2026-2614](https://github.com/advisories/GHSA-42h5-h8qh-vv9v) | 2 | High (7.5) | `< 3.10.0` | 3.10.0 | Reachable model-version creation API can disclose local tracking-server files. |
| mlflow 3.18.0 | [CVE-2026-33866](https://github.com/advisories/GHSA-46r5-x6jq-v8g6) | 2 | Medium (4.3) | `<= 3.10.1` | 3.11.0rc0 | Reachable AJAX artifact-download endpoint checks authorization incompletely. |
| mlflow 3.18.0 | [CVE-2026-10803](https://github.com/advisories/GHSA-5qmp-p3c4-72qj) | 2 | Low (3.6) | `< 3.10.1` | 3.10.1 | Predictable sampling permits a collision in a dataset provenance digest. |
| mlflow 3.18.0 | [CVE-2026-2393](https://github.com/advisories/GHSA-65h7-c7c4-mghx) | 2 | High (7.1) | `< 3.9.0` | 3.9.0 | Creation or testing of tracking webhooks can send server-originated requests. |
| mlflow 3.18.0 | [CVE-2026-2652](https://github.com/advisories/GHSA-75cm-x2w3-8mgf) | 2 | High (8.6) | `< 3.11.0` | 3.11.0 | Reachable FastAPI tracking routes permit access without the expected authentication. |
| mlflow 3.18.0 | [CVE-2026-64849](https://github.com/advisories/GHSA-7gwp-5pfp-969j) | 2 | Critical (9.3) | `>= 3.3.0, < 3.15.0` | 3.15.0 | Reachable default tracking server with enabled webhook delivery can read internal responses. |
| mlflow 3.18.0 | [CVE-2026-0545](https://github.com/advisories/GHSA-7qhf-v65m-g5f3) | 2 | Critical (9.1) | `<= 3.10.1` | Unspecified | Reachable job-management endpoints omit authentication and authorization. |
| mlflow 3.18.0 | [CVE-2026-2651](https://github.com/advisories/GHSA-8c7q-86fq-vvmh) | 2 | Critical (9) | `< 3.10.0` | 3.10.0 | Artifact-serving mode exposes multipart upload controls without sufficient authorization. |
| mlflow 3.18.0 | [CVE-2026-4137](https://github.com/advisories/GHSA-f2m9-wcf4-cwwx) | 2 | High (7) | `>= 1.26.0, < 3.11.0` | 3.11.0 | Local peer can interact with insecurely permissioned temporary storage used for shared NFS work. |
| mlflow 3.18.0 | [CVE-2026-33865](https://github.com/advisories/GHSA-fh64-r2vc-xvhr) | 2 | Medium (5.4) | `<= 3.10.1` | 3.11.1 | Opening attacker-controlled model metadata in the tracking UI exposes stored script injection. |
| mlflow 3.18.0 | [CVE-2025-15031](https://github.com/advisories/GHSA-fhff-qmm8-h2fp) | 2 | High (8.1) | `< 3.9.0rc0` | 3.9.0rc0 | Pyfunc extraction processes an untrusted tar archive and can write outside its destination. |
| mlflow 3.18.0 | [CVE-2026-4035](https://github.com/advisories/GHSA-g35p-px32-whv6) | 2 | Critical (9.1) | `< 3.11.0` | 3.11.0 | Gateway secret creation resolves environment-variable references on the server. |
| mlflow 3.18.0 | [CVE-2025-15381](https://github.com/advisories/GHSA-g6pg-52vf-843h) | 2 | High (8.1) | `<= 3.8.1` | Unspecified | Basic-auth tracking deployment allows cross-user trace or assessment access. |
| mlflow 3.18.0 | [CVE-2026-2635](https://github.com/advisories/GHSA-gq3w-7jj3-x7gr) | 2 | Critical (9.8) | `< 3.8.0rc0` | 3.8.0rc0 | Affected tracking authentication can accept default credentials. |
| mlflow 3.18.0 | [GHSA-gqvg-gmmx-x4hm](https://github.com/advisories/GHSA-gqvg-gmmx-x4hm) | 1 | High (8.8) | `>= 2.1.0, < 3.15.0` | 3.15.0 | Loading an untrusted statsmodels artifact can bypass the pickle safety setting. |
| mlflow 3.18.0 | [CVE-2026-116691](https://github.com/advisories/GHSA-j7qq-vr8c-xvw3) | 1 | Medium (6.5) | `>= 2.19.0, < 3.17.0` | 3.17.0 | CrewAI autologging can put provider credentials into traces reachable by trace readers. |
| mlflow 3.18.0 | [CVE-2026-2033](https://github.com/advisories/GHSA-q2r8-vmq7-fpx2) | 2 | High (8.1) | `< 3.8.0rc0` | 3.8.0rc0 | Reachable artifact handler can permit traversal and code execution. |
| mlflow 3.18.0 | [CVE-2025-15379](https://github.com/advisories/GHSA-r23q-823p-vmf7) | 2 | Critical (10) | `< 3.8.1` | 3.8.1 | Model serving container initialization processes untrusted model arguments. |
| mlflow 3.18.0 | [CVE-2026-3198](https://github.com/advisories/GHSA-r5m9-wm49-959f) | 2 | Medium (6.5) | `< 3.11.0rc0` | 3.11.0rc0 | A user authenticated to Basic Auth can enumerate gateway data across permission boundaries. |
| mlflow 3.18.0 | [CVE-2026-0596](https://github.com/advisories/GHSA-rvhj-8chj-8v3c) | 2 | Critical (9.6) | `< 3.9.0` | 3.9.0 | The optional MLServer serving mode processes an untrusted model URI. |
| mlflow 3.18.0 | [CVE-2025-15036](https://github.com/advisories/GHSA-vhcx-3pq2-4fvc) | 2 | Critical (9.6) | `< 3.9.0rc0` | 3.9.0rc0 | Databricks Connect pyfunc code extracts an untrusted archive. |
| mlflow 3.18.0 | [CVE-2026-2734](https://github.com/advisories/GHSA-w5xq-c4pf-ghq7) | 2 | Medium (6.5) | `< 3.10.0` | 3.10.0 | Authenticated registry user can enumerate model versions across permission boundaries. |
| mlflow 3.18.0 | [CVE-2026-53995](https://github.com/advisories/GHSA-wqmh-qccw-pqwf) | 1 | High (8.2) | `< 3.18.0` | 3.18.0 | FileStore tracing accepts path-bearing input from an untrusted caller. |
| mlflow 3.18.0 | [CVE-2025-14287](https://github.com/advisories/GHSA-xch3-2f9x-wh9f) | 2 | High (7.5) | `< 3.8.0rc0` | 3.8.0rc0 | SageMaker deployment path receives untrusted arguments. |
| pyarrow 23.0.1 | [CVE-2026-25087](https://github.com/advisories/GHSA-rgxp-2hwp-jwgg) | 2 | High (7) | `>= 15.0.0, < 23.0.1` | 23.0.1 | Arrow C++ reads IPC input under the affected pre-buffering conditions. |
| setuptools 84.1.0 | [CVE-2026-59890](https://github.com/advisories/GHSA-h35f-9h28-mq5c) | 2 | Medium (6.1) | `< 83.0.0` | 83.0.0 | Source distribution built from specially normalized names on macOS can contain excluded files. |
| setuptools 84.1.0 | [GHSA-xmj3-9gf7-h52w](https://github.com/advisories/GHSA-xmj3-9gf7-h52w) | 1 | Low | `>= 38.2.2, < 84.1.0` | 84.1.0 | Windows legacy wheel install consumes untrusted namespace package metadata. |

See [Security](../SECURITY.md) for the release decision and fresh audit scope.
