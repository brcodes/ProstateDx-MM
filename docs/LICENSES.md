# Third-party licenses and what they mean for this project

| Asset | Source | License | Verified | Consequence |
|---|---|---|---|---|
| PI-CAI images | Zenodo 6624726 | CC BY-NC 4.0 | Plan §1 (16 Dec 2026); re-confirmed in `data_manifests/zenodo/6624726.license.json` by `make data-fetch` | Weights trained on it are published under CC BY-NC 4.0; no commercial use |
| PI-CAI labels + marksheet | `DIAGNijmegen/picai_labels` @ `ce4a4723` | CC BY-NC 4.0 | LICENSE file at pinned commit (17 Dec 2026) | Same as above |
| picai_baseline (official splits) | GitHub @ `2f31d8e7` | Apache-2.0 | LICENSE file at pinned commit (17 Dec 2026) | Split IDs copied to `data_manifests/splits/` with attribution |
| picai_prep, picai_eval | GitHub | Apache-2.0 | Plan §1; re-check when added (P2/P4) | Library use |
| Prostate158 images | Zenodo 6481141 + 6592345 | **To confirm**: the Zenodo record page shows no license text (checked 17 Dec 2026); data article is CC BY 4.0; code repo `kbressem/prostate158` is MIT | `make data-fetch` records the API license field | External evaluation only; no redistribution of data |
| ProstateX DICOM | TCIA / IDC | **To verify on TCIA** (P2) | — | Conformance tests and demo only |
| Bosma22b gland masks | in `picai_labels` | CC BY-NC 4.0 | as labels | Training target for the gland head |

## Our outputs

- **Code** in this repository: Apache-2.0 (`LICENSE`).
- **Model weights** (Hugging Face, P6): CC BY-NC 4.0, inherited from PI-CAI. The model card will say so.
- **Docs/figures**: Apache-2.0 unless they reproduce dataset content, in which case CC BY-NC 4.0 with attribution.

Python dependency licenses are listed from `uv.lock` in P6 (SBOM via `syft`).
