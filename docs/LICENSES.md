# Third-party licenses and what they mean for this project

| Asset | Source | License | Verified | Consequence |
|---|---|---|---|---|
| PI-CAI images | Zenodo 6624726 | CC BY-NC 4.0 | Plan §1 (16 Dec 2026); re-confirmed in `data_manifests/zenodo/6624726.license.json` by `make data-fetch` | Weights trained on it are published under CC BY-NC 4.0; no commercial use |
| PI-CAI labels + marksheet | `DIAGNijmegen/picai_labels` @ `ce4a4723` | CC BY-NC 4.0 | LICENSE file at pinned commit (17 Dec 2026) | Same as above |
| picai_baseline (official splits) | GitHub @ `2f31d8e7` | Apache-2.0 | LICENSE file at pinned commit (17 Dec 2026) | Split IDs copied to `data_manifests/splits/` with attribution |
| picai_prep 2.1.13 | PyPI `picai-prep` | Apache-2.0 | Package metadata of the installed version (17 Dec 2026, WS2) | Library use (DICOM reading, resampling, centre crop) |
| picai_eval 1.4.13 | PyPI `picai-eval` | Apache-2.0 | Package metadata of the installed version (17 Dec 2026, WS4 eval) | Library use (lesion matching, AP, permutation test) |
| report-guided-annotation 0.3.4 | PyPI | MIT | Package metadata of the installed version (17 Dec 2026) | Library use (softmax → detection map, as in picai_baseline) |
| mlxtend 0.25.0 | PyPI (dependency of picai_eval) | BSD-3-Clause | Package metadata (17 Dec 2026) | Indirect: permutation test |
| pydicom 3.x | PyPI | MIT | PyPI metadata (WS2) | Library use (DICOM headers, synthetic fixtures) |
| Prostate158 images + masks | Zenodo 6481141 + 6592345 | **No data license stated.** The Zenodo record page shows none (checked 17 Dec 2026); the data article (PMC9679750) is CC BY 4.0 as an *article* and states that sharing of the data is prohibited. Code repo `kbressem/prostate158` is MIT. | `make data-fetch` records the Zenodo API license field in `data_manifests/zenodo/<record>.license.json`; re-check then | Evaluation use only. Never redistribute images, masks or derived per-case outputs; publish only aggregate metrics with citation of the data article and Adams et al. 2022 (Comput Biol Med 148:105817). |
| ProstateX DICOM (MR series) | TCIA via IDC (DOI 10.7937/K9TCIA.2017.MURS5CL) | CC BY 3.0 | IDC v26 index `license_short_name` for every MR series we fetch (17 Dec 2026); recorded per series in `data_manifests/external/prostatex.json` | Conformance tests and demo only; cite the TCIA collection and Litjens et al. 2014 when showing images |
| idc-index 0.14.0, idc-index-data 26.0.0, s5cmd (PyPI wrapper) 0.3.3 | PyPI | MIT | license files of the installed packages (17 Dec 2026) | Dev tooling for the ProstateX fetch |
| Bosma22b gland masks | in `picai_labels` | CC BY-NC 4.0 | as labels | Training target for the gland head |

## Our outputs

- **Code** in this repository: Apache-2.0 (`LICENSE`).
- **Model weights** (Hugging Face, WS6): CC BY-NC 4.0, inherited from PI-CAI. The model card will say so.
- **Docs/figures**: Apache-2.0 unless they reproduce dataset content, in which case CC BY-NC 4.0 with attribution.

Python dependency licenses are listed from `uv.lock` in WS6 (SBOM via `syft`).
