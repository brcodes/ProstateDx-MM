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
| PyTorch 2.15 | PyPI `torch` | BSD-3-Clause (plus bundled Apache-2.0/MIT/BSD/Zlib/BSL-1.0 parts, per package metadata) | Installed package metadata (17 Dec 2026, WS3) | Library use (training) |
| NVIDIA CUDA runtime wheels (`nvidia-*`, pulled in by PyPI `torch` on Linux) | PyPI | NVIDIA proprietary EULAs (redistributable runtime components) | Dependency of the PyPI torch wheel (WS3) | Present in the dev/train image only. The serving image (WS6, ONNX Runtime CPU) must not ship them; re-check before pushing any image to GHCR |
| MONAI 1.6.2 | PyPI `monai` | Apache-2.0 | Installed package metadata (WS3) | Library use (DynUNet, losses, transforms) |
| Lightning 2.6.6 | PyPI `lightning` | Apache-2.0 | Installed package metadata (WS3) | Library use (training loop) |
| Hydra 1.3.8 / OmegaConf 2.3 | PyPI | MIT / BSD-3-Clause | Installed package metadata (WS3) | Library use (configs) |
| MLflow 3.18 | PyPI `mlflow` | Apache-2.0 | Installed package metadata (WS3) | Library use (tracking; telemetry disabled by default in `prostatedx/__init__.py`) |
| PI-CAI U-Net baseline recipe (focal loss, Adam/poly LR, augmentation ranges) | `picai_baseline` @ `2f31d8e7` | Apache-2.0 | Source files at the pinned commit (17 Dec 2026, WS3) | Hyperparameters re-used (ADR-0010); no code copied |
| Definitions of the baseline's intensity transforms, reimplemented in `prostatedx.train.intensity` | `batchgenerators` 0.25.6 (DKFZ) | Apache-2.0 | Source distribution on PyPI (31 Dec 2026, WS3) |
| FastAPI 0.168, Uvicorn 0.58, python-multipart 0.0.36 | PyPI | MIT / BSD-3-Clause / Apache-2.0 | Installed package metadata (17 Dec 2026, WS6) | Library use (serving) |
| ONNX Runtime 1.32 (CPU) | PyPI `onnxruntime` | MIT | Installed package metadata (WS6) | Library use (inference in the serve image) |
| ONNX 1.23, onnxscript 0.7 | PyPI | Apache-2.0 / MIT | Installed package metadata (WS6) | Export only (dev image) |
| highdicom 0.29.1 | PyPI | MIT | Installed package metadata (WS6) | Library use (DICOM SEG + SR writing) |
| dicomweb-client 0.61.2 | PyPI | MIT | Installed package metadata (WS6) | Library use (WADO-RS / STOW-RS / QIDO-RS) |
| httpx2 2.18 | PyPI | BSD-3-Clause | Installed package metadata (WS6) | Dev only (Starlette test client) |
| Orthanc (`orthancteam/orthanc:26.12.0` Docker image, with its DICOMweb and OHIF plugins) | Docker Hub | Orthanc core GPL-3.0; plugins GPL/AGPL family, OHIF viewer MIT (from the Orthanc project's published licensing; **not re-checked from the image in this session**) | Check the image's bundled license files on first `make serve` | Run unmodified as a separate container in the local sandbox and talked to over HTTP only; never linked into or shipped with our code or images |
| Bosma22b gland masks | in `picai_labels` | CC BY-NC 4.0 | as labels | Training target for the gland head |

## Our outputs

- **Code** in this repository: Apache-2.0 (`LICENSE`).
- **Model weights** (Hugging Face, WS6): CC BY-NC 4.0, inherited from PI-CAI. The model card will say so.
- **Docs/figures**: Apache-2.0 unless they reproduce dataset content, in which case CC BY-NC 4.0 with attribution.

Python dependency licenses of the serve image are listed in its SPDX SBOM, which CI writes with `anchore/sbom-action` (syft) on every run (job `docker-serve`, artifact `prostatedx-serve.spdx.json`).
