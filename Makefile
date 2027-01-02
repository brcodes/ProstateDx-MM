# ProstateDx-MM. On the Mac every Python target runs inside the Docker dev image.
# Inside the container (or in CI) set IN_CONTAINER=1 to run commands directly.
SHELL := /bin/bash
-include .env
export

IMAGE      ?= prostatedx-dev:latest
PLATFORM   ?= linux/amd64
DATA       ?= $(PROSTATEDX_DATA)
MODAL_TOML := $(HOME)/.modal.toml
# .env (secrets, e.g. MODAL_TOKEN_ID/SECRET) and ~/.modal.toml (from `make modal-setup`) are
# passed into the container; neither is ever baked into the image or committed.
# --shm-size: DataLoader workers pass batches through /dev/shm (Docker's default is 64 MB).
DOCKER_RUN := docker run --rm -it --platform $(PLATFORM) --shm-size=4g \
              -v $(CURDIR):/workspace \
              $(if $(wildcard .env),--env-file .env,) \
              -v $(MODAL_TOML):/root/.modal.toml \
              $(if $(DATA),-v $(DATA):/data -e PROSTATEDX_DATA=/data,) \
              $(if $(PROSTATEDX_CONFORMANCE_LIMIT),-e PROSTATEDX_CONFORMANCE_LIMIT=$(PROSTATEDX_CONFORMANCE_LIMIT),) \
              -e IN_CONTAINER=1 $(IMAGE)

# ~/.modal.toml is always mounted (created empty if missing, so Docker never makes it a dir).
$(shell [ -n "$(IN_CONTAINER)" ] || [ -e "$(MODAL_TOML)" ] || touch "$(MODAL_TOML)")

ifeq ($(IN_CONTAINER),1)
RUN := uv run --frozen
else
RUN := $(DOCKER_RUN) uv run --frozen
endif

.PHONY: help build shell lint format test test-integration test-conformance \
        data-fetch data-fetch-p158 data-fetch-prostatex data-facts labels-flow clinical-baseline \
        preprocess preprocess-verify qc-auto qc-spotcheck qc-spotcheck-expert qc-spotcheck-nonexpert qc-review-check train-targets train-smoke train-bringup modal-train-dry modal-train train-folds modal-fetch-run eval-fold fusion-check fusion-nested rescore-folds robustness score-runs score-folds modal-upload-dry modal-upload-data hooks \
        modal-setup modal-check modal-hello lock export-dummy serve-build serve serve-down \
        serve-logs demo publish-results

help:  ## list targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk -F':.*?## ' '{printf "  %-18s %s\n", $$1, $$2}'

build:  ## build the dev image (linux/amd64)
	docker build --platform $(PLATFORM) -f docker/Dockerfile --target dev -t $(IMAGE) .

shell:  ## interactive dev container with repo + $$PROSTATEDX_DATA mounted at /data
	$(DOCKER_RUN) bash

lock:  ## update uv.lock (commit it)
	uv lock

lint:  ## ruff + mypy (strict on src/)
	$(RUN) ruff format --check src tests scripts
	$(RUN) ruff check src tests scripts
	$(RUN) mypy

format:  ## auto-format
	$(RUN) ruff format src tests
	$(RUN) ruff check --fix src tests

test:  ## fast unit tests (CPU, synthetic data)
	$(RUN) pytest -q

test-integration:  ## small real-data subset from development folds (needs $$PROSTATEDX_DATA)
	$(RUN) pytest -q -m integration

test-conformance:  ## DICOM vs MHA path (WS2)
	$(RUN) pytest -q -s -rs -m conformance

data-fetch:  ## download + md5-verify PI-CAI and Prostate158; pin picai_labels (~35 GB, resumable)
	@test -n "$(DATA)" || (echo "Set PROSTATEDX_DATA in .env" && exit 1)
	$(RUN) python -m prostatedx.data.fetch $(ARGS)

data-fetch-p158:  ## Prostate158 only (Zenodo 6481141 + 6592345, ~3 GB, md5-verified); run after PI-CAI
	@test -n "$(DATA)" || (echo "Set PROSTATEDX_DATA in .env" && exit 1)
	$(RUN) python -m prostatedx.data.fetch --only prostate158_train prostate158_test

data-fetch-prostatex:  ## ProstateX DICOM from IDC (conformance/demo only; ARGS="--limit 20" default, "--dry-run", "--limit 0" = all ~3.5 GB)
	@test -n "$(DATA)" || (echo "Set PROSTATEDX_DATA in .env" && exit 1)
	$(RUN) python -m prostatedx.data.prostatex $(ARGS)

data-facts:  ## profile data -> docs/DATA.md (fold 4 + Prostate158: counts only)
	@test -n "$(DATA)" || (echo "Set PROSTATEDX_DATA in .env" && exit 1)
	$(RUN) python -m prostatedx.data.facts

labels-flow:  ## check case labels (dev folds) + write the TRIPOD-style flow into docs/LABELS.md (after GATE 0)
	@test -n "$(DATA)" || (echo "Set PROSTATEDX_DATA in .env" && exit 1)
	$(RUN) python -m prostatedx.data.labels

clinical-baseline:  ## clinical-only LR + PSAD rules on folds 0-3 CV -> $$PROSTATEDX_DATA/runs (clean tree)
	@test -n "$(DATA)" || (echo "Set PROSTATEDX_DATA in .env" && exit 1)
	$(RUN) python -m prostatedx.clinical.baseline $(ARGS)

# RUN_DIR (not RUN, which is the command runner above) may be the host path
# ($$PROSTATEDX_DATA/runs/...) or relative to $$PROSTATEDX_DATA (runs/<experiment>/<run_id>); on the
# Mac the container sees $$PROSTATEDX_DATA at /data, so a host path is rewritten.
ifeq ($(IN_CONTAINER),1)
RUN_PATH = $(RUN_DIR)
else
RUN_PATH = $(patsubst $(DATA)/%,/data/%,$(RUN_DIR))
endif

publish-results:  ## run summary (aggregates only) -> results/<exp>/<run_id>/ for git: RUN_DIR=runs/<exp>/<id> [ARGS="--dry-run"]
	@test -n "$(DATA)" || (echo "Set PROSTATEDX_DATA in .env" && exit 1)
	@test -n "$(RUN_DIR)" || (echo 'Usage: make publish-results RUN_DIR=runs/<experiment>/<run_id>  (relative to PROSTATEDX_DATA)' && exit 1)
	$(RUN) python -m prostatedx.publish "$(RUN_PATH)" $(ARGS)

preprocess-verify:  ## check preprocessed outputs against their sidecars (sizes + sha256); no processing
	@test -n "$(DATA)" || (echo "Set PROSTATEDX_DATA in .env" && exit 1)
	$(RUN) python -m prostatedx.preprocess --verify $(ARGS)

preprocess:  ## preprocess PI-CAI MHA -> $$DATA/preprocessed/v<ver> + qc_table.csv (ARGS="--limit 3", then 30, then all)
	@test -n "$(DATA)" || (echo "Set PROSTATEDX_DATA in .env" && exit 1)
	$(RUN) python -m prostatedx.preprocess $(ARGS)

qc-auto:  ## automated QC flags for every QC-passed dev-fold study -> $$DATA/qc_auto/v<ver> (ARGS="--limit 3", then 30, then all with "--workers 4"; ADR-0013)
	@test -n "$(DATA)" || (echo "Set PROSTATEDX_DATA in .env" && exit 1)
	$(RUN) python -m prostatedx.preprocess.autoqc $(ARGS)

qc-spotcheck-expert:  ## EXPERT review (radiologist; ADR-0013 tier 3): figures + HTML + review.csv for a seeded dev-fold sample -> $$DATA/qc_review (ARGS="--keys <key>...", "--check-review <review.csv>")
	@test -n "$(DATA)" || (echo "Set PROSTATEDX_DATA in .env" && exit 1)
	$(RUN) python -m prostatedx.preprocess.spotcheck $(ARGS)

qc-spotcheck:  ## old name of qc-spotcheck-expert (kept for one release)
	@echo "note: 'make qc-spotcheck' is now 'make qc-spotcheck-expert' (review by a radiologist); for the review a non-radiologist can do, use 'make qc-spotcheck-nonexpert'" >&2
	@$(MAKE) --no-print-directory qc-spotcheck-expert  # ARGS from the command line passes through MAKEFLAGS

qc-spotcheck-nonexpert:  ## NON-EXPERT review (ADR-0013 tier 2; after qc-auto): yes/no/unsure questions that need no anatomy -> $$DATA/qc_review_nonexpert (ARGS="--check-review <review.csv>")
	@test -n "$(DATA)" || (echo "Set PROSTATEDX_DATA in .env" && exit 1)
	$(RUN) python -m prostatedx.preprocess.spotcheck_nonexpert $(ARGS)

# The sheet may be anywhere on the host, so it is copied under $(DATA), which the container sees.
REVIEW_PATH = $(patsubst ~/%,$(HOME)/%,$(REVIEW))
SUBMITTED  := qc_review_nonexpert/.submitted.csv

qc-review-check:  ## check a finished non-expert review sheet, wherever it is saved: REVIEW=~/Downloads/review.csv
	@test -n "$(DATA)" || (echo "Set PROSTATEDX_DATA in .env" && exit 1)
	@test -f "$(REVIEW_PATH)" || (echo "Usage: make qc-review-check REVIEW=<path to your review.csv>  (not found: '$(REVIEW_PATH)')" && exit 1)
	@mkdir -p "$(DATA)/qc_review_nonexpert" && cp "$(REVIEW_PATH)" "$(DATA)/$(SUBMITTED)"
	@$(RUN) python -m prostatedx.preprocess.spotcheck_nonexpert --submit "$(if $(IN_CONTAINER),$(DATA),/data)/$(SUBMITTED)"; \
	  code=$$?; rm -f "$(DATA)/$(SUBMITTED)"; exit $$code

train-targets:  ## lesion targets on the crop grid, dev folds 0-3 only -> $$DATA/targets/v<ver> (after preprocess)
	@test -n "$(DATA)" || (echo "Set PROSTATEDX_DATA in .env" && exit 1)
	$(RUN) python -m prostatedx.train.targets $(ARGS)

train-smoke:  ## CPU fast_dev_run on synthetic data (experiment=scratch; never cited)
	$(RUN) python -m prostatedx.train +experiment=scratch paths.data=/tmp/prostatedx $(ARGS)

train-bringup:  ## Mac CPU bring-up on real dev-fold data: tiny crops, 2 batches (clean tree)
	@test -n "$(DATA)" || (echo "Set PROSTATEDX_DATA in .env" && exit 1)
	$(RUN) python -m prostatedx.train +experiment=bringup $(ARGS)

modal-train-dry:  ## dry-run cost estimate for a Modal training job: EXP=mm_fold0
	$(RUN) modal run infra/modal_app.py::train --experiment=$(EXP) --dry-run $(ARGS)

modal-train:  ## PAID GPU job on Modal, only after B approved the dry-run estimate: EXP=mm_fold0 (ARGS="--confirm-cost" above 1 GPU-h or $$5); keeps running if this Mac disconnects
	$(RUN) modal run --detach infra/modal_app.py::train --experiment=$(EXP) --no-dry-run $(ARGS)

train-folds:  ## PAID: the six fold 1-3 runs of ADR-0015, side by side, once each, after a survival test that costs under a cent; prints the estimate only, unless ARGS="--confirm-cost" (after B approved it)
	@test -n "$(DATA)" || (echo "Set PROSTATEDX_DATA in .env" && exit 1)
	$(RUN) bash scripts/train_folds.sh $(ARGS)

modal-fetch-run:  ## copy one Modal run to $$DATA/runs/train/<EXP>/<NAME>/: EXP=mm_fold0 NAME=<run name the launch printed>
	@test -n "$(DATA)" || (echo "Set PROSTATEDX_DATA in .env" && exit 1)
	@test -n "$(EXP)" -a -n "$(NAME)" || (echo "Set EXP=<experiment> NAME=<run name>" && exit 1)
	$(RUN) bash -c 'mkdir -p /data/runs/train/$(EXP) /data/mlflow/modal && modal volume get prostatedx-data runs/train/$(EXP)/$(NAME) /data/runs/train/$(EXP)/ && modal volume get prostatedx-data mlflow/modal/$(NAME)_$(EXP).db /data/mlflow/modal/'

eval-fold:  ## score a fetched run on its held-out dev fold (CPU, under an hour): RUN_DIR=runs/train/<exp>/<run> [COMPARE=runs/train/<exp>/<run>] -> metrics.json with the GATE 3 checks (ADR-0014)
	@test -n "$(DATA)" || (echo "Set PROSTATEDX_DATA in .env" && exit 1)
	@test -n "$(RUN_DIR)" || (echo "Set RUN_DIR=runs/train/<experiment>/<run name>" && exit 1)
	$(RUN) python -m prostatedx.evaluate.fold --run-dir /data/$(RUN_DIR) $(if $(COMPARE),--compare /data/$(COMPARE),) $(ARGS)

# Exploratory (rule in docs/EVALUATION.md): default = the two 40-epoch fold 0 runs; the image-only
# one is the primary run. RUNS takes paths relative to $$PROSTATEDX_DATA, separated by spaces.
FUSION_RUNS ?= runs/train/img_fold0/20261231T035303Z_d1237c1 runs/train/mm_fold0/20261231T035303Z_d1237c1
fusion-check:  ## exploratory: do age, PSA and model PSAD add to the lesion map of finished runs? (CPU, minutes) [RUNS="runs/train/<exp>/<run> ..."] -> fusion_check.json per run
	@test -n "$(DATA)" || (echo "Set PROSTATEDX_DATA in .env" && exit 1)
	$(RUN) python -m prostatedx.evaluate.fusion_check --run-dir $(addprefix /data/,$(or $(RUNS),$(FUSION_RUNS))) $(ARGS)

fusion-nested:  ## across folds, CPU, minutes: case equations fitted on the other folds' out-of-fold rows: RUNS="runs/train/<exp>/<run> ..." (one image-only run per fold) [COMPARE="..." learned heads on the same folds] -> runs/fusion_nested/<stamp>/metrics.json (ADR-0015)
	@test -n "$(DATA)" || (echo "Set PROSTATEDX_DATA in .env" && exit 1)
	@test -n "$(RUNS)" || (echo 'Set RUNS="runs/train/<experiment>/<run name> ..." (one run per fold)' && exit 1)
	$(RUN) python -m prostatedx.evaluate.fusion_nested --run-dir $(addprefix /data/,$(RUNS)) $(if $(COMPARE),--compare-run-dir $(addprefix /data/,$(COMPARE)),) $(ARGS)

# The four image-only runs of ADR-0015 (RESULTS R4), one per development fold.
IMG_RUNS ?= runs/train/img_fold0/20261231T035303Z_d1237c1 runs/train/img_fold1/20270101T022622Z_6980f93 runs/train/img_fold2/20270101T022622Z_6980f93 runs/train/img_fold3/20270101T022622Z_6980f93
rescore-folds:  ## free, CPU, a few hours: dev folds 0-3 scored again from the raw images with the crop the service uses (the network finds the gland), against the supplied-mask crop (SAP D6) [RUNS="runs/train/<exp>/<run> ..." WORKERS=5] -> rescore_folds.tar.gz in the repo folder (aggregates only); repeatable after an interruption
	@test -n "$(DATA)" || (echo "Set PROSTATEDX_DATA in .env" && exit 1)
	$(RUN) bash scripts/rescore_folds.sh $(or $(WORKERS),5) $(addprefix /data/,$(or $(RUNS),$(IMG_RUNS)))

robustness:  ## descriptive, CPU, minutes: input error, cut-off transfer, subgroups and missed cancers for the two case equations: RUNS="runs/train/<exp>/<run> ..." (the four image-only runs) -> runs/robustness/<stamp>/metrics.json
	@test -n "$(DATA)" || (echo "Set PROSTATEDX_DATA in .env" && exit 1)
	@test -n "$(RUNS)" || (echo 'Set RUNS="runs/train/<experiment>/<run name> ..." (one run per fold)' && exit 1)
	$(RUN) python -m prostatedx.evaluate.robustness --run-dir $(addprefix /data/,$(RUNS)) --qc-table /data/$(or $(QC),preprocessed/v1.2.0/qc_table.csv) $(ARGS)

# One command after a pair of Modal runs. REFS: finished runs whose fusion_check.json goes in too.
score-runs:  ## fetch, score (eval-fold + fusion-check) and pack a pair of runs, about an hour, free: MM=<exp>/<run name> IMG=<exp>/<run name> -> scores_<mm exp>_<run name>.tar.gz in the repo folder
	@test -n "$(DATA)" || (echo "Set PROSTATEDX_DATA in .env" && exit 1)
	@test -n "$(MM)" -a -n "$(IMG)" || (echo "Set MM=<experiment>/<run name> IMG=<experiment>/<run name>" && exit 1)
	$(RUN) bash scripts/score_runs.sh $(MM) $(IMG) $(if $(REFS),$(REFS),$(patsubst runs/train/%,%,$(FUSION_RUNS)))

score-folds:  ## fetch, score and pack the six fold 1-3 runs of ADR-0015, about 3 hours, free; run names come from make train-folds (an approved repeat: ARGS="mm_fold2=<run name>") -> scores_folds123.tar.gz in the repo folder
	@test -n "$(DATA)" || (echo "Set PROSTATEDX_DATA in .env" && exit 1)
	$(RUN) bash scripts/score_folds.sh $(ARGS)

modal-upload-dry:  ## count and size of what modal-upload-data would send; uploads nothing
	@test -n "$(DATA)" || (echo "Set PROSTATEDX_DATA in .env" && exit 1)
	$(RUN) modal run infra/modal_app.py::upload_data --dry-run

modal-upload-data:  ## upload dev-fold preprocessed data + targets + dev-only marksheet to the Modal Volume (ask first)
	@test -n "$(DATA)" || (echo "Set PROSTATEDX_DATA in .env" && exit 1)
	$(RUN) modal run infra/modal_app.py::upload_data

hooks:  ## install pre-commit hooks (host)
	pre-commit install

modal-setup:  ## one-time Modal login from the dev container; token saved to ~/.modal.toml on the host
	$(RUN) modal token new

modal-check:  ## show which Modal credentials the container sees (never prints secrets)
	$(RUN) python scripts/modal_check.py

modal-hello:  ## Modal hello-GPU smoke test in the dev container (L4, < 2 min, a few cents)
	$(RUN) modal run infra/modal_app.py::hello_gpu

# ------------------------------------------------------------------ serving (WS6)
# Model bundle the API serves (host folder with model.onnx + bundle.json).
PROSTATEDX_MODEL_HOST_DIR ?= $(DATA)/models/dummy-untrained
COMPOSE := PROSTATEDX_MODEL_HOST_DIR=$(PROSTATEDX_MODEL_HOST_DIR) \
           GIT_SHA=$(shell git rev-parse HEAD 2>/dev/null) docker compose

export-dummy:  ## UNTRAINED random-init ONNX bundle for service tests/demo -> $$DATA/models/dummy-untrained
	@test -n "$(DATA)" || (echo "Set PROSTATEDX_DATA in .env" && exit 1)
	$(RUN) python -m prostatedx.export --random-init --out /data/models/dummy-untrained

serve-build:  ## build the slim serve image (linux/amd64, non-root, no torch)
	$(COMPOSE) build api

serve:  ## Orthanc (DICOMweb + OHIF) + inference API on 127.0.0.1:8042 / :8000
	@test -n "$(DATA)" || test "$(PROSTATEDX_MODEL_HOST_DIR)" != "/models/dummy-untrained" || \
	  (echo "Set PROSTATEDX_DATA in .env" && exit 1)
	$(COMPOSE) build api
	@# Looked up inside a container: the Mac Terminal may not read the data drive, Docker can.
	@$(COMPOSE) run --rm --no-deps -T --entrypoint python api -c \
	  "import pathlib, sys; sys.exit(not pathlib.Path('/model/bundle.json').is_file())" || \
	  (echo "No bundle in $(PROSTATEDX_MODEL_HOST_DIR); run make export-dummy" && exit 1)
	$(COMPOSE) up -d --wait orthanc api

serve-down:  ## stop the sandbox (keeps the Orthanc volume; add ARGS=-v to delete it)
	$(COMPOSE) down $(ARGS)

serve-logs:  ## follow the API and Orthanc logs
	$(COMPOSE) logs -f api orthanc

demo:  ## ProstateX DICOM -> Orthanc -> /v1/predict/dicomweb -> SEG + SR back (ARGS="--limit 3")
	@test -n "$(DATA)" || (echo "Set PROSTATEDX_DATA in .env" && exit 1)
	$(COMPOSE) --profile demo run --rm demo python -m prostatedx.serve.demo $(ARGS)
