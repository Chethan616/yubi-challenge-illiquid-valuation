# One-command entry points. `make run` is the evaluation command.
IMAGE ?= yubi-ivp:1.0.0
UID := $(shell id -u 2>/dev/null || echo 10001)
GID := $(shell id -g 2>/dev/null || echo 10001)

.PHONY: run build test bench serve local local-test lock

run: build ## build the container and run the full pipeline on the sample data (< 1 min)
	mkdir -p reports
	docker run --rm --user $(UID):$(GID) -v "$(CURDIR)/reports:/app/reports" $(IMAGE)

build:
	docker build -t $(IMAGE) .

test: build ## unit + property + invariant + adversarial + integration suites, inside the container
	docker run --rm --user root --entrypoint python $(IMAGE) -m pytest

bench: build ## multi-seed out-of-sample robustness study
	mkdir -p reports
	docker run --rm --user root -v "$(CURDIR)/reports:/app/reports" $(IMAGE) bench --workdir /tmp/bench --out reports

serve: build ## HTTP API on :8000 (OpenAPI docs at /docs)
	docker run --rm -p 8000:8000 $(IMAGE) serve --data data/sample

local: ## same pipeline without Docker (requires uv)
	uv run ivp run --data data/sample --out reports

local-test:
	uv run pytest

lock: ## regenerate the hash-pinned lock after editing pyproject.toml
	uv lock && uv export --format requirements-txt --frozen --no-emit-project --all-groups -o requirements.lock
