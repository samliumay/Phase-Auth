.PHONY: sync data validate test lint eval mutual report clean-cache

UV := uv --directory phase_auth

sync:
	$(UV) sync

data:
	$(UV) run phase-auth data

validate:
	$(UV) run phase-auth validate

test:
	$(UV) run pytest -q

lint:
	$(UV) run ruff check src tests

eval:
	$(UV) run phase-auth run

mutual:
	@latest=$$(ls -1dt ../results/runs/*/run_meta.json 2>/dev/null | head -n 1); \
	if [ -z "$$latest" ]; then echo "No runs found under ../results/runs/"; exit 1; fi; \
	$(UV) run phase-auth mutual "$$(realpath "$$(dirname "$$latest")")"

report:
	@latest=$$(ls -1dt ../results/runs/*/summary.json 2>/dev/null | head -n 1); \
	if [ -z "$$latest" ]; then echo "No runs found under ../results/runs/"; exit 1; fi; \
	$(UV) run phase-auth report "$$(realpath "$$latest")"

clean-cache:
	rm -rf phase_auth/cache
