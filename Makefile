.PHONY: run test bench down

run:
	docker compose up -d --build
	@echo "Waiting for API to become healthy..."
	@for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do \
		if curl -sf http://localhost:8000/health > /dev/null; then break; fi; \
		sleep 2; \
	done
	docker compose exec -T api python -m src.data.evaluate --seed-demo --api-url http://localhost:8000
	@echo ""
	@echo "=========================================="
	@echo " Dashboard is LIVE at http://localhost:8000"
	@echo "=========================================="

test:
	docker compose exec -T api pytest -v

bench:
	docker compose exec -T api python -m src.data.evaluate

down:
	docker compose down -v
