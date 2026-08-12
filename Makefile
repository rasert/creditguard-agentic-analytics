.PHONY: help install lint format typecheck test test-cov docker-build docker-up clean

# =============================================================
# Help
# =============================================================
help: ## Exibe esta ajuda
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}'

# =============================================================
# Setup
# =============================================================
install: ## Instala todas as dependências (prod + dev) com uv
	uv sync --dev

# =============================================================
# Qualidade de Código
# =============================================================
lint: ## Executa ruff check (lint)
	uv run ruff check src/ tests/

format: ## Formata o código com ruff
	uv run ruff format src/ tests/

format-check: ## Verifica formatação sem alterar arquivos (usado no CI)
	uv run ruff format --check src/ tests/

typecheck: ## Executa mypy (type checking)
	uv run mypy src/

# =============================================================
# Testes
# =============================================================
test: ## Executa testes unitários
	uv run pytest tests/unit/ -v

test-cov: ## Executa testes unitários com cobertura
	uv run pytest tests/unit/ \
		--cov=src \
		--cov-report=term-missing \
		--cov-report=html:htmlcov \
		--cov-fail-under=70 \
		-v

test-evals: ## Executa o harness de avaliação do agente
	uv run pytest tests/evals/ -v

test-integration: ## Executa testes de integração (requer API rodando)
	uv run pytest tests/integration/ -v

ci: lint format-check typecheck test-cov ## Roda todo o pipeline de CI localmente

# =============================================================
# Pipeline de Dados
# =============================================================
pipeline: ## Executa o pipeline de feature engineering
	uv run python -m src.pipeline.run

# =============================================================
# Modelagem
# =============================================================
train: ## Treina o modelo LightGBM e gera SHAP values
	uv run python -m src.model.train

drift-report: ## Gera relatório de data drift com Evidently AI
	uv run python -m src.observability.generate_drift_report

# =============================================================
# API
# =============================================================
run: ## Sobe a API FastAPI em modo desenvolvimento
	uv run uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

# =============================================================
# Docker
# =============================================================
docker-build: ## Constrói a imagem Docker da API
	docker build -t creditguard:latest .

docker-up: ## Sobe a stack completa via docker-compose
	docker compose up --build

docker-down: ## Para a stack
	docker compose down

# =============================================================
# Limpeza
# =============================================================
clean: ## Remove artefatos gerados (cache, coverage, etc.)
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .mypy_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .ruff_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name htmlcov -exec rm -rf {} + 2>/dev/null || true
	rm -f .coverage coverage.xml
	@echo "✅ Limpeza concluída."
