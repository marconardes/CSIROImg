.PHONY: help all folds eda train_tab train_cnn oof infer submit clean

.DEFAULT_GOAL := help

PYTHON := csiro/bin/python
CONFIG := configs/local.yaml
RAW_DIR := data/raw

help:
	@echo "Available targets:"
	@echo "  make all        # run full pipeline (folds → train → infer → submit) [stubs]"
	@echo "  make folds      # generate cross-validation folds"
	@echo "  make eda        # exploratory data analysis utilities (TODO)"
	@echo "  make train_tab  # run tabular baseline training"
	@echo "  make train_cnn  # run CNN baseline training"
	@echo "  make oof        # compile out-of-fold predictions (TODO)"
	@echo "  make infer      # run inference pipeline with TTA (TODO)"
	@echo "  make submit     # build submission file (TODO)"
	@echo "  make clean      # remove derived artifacts"

all: folds train_tab train_cnn oof infer submit

folds:
	@if [ -f scripts/make_folds.py ]; then \
		$(PYTHON) scripts/make_folds.py --config $(CONFIG); \
	else \
		echo "[stub] scripts/make_folds.py ainda não implementado."; \
	fi

eda:
	@if [ -f scripts/run_eda.py ]; then \
		$(PYTHON) scripts/run_eda.py --data $(RAW_DIR); \
	else \
		echo "[stub] scripts/run_eda.py ainda não implementado."; \
	fi

train_tab:
	@if [ -f scripts/train_tab.py ]; then \
		$(PYTHON) scripts/train_tab.py --config $(CONFIG); \
	else \
		echo "[stub] scripts/train_tab.py ainda não implementado."; \
	fi

train_cnn:
	$(PYTHON) scripts/train_cnn.py --config $(CONFIG)

oof:
	@if [ -f scripts/make_oof.py ]; then \
		$(PYTHON) scripts/make_oof.py --config $(CONFIG); \
	else \
		echo "[stub] scripts/make_oof.py ainda não implementado."; \
	fi

infer:
	$(PYTHON) scripts/infer.py --config $(CONFIG)

submit:
	$(PYTHON) scripts/make_submission.py --config $(CONFIG)

clean:
	@echo "Removing artifacts and temporary files..."
	@rm -rf artifacts/* submissions/* tmp/*
