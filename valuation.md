# 🧰 Roadmap — Setup Local-First (Linux + RTX 2060)

> Objetivo: preparar um pipeline **100% local** para a competição CSIRO Image2Biomass, com ambiente, dados, configuração, CV por site, baselines (tabular + visão leve), ensembling simples e submissão.

---

## 🎯 Escopo desta etapa

* Ambiente Python 3.11 com PyTorch CUDA
* Dados baixados via Kaggle CLI
* Config central (`configs/local.yaml`)
* Makefile de atalhos
* Skeleton de scripts (train/infer/submission)
* Validação **GroupKFold por site**
* Baseline tabular + CNN leve (multi-task)
* Submissão inicial

---

## ⏱ Cronograma (D0 → D14)

### 🔹 D0 — Preparação

* [x] Criar repositório Git (com `.gitignore` e `README.md` mínimo)
* [x] Definir estrutura de pastas (`data/`, `configs/`, `scripts/`, `artifacts/`, `submissions/`)
* [x] Planejar seeds, métrica offline e CV por site

**Entregáveis:** estrutura criada + README básico
**DoD:** repositório inicializado e versionado

---

### 🔹 D1 — Ambiente

* [x] Criar env `csiro` (Python 3.11)
* [x] Instalar PyTorch CUDA + deps mínimas (numpy, pandas, sklearn, lightgbm, catboost, opencv, albumentations, timm, torchmetrics, pyyaml, matplotlib, kaggle, tqdm)
* [x] Teste rápido de GPU (`torch.cuda.is_available()`)

**Entregáveis:** `requirements.txt` congelado
**DoD:** script de sanity check roda e detecta GPU

---

### 🔹 D2 — Dados

* [x] Configurar Kaggle API local
* [x] Baixar e descompactar o dataset em `data/raw/`
* [x] Conferir integridade (contagem de arquivos, CSVs, paths)

**Entregáveis:** `data/raw/` populada
**DoD:** todos os arquivos necessários presentes e legíveis

---

### 🔹 D3 — Config central

* [x] Criar `configs/local.yaml` com:

  * seed, `cv.n_splits=5`, `cv.group_col="image_path"`
  * `targets.names` e `targets.transform` (ex.: `log1p`)
  * hiperparâmetros iniciais de visão (img_size=256, backbone=efficientnet_b0, batch_size=16 fp16)
  * hiperparâmetros tabulares (LightGBM)
  * TTA e pesos de blend (ex.: 0.6/0.4)
* [x] Padronizar caminhos (`paths.*`)

**Entregáveis:** `configs/local.yaml`
**DoD:** config validada por um loader simples

---

### 🔹 D4 — Makefile & utilitários

* [x] Criar `Makefile` com alvos: `folds`, `eda`, `train_tab`, `train_cnn`, `oof`, `infer`, `submit`, `clean`
* [x] Script util: checagens rápidas (formas de y, inversão de `log1p`, existência de colunas)

**Entregáveis:** `Makefile`, `src/utils/checks.py`
**DoD:** `make` lista alvos e executa sem erro os “dry-runs”

---

### 🔹 D5 — Folds & Métrica

* [x] `scripts/make_folds.py`: gera `artifacts/folds.csv` com **GroupKFold por imagem**
* [x] `src/metrics/r2.py`: R² por componente + R² ponderado (espelhando regras)

**Entregáveis:** `artifacts/folds.csv`, `src/metrics/r2.py` com teste unitário mínimo
**DoD:** distribuição equilibrada entre folds; cálculo de métrica consistente

---

### 🔹 D6 — Baseline Tabular

* [x] `scripts/train_tab.py`: LightGBM nos atributos tabulares (NDVI/altura/metadados)
* [x] Salvar OOFs e métricas por fold em `artifacts/`

**Entregáveis:** `artifacts/models/tabular_*`, `artifacts/oof/tabular_oof.csv`, `artifacts/metrics_tab.json`
**DoD:** R² base válido e reprodutível (seed fixa)

---

### 🔹 D7–D9 — Baseline Visão (CNN leve)

* [x] `scripts/train_cnn.py`: dataset + transforms leves (resize/crop, flips, jitter suave)
* [x] Saída **multi-task** (1 head por componente), loss MSE nos alvos transformados, fp16
* [x] Early stopping por R² validado; logging local (json + png de curvas)

**Entregáveis:** `artifacts/models/cnn_fold*.pt`, `artifacts/oof/cnn_oof.csv`, `artifacts/metrics_cnn.json`, `artifacts/logs/train_cnn_fold*.{json,png}`
**DoD:** treino conclui em 256px com VRAM ≤ 6 GB; curvas salvas

---

### 🔹 D10 — Inferência + TTA

* [x] `scripts/infer.py`: TTA (flips) e média
* [x] `scripts/make_submission.py`: **inverte transformações** e gera CSV no layout da competição

**Entregáveis:** `artifacts/predictions/*.csv`, `submissions/sub_local_baseline.csv`
**DoD:** arquivo validado (colunas/linhas corretas), pronto para upload

---

### 🔹 D11 — Blend simples

* [x] `scripts/make_oof.py`: unifica OOFs (tabular + CNN)
* [x] Blend ponderado (0.17 CNN / 0.83 Tab) definido por CV
* [x] Gerar submissão blend e comparar CV vs LB (após upload manual)
* [x] Testes executados: `csiro/bin/python scripts/make_oof.py`, `csiro/bin/python scripts/infer.py`, `csiro/bin/python scripts/make_submission.py --output submissions/sub_blend.csv`, `csiro/bin/python -m pytest tests/test_metrics.py`

**Entregáveis:** `artifacts/oof/blend_oof.csv`, `artifacts/metrics_blend.json`, `submissions/sub_blend.csv`
**DoD:** blend supera os baselines isolados no CV; submissão pronta para upload

---

### 🔹 D12–D13 — Harden & QA

* [x] Testes rápidos (unitários) para: folds, métrica, inversão de alvo, shapes
* [x] Scripts idempotentes (re-rodar sem efeitos colaterais) — `make oof`, `make infer`, `make submit`
* [x] Documentar comandos no README
* [x] Testes executados: `csiro/bin/python -m pytest tests/test_metrics.py tests/test_folds.py tests/test_targets.py tests/test_dataset.py`, `csiro/bin/python scripts/make_oof.py`, `csiro/bin/python scripts/infer.py`, `csiro/bin/python scripts/make_submission.py --output submissions/sub_blend.csv`

**Entregáveis:** `tests/`, `README.md` atualizado
**DoD:** `pytest -q` passa; README orienta execução end-to-end

---

### 🔹 D14 — Submissão Sólida

* [x] Rodar etapas finais (`make oof`, `make infer`, `make submit`) e consolidar artefatos
* [x] Escolher 1–2 submissões (baseline + blend) para marcar LB
* [x] Documentar resumo CV vs LB (`reports/cv_vs_lb.md`)

**Entregáveis:** `submissions/` finais, `reports/cv_vs_lb.md`
**DoD:** submissão pronta para upload, relatório CV disponível, LB a registrar após envio

---

## ✅ Critérios de Qualidade (Definition of Done)

* Reprodutibilidade: um único comando por etapa via `make`
* Determinismo: seeds fixas + `cudnn.deterministic=True`
* Métrica: R² ponderado idêntico offline/online (até variação esperada)
* Sem vazamento: **GroupKFold por site** verificado
* Artefatos organizados em `artifacts/` e `submissions/`
* Documentação mínima no `README.md` (setup → treino → inferência → submissão)

---

## 📎 Próximos passos (após esta etapa)

* Features de textura (GLCM) no tabular
* Tuning leve (Optuna) e regularizações (mixup/cutmix suaves)
* Ensembling por múltiplas seeds e modelos vizinhos (EffNet-B0/V2-S, ConvNeXt-T)
