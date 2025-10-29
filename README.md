# CSIRO Image2Biomass — Local Pipeline

Pipeline local-first para a competição CSIRO Image2Biomass (Kaggle), cobrindo ambiente, ingestão de dados, scripts utilitários e validações para treinos reprodutíveis 100% offline.

## Quickstart

1. Instale o gerenciador `uv`: `curl -LsSf https://astral.sh/uv/install.sh | sh`.
2. Dentro do repositório, crie e ative o ambiente: `uv venv --python 3.11 csiro` e `source csiro/bin/activate`.
3. Instale dependências: `pip install -r requirements.txt`.
4. Verifique GPU, dados e config:
   - `python scripts/sanity_check.py`
   - `python scripts/check_raw_data.py`
   - `python scripts/validate_config.py`
5. Liste alvos auxiliares: `make`
6. Rode o baseline tabular: `make train_tab` (salva OOFs, modelos e métricas).
7. Rode o baseline de visão (CNN leve): `make train_cnn` (gera pesos, OOF e métricas R²).
8. Gere predições no conjunto de teste: `make infer` (salva arquivos em `artifacts/predictions/`).
9. Monte a submissão final: `make submit` (gera `submissions/sub_local_baseline.csv`).
10. Siga o roadmap em `valuation.md` para configurar configs, treinamento e submissões.

## Estrutura do projeto

- `data/`: dados brutos e processados (não versionados).
- `configs/`: arquivos de configuração (ex.: `local.yaml`).
- `scripts/`: utilitários para sanity checks, treino, inferência e submissão.
- `artifacts/`: modelos, métricas e OOFs.
- `submissions/`: arquivos prontos para upload no Kaggle.

## Ambiente

- Ambiente virtual `csiro` (Python 3.11.14) gerenciado via `uv`.
- Stack CUDA 12.1: `torch 2.5.1+cu121`, `torchvision 0.20.1`, `torchaudio 2.5.1`.
- Dependências principais congeladas em `requirements.txt`: `pandas`, `scikit-learn`, `lightgbm`, `catboost`, `albumentations`, `timm`, `torchmetrics`, `opencv-python-headless`, `pyyaml`, `matplotlib`, `kaggle`, `tqdm` entre outras.
- `scripts/sanity_check.py` assegura que `torch.cuda.is_available()` retorna `True` e identifica a GPU (`NVIDIA GeForce RTX 2060`).

## Dados

- Configure a API do Kaggle criando `~/.kaggle/kaggle.json` com permissões `0600`.
- Faça download do dataset em `data/raw/` via `kaggle competitions download -c csiro-biomass` e descompacte ali.
- `scripts/check_raw_data.py` garante presença de `train/`, `test/`, `train.csv`, `test.csv`, `sample_submission.csv`, confere colunas obrigatórias e resume contagens (357 imagens de treino, 1 imagem de teste mock, 5 targets).

## Configuração

- Configurações locais em `configs/local.yaml`: seed global, caminhos padronizados, CV `GroupKFold` (5 folds por `image_path`), targets com `log1p`, hiperparâmetros iniciais para LightGBM (tabular) e CNN leve (`efficientnet_b0`, 256px, fp16).
- Seção de TTA e blend (pesos 0.6 visão / 0.4 tabular) pronta para scripts de inferência/submissão.
- `python scripts/validate_config.py` carrega o YAML e verifica chaves obrigatórias.

## Utilitários

- `Makefile` centraliza atalhos (`folds`, `eda`, `train_tab`, `train_cnn`, `oof`, `infer`, `submit`, `clean`); `train_tab` e `train_cnn` executam os baselines, `oof` gera o blend CV, os demais permanecem como stubs.
- `src/utils/checks.py` roda checagens rápidas dos dados (existência de imagens, consistência dos targets, coluna usada para GroupKFold conforme config).

## Folds & Métrica

- `scripts/make_folds.py` gera `artifacts/folds.csv` aplicando `GroupKFold` por `image_path` (garante que todas as componentes de cada imagem fiquem no mesmo fold). Execute via `make folds`.
- Métrica oficial disponível em `src/metrics/r2.py`: calcula R² por componente e o R² ponderado. Testes unitários em `tests/test_metrics.py` (`pytest`).

## Baseline tabular

- `scripts/train_tab.py` carrega `configs/local.yaml`, usa `GroupKFold` por `image_path` e treina LightGBM com features (`Pre_GSHH_NDVI`, `Height_Ave_cm`, `State`, `Species`) para cada target.
- Saídas: modelos em `artifacts/models/tabular_*`, OOFs em `artifacts/oof/tabular_oof.csv` e métricas salvas em `artifacts/metrics_tab.json` (inclui R² por fold/target e média ponderada ~0.598).
- Execute via `make train_tab` ou `python scripts/train_tab.py`. Logs do LightGBM permanecem verbosos (baseline simples), mas o pipeline conclui em poucos segundos.
- Verificações úteis:
  - `csiro/bin/python scripts/train_tab.py`
  - `csiro/bin/python -m pytest tests/test_metrics.py`

## Baseline visão (CNN leve)

- `scripts/train_cnn.py` lê `configs/local.yaml`, pivota targets por `image_path` e treina `timm.efficientnet_b0` (fp16, AdamW, cosine) com augmentations Albumentations.
- Saídas: melhor modelo por fold (`artifacts/models/cnn_fold*.pt`), OOFs (`artifacts/oof/cnn_oof.csv`) e métricas (`artifacts/metrics_cnn.json`, weighted R² ~0.257). Logs por época (JSON + PNG) em `artifacts/logs/train_cnn_fold*.{json,png}`.
- Execute via `make train_cnn` ou `csiro/bin/python scripts/train_cnn.py`. Treino 5-fold leva ~18 min na RTX 2060 (epochs=20, patience=5).

## Blend OOF

- `scripts/make_oof.py` junta `artifacts/oof/tabular_oof.csv` e `artifacts/oof/cnn_oof.csv`, aplica o blend 0.17 visão / 0.83 tabular (ajustado por CV) e salva `artifacts/oof/blend_oof.csv` + métricas consolidadas em `artifacts/metrics_blend.json` (R² ponderado ~0.612 > tabular ~0.598).
- Dispare via `make oof`.

## Inferência & submissão

- `scripts/infer.py` reaproveita os modelos treinados, aplica TTA (flips) e salva predições individuais em `artifacts/predictions/cnn_predictions.csv`; para o tabular, se faltarem colunas em `test.csv`, valores médios/moda do treino são usados como fallback em `artifacts/predictions/tabular_predictions.csv`.
- `scripts/make_submission.py` combina as fontes usando os pesos de blend (0.17 visão / 0.83 tabular) e produz `submissions/sub_local_baseline.csv` (ou `submissions/sub_blend.csv` via `--output`) + metadados `.json`.
- Atalhos via `make infer` e `make submit`.

## Testes

- `csiro/bin/python -m pytest tests/test_metrics.py` — garante que utilitários de métrica (R² por componente/peso) continuam consistentes.
- `csiro/bin/python scripts/make_oof.py` — checa se o blend de OOFs gera `artifacts/oof/blend_oof.csv` e métricas atualizadas.
- `csiro/bin/python scripts/infer.py` — valida inferência (CNN + tabular com fallback) e os arquivos em `artifacts/predictions/`.
- `csiro/bin/python scripts/make_submission.py --output submissions/sub_blend.csv` — confirma a geração da submissão combinada com pesos do blend.

## Visão geral da competição

- Desafio: prever biomassa seca a partir de imagens de campo e metadados tabulares ([overview](https://www.kaggle.com/competitions/csiro-biomass/overview)).
- Targets (5 por imagem): `Dry_Clover_g`, `Dry_Dead_g`, `Dry_Green_g`, `Dry_Total_g`, `GDM_g`.
- Features tabulares: data de amostragem, estado (site), espécie dominante, NDVI pré-corte (`Pre_GSHH_NDVI`), altura média (`Height_Ave_cm`) e outros metadados.
- Métrica oficial: coeficiente de determinação (`R²`) agregado sobre os componentes.

## Decisões iniciais (D0)

- Seed global `42` (Python, NumPy, PyTorch) para reprodutibilidade.
- Métrica offline alinhada com a oficial (`R²` ponderado por target) após transformação `log1p`.
- Validação cruzada: `GroupKFold` com `n_splits=5`, agrupando por `image_path` para manter todas as componentes da mesma imagem no mesmo fold.

## Próximos passos

Consultar `valuation.md` para acompanhar pendências (configs, treinamento tabular/CNN, inferência e submissões).
