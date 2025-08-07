# Case Técnico – Cientista de Dados Júnior | Datarisk

Bem-vindo ao repositório da solução.  Este README descreve **como o projeto está organizado, como configurar o ambiente e como reproduzir a modelagem**, seguindo as recomendações do PDF oficial do case.

---

## Table of Contents <!-- omit in toc -->
1. [Visão geral](#visão-geral)
2. [Estrutura de pastas](#estrutura-de-pastas)
3. [Arquivo `config.yaml`](#arquivo-configyaml)
4. [Módulo `utils.py`](#módulo-utilspy)
5. [Configuração do ambiente](#configuração-do-ambiente)
6. [Execução do notebook](#execução-do-notebook)
7. [Pasta `docs/`](#pasta-docs)
8. [Observações sobre a submissão](#observações-sobre-a-submissão)

---

## Visão geral
O desafio consiste em **prever a probabilidade de inadimplência** para cobranças recentes, utilizando histórico de pagamentos, informações cadastrais e variáveis derivadas.  
O notebook principal (`src/modelagem_inadimplencia.ipynb`) constrói a variável-alvo, realiza EDA, gera features, treina modelos (Random Forest e XGBoost) e cria o arquivo de submissão `submissao_case.csv`.

---

## Estrutura de pastas
```text
.
├── data/            # (vazio no repositório) coloque aqui os .csv fornecidos
├── docs/
│   ├── followup_decisoes.md
│   └── presentation.md      # apresentação MARP
├── img/             # figuras geradas pelo notebook
├── output/          # arquivo final de submissão (.csv)
├── src/
│   ├── utils.py
│   └── modelagem_inadimplencia.ipynb
├── .gitignore
├── config.yaml
└── requirements.txt
````

| Pasta/Arquivo      | Descrição rápida                                                                                                                             |
| ------------------ | -------------------------------------------------------------------------------------------------------------------------------------------- |
| `data/`            | **Não versionada**. Copie para cá `base_cadastral.csv`, `base_info.csv`, `base_pagamentos_desenvolvimento.csv`, `base_pagamentos_teste.csv`. |
| `img/`             | Gráficos gerados (taxas de inadimplência, matrizes de confusão etc.).                                                                        |
| `output/`          | Onde o notebook salva `submissao_case.csv`.                                                                                                  |
| `src/`             | Código-fonte: notebook + utilitários.                                                                                                        |
| `docs/`            | Documentação adicional e slides (MARP).                                                                                                      |
| `config.yaml`      | Caminhos e parâmetros globais.                                                                                                               |
| `requirements.txt` | Lista de dependências.                                                                                                                       |

---

## Arquivo `config.yaml`

```yaml
paths:
  data_raw: ../data
  output: ../output
  img: ../img

files:
  base_cadastral: base_cadastral.csv
  base_info: base_info.csv
  base_dev: base_pagamentos_desenvolvimento.csv
  base_test: base_pagamentos_teste.csv
  submission: submissao_case.csv
```

*Modifique apenas se alterar a localização das pastas.*

---

## Módulo `utils.py`

Principais funções:

| Função                                                                          | Propósito                                                                              |
| ------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------- |
| `load_config()`                                                                 | Lê `config.yaml`, constrói paths absolutos e garante a existência de `output/`.        |
| `eda_basica()`                                                                  | EDA automatizada com metadados, tipos, nulos e estatísticas.                           |
| `processar_dados_para_modelo()`                                                 | Engenharia de atributos, merges, tratamento de nulos e controle de colunas auxiliares. |
| `taxa_inadimplencia_por_categoria()`  | Visualizações de inadimplência.                                                        |
| `plotar_confusion_matrix()`                                                     | Heatmap + classification report.                                                       |

---

## Configuração do ambiente

> Este projeto foi desenvolvido com **Python 3.10+**.

1. **Crie e ative um ambiente virtual (recomendado):**

   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS / Linux:
   source venv/bin/activate
    ```

2. **Instale as dependências necessárias:**

   ```bash
   pip install -r requirements.txt
   ```

`requirements.txt`:

```text
imbalanced-learn>=0.12.0
matplotlib>=3.4.0
numpy>=1.21.0
pandas>=1.3.0
pyyaml>=5.4
scikit-learn>=1.0
seaborn>=0.11.0
xgboost>=2.0.0
```

---

## Execução do notebook

1. Abra o arquivo `src/modelagem_inadimplencia.ipynb` no VS Code.

2. No canto superior direito do notebook, selecione o kernel correspondente ao seu **ambiente virtual**. Se o ambiente foi corretamente ativado e instalado, ele aparecerá como uma opção no seletor de kernel (ex: `Python 3.x (venv)`).

3. **Execute as células do notebook em ordem.** O notebook irá:

   * Ler as bases de dados da pasta `data/`
   * Realizar a engenharia de atributos com `utils.processar_dados_para_modelo`
   * Treinar os modelos e gerar as previsões
   * Salvar o arquivo `output/submissao_case.csv` com a probabilidade de inadimplência

4. Após a execução completa, você pode abrir a apresentação em `docs/presentation.md` com a extensão **MARP** do VS Code. Basta instalar a extensão e pressionar `Ctrl+Shift+V` com o arquivo aberto.

---

## Pasta `docs`

| Arquivo                | Conteúdo                                                                              |
| ---------------------- | ------------------------------------------------------------------------------------- |
| `followup_decisoes.md` | Registro das decisões técnicas, métricas e justificativas adotadas durante o projeto. |
| `presentation.md`      | Slides em Markdown (MARP) para apresentar a solução após a execução do notebook.      |


