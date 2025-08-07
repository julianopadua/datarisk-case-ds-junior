# Follow-up de Decisões do Projeto

## 1. Utilização de versionamento com Git
- Criação da branch `feature/modelagem-inadimplencia` para isolar o desenvolvimento do modelo preditivo.
- A branch principal `main` será utilizada apenas para versões estáveis e submissão final.

## 2. Estrutura inicial do projeto
- Criação das pastas:
  - `data/`: para armazenar as bases fornecidas (não incluídas na entrega).
  - `output/`: para salvar o arquivo final de submissão (`submissao_case.csv`).
  - `src/`: para armazenar todos os scripts Python (`.py`) e o notebook principal.
- Criação do arquivo `.gitignore` para evitar o versionamento de arquivos desnecessários (ex: `.ipynb_checkpoints`, `__pycache__`, bases etc.).
- Criação do arquivo `requirements.txt` com bibliotecas essenciais e suas versões mínimas para reprodutibilidade.
- Criação do `config.yaml` com caminhos das pastas e parâmetros do modelo (ex: `threshold` de atraso, `test_size`, `random_state`, etc.).
- Criação do `utils.py` contendo funções auxiliares como carregamento do `config.yaml`, gerenciamento de paths e EDA dinâmica.

## 3. Nome do notebook principal
- O notebook que concentra a modelagem e pipeline geral do projeto se chama `modelagem_inadimplencia.ipynb`.

## 4. Decisão de fazer uma análise exploratória completa antes da modelagem
- A análise foi realizada sobre todas as bases (`base_cadastral.csv`, `base_info.csv`, `base_pagamentos_desenvolvimento.csv` e `base_pagamentos_teste.csv`).
- O objetivo da EDA é levantar hipóteses, entender as distribuições, detectar problemas nos dados e fundamentar as transformações futuras.

## 5. Organização das transformações
- A criação da variável target é executada antes do merge geral.
- O merge das bases é encadeado e ordenado: `desenvolvimento → info → cadastral`.
- Features derivadas são propostas com base na EDA.

## 6. Função `eda_basica` e uso de metadados
Para automatizar e padronizar a análise exploratória, foi criada a função `eda_basica` no módulo `utils.py`. Essa função é dinâmica e genérica, podendo ser aplicada a qualquer DataFrame do projeto.

**Principais decisões técnicas**  
- Utilização de dicionários como metadados para descrever semanticamente as variáveis.  
- Identificação automática do DataFrame via `inspect` para vincular o conjunto correto de metadados.  
- Execução padronizada de exibição de dimensões, tipos, nulos, estatísticas descritivas, amostras e quantidade de categorias.

**Motivação**  
Evitar repetição de código, garantir consistência analítica, facilitar leitura e documentação automática e tornar a função reaproveitável e expansível.


## 7. Análise exploratória aprofundada
A EDA visualizou a taxa de inadimplência segmentada por:
- **Porte da empresa**
- **Faixa de renda mensal** (binning de `RENDA_MES_ANTERIOR`)
- **Segmento industrial**
- **Tipo de cliente** (`TIPO_CLIENTE`)
- **Faixa de valor a pagar** (binning de `VALOR_A_PAGAR`)
- **Faixa de peso da cobrança** (`PESO_COBRANCA`)
- **Unidade da Federação** (UF extraída do DDD)
- **Região** (`REGIAO_DDD`)

Essas visualizações identificaram variáveis com forte correlação com a inadimplência e orientaram a criação ou eliminação de atributos.


## 8. Engenharia de atributos
- **Variáveis contínuas** (`VALOR_A_PAGAR`, `RENDA_MES_ANTERIOR`, `PESO_COBRANCA`) ganharam versões em faixas durante a EDA; essas faixas foram descartadas na modelagem de árvores, mas mantidas para eventuais testes com regressão logística.
- **`TIPO_CLIENTE`** derivada de `FLAG_PF`, incluindo categoria “PJ” e classe “Desconhecido” para nulos.
- **`REGIAO_DDD`** criada a partir do mapeamento DDD → UF → Região, incorporando contexto geográfico.
- **Tratamento de nulos**: numéricos preenchidos pela mediana da amostra; categóricos convertidos para string “Desconhecido”.
- **Drop** de colunas auxiliares (`FLAG_PF`, `DDD`, `UF`) após derivação, evitando vazamento de informações.


## 9. Pré-processamento
- **Pipelines do scikit-learn** montados com `ImbPipeline` para incluir etapas de balanceamento e pré-processamento em um único objeto.
- **`SMOTE`** aplicado para corrigir o desequilíbrio (≈ 7 % de inadimplentes) antes do estimador.
- **`OneHotEncoder`** para variáveis categóricas; `handle_unknown='ignore'` evita erro em categorias inéditas.
- **`StandardScaler`** aplicado apenas a variáveis numéricas nas versões que testaram modelos lineares; mantido no pipeline para consistência, embora árvores não dependam de escala.


## 10. Modelos avaliados
| Algoritmo | Balanceamento | CV | Métrica de otimização |
|-----------|---------------|----|-----------------------|
| Random Forest | SMOTE | StratifiedKFold (5) | `precision` |
| XGBoost (Gradient Booster) | SMOTE | StratifiedKFold (5) | `precision` |

Hiperparâmetros foram ajustados com `GridSearchCV`:
- **Random Forest**: `n_estimators` [100, 200], `max_depth` [None, 10, 20], `min_samples_split` [2, 5], `min_samples_leaf` [1, 2].
- **XGBoost**: learning rate, número de árvores, profundidade, subsample, colsample.



## 11. Avaliação de desempenho
| Métrica (teste) | Random Forest | XGBoost |
|-----------------|---------------|---------|
| ROC AUC | 0.9107 | 0.8908 |
| Brier Score | 0.0524 | 0.0703 |
| Precisão (classe 1) | **0.503** | 0.500 |
| Recall (classe 1) | **0.689** | 0.656 |
| F1-score (classe 1) | **0.582** | 0.567 |
| Acurácia global | 0.930 | 0.931 |

**Interpretação**  
A ligeira vantagem do XGBoost em métricas probabilísticas (ROC AUC e Brier) não compensou o melhor equilíbrio entre recall e precisão do Random Forest. Como a prioridade do negócio é identificar o maior número possível de potenciais inadimplentes sem aumentar falsos positivos, o **Random Forest** foi escolhido.


## 12. Implementação final de previsões
1. **Treino** do `best_rf` no conjunto de desenvolvimento completo.  
2. **Processamento da base `base_pagamentos_teste.csv`** com a função `processar_dados_para_modelo`, garantindo mesmo esquema de colunas.  
3. **Geração das probabilidades** via `predict_proba`.  
4. **Criação de `submissao_case.csv`** com `ID_CLIENTE`, `SAFRA_REF` e `PROBABILIDADE_INADIMPLENCIA`.  
5. Salvamento do arquivo em `output/`, no caminho definido por `config.yaml`.

---