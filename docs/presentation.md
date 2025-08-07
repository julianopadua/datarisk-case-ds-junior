---
marp: true
theme: dark
paginate: true
size: 16:9
header: 'Case DS Júnior 2025 · Datarisk'
footer: '09/07/2025'
---

# Previsão de Inadimplência de Cobranças
**Datarisk · Projeto Técnico**  

---

## Contexto e Objetivos

- **Desafio**: prever a probabilidade de atraso ≥ 5 dias em cobranças mensais  
- **Bases**: cadastro, informações mensais, histórico de pagamentos (desenvolvimento) e pagamentos de teste  
- **Objetivo**: gerar uma estimativa de _probabilidade de inadimplência_ (valor entre 0 e 1)  
- **Fluxo**: EDA → engenharia de atributos → modelagem comparativa (RFC vs XGBoost) → avaliação

---

## 1. Importação e EDA Inicial

```python
import pandas as pd
from utils import load_config

paths, config = load_config()
cad = pd.read_csv(paths["base_cadastral"])
info = pd.read_csv(paths["base_info"])
dev  = pd.read_csv(paths["base_dev"])
test = pd.read_csv(paths["base_test"])
```

* Dimensões, tipos, valores nulos e estatísticas básicas
* Criação da variável alvo `INADIMPLENTE` (atraso ≥ 5 dias)

---

## 2. Engenharia de Atributos

### 2.1 Binning de Variáveis Contínuas  
* **Valor a Pagar** → R\$ 0–10 k, 10–25 k, …, 250 k+  
* **Renda Mês Anterior** → 0–2 k, 2–5 k, …, 50 k+  
* **Peso da Cobrança** (valor / renda) → 0–0,05, 0,05–0,10, …, 10+  

> A discretização facilita a interpretação, ameniza a influência de outliers e permite ao modelo capturar não-linearidades.
---
### 2.2 Variáveis Categóricas Derivadas  
* **Tipo de Cliente**  
  * Derivada de `flag_pf`:  
    * `1` → Pessoa Física (PF)  
    * `0` → Pessoa Jurídica (PJ)  
    * `NaN` → “Indefinido” (assumido como nova categoria para evitar perda de informação)  
* **Região**  
  * Criada a partir do **DDD** usando mapeamento oficial ANATEL → `Norte`, `Nordeste`, `Centro-Oeste`, `Sudeste`, `Sul`.    

> A normalização de nulos em `flag_pf` preserva a amostra, enquanto a variável de região incorpora contexto geográfico ao modelo.


---
## 3. Distribuição por Porte


<img src="../img/taxa_inadimplencia_porte.png" width="70%">


---

## 4. Distribuição por Segmento Industrial

<img src="../img/taxa_inadimplencia_segmento_industrial.png" width="70%">

---

## 5. Distribuição por Tipo de Cliente
<img src="../img/taxa_inadimplencia_tipo_cliente.png" width="70%">


---

## 6. Distribuição por Faixa de Valor a Pagar

<img src="../img/taxa_inadimplencia_faixa_valor_a_pagar.png" width="70%">



---

## 7. Distribuição por Faixa de Renda Mês Anterior

<img src="../img/taxa_inadimplencia_faixa_renda_mes_anterior.png" width="70%">

---

## 8. Distribuição por Faixa de Peso da Cobrança
<img src="../img/taxa_inadimplencia_faixa_peso_cobranca.png" width="70%">



---

## 9. Distribuição por UF
<img src="../img/taxa_inadimplencia_uf.png" width="70%">



---

## 10. Distribuição por Região
<img src="../img/taxa_inadimplencia_regiao_ddd.png" width="70%">

---

## Insights dos Histogramas

* **Porte** – Pequenas empresas concentram ~9 % de inadimplência; grandes ficam em ~5–6 %.  
* **Segmento** – Serviços exibem maior risco, seguidos de Indústria; Comércio é o meno​r.  
* **Tipo de cliente** – PF (≈ 20 %) é quase 3 × mais inadimplente que PJ (≈ 7 %).  
* **Valor a Pagar** – Extremidades críticas:  
  * 0–10 k → **37 %**  
  * 250 k+ → **32 %**  
  * Faixas intermediárias ≤ 5 %.  
* **Renda anterior** – Relação inversa clara: renda sobe ⇒ risco cai (50 k+ ≈ 6 %).  

---

* **Peso da cobrança** – Comprometimento elevado eleva risco (≥ 10 × renda → **36 %**).  
* **UF** – Alta variabilidade; RR chega a 75 %, PB a 0 % (poucas amostras → cautela).  
* **Região** – Centro-Oeste (12,6 %) e Norte (11,3 %) lideram; Sul é o mais adimplente (4,5 %).

> **Síntese**  
> - O risco de inadimplência é maior entre clientes de **menor porte, menor renda** e **alto peso relativo da dívida**.  
> - **Segmento, tipo de cliente e localização** adicionam poder de discriminação.  
> - Esses achados orientam a engenharia de atributos, ajudam a lidar com desbalanceamentos e alertam para possíveis vieses regionais ou socioeconômicos nos modelos.

---

## 11 - Pré-processamento de Dados  

*Objetivo: entregar aos modelos apenas variáveis informativas, sem vazamento de resposta e com distribuições comparáveis.*

---

### Correlação com `INADIMPLENTE`

* Construímos **dummies** (`drop_first=True`) para cada categoria e
  preenchemos nulos numéricos pela **mediana**.  
* Calculamos a correlação de **todas** as features com a variável-alvo
  e ranqueamos por ‖corr‖.

| Destaques | Sinal | Leitura |
|-----------|-------|---------|
| `VALOR_A_PAGAR`, `RENDA_MES_ANTERIOR` | – | maiores valores → menor risco |
| `SEGMENTO_INDUSTRIAL_Serviços` | + | setor com maior inadimplência |
| `PORTE_PEQUENO` | + | empresas menores, risco maior |
| Regiões Norte / Nordeste | + | efeito geográfico visível |

---
### Seleção / Remoção de Colunas

| Coluna removida | Razão principal |
|-----------------|-----------------|
| `ID_CLIENTE` | Identificador, sem valor preditivo |
| `DATA_PAGAMENTO`, `ATRASO` | **Pós-evento** → vazariam o alvo |
| `DATA_*` brutas | Transformadas em *features* de tempo, não entram cruas |
| `FLAG_PF` | Redundante (já temos `TIPO_CLIENTE`) |
| `DDD`, `UF` | Alta cardinalidade; usamos `REGIAO_DDD` agregada |
| Faixas derivadas (`FAIXA_*`) | Manter variáveis contínuas evita multicolinearidade nas árvores |

---

### Tratamento de Nulos & Variáveis Numéricas

* **Mediana** para `VALOR_A_PAGAR`, `RENDA_MES_ANTERIOR`,
  `NO_FUNCIONARIOS` → robusta a outliers.  
* Recalculo de PESO_COBRANCA substituindo `inf/NaN` por 0.  
* Categóricas normalizadas para *string* e preenchidas com
  **“Desconhecido”** para evitar falhas no `OneHotEncoder`.

---

### Por que **não** usamos as faixas nos modelos de árvore 

* **XGBoost** e **Random Forest** capturam *splits* ótimos
  internamente → perdem informação se discretizarmos antes.  
* Manter as variáveis contínuas preserva:
  * Gradientes mais precisos (XGB)  
  * Maior profundidade de corte (RF)  
* As faixas continuam úteis na **EDA** e em relatórios de risco,
  mas ficam **fora da matriz de treino** das árvores.

> Resultado: menos colunas, menor sparsidade e
> ganho de poder preditivo sem inflar multicolinearidade.

---

## 12. Modelos Comparados

Ambos os algoritmos compartilham o **mesmo pipeline**  
&nbsp;&nbsp;➔ pré-processamento&nbsp;&nbsp;·&nbsp;&nbsp;SMOTE&nbsp;&nbsp;·&nbsp;&nbsp;Grid-Search ( _precision_ )  
&nbsp;&nbsp;➔ limiar ajustado para **precisão ≥ 50 %** na classe de inadimplentes.

| Algoritmo | Árvores | Boosting | Interpretação |
|-----------|---------|----------|---------------|
| **Random Forest** | ✓ | – | Ensemble de árvores independentes |
| **XGBoost**       | ✓ | ✓ | Árvores em série, gradiente & regularização |

---

## 13. Random Forest – Resultados de Teste  

| Métrica | Valor |
|---------|-------|
| **ROC AUC** | **0.911** |
| **Brier Score** | 0.052 |
| **Threshold** (prec ≥ 0.5) | 0.468 |

| Classe | Precision | Recall | F1 |
|--------|-----------|--------|----|
| 0 – Pago | **0.976** | 0.949 | 0.962 |
| 1 – Inadimplente | 0.503 | **0.689** | 0.582 |

---
<div style="text-align:center;">
  <img src="../img/confusion_rf.png" width="60%">
</div>

*Maior **recall** (69 %) – captura a maioria dos inadimplentes, com custo de mais falsos positivos.*

---

## 14. XGBoost – Resultados de Teste  

| Métrica | Valor |
|---------|-------|
| **ROC AUC** | **0.891** |
| **Brier Score** | 0.070 |
| **Threshold** (prec ≥ 0.5) | 0.556 |

| Classe | Precision | Recall | F1 |
|--------|-----------|--------|----|
| 0 – Pago | **0.973** | 0.950 | 0.962 |
| 1 – Inadimplente | **0.500** | 0.656 | 0.567 |

---

<div style="text-align:center;">
  <img src="../img/confusion_xgb.png" width="60%">
</div>

*Limiar mais alto ➔ modelo **conservador**: menos alertas, ligeiro sacrifício de recall.*

---

## 15. Comparativo & Escolha  

|                     | Random Forest | XGBoost |
|---------------------|--------------|---------|
| **ROC AUC**         | **0.911** | 0.891 |
| **Brier Score**     | **0.052** | 0.070 |
| **Recall (classe 1)** | **0.689** | 0.656 |
| **Precision (classe 1)** | 0.503 | **0.500** (≈) |
| **F1 (classe 1)**   | **0.582** | 0.567 |
| **Tempo de treino** | ⏤ menor | ⏤ maior |

---
**Decisão:**  
> Selecionamos o **Random Forest** como modelo de produção, pois entrega melhor **separabilidade global** (AUC), melhores **probabilidades calibradas** (Brier) e maior **recall** – atributo crítico para reduzir perdas financeiras.
