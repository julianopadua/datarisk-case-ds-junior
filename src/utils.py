import os
import yaml
import inspect
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.ticker as mtick
import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report



mapa_df_metadado = {
    "df_cad": "base-cadastral",
    "df_info": "base-info",
    "df_dev": "base-pagamentos-desenvolvimento",
    "df_test": "base-pagamentos-teste"
}


metadados = {
    "base-cadastral": {
        "ID_CLIENTE": {
            "descricao": "Identificador único do cliente",
            "tipo": "chave primária (numérica)"
        },
        "DATA_CADASTRO": {
            "descricao": "Data de cadastro no sistema",
            "tipo": "temporal"
        },
        "DDD": {
            "descricao": "Código de área do telefone",
            "tipo": "quantitativa discreta"
        },
        "FLAG_PF": {
            "descricao": "Indica se o cliente é pessoa física ('X') ou jurídica (NaN)",
            "tipo": "qualitativa nominal"
        },
        "SEGMENTO_INDUSTRIAL": {
            "descricao": "Setor de atuação da empresa",
            "tipo": "qualitativa nominal"
        },
        "DOMINIO_EMAIL": {
            "descricao": "Domínio do e-mail cadastrado",
            "tipo": "qualitativa nominal"
        },
        "PORTE": {
            "descricao": "Porte da empresa",
            "tipo": "qualitativa ordinal"
        },
        "CEP_2_DIG": {
            "descricao": "Dois primeiros dígitos do CEP",
            "tipo": "quantitativa discreta"
        }
    },

    "base-info": {
        "ID_CLIENTE": {
            "descricao": "Identificador único do cliente",
            "tipo": "chave primária (relacional)"
        },
        "SAFRA_REF": {
            "descricao": "Mês de referência da amostra",
            "tipo": "temporal (mensal)"
        },
        "RENDA_MES_ANTERIOR": {
            "descricao": "Renda ou faturamento declarado pelo cliente no fim do mês anterior",
            "tipo": "quantitativa contínua"
        },
        "NO_FUNCIONARIOS": {
            "descricao": "Número de funcionários reportado no fim do mês anterior",
            "tipo": "quantitativa discreta"
        }
    },

    "base-pagamentos-desenvolvimento": {
        "ID_CLIENTE": {
            "descricao": "Identificador do cliente",
            "tipo": "chave relacional"
        },
        "SAFRA_REF": {
            "descricao": "Mês de referência da cobrança",
            "tipo": "temporal"
        },
        "DATA_EMISSAO_DOCUMENTO": {
            "descricao": "Data de emissão da nota de crédito",
            "tipo": "temporal"
        },
        "DATA_VENCIMENTO": {
            "descricao": "Data limite para pagamento",
            "tipo": "temporal"
        },
        "DATA_PAGAMENTO": {
            "descricao": "Data em que o cliente realizou o pagamento",
            "tipo": "temporal"
        },
        "VALOR_A_PAGAR": {
            "descricao": "Valor total da nota emitida para o cliente",
            "tipo": "quantitativa contínua"
        },
        "TAXA": {
            "descricao": "Taxa de juros cobrada no empréstimo",
            "tipo": "quantitativa contínua"
        }
    },

    "base-pagamentos-teste": {
        "ID_CLIENTE": {
            "descricao": "Identificador do cliente",
            "tipo": "chave relacional"
        },
        "SAFRA_REF": {
            "descricao": "Mês de referência da cobrança",
            "tipo": "temporal"
        },
        "DATA_EMISSAO_DOCUMENTO": {
            "descricao": "Data de emissão da nota de crédito",
            "tipo": "temporal"
        },
        "DATA_VENCIMENTO": {
            "descricao": "Data limite para pagamento",
            "tipo": "temporal"
        },
        "VALOR_A_PAGAR": {
            "descricao": "Valor total da nota emitida para o cliente",
            "tipo": "quantitativa contínua"
        },
        "TAXA": {
            "descricao": "Taxa de juros cobrada no empréstimo",
            "tipo": "quantitativa contínua"
        }
    }
}



def load_config():
    """Load config.yaml and build absolute paths."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(script_dir, "..", "config.yaml")

    with open(config_path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    # Construção de paths absolutos
    paths = {
        "script_dir": script_dir,
        "data_raw": os.path.join(script_dir, config["paths"]["data_raw"]),
        "output": os.path.join(script_dir, config["paths"]["output"]),
        "img": os.path.join(script_dir, config["paths"]["img"]),
        "base_cadastral": os.path.join(script_dir, config["paths"]["data_raw"], config["files"]["base_cadastral"]),
        "base_info": os.path.join(script_dir, config["paths"]["data_raw"], config["files"]["base_info"]),
        "base_dev": os.path.join(script_dir, config["paths"]["data_raw"], config["files"]["base_dev"]),
        "base_test": os.path.join(script_dir, config["paths"]["data_raw"], config["files"]["base_test"]),
        "submission": os.path.join(script_dir, config["paths"]["output"], config["files"]["submission"]),
    }

    # Cria pastas de output se necessário
    os.makedirs(paths["output"], exist_ok=True)

    return paths, config

def eda_basica(df, nome_df=None):
    """
    Realiza uma análise exploratória básica de qualquer DataFrame.
    Exibe dimensões, tipos, nulos, únicos, amostra, estatísticas e descrições das variáveis.
    """
    # Detecta o nome da variável que está sendo passada
    frame = inspect.currentframe()
    caller_locals = frame.f_back.f_locals
    nome_variavel = [var for var in caller_locals if caller_locals[var] is df]
    nome_variavel = nome_variavel[0] if nome_variavel else "DataFrame"

    # Nome opcional para exibição
    nome_df = nome_df or nome_variavel

    print("=" * 60)
    print(f"EDA Básica: {nome_df}")
    print("=" * 60)

    print("\nDimensões:")
    print(f"- Linhas: {df.shape[0]}")
    print(f"- Colunas: {df.shape[1]}")

    print("\nTipos de Dados:")
    print(df.dtypes.value_counts())

    print("\nPorcentagem de Valores Nulos:")
    nulos = (df.isnull().sum() / df.shape[0]) * 100
    nulos = nulos[nulos > 0].sort_values(ascending=False).round(2)
    if nulos.empty:
        print("Nenhum valor nulo encontrado.")
    else:
        print(nulos)

    print("\nValores Únicos por Coluna:")
    print(df.nunique().sort_values())

    print("\nPrimeiras Linhas:")
    display(df.head())

    print("\nEstatísticas Descritivas (variáveis numéricas):")
    variaveis_numericas = df.select_dtypes(include=["number"]).columns
    variaveis_para_descrever = [col for col in variaveis_numericas if col.upper() != "ID_CLIENTE"]

    if variaveis_para_descrever:
        display(df[variaveis_para_descrever].describe().transpose().round(2))
    else:
        print("Nenhuma variável numérica relevante para descrever.")


    nome_metadado = mapa_df_metadado.get(nome_variavel)

    if nome_metadado and nome_metadado in metadados:
        print("\nDescrição das Variáveis:")
        for coluna in df.columns:
            meta = metadados[nome_metadado].get(coluna)
            if meta:
                print(f"- {coluna} | {meta['tipo']}: {meta['descricao']}")
            else:
                print(f"- {coluna}: descrição não disponível")
    else:
        print("\nAviso: Metadado correspondente não encontrado.")


def taxa_inadimplencia_por_categoria(df, categoria, paths=None, plotar=True, salvar=True):
    """
    Calcula e plota a taxa de inadimplência por categoria.

    Parâmetros:
    - df: DataFrame com a variável INADIMPLENTE
    - categoria: nome da coluna categórica a ser analisada
    - paths: (opcional) dicionário de caminhos carregado com load_config. Se None, é carregado automaticamente.
    - plotar: se True, exibe o gráfico na tela
    - salvar: se True, salva o gráfico em paths["img"]

    Retorna:
    - DataFrame com total, inadimplências e taxa (%)
    """
    if paths is None:
        paths, _ = load_config()

    grupo = df.groupby(categoria, observed=True)['INADIMPLENTE'].agg(['count', 'sum'])
    grupo['taxa_inadimplencia'] = 100 * grupo['sum'] / grupo['count']
    grupo = grupo.rename(columns={
        'count': 'Total Cobranças',
        'sum': 'Inadimplências'
    })
    grupo = grupo.sort_values('taxa_inadimplencia', ascending=False).round(2)

    if plotar or salvar:
        plt.figure(figsize=(10, 6))
        sns.barplot(
            data=grupo.reset_index(),
            x=categoria,
            y='taxa_inadimplencia',
            hue=categoria,
            palette='viridis',
            legend=False
        )
        plt.title(f"Taxa de Inadimplência por {categoria.replace('_', ' ').title()}")
        plt.ylabel('Taxa de Inadimplência (%)')
        plt.xlabel(categoria)
        plt.xticks(rotation=45)
        plt.grid(axis='y', linestyle='--', alpha=0.3)
        plt.tight_layout()

        if salvar:
            nome_arquivo = f"taxa_inadimplencia_{categoria}.png".lower()
            caminho_arquivo = os.path.join(paths["img"], nome_arquivo)
            plt.savefig(caminho_arquivo)

        if plotar:
            plt.show()
        else:
            plt.close()

    return grupo


def plotar_confusion_matrix(y_true, y_pred, threshold, modelo_nome, paths, salvar_como):
    """
    Gera, salva e exibe a matriz de confusão e o classification report.

    Parâmetros:
    - y_true: valores reais da variável alvo
    - y_pred: predições binárias
    - threshold: limiar usado na predição
    - modelo_nome: nome do modelo (ex: 'Random Forest', 'XGBoost')
    - paths: dicionário de paths (inclui paths["img"])
    - salvar_como: nome do arquivo de imagem a ser salvo (ex: 'confusion_rf.png')
    """

    # Matriz de confusão
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=["Pago", "Inadimplente"],
                yticklabels=["Pago", "Inadimplente"])
    plt.title(f"Matriz de Confusão – {modelo_nome} (thr={threshold:.3f})")
    plt.xlabel("Previsto")
    plt.ylabel("Real")
    plt.tight_layout()

    # Salva imagem
    path_img = os.path.join(paths["img"], salvar_como)
    plt.savefig(path_img)
    plt.show()

    # Relatório de classificação
    print(classification_report(y_true, y_pred, digits=3))

def processar_dados_para_modelo(df, df_info, df_cad):
    """Aplica merges, engenharia de atributos e pré-processamento de dados para uso no modelo."""
    df = df.copy()

    # Conversão de datas
    df['DATA_VENCIMENTO'] = pd.to_datetime(df['DATA_VENCIMENTO'], errors='coerce')
    df['DATA_EMISSAO_DOCUMENTO'] = pd.to_datetime(df['DATA_EMISSAO_DOCUMENTO'], errors='coerce')

    # Merge com info mensal e cadastro fixo
    df = df.merge(
        df_info[['ID_CLIENTE', 'SAFRA_REF', 'RENDA_MES_ANTERIOR', 'NO_FUNCIONARIOS']],
        on=['ID_CLIENTE', 'SAFRA_REF'],
        how='left'
    )
    df = df.merge(
        df_cad[['ID_CLIENTE', 'PORTE', 'SEGMENTO_INDUSTRIAL', 'FLAG_PF', 'DDD']],
        on='ID_CLIENTE',
        how='left'
    )

    # Variável TIPO_CLIENTE
    df['TIPO_CLIENTE'] = df['FLAG_PF'].apply(lambda x: 'PF' if x == 'X' else 'PJ')

    # Mapeamento DDD → UF
    ddd_estado = {
        '68': 'AC', '96': 'AP', '92': 'AM', '97': 'AM', '69': 'RO', '95': 'RR', '63': 'TO',
        '82': 'AL', '71': 'BA', '73': 'BA', '74': 'BA', '75': 'BA', '77': 'BA',
        '85': 'CE', '88': 'CE', '98': 'MA', '99': 'MA', '83': 'PB', '81': 'PE', '87': 'PE',
        '86': 'PI', '89': 'PI', '84': 'RN', '79': 'SE',
        '61': 'DF', '62': 'GO', '64': 'GO', '65': 'MT', '66': 'MT', '67': 'MS',
        '27': 'ES', '28': 'ES', '31': 'MG', '32': 'MG', '33': 'MG', '34': 'MG', '35': 'MG',
        '37': 'MG', '38': 'MG', '21': 'RJ', '22': 'RJ', '24': 'RJ', '11': 'SP', '12': 'SP',
        '13': 'SP', '14': 'SP', '15': 'SP', '16': 'SP', '17': 'SP', '18': 'SP', '19': 'SP',
        '41': 'PR', '42': 'PR', '43': 'PR', '44': 'PR', '45': 'PR', '46': 'PR',
        '51': 'RS', '53': 'RS', '54': 'RS', '55': 'RS', '47': 'SC', '48': 'SC', '49': 'SC',
    }

    df['UF'] = df['DDD'].map(ddd_estado)

    # Mapeamento UF → REGIAO
    mapa_regiao = {
        'AC':'Norte','AP':'Norte','AM':'Norte','PA':'Norte','RO':'Norte','RR':'Norte','TO':'Norte',
        'AL':'Nordeste','BA':'Nordeste','CE':'Nordeste','MA':'Nordeste','PB':'Nordeste','PE':'Nordeste',
        'PI':'Nordeste','RN':'Nordeste','SE':'Nordeste',
        'DF':'Centro-Oeste','GO':'Centro-Oeste','MT':'Centro-Oeste','MS':'Centro-Oeste',
        'ES':'Sudeste','MG':'Sudeste','RJ':'Sudeste','SP':'Sudeste',
        'PR':'Sul','RS':'Sul','SC':'Sul'
    }

    df['REGIAO_DDD'] = df['UF'].map(mapa_regiao).fillna('Desconhecido')

    # Preenchimento de nulos (numéricos)
    df['RENDA_MES_ANTERIOR'] = df['RENDA_MES_ANTERIOR'].fillna(df['RENDA_MES_ANTERIOR'].median())
    df['NO_FUNCIONARIOS'] = df['NO_FUNCIONARIOS'].fillna(df['NO_FUNCIONARIOS'].median())
    df['VALOR_A_PAGAR'] = df['VALOR_A_PAGAR'].fillna(df['VALOR_A_PAGAR'].median())

    # Recalcular PESO_COBRANCA
    df['PESO_COBRANCA'] = df['VALOR_A_PAGAR'] / df['RENDA_MES_ANTERIOR']
    df['PESO_COBRANCA'] = df['PESO_COBRANCA'].replace([np.inf, -np.inf], np.nan).fillna(0)

    # Preenchimento de nulos (categóricos) como string
    for col in ['PORTE', 'SEGMENTO_INDUSTRIAL', 'TIPO_CLIENTE', 'REGIAO_DDD']:
        df[col] = df[col].astype(str).fillna('Desconhecido')

    # Dropa colunas auxiliares não utilizadas no modelo
    df.drop(columns=['FLAG_PF', 'UF', 'DDD'], inplace=True, errors='ignore')
    # Garantia final
    assert df.isnull().sum().sum() == 0, "Ainda há nulos na base processada!"

    return df
