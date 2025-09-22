import pandas as pd
from collections import defaultdict

# ===============================
# Função de Treinamento
# ===============================
def TreinaNaiveBayes(dados_treino, classe_alvo='Play', alpha=1):
    """
    Treina o classificador Naive Bayes a partir dos dados de treino.
    Usa a suavização de Laplace (alpha) para evitar probabilidades zero.
    """
    p_prior = {} # Probabilidades a priori das classes
    p_condicional = defaultdict(lambda: defaultdict(dict)) # Probabilidades condicionais P(atributo=valor | classe)

    total_exemplos = len(dados_treino)
    classes = set(dados_treino[classe_alvo]) # Conjunto de classes (Yes\No)

    # Probabilidades a priori (frequencia relativa de cada classe)
    for c in classes:
        count_c = sum(dados_treino[classe_alvo] == c)
        p_prior[c] = count_c / total_exemplos

    # Probabilidades condicionais
    atributos = [col for col in dados_treino.columns if col != classe_alvo]

    for c in classes:
        exemplos_c = dados_treino[dados_treino[classe_alvo] == c]
        Nc = len(exemplos_c) # Número de exemplos da classe c
        for a in atributos:
            valores = dados_treino[a].unique() # Todos os valores possíveis do atributo a
            V = len(valores) # Número de valores distintos do atributo a
            for v in valores:
                # Contagem de exemplos em que atributo=a e classe=c
                count_avc = sum(exemplos_c[a] == v)
                # Probabalidade condicional com suavização de Laplace
                p_condicional[a][v][c] = (count_avc + alpha) / (Nc + alpha * V)

    return p_prior, p_condicional

# ===============================
# Função de Classificação
# ===============================
def ClassificaNaiveBayes(p_prior, p_condicional, exemplo_novo):
    """
    Classifica um exemplo novo com base nas probabilidades calculadas.
    Retorna a classe com maior probabilidade (classe predita).
    """
    melhor_probabilidade = 0
    classe_predita = None

    # Para cada classe, calcula P(classe) * P(atributos|classe)
    for c in p_prior:
        prob_classe = p_prior[c]
        for a, valor in exemplo_novo.items():
            # Se o atributo/valor existe na tabela, usa a probabilidade.
            # Caso contrário, assume uma probabilidade muito pequena (1e-6) para não zerar o cálculo.
            if a in p_condicional and valor in p_condicional[a]:
                prob_cond = p_condicional[a][valor].get(c, 1e-6)
            else:
                prob_cond = 1e-6
            prob_classe *= prob_cond
        # Mantém a classe com maior probabilidade
        if prob_classe > melhor_probabilidade:
            melhor_probabilidade = prob_classe
            classe_predita = c

    return classe_predita

# ===============================
# Avaliação de desempenho
# ===============================
def AvaliaDesempenho(y_true, y_pred, classe_positiva='Yes'):
    """
    Calcula métricas de desempenho:
    -- Acurácia: proporção de acertos
    -- Sensibilidade (Recall): proporção de positivos corretamente identificados (capacidade de prever a classe positiva).
    -- Especificidade: proporção de negativos corretamente identificados (capacidade de prever corretamente a classe negativa).
    """
    TP = sum(yt==classe_positiva and yp==classe_positiva for yt, yp in zip(y_true, y_pred))
    TN = sum(yt!=classe_positiva and yp!=classe_positiva for yt, yp in zip(y_true, y_pred))
    FP = sum(yt!=classe_positiva and yp==classe_positiva for yt, yp in zip(y_true, y_pred))
    FN = sum(yt==classe_positiva and yp!=classe_positiva for yt, yp in zip(y_true, y_pred))

    acuracia = (TP + TN) / len(y_true)
    sensibilidade = TP / (TP + FN) if (TP + FN) > 0 else 0
    especificidade = TN / (TN + FP) if (TN + FP) > 0 else 0

    return acuracia, sensibilidade, especificidade

# ===============================
# Programa principal
# ===============================
if __name__ == "__main__":
    # 1. Carregar dataset
    df = pd.read_csv("play_tennis_dataset.csv")

    # Garantir consistência nos valores da classe
    df['Play'] = df['Play'].astype(str)

    # 2. Selecionar atributos (INCLUINDO Day)
    atributos_modelo = ['Day', 'Outlook', 'Temperature', 'Humidity', 'Wind']

    # 3. Divisão treino/teste (70/30)
    df_treino = df.sample(frac=0.7, random_state=42)
    df_teste = df.drop(df_treino.index)

    # 4. Treinar
    p_prior, p_condicional = TreinaNaiveBayes(df_treino[atributos_modelo + ['Play']], classe_alvo='Play')

    # 5. Classificar
    y_true = df_teste['Play'].tolist()
    y_pred = []

    for _, row in df_teste.iterrows():
        exemplo = {a: row[a] for a in atributos_modelo}
        pred = ClassificaNaiveBayes(p_prior, p_condicional, exemplo)
        y_pred.append(pred)

    # 6. Avaliar desempenho
    acuracia, sensibilidade, especificidade = AvaliaDesempenho(y_true, y_pred, classe_positiva='Yes')
    print(f"Acurácia: {acuracia:.3f}")
    print(f"Sensibilidade (Yes): {sensibilidade:.3f}")
    print(f"Especificidade (No): {especificidade:.3f}")

    # 7. Classificar novo exemplo
    novo_exemplo = {
        'Day': 'D15',
        'Outlook': 'Sunny',
        'Temperature': 'Cool',
        'Humidity': 'High',
        'Wind': 'Strong'
    }

    predicao_novo = ClassificaNaiveBayes(p_prior, p_condicional, novo_exemplo)
    print("\nNovo exemplo:", novo_exemplo)
    print("Classe predita:", predicao_novo)

    # Exemplo que deve resultar em "No"
    novo_exemplo2 = {
        "Day": "D13",
        "Outlook": "Rainy",
        "Temperature": "Cool",
        "Humidity": "High",
        "Wind": "Strong"
    }

    classe_predita2 = ClassificaNaiveBayes(p_prior, p_condicional, novo_exemplo2)
    print("\nNovo exemplo:", novo_exemplo2)
    print("Classe predita:", classe_predita2)


