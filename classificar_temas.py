import html
import json
import re

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

with open("dados_limpos.json", "r", encoding = "utf-8") as arquivo:
    dados = pd.DataFrame(json.load(arquivo)) 


def limpar_texto(texto):

    if not isinstance(texto, str):
        return ""

    texto = html.unescape(texto)

    texto = re.sub(r"<[^>]+>", " ", texto)

    texto = re.sub(r"http\S+|www\S+", "", texto)

    texto = re.sub(r"[^\w\sÀ-ÿ.,!?;:()-]", "", texto)

    texto = re.sub(r"\s+", " ", texto).strip()

    return texto


dados["texto_limpo"] = dados["texto"].apply(limpar_texto)
dados["texto_completo"] = (
    dados["titulo"].fillna("") + " " + dados["texto_limpo"]
).str.strip()

dados_train = dados[dados["categoria"].notna()].copy()
dados_pred = dados[dados["categoria"].isna()].copy()

X = dados_train["texto_completo"]
Y = dados_train["categoria"]

model = Pipeline(
    [
        ("tfidf", TfidfVectorizer(ngram_range = (1, 2), sublinear_tf = True)),
        ("clf", LinearSVC(random_state = 42, dual = "auto")),
    ]
)

validacao = StratifiedKFold(n_splits = 5, shuffle = True, random_state = 42)
precisao = cross_val_score(model, X, Y, cv = validacao, scoring = "accuracy")
print(
    f"LinearSVC | Precisão: {precisao.mean():.2%} (Desvio-Padrão: {precisao.std():.2%})"
)

model.fit(X, Y)
previsao = model.predict(dados_pred["texto_completo"])

resultado = (
    pd.DataFrame({"id": dados_pred["id"].values, "categoria_prevista": previsao})
    .sort_values("id")
    .reset_index(drop = True)
)

resultado.to_csv("previsoes.csv", index = False, encoding = "utf-8")
