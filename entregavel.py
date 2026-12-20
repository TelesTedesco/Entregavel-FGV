import html
import json
import re
import numpy as np
from sentence_transformers import SentenceTransformer

# Carregando e limpando as notícias do arquivo JSON

with open("noticias_brutas.json", "r", encoding = "utf-8") as arquivo:
    noticias = json.load(arquivo)

print("Arquivo carregado com sucesso!")

print("Total de notícias:", len(noticias))


def limpar_texto(texto):

    if not isinstance(texto, str):
        return ""

    texto = html.unescape(texto)

    texto = re.sub(r"<[^>]+>", " ", texto)

    texto = re.sub(r"http\S+|www\S+", "", texto)

    texto = re.sub(r"[^\w\sÀ-ÿ.,!?;:()-]", "", texto)

    texto = re.sub(r"\s+", " ", texto).strip()

    return texto


# Definindo os campos utilizados para extração de texto

campos_utilizados = ["id", "titulo", "texto", "categoria", "data", "fonte"]


def extrair_texto(item):

    if not isinstance(item, dict):
        return ""

    for campo in campos_utilizados:

        for chave, valor in item.items():

            if chave.lower() == campo:

                if isinstance(valor, str) and valor.strip():
                    return limpar_texto(valor)


# Extraindo e limpando o conteúdo das notícias

for item in noticias:

    item["conteudo_limpo"] = extrair_texto(item)


textos_validos = [item["conteudo_limpo"] for item in noticias if item["conteudo_limpo"]]

print("\nTextos encontrados:", len(textos_validos))

# Utilizando o modelo de embeddings para gerar vetores das notícias

print("\nCarregando modelo...")

modelo = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

if not textos_validos:

    raise ValueError(
        "Nenhum texto foi encontrado. " "Verifique a estrutura de noticias_brutas.json."
    )


embeddings = modelo.encode(
    textos_validos, batch_size = 32, show_progress_bar = True, normalize_embeddings = True
)

indice = 0

for item in noticias:

    if item["conteudo_limpo"]:

        item["embedding"] = embeddings[indice].tolist()

        indice += 1

    else:

        item["embedding"] = None

if isinstance(noticias, list):

    resultado = noticias

else:

    resultado = noticias

    for chave, valor in noticias.items():

        if isinstance(valor, list) and len(valor) > 0:
            if isinstance(valor[0], dict):
                resultado[chave] = noticias
                break

    else:
        resultado = noticias


with open("dados_limpos.json", "w", encoding = "utf-8") as arquivo:

    json.dump(resultado, arquivo, ensure_ascii = False, indent = 4)

vetorizadas = [item for item in noticias if item.get("embedding") is not None]

print("\n========== RESULTADOS ==========")

print("Total de notícias:", len(noticias))

print("Textos encontrados:", len(textos_validos))

print("Notícias vetorizadas:", len(vetorizadas))

if vetorizadas:

    print("Dimensões dos vetores:", len(vetorizadas[0]["embedding"]))

print("\nArquivo dados_limpos.json salvo!")
