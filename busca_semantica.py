import json
import numpy as np
from sentence_transformers import SentenceTransformer

# Carregamento dos dados limpos do arquivo JSON
with open("dados_limpos.json", "r", encoding = "utf-8") as arquivo:
    dados = json.load(arquivo)

if isinstance(dados, list):
    noticias = dados
elif isinstance(dados, dict):
    noticias = next(
        (
            valor
            for valor in dados.values()
            if isinstance(valor, list) and valor and isinstance(valor[0], dict)
        ),
        [],
    )
else:
    noticias = []

if not noticias:
    raise ValueError("Nenhuma notícia foi encontrada no arquivo.")

# Carregamento do modelo de embeddings

modelo = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

# Preparação de artigos

artigos_validos = []

for noticia in noticias:
    texto = noticia.get("conteudo_limpo")

    if not isinstance(texto, str) or not texto.strip():
        continue

    artigo = noticia.copy()

    # Gera o embedding caso ele ainda não exista
    embedding = artigo.get("embedding")

    if not isinstance(embedding, list) or not embedding:
        embedding = modelo.encode(texto, normalize_embeddings = True).tolist()

    artigo["embedding"] = embedding
    artigos_validos.append(artigo)

if not artigos_validos:
    raise ValueError(
        "Nenhum artigo possui conteúdo_limpo válido. "
        "Verifique a etapa de limpeza dos dados."
    )

# Organização de vetores

vetores = np.array([artigo["embedding"] for artigo in artigos_validos], dtype=float)

# Normaliza os vetores para calcular similaridade do cosseno

normas = np.linalg.norm(vetores, axis = 1, keepdims = True)

if np.any(normas == 0):
    raise ValueError("Foi encontrado um embedding com norma zero.")

vetores = vetores / normas


# Função de busca semântica
def buscar_noticias(consulta, quantidade=3):

    # Transforma a consulta em um vetor
    vetor_consulta = modelo.encode(consulta, normalize_embeddings = True)

    # Calcula a similaridade do cosseno
    scores = np.dot(vetores, vetor_consulta)

    # Seleciona os artigos com maiores scores
    indices = np.argsort(scores)[::-1][:quantidade]

    resultados = []

    for indice in indices:
        artigo = artigos_validos[indice]

        resultados.append(
            {
                "titulo": artigo.get(
                    "titulo", artigo.get("title", "Título não disponível")
                ),
                "conteudo": artigo["conteudo_limpo"],
                "score": float(scores[indice]),
            }
        )

    return resultados


# Consultas de validação

consultas = [
    "déficit fiscal e endividamento do governo",
    "queda da atividade industrial",
    "valorização do dólar e impacto nas exportações",
]

# Execução dos testes

for consulta in consultas:

    print("\n" + "=" * 70)
    print("CONSULTA:", consulta)
    print("=" * 70)

    resultados = buscar_noticias(consulta, quantidade=3)

    for posicao, resultado in enumerate(resultados, start=1):

        print(f"\n{posicao}º ARTIGO")
        print("Título:", resultado["titulo"])
        print("Score de similaridade:", round(resultado["score"], 4))
        print("Conteúdo:", resultado["conteudo"][:500])
