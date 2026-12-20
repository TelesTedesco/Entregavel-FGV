# Entregável FGV

## Descrição

O objetivo desse projeto é utilizar um acervo de notícias em formato JSON, preparar os textos para análise computacional, gerar representações vetoriais (*embeddings*), recuperar artigos por similaridade semântica e classificar notícias que estão sem categoria.

---

Os três scripts principais devem ser compreendidos nesta ordem:

1. `entregavel.py` — limpeza e preparação dos dados, seguida da geração de *embeddings*;
2. `busca_semantica.py` — recuperação dos artigos mais relacionados a uma consulta em linguagem natural;
3. `classificar_temas.py` — classificação das notícias que não possuem categoria preenchida.

---

### Bibliotecas utilizadas

- **`json`**: permite ler o arquivo JSON de entrada (`json.load`) e gravar o arquivo processado (`json.dump`).
- **`html`**: a função `html.unescape()` converte entidades HTML em caracteres correspondentes. Por exemplo, sequências como `&amp;`, `&ccedil;` e `&nbsp;` são tratadas antes da análise textual.
- **`re`**: oferece expressões regulares para localizar e substituir padrões. No projeto, `re.sub()` remove tags HTML, endereços de páginas e caracteres indesejados, além de padronizar espaços.
- **`numpy` (`np`)**: é importada para operações numéricas com vetores. Nesta versão do `entregavel.py`, porém, não há chamadas efetivas a funções do NumPy; a biblioteca é utilizada de forma central na etapa de busca semântica.
- **`sentence_transformers`**: disponibiliza a classe `SentenceTransformer`, usada para carregar e executar modelos que convertem textos em vetores semânticos.
- **`pandas` (`pd`)**: organiza os registros em um `DataFrame`, facilita a seleção das notícias com e sem categoria e cria o arquivo CSV final.
- **`TfidfVectorizer` (`sklearn.feature_extraction.text`)**: converte os textos em uma matriz numérica de pesos TF-IDF.
- **`StratifiedKFold` e `cross_val_score` (`sklearn.model_selection`)**: realizam a validação cruzada estratificada e calculam a métrica de desempenho em diferentes divisões dos dados.
- **`Pipeline` (`sklearn.pipeline`)**: encadeia a transformação TF-IDF e o classificador em um único fluxo, garantindo que o vetorizador seja ajustado dentro de cada divisão da validação.
- **`LinearSVC` (`sklearn.svm`)**: implementa o classificador escolhido, baseado em máquinas de vetores de suporte lineares.

---

## 1. `entregavel.py` — limpeza dos dados e geração de embeddings

### Objetivo

O script parte do arquivo `noticias_brutas.json` e gera `dados_limpos.json`. Para isso, percorre as notícias, limpa o conteúdo textual e utiliza um modelo de linguagem multilíngue para transformar cada texto em um vetor numérico (*embedding*).

Essa etapa é a base do projeto: os textos precisam estar em um formato consistente para que possam ser comparados semanticamente nas etapas seguintes.

---

### Funções e procedimentos

#### `limpar_texto(texto)`

Executa a limpeza de cada conteúdo textual. A contribuição dessa função é reduzir ruídos de formatação e deixar o texto mais uniforme para a vetorização, suas principais funções são:

1. verifica se o valor é uma string; se não for, retorna uma string vazia;
2. converte entidades HTML em caracteres legíveis com `html.unescape()`;
3. remove tags HTML por meio de `re.sub(r"<[^>]+>", " ", texto)`;
4. remove URLs iniciadas por `http` ou `www`;
5. elimina caracteres fora do conjunto permitido, preservando letras, números, acentos, espaços e pontuação básica;
6. substitui sequências de espaços por um único espaço e remove espaços nas extremidades.

#### `extrair_texto(item)`

Recebe um registro de notícia e procura um campo textual entre os campos definidos em `campos_utilizados`. Quando encontra um valor do tipo string que não esteja vazio, aplica `limpar_texto()` e o retorna.

### Modelo escolhido: `paraphrase-multilingual-MiniLM-L12-v2`

O script utiliza o modelo `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, da família Sentence Transformers.

A escolha é adequada ao acervo porque:

1. oferece suporte a múltiplos idiomas, incluindo português;
2. produz representações vetoriais de sentenças e textos;
3. busca representar o significado do texto, e não apenas a ocorrência literal de palavras;
4. é uma arquitetura MiniLM, relativamente compacta, o que favorece o processamento de um corpus de tamanho moderado.

O modelo é carregado por `SentenceTransformer(...)` e executado por `modelo.encode(...)`.

No código, `encode()` recebe a lista `textos_validos`, gera um vetor para cada texto. Cada vetor é convertido para lista com `.tolist()` para que possa ser armazenado no JSON. Notícias sem texto válido recebem `embedding: None`.

### Arquivo gerado

`dados_limpos.json` mantém os dados das notícias e acrescenta:

- `conteudo_limpo`: texto após o procedimento de limpeza e extração;
- `embedding`: representação vetorial do texto, ou `null` quando não foi possível gerar o vetor.

---

## 2. `busca_semantica.py` — recuperação de notícias por significado

### Objetivo

O script lê `dados_limpos.json` e implementa uma busca que recebe uma consulta em texto livre e retorna os três artigos com maior similaridade semântica. Diferentemente de uma busca puramente literal, a proposta é aproximar textos que tratam de assuntos relacionados mesmo quando não utilizam exatamente as mesmas palavras.

---

### Organização e preparação dos vetores

O script aceita os dados organizados tanto como uma lista quanto como um dicionário que contenha uma lista de notícias. Em seguida:

1. descarta registros sem `conteudo_limpo` válido;
2. utiliza o *embedding* já salvo no artigo;
3. caso o vetor não exista ou esteja vazio, gera um novo com `modelo.encode()`;
4. reúne os vetores em uma matriz NumPy;
5. verifica se algum vetor possui norma zero;
6. normaliza os vetores antes da comparação.

Essa preparação evita recalcular os vetores que já estão disponíveis e deixa os dados prontos para a operação de similaridade.

### Função `buscar_noticias(consulta, quantidade=3)`

É a função central do mecanismo de busca. Ela executa as seguintes operações:

1. **Vetorização da consulta:** `modelo.encode(consulta, normalize_embeddings=True)` transforma a pergunta em um vetor no mesmo espaço semântico dos artigos.
2. **Cálculo da similaridade:** `np.dot(vetores, vetor_consulta)` calcula o produto escalar entre cada artigo e a consulta. Como os vetores estão normalizados, esse resultado corresponde à similaridade do cosseno.
3. **Ordenação:** `np.argsort(scores)[::-1]` organiza os índices do maior para o menor score.
4. **Seleção:** considera os primeiros `quantidade` índices — três por padrão.
5. **Retorno:** monta uma lista com título, conteúdo limpo e score de cada artigo selecionado.

O score indica o grau de proximidade vetorial entre consulta e artigo. Ele é útil para ordenar os resultados, mas não deve ser interpretado automaticamente como uma probabilidade de o artigo estar correto ou ser relevante.

### Consultas de validação

O script executa três consultas definidas no próprio código:

- `déficit fiscal e endividamento do governo`;
- `queda da atividade industrial`;
- `valorização do dólar e impacto nas exportações`.

Para cada consulta, imprime os três artigos mais próximos, seus scores e uma parte do conteúdo. Essa etapa permite verificar qualitativamente se os resultados recuperados correspondem ao tema procurado.

---

## 3. `classificar_temas.py` — previsão das categorias ausentes

### Objetivo

O script identifica notícias cujo campo `categoria` está vazio (`null`) e prevê seus temas a partir do título e do texto. Para isso, utiliza uma abordagem de aprendizado supervisionado: notícias que já possuem categoria funcionam como exemplos rotulados para treinar o classificador.

O resultado é salvo em `previsoes.csv`, com as colunas `id` e `categoria_prevista`.

---

### Preparação dos textos

A função `limpar_texto(texto)` segue a mesma lógica geral de limpeza do primeiro script: trata valores que não são strings, converte entidades HTML, remove tags, URLs e caracteres indesejados e normaliza os espaços.

Em seguida, o código cria `texto_completo`, concatenando o título com o texto limpo da notícia. Essa escolha acrescenta informação temática: títulos costumam sintetizar o assunto principal, enquanto o corpo fornece contexto adicional.

Os dados são separados em dois grupos:

- `dados_train`: notícias que já possuem uma categoria conhecida e serão usadas no treinamento e na avaliação;
- `dados_pred`: notícias cuja categoria está ausente e que receberão uma previsão.

### Representação textual: TF-IDF

O `TfidfVectorizer` transforma cada notícia em uma representação numérica com base na importância relativa dos termos.

TF-IDF combina duas ideias:

- **TF (Term Frequency):** considera a frequência de um termo no documento;
- **IDF (Inverse Document Frequency):** reduz o peso de termos muito comuns no conjunto de documentos e dá maior destaque a termos mais específicos.

No código, foram definidos dois parâmetros:

- `ngram_range=(1, 2)`: considera unigramas (palavras isoladas) e bigramas (pares consecutivos de palavras). Isso permite capturar tanto termos individuais quanto expressões como “taxa Selic” e “mercado de trabalho”.
- `sublinear_tf=True`: aplica uma escala logarítmica à frequência dos termos, reduzindo o crescimento do peso quando uma palavra aparece muitas vezes no mesmo documento.

O TF-IDF foi escolhido por ser uma representação adequada para classificação de textos, simples de interpretar conceitualmente e eficiente em conjuntos de notícias. Ele permite que o classificador identifique padrões de vocabulário associados às categorias.

### Modelo escolhido: `LinearSVC`

O classificador é o `LinearSVC`, uma implementação de máquina de vetores de suporte (SVM) com fronteira de decisão linear.

A escolha se justifica por:

- bom desempenho em problemas de classificação de texto com muitas variáveis;
- compatibilidade com matrizes esparsas produzidas pelo TF-IDF;
- eficiência em espaços com grande número de características;
- capacidade de separar categorias por combinações de termos relevantes, sem exigir que os textos tenham tamanho igual.

O parâmetro `random_state=42` fixa a semente associada aos procedimentos aleatórios do estimador, favorecendo a reprodutibilidade. `dual="auto"` permite que o scikit-learn escolha a formulação primal ou dual apropriada conforme as dimensões dos dados.

### Validação do modelo

Antes de classificar as notícias sem tema, o código avalia o pipeline com validação cruzada estratificada de cinco partes:

```python
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
precisao = cross_val_score(model, X, Y, cv=skf, scoring="accuracy")
```

- `StratifiedKFold`: procura preservar, em cada parte, a proporção das categorias existente no conjunto completo;
- `cross_val_score`: treina e avalia o pipeline repetidamente, usando uma parte para validação e as demais para treinamento;
- `scoring="accuracy"`: calcula a proporção de previsões corretas em cada rodada.

O script imprime a média e o desvio-padrão da acurácia. A média resume o desempenho observado nas cinco rodadas; o desvio-padrão indica quanto o resultado varia entre as divisões. A estratificação é importante porque evita, na medida do possível, que algumas categorias fiquem desproporcionalmente representadas em uma das partes.

**Limite da avaliação implementada:** apesar de a validação cruzada fornecer uma estimativa do desempenho, o código atual calcula somente acurácia e desvio-padrão. Ele não gera matriz de confusão, métricas por categoria (como precisão, revocação e F1) nem uma análise dos exemplos classificados incorretamente. Portanto, não é correto afirmar que o script realiza uma análise detalhada dos erros. Essas análises podem ser acrescentadas para verificar, por exemplo, quais categorias são mais confundidas entre si. A validação também depende de haver exemplos suficientes de cada categoria para distribuí-los entre as cinco partes.

### Treinamento final e geração do arquivo

Depois da avaliação, `model.fit(X, Y)` ajusta o pipeline com todos os exemplos que possuem categoria conhecida. Em seguida, `model.predict()` prevê as categorias das notícias em `dados_pred`.

O DataFrame final reúne o identificador original (`id`) e a previsão (`categoria_prevista`), ordena os registros por ID e grava `previsoes.csv` com `index=False` e codificação UTF-8.

As previsões são estimativas do modelo, não rótulos confirmados. É recomendável revisar especialmente categorias com poucos exemplos ou temas semanticamente próximos.

---

## Fluxo de execução

Os scripts dependem dos arquivos de entrada e saída indicados abaixo:

```text
noticias_brutas.json
       |
       v
entregavel.py
       |
       v
dados_limpos.json  -----
       |                 \
       v                  v
busca_semantica.py   classificar_temas.py
                          |
                          v
                     previsoes.csv
```

O arquivo `dados_limpos.json` precisa estar no mesmo diretório dos scripts que o utilizam. O `entregavel.py` gera esse arquivo a partir de `noticias_brutas.json`.
