"""
embeddings.py — EmbeddingGemma com os prefixos de tarefa que o modelo espera.

POR QUE ISTO EXISTE
O EmbeddingGemma foi treinado para receber um "prefixo de tarefa" diante
do texto, e o formato e DIFERENTE para quem pergunta e para quem e
respondido:

  consulta  ->  "task: search result | query: <pergunta>"
  documento ->  "title: none | text: <trecho>"

Isso alinha os dois lados no mesmo espaco vetorial: a pergunta e o trecho
que a responde ficam mais proximos do que ficariam sem prefixo. O
OllamaEmbeddings padrao NAO adiciona esses prefixos, entao esta subclasse
faz isso nos dois metodos que o LangChain chama:

  embed_documents()  -> usado na INGESTAO (ingest.py)
  embed_query()      -> usado na BUSCA (query.py)

IMPORTANTE: ingestao e busca precisam usar a mesma classe. Se voce mudar
isto, reingira os documentos, senao os vetores guardados no Qdrant ficam
em "formatos" diferentes dos vetores das perguntas.

CONFIRME o formato exato na pagina do modelo (embeddinggemma no Ollama /
model card do Google): se os prefixos de la forem diferentes, ajuste so as
duas constantes abaixo.
"""

from langchain_ollama import OllamaEmbeddings

EMBEDDING_MODEL = "embeddinggemma"

QUERY_PREFIX = "task: search result | query: "
DOCUMENT_PREFIX = "title: none | text: "


class PrefixedEmbeddings(OllamaEmbeddings):
    def embed_documents(self, texts):
        return super().embed_documents([DOCUMENT_PREFIX + t for t in texts])

    def embed_query(self, text):
        return super().embed_query(QUERY_PREFIX + text)


def get_embeddings() -> PrefixedEmbeddings:
    return PrefixedEmbeddings(model=EMBEDDING_MODEL)
