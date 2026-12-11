"""
query.py — busca nos documentos da escola + resposta com memoria de conversa.

Fluxo de answer_question():
1. Pega o historico da sessao (session_id = numero de WhatsApp).
2. Reescreve a pergunta como pergunta independente (resolve "e sobre
   matematica?"), ANTES da busca vetorial.
3. Busca os TOP_K trechos mais proximos NO Qdrant, filtrando por school_id.
4. DESCARTA os trechos cuja similaridade e menor que MIN_SIMILARITY.
   Se nada sobrar, responde "nao encontrei" SEM chamar o modelo.
5. Gera a resposta com o Gemma 4 e salva a troca na sessao.

Sobre o passo 4: busca vetorial sempre devolve os K "menos distantes",
mesmo quando nenhum e relevante. Sem um limiar, a pergunta "qual a capital
da Franca?" tambem recebe 4 trechos do edital e a recusa depende so do
prompt. O limiar faz o ramo "nao encontrei" funcionar de verdade.

CALIBRACAO: o valor de MIN_SIMILARITY abaixo e um PONTO DE PARTIDA, nao uma
medida. Rode `python query.py ... --debug` com perguntas que o edital
responde e com perguntas fora do assunto, olhe os scores impressos e
escolha um valor entre os dois grupos. Pode ser sobrescrito sem editar o
codigo: MIN_SIMILARITY=0.5 python webhook.py
"""

import argparse
import logging
import os

from langchain_ollama import ChatOllama
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http import models

from conversation import SessionStore, rewrite_as_standalone_question, build_chat_messages
from embeddings import get_embeddings

log = logging.getLogger("query")

QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "school_documents"
LLM_MODEL = "gemma4:e4b"

TOP_K = 4

# Com distancia COSSENO, o score do Qdrant e a similaridade: quanto MAIOR,
# mais parecido (1.0 = identico). Abaixo do limiar, o trecho e descartado.
MIN_SIMILARITY = float(os.environ.get("MIN_SIMILARITY", "0.40"))

NOT_FOUND_ANSWER = ("Nao encontrei informacoes sobre isso nos documentos "
                    "dessa escola. Recomendo falar com a secretaria.")

SYSTEM_PROMPT = """Voce e um assistente que responde perguntas de estudantes
sobre processos seletivos e documentacao escolar, usando APENAS as
informacoes fornecidas no contexto abaixo.

Se a resposta nao estiver no contexto, diga claramente que nao tem essa
informacao disponivel e sugira que o estudante entre em contato com a
secretaria da escola. NUNCA invente informacoes que nao estejam no contexto.

Voce tambem pode ver as mensagens anteriores desta conversa — use-as pra
entender perguntas de acompanhamento, mas continue respondendo so com
base no contexto dos documentos abaixo.

Contexto:
{context}
"""

# Uma unica instancia, compartilhada entre chamadas — e aqui que o
# historico de cada numero de WhatsApp fica guardado enquanto o
# processo roda. Trocar por Redis em producao muda so esta linha.
session_store = SessionStore()


def load_vector_store():
    client = QdrantClient(url=QDRANT_URL)
    return QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=get_embeddings(),
    )


def build_metadata_filter(school_id: str, document_type: str = None):
    conditions = [
        models.FieldCondition(
            key="metadata.school_id",
            match=models.MatchValue(value=school_id),
        )
    ]
    if document_type:
        conditions.append(
            models.FieldCondition(
                key="metadata.document_type",
                match=models.MatchValue(value=document_type),
            )
        )
    return models.Filter(must=conditions)


def retrieve_chunks(vector_store, search_question: str, school_id: str, document_type: str = None):
    """Devolve so os trechos com similaridade >= MIN_SIMILARITY.

    'search_question' e a pergunta JA REESCRITA (standalone), nao a
    mensagem crua do estudante. Os scores vao pro log (sem o texto da
    pergunta, por privacidade) para voce poder calibrar o limiar."""
    qdrant_filter = build_metadata_filter(school_id, document_type)
    scored = vector_store.similarity_search_with_score(
        search_question, k=TOP_K, filter=qdrant_filter
    )
    kept = [doc for doc, score in scored if score >= MIN_SIMILARITY]
    log.info("scores=%s limiar=%.2f mantidos=%d/%d",
             [round(score, 3) for _, score in scored], MIN_SIMILARITY, len(kept), len(scored))
    return kept


def generate_answer(system_prompt: str, history, question: str) -> str:
    llm = ChatOllama(model=LLM_MODEL, temperature=0.1)
    messages = build_chat_messages(system_prompt, history, question)
    response = llm.invoke(messages)
    return response.content


def answer_question(vector_store, session_id: str, school_id: str, question: str,
                     document_type: str = None) -> str:
    """Funcao principal, chamada pelo webhook do WhatsApp — um session_id
    (numero do estudante) entra, uma resposta sai, e o historico fica
    guardado entre chamadas."""

    history = session_store.get_history(session_id)

    # Reescreve a pergunta usando o historico, ANTES de embutir e buscar.
    search_question = rewrite_as_standalone_question(question, history)

    chunks = retrieve_chunks(vector_store, search_question, school_id, document_type)

    if not chunks:
        session_store.append(session_id, question, NOT_FOUND_ANSWER)
        return NOT_FOUND_ANSWER

    context_text = "\n\n---\n\n".join(chunk.page_content for chunk in chunks)
    system = SYSTEM_PROMPT.format(context=context_text)

    # A pergunta ORIGINAL (nao a reescrita) e o que entra no prompt e no
    # historico — a versao reescrita existe so pra servir a busca.
    answer = generate_answer(system, history, question)

    session_store.append(session_id, question, answer)
    return answer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--school_id", required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--session_id", default="terminal-test",
                         help="Simula um numero de WhatsApp — use o mesmo valor entre chamadas para manter o historico")
    parser.add_argument("--document_type", default=None)
    parser.add_argument("--debug", action="store_true",
                         help="Mostra os scores de similaridade (use para calibrar MIN_SIMILARITY)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO if args.debug else logging.WARNING,
                        format="%(levelname)s %(message)s")

    vector_store = load_vector_store()

    print(f"[sessao: {args.session_id}] Processando pergunta...")
    answer = answer_question(
        vector_store, args.session_id, args.school_id, args.question, args.document_type
    )

    print("\nResposta:")
    print(answer)


if __name__ == "__main__":
    main()
