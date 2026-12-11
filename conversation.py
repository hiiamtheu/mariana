"""
conversation.py — memoria de conversa por sessao (ex: numero de WhatsApp).

Duas responsabilidades, que resolvem os dois problemas diferentes de
"lembrar":

1. Guardar o historico de uma sessao (pra o Gemma 4 ver as mensagens
   anteriores ao gerar a resposta).
2. Reescrever a pergunta de acompanhamento numa pergunta independente,
   ANTES da busca vetorial — senao "e sobre matematica?" vira uma busca
   fraca, mesmo que o Gemma 4 entenda a pergunta perfeitamente.

Versao de prototipo: guarda tudo em memoria (um dicionario Python). Isso
funciona enquanto o processo roda, mas se reinicia, perde tudo. Pra
producao (WhatsApp valendo pra usuarios reais), troque SessionStore por
Redis ou um banco simples — a interface (get/append) continua igual.
"""

import time

from langchain_ollama import ChatOllama

LLM_MODEL = "gemma4:e4b"

MAX_TURNS = 6  # quantos pares (pergunta, resposta) manter por sessao
# Limitar isso importa por dois motivos: o contexto do modelo nao e
# infinito (vimos isso na explicacao da context window), e historico
# velho demais tende a confundir mais do que ajudar.

REWRITE_PROMPT = """Reescreva a ULTIMA pergunta do estudante como uma
pergunta completa e independente, incorporando o contexto necessario do
historico abaixo. Se a ultima pergunta ja for independente, repita ela
sem mudar o sentido. Responda APENAS com a pergunta reescrita, nada mais.

Historico:
{history}

Ultima pergunta: {question}
"""


class SessionStore:
    """Guarda o estado de cada sessao (ex: numero de WhatsApp) em
    memoria. Troque esta classe por uma versao com Redis quando for
    para producao — o resto do codigo nao precisa mudar.

    Guarda, por sessao, o historico de perguntas/respostas e o momento
    da ultima atividade."""

    def __init__(self):
        # session_id -> {"history": [(pergunta, resposta), ...], "last_active": timestamp}
        self._sessions = {}

    def _get_or_create(self, session_id: str):
        return self._sessions.setdefault(
            session_id,
            {"history": [], "last_active": time.time()},
        )

    def touch(self, session_id: str):
        """Marca a sessao como ativa agora."""
        self._get_or_create(session_id)["last_active"] = time.time()

    def idle_seconds(self, session_id: str) -> float:
        return time.time() - self._get_or_create(session_id)["last_active"]

    def clear_history(self, session_id: str):
        """Apaga so o historico, mantendo a sessao."""
        self._get_or_create(session_id)["history"].clear()

    def get_history(self, session_id: str):
        return self._get_or_create(session_id)["history"]

    def prune_idle(self, max_idle_seconds: float):
        """Remove sessoes paradas ha mais que max_idle_seconds e devolve
        os session_ids removidos. Sem isso o dicionario cresce para
        sempre, uma entrada por numero que ja escreveu algum dia."""
        now = time.time()
        stale = [sid for sid, s in list(self._sessions.items())
                 if now - s["last_active"] > max_idle_seconds]
        for sid in stale:
            self._sessions.pop(sid, None)
        return stale

    def append(self, session_id: str, question: str, answer: str):
        session = self._get_or_create(session_id)
        session["history"].append((question, answer))
        # mantem so as ultimas MAX_TURNS trocas
        if len(session["history"]) > MAX_TURNS:
            del session["history"][0]

    def clear(self, session_id: str):
        self._sessions.pop(session_id, None)


def format_history(history):
    """Transforma a lista de (pergunta, resposta) em texto simples,
    pronto pra entrar num prompt."""
    if not history:
        return "(nenhuma mensagem anterior)"
    lines = []
    for question, answer in history:
        lines.append(f"Estudante: {question}")
        lines.append(f"Assistente: {answer}")
    return "\n".join(lines)


def rewrite_as_standalone_question(question: str, history) -> str:
    """Resolve o problema #2: usa o historico pra reescrever a
    pergunta de acompanhamento numa pergunta completa, ANTES de
    embutir e buscar no Qdrant.

    Se nao houver historico, nao ha nada pra reescrever — devolve a
    pergunta original direto, sem gastar uma chamada ao modelo a toa.
    """
    if not history:
        return question

    llm = ChatOllama(model=LLM_MODEL, temperature=0.0)
    prompt = REWRITE_PROMPT.format(history=format_history(history), question=question)
    response = llm.invoke([("human", prompt)])
    return response.content.strip()


def build_chat_messages(system_prompt: str, history, question: str):
    """Resolve o problema #1: monta a lista de mensagens que vai pro
    Gemma 4, incluindo as trocas anteriores — nao so a pergunta atual.
    Isso e o que deixa a RESPOSTA soar como continuacao da conversa.
    """
    messages = [("system", system_prompt)]
    for past_question, past_answer in history:
        messages.append(("human", past_question))
        messages.append(("assistant", past_answer))
    messages.append(("human", question))
    return messages
