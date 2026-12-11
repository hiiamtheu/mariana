"""
webhook.py — servidor que liga o WhatsApp (Meta Cloud API) ao pipeline RAG
(query.py + conversation.py + schools.py).

Rotas:
  GET  /webhook  — verificacao do Meta (uma vez, ao cadastrar a URL).
  POST /webhook  — recebe cada evento (mensagens, status de entrega...).
  GET  /health   — para checar se o servidor esta de pe.

Fluxo de cada POST:
  1. Valida a assinatura X-Hub-Signature-256 (prova que veio do Meta).
  2. Responde 200 IMEDIATAMENTE. O Meta reenvia o webhook se demorar.
  3. Coloca a mensagem na fila DAQUELE numero; uma thread de fundo
     esvazia essa fila, e ela:
       - ignora mensagens repetidas (o Meta pode reenviar);
       - processa uma mensagem por vez por numero (ordem preservada),
         SEM prender varias threads esperando o mesmo numero;
       - decide: saudacao/reiniciar, ou responder via RAG;
       - envia a resposta por uma chamada SEPARADA a API do Meta.

Variaveis de ambiente:
  WHATSAPP_VERIFY_TOKEN     string secreta que voce inventa (passo GET)
  WHATSAPP_ACCESS_TOKEN     token da API (permanente em producao)
  WHATSAPP_PHONE_NUMBER_ID  ID do numero, no painel do Meta
  WHATSAPP_APP_SECRET       "Chave secreta do app" (valida assinatura)
  SCHOOL_ID                 opcional, padrao 042 (a escola atendida)
  GRAPH_API_VERSION         opcional, padrao v21.0
  SESSION_IDLE_HOURS        opcional, padrao 6 (apaga so o historico)
  SKIP_SIGNATURE_CHECK=1    SO para teste local sem Meta
"""

import hashlib
import hmac
import logging
import os
import threading
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor

import requests
from flask import Flask, jsonify, request

from query import load_vector_store, answer_question, session_store
from schools import school_name

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("webhook")

app = Flask(__name__)

VERIFY_TOKEN = os.environ.get("WHATSAPP_VERIFY_TOKEN", "")
ACCESS_TOKEN = os.environ.get("WHATSAPP_ACCESS_TOKEN", "")
PHONE_NUMBER_ID = os.environ.get("WHATSAPP_PHONE_NUMBER_ID", "")
APP_SECRET = os.environ.get("WHATSAPP_APP_SECRET", "")
SKIP_SIGNATURE_CHECK = os.environ.get("SKIP_SIGNATURE_CHECK") == "1"
GRAPH_VERSION = os.environ.get("GRAPH_API_VERSION", "v21.0")
SESSION_IDLE_SECONDS = float(os.environ.get("SESSION_IDLE_HOURS", "6")) * 3600

GRAPH_API_URL = f"https://graph.facebook.com/{GRAPH_VERSION}/{PHONE_NUMBER_ID}/messages"
MAX_WHATSAPP_CHARS = 4000  # o limite do WhatsApp e 4096

if not SKIP_SIGNATURE_CHECK and not APP_SECRET:
    log.warning("WHATSAPP_APP_SECRET nao definido: toda requisicao POST sera recusada.")

NON_TEXT_REPLY = "Por enquanto eu so consigo ler mensagens de texto. Pode escrever sua pergunta?"
ERROR_REPLY = "Desculpe, tive um problema para responder agora. Pode tentar de novo em instantes?"

GREETINGS = {"oi", "ola", "olá", "bom dia", "boa tarde", "boa noite", "menu", "inicio", "início", "start"}
RESET = {"reiniciar", "recomecar", "recomeçar", "/reiniciar"}

# Assistente de UMA escola so: o school_id e fixo (nada de perguntar).
SCHOOL_ID = os.environ.get("SCHOOL_ID", "042")
WELCOME = (f"Ola! Eu ajudo com informacoes sobre o processo seletivo e a "
           f"documentacao de matricula da {school_name(SCHOOL_ID)}. "
           "O que voce gostaria de saber?")

# Carregado uma vez, quando o servidor sobe.
vector_store = load_vector_store()

# Fila de fundo + protecoes
#
# Por que uma fila por numero e nao um lock por numero: com lock, cada
# mensagem ocupa uma das 4 threads mesmo quando so fica ESPERANDO a
# anterior do mesmo numero terminar. Um aluno mandando 4 mensagens
# seguidas prenderia o pool inteiro e os outros alunos ficariam sem
# resposta. Aqui, no maximo UMA thread por numero trabalha por vez, e as
# demais mensagens do numero esperam na fila (sem ocupar thread).
_executor = ThreadPoolExecutor(max_workers=4)
_queue_guard = threading.Lock()
_pending = defaultdict(deque)   # numero -> mensagens esperando
_active = set()                 # numeros que ja tem uma thread cuidando
MAX_PENDING_PER_USER = 5

_seen_ids = {}                  # message_id -> quando vimos
_seen_lock = threading.Lock()
SEEN_TTL = 3600

PRUNE_INTERVAL_SECONDS = 600
_last_prune = 0.0


def mask(number) -> str:
    """Para logs: nao registra o telefone inteiro (dado pessoal, LGPD)."""
    return f"***{number[-4:]}" if number else "?"


# ---------------------------------------------------------------- envio

def _post_graph(payload: dict):
    headers = {"Authorization": f"Bearer {ACCESS_TOKEN}"}
    return requests.post(GRAPH_API_URL, json=payload, headers=headers, timeout=15)


def split_message(text: str, limit: int = MAX_WHATSAPP_CHARS):
    """Divide um texto longo em partes, preferindo quebrar em paragrafo,
    depois em linha, depois em espaco."""
    parts = []
    text = text.strip()
    while len(text) > limit:
        cut = max(text.rfind("\n\n", 0, limit), text.rfind("\n", 0, limit), text.rfind(" ", 0, limit))
        if cut < limit // 2:
            cut = limit
        parts.append(text[:cut].strip())
        text = text[cut:].strip()
    if text:
        parts.append(text)
    return parts


def send_whatsapp_message(to_number: str, text: str):
    """Chamada SEPARADA que manda a resposta ao estudante. Nunca levanta
    excecao: uma falha de envio so e registrada em log."""
    for part in split_message(text):
        payload = {
            "messaging_product": "whatsapp",
            "to": to_number,
            "type": "text",
            "text": {"body": part},
        }
        try:
            response = _post_graph(payload)
            if not response.ok:
                log.error("Falha ao enviar: %s %s", response.status_code, response.text)
        except requests.RequestException as exc:
            log.error("Erro de rede ao enviar: %s", exc)


def mark_read_and_type(message_id: str):
    """Melhor esforco: marca como lida e mostra 'digitando...' enquanto o
    modelo pensa. Se a API recusar, so ignoramos — nao e essencial."""
    payload = {
        "messaging_product": "whatsapp",
        "status": "read",
        "message_id": message_id,
        "typing_indicator": {"type": "text"},
    }
    try:
        _post_graph(payload)
    except requests.RequestException:
        pass


# ----------------------------------------------------------- seguranca

def signature_is_valid(raw_body: bytes, header: str) -> bool:
    """O Meta assina o corpo BRUTO com HMAC-SHA256 usando o App Secret e
    manda 'sha256=<hex>' em X-Hub-Signature-256."""
    if SKIP_SIGNATURE_CHECK:
        return True
    if not APP_SECRET or not header or not header.startswith("sha256="):
        return False
    expected = hmac.new(APP_SECRET.encode(), raw_body, hashlib.sha256).hexdigest()
    received = header.removeprefix("sha256=")
    # Compara BYTES: compare_digest com str levanta TypeError se houver
    # caractere nao-ASCII, o que viraria erro 500 em vez de 403.
    return hmac.compare_digest(expected.encode(), received.encode())


def _is_duplicate(message_id: str) -> bool:
    now = time.time()
    with _seen_lock:
        for key in [k for k, t in _seen_ids.items() if now - t > SEEN_TTL]:
            del _seen_ids[key]
        if message_id in _seen_ids:
            return True
        _seen_ids[message_id] = now
        return False


# --------------------------------------------------------------- rotas

@app.route("/health")
def health():
    return jsonify({"ok": True})


@app.route("/webhook", methods=["GET"])
def verify_webhook():
    mode = request.args.get("hub.mode")
    token = request.args.get("hub.verify_token")
    challenge = request.args.get("hub.challenge", "")
    if (mode == "subscribe" and VERIFY_TOKEN
            and hmac.compare_digest((token or "").encode(), VERIFY_TOKEN.encode())):
        return challenge, 200
    return "Verificacao falhou", 403


@app.route("/webhook", methods=["POST"])
def receive_message():
    raw = request.get_data()  # corpo bruto, exatamente como veio
    if not signature_is_valid(raw, request.headers.get("X-Hub-Signature-256", "")):
        log.warning("Assinatura invalida — requisicao recusada")
        return "Assinatura invalida", 403

    _maybe_prune()

    data = request.get_json(silent=True) or {}
    for entry in data.get("entry", []):
        for change in entry.get("changes", []):
            for message in change.get("value", {}).get("messages", []) or []:
                _enqueue(message)
    # Eventos de status (entregue/lido) nao tem "messages": sao ignorados.
    return jsonify({"status": "received"}), 200


# ------------------------------------------------- fila por numero

def _enqueue(message: dict):
    number = message.get("from")
    if not number:
        return
    with _queue_guard:
        queue = _pending[number]
        if len(queue) >= MAX_PENDING_PER_USER:
            log.warning("Fila cheia para %s: mensagem descartada", mask(number))
            return
        queue.append(message)
        if number in _active:
            return  # a thread que ja cuida deste numero vai pegar esta
        _active.add(number)
    _executor.submit(_drain, number)


def _drain(number: str):
    """Esvazia a fila de UM numero, uma mensagem por vez, na ordem."""
    while True:
        with _queue_guard:
            queue = _pending.get(number)
            if not queue:
                _pending.pop(number, None)
                _active.discard(number)
                return
            message = queue.popleft()
        try:
            process_message(message)
        except Exception:  # process_message ja trata erros; isto e so uma rede de seguranca
            log.exception("Erro inesperado na fila de %s", mask(number))


def _maybe_prune():
    """De tempos em tempos, esquece sessoes paradas. O historico delas ja
    seria descartado ao voltarem (SESSION_IDLE_HOURS), entao nada muda
    para o aluno — so a memoria deixa de crescer sem limite."""
    global _last_prune
    now = time.time()
    if now - _last_prune < PRUNE_INTERVAL_SECONDS:
        return
    _last_prune = now
    removed = session_store.prune_idle(SESSION_IDLE_SECONDS)
    if removed:
        log.info("%d sessoes ociosas removidas da memoria", len(removed))


# ----------------------------------------------------- logica da conversa

def process_message(message: dict):
    """Processa UMA mensagem. Nunca deixa uma excecao escapar."""
    number = message.get("from")
    message_id = message.get("id", "")
    try:
        if not number or (message_id and _is_duplicate(message_id)):
            return
        if message_id:
            mark_read_and_type(message_id)
        if message.get("type") != "text":
            send_whatsapp_message(number, NON_TEXT_REPLY)
            return
        handle_text(number, message["text"]["body"].strip())
    except Exception:
        log.exception("Erro ao processar mensagem de %s", mask(number))
        if number:
            send_whatsapp_message(number, ERROR_REPLY)


def handle_text(number: str, text: str):
    lowered = text.lower().strip()

    # Sessao parada ha muito tempo: esquece a conversa.
    if session_store.idle_seconds(number) > SESSION_IDLE_SECONDS:
        session_store.clear_history(number)
    session_store.touch(number)

    if lowered in RESET:
        session_store.clear(number)
        send_whatsapp_message(number, WELCOME)
        return
    if lowered in GREETINGS:
        send_whatsapp_message(number, WELCOME)
        return

    answer = answer_question(vector_store, number, SCHOOL_ID, text)
    send_whatsapp_message(number, answer)


if __name__ == "__main__":
    # So para teste local. Em producao: gunicorn (ver README).
    app.run(host="0.0.0.0", port=8080)
