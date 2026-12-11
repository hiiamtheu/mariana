"""
simulate.py — manda mensagens falsas (assinadas como o Meta faria) ao seu
webhook local, para testar SEM WhatsApp. As respostas do bot saem pela
API do Meta, entao com tokens falsos elas falham no envio (aparece no log
do servidor) — mas voce ve o fluxo inteiro funcionando.

Uso (servidor rodando em outro terminal, com SKIP_SIGNATURE_CHECK=1 ou
com o mesmo WHATSAPP_APP_SECRET):
  python simulate.py "Oi"
  python simulate.py "Quais materias tem na prova?" --number 5511999990000
"""
import argparse, hashlib, hmac, json, os, time, uuid
import requests

parser = argparse.ArgumentParser()
parser.add_argument("text")
parser.add_argument("--number", default="5511999990000")
parser.add_argument("--url", default="http://localhost:8080/webhook")
args = parser.parse_args()

body = json.dumps({"object": "whatsapp_business_account", "entry": [{"id": "x", "changes": [{
    "field": "messages", "value": {"messaging_product": "whatsapp", "messages": [{
        "from": args.number, "id": "wamid." + uuid.uuid4().hex,
        "timestamp": str(int(time.time())), "type": "text", "text": {"body": args.text}}]}}]}]}).encode()

secret = os.environ.get("WHATSAPP_APP_SECRET", "")
sig = "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
r = requests.post(args.url, data=body, headers={"Content-Type": "application/json", "X-Hub-Signature-256": sig})
print(r.status_code, r.text)
