# Assistente Escolar com RAG no WhatsApp

Os estudantes mandam mensagem para um número de WhatsApp → a Meta chama o seu **webhook** → o webhook executa o pipeline RAG (Gemma 4 + EmbeddingGemma + Qdrant) → a resposta volta pela API da Meta.

```
Estudante ──► WhatsApp ──► Meta ──POST /webhook──► webhook.py ──► query.py (RAG)
    ▲                                  │ 200 OK imediato             │
    └──────── Meta ◄── POST /messages ◄┴── thread em segundo plano ◄─┘
```

## O que cada arquivo faz
| Arquivo | Função |
|---|---|
| `webhook.py` | Servidor Flask: verificação, checagem de assinatura, fila por estudante, processamento em segundo plano |
| `query.py` / `conversation.py` / `schools.py` / `ingest.py` | O pipeline RAG (limiar de similaridade em `query.py`; ingestão que pode ser repetida em `ingest.py`) |
| `embeddings.py` | Adaptador do EmbeddingGemma que adiciona os prefixos de tarefa para consulta e documento (usado na ingestão e na busca) |
| `simulate.py` | Envia mensagens falsas de WhatsApp, assinadas, ao seu servidor local |
| `tests/test_webhook.py` | Testes automatizados com um RAG falso (`python tests/test_webhook.py`) |

## Como a conversa funciona
Este assistente atende uma única escola (`SCHOOL_ID`, padrão `042`), então nunca pergunta de qual escola se trata.
1. Uma saudação ("Oi") recebe uma mensagem de boas-vindas; qualquer outro texto vai direto ao pipeline RAG, junto com o histórico.
2. `reiniciar` limpa a conversa.
3. Depois de 6 horas de inatividade, o histórico é esquecido.

Proteções: checagem de assinatura (`X-Hub-Signature-256`), 200 OK antes do trabalho demorado, proteção contra mensagens duplicadas, uma mensagem por vez para cada estudante (uma fila por estudante, com no máximo 5 esperando, para que um único estudante não ocupe todo o conjunto de workers), respostas longas divididas para caber no limite do WhatsApp, respostas de erro amigáveis, sessões ociosas removidas da memória e números de telefone mascarados nos logs.

## Qualidade da busca
- **Limiar de similaridade**: o `query.py` descarta os trechos recuperados cuja similaridade de cosseno fica abaixo de `MIN_SIMILARITY` (padrão `0.40`, um *palpite inicial*). Se nenhum trecho passar, o assistente responde "não encontrei" sem chamar o modelo. Para calibrar: rode `python query.py --school_id 042 --question "..." --debug` com perguntas que os documentos respondem e com perguntas fora do assunto, compare os scores impressos e defina `MIN_SIMILARITY` em um valor entre os dois grupos.
- **Prefixos de tarefa**: o `embeddings.py` coloca prefixos nas consultas e nos documentos do jeito que o EmbeddingGemma espera. Confirme os textos exatos na página do modelo; se você os mudar, reingira os documentos.
- **Reingestão**: rodar o `ingest.py` de novo sobre o mesmo arquivo substitui os trechos antigos em vez de duplicá-los. O tamanho e a sobreposição dos trechos são opções (`--chunk_size 800 --chunk_overlap 120`).
- **Depois de atualizar a partir da versão antiga, reingira todos os documentos** (os vetores antigos não têm os prefixos).

## Configuração, passo a passo

### 1. Rodar tudo localmente
```bash
ollama pull gemma4:e4b && ollama pull embeddinggemma
docker run -p 6333:6333 qdrant/qdrant
pip install -r requirements.txt --break-system-packages
python ingest.py ...        # como antes
```

### 2. Criar o app na Meta
1. developers.facebook.com → **Create app** → tipo **Business** → adicione o produto **WhatsApp**.
2. WhatsApp → **API Setup**: a Meta fornece um **número de teste**, um **Phone number ID** e um **token de acesso** temporário (24 h).
3. Adicione o seu próprio celular em "To" como destinatário e confirme o código.
4. **App settings → Basic**: copie o **App Secret** (usado para verificar as assinaturas).

### 3. Definir as variáveis de ambiente
```bash
export WHATSAPP_VERIFY_TOKEN="qualquer-texto-secreto-que-voce-inventar"
export WHATSAPP_ACCESS_TOKEN="..."        # do API Setup
export WHATSAPP_PHONE_NUMBER_ID="..."     # do API Setup
export WHATSAPP_APP_SECRET="..."          # de App settings → Basic
```

### 4. Testar sem o WhatsApp (opcional)
```bash
SKIP_SIGNATURE_CHECK=1 python webhook.py     # terminal 1
python simulate.py "Oi"                      # terminal 2
python simulate.py "Quais materias tem na prova?"
```
As respostas vão falhar ao ser enviadas (os tokens são falsos), mas o log mostra o fluxo inteiro. Remova o `SKIP_SIGNATURE_CHECK` em qualquer uso real.

### 5. Expor o seu notebook com HTTPS
A Meta só chama URLs públicas com HTTPS:
```bash
python webhook.py            # ou: gunicorn -w 1 --threads 8 -b 0.0.0.0:8080 webhook:app
ngrok http 8080              # copie a URL https://xxxx.ngrok-free.app
```
Use **um** worker do gunicorn (`-w 1`) enquanto as sessões ficarem na memória; com mais workers, cada um teria a sua própria memória.

### 6. Registrar o webhook
WhatsApp → **Configuration** → Webhook → **Edit**:
- Callback URL: `https://xxxx.ngrok-free.app/webhook`
- Verify token: o mesmo texto de `WHATSAPP_VERIFY_TOKEN`
- Clique em **Verify and save** e depois **assine o campo `messages`**.

### 7. Conversar com ele
O número de teste só conversa com os celulares que você cadastrou. Mande uma mensagem a ele pelo WhatsApp: "Oi" → pergunta. (Se a janela de 24 horas estiver fechada, envie primeiro o template `hello_world` do API Setup, e depois o estudante responde.)

## Indo para produção
- **Token permanente**: Business Settings → Users → **System Users** → crie um, atribua o app e gere um token com `whatsapp_business_messaging` e `whatsapp_business_management`. O token de 24 h serve só para testes.
- **Número real e verificação da empresa**: cadastre o número da escola ou do órgão estadual no WhatsApp Manager; a Meta verifica a empresa.
- **Hospedagem**: o notebook serve para demonstrações. Para usuários reais, você precisa de um servidor sempre ligado e capaz de rodar o Gemma 4 (GPU), ou então de chamar um modelo hospedado. Mantenha o webhook, o Ollama e o Qdrant próximos uns dos outros.
- **Sessões**: mude o `SessionStore` para Redis (mesma interface), para que reinícios e múltiplos workers não percam as conversas.
- **Privacidade (LGPD)**: os números de telefone e as perguntas dos estudantes são dados pessoais. Defina o tempo de retenção, informe aos estudantes o que é armazenado e evite registrar o texto das mensagens em log.
- **Custo**: as respostas dentro da janela de 24 h depois que o estudante escreve são mensagens livres (sem template), que a página de preços da Meta lista como gratuitas. Templates enviados fora da janela são cobrados. Confira os valores atuais antes do lançamento.
- **Política de provedores de IA da Meta**: a Meta tem uma política para provedores de chatbots de IA na plataforma (em vigor desde fevereiro de 2026). Um assistente de informações escolares é um caso de uso empresarial, mas leia a política para confirmar.
- **Versão da Graph API**: defina `GRAPH_API_VERSION` se a v21.0 for desativada.
