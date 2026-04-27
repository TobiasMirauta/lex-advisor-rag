# Lex Advisor RAG API

## 1. Install & Deploy
Intrați în fișierul .env și introduceți cheia reala la variabila OPENAI_API_KEY
Serviciul este complet containerizat și necesită Docker + Docker Compose.
`docker compose -f docker-compose.service.yml up -d --build`

## 2. Environment Variables Reference
- `OPENAI_API_KEY`: Cheia API pentru Google Gemini (Obligatoriu).
- `QDRANT_HOST`: URL-ul bazei de date Qdrant (Default: localhost).
- `QDRANT_PORT`: Portul pentru Qdrant (Default: 6333).

## 3. Ops Runbook

### Common Failure Modes
- **Qdrant OOM (Out of Memory):** Dacă Qdrant pică, API-ul va returna 500 la `/v1/query`. Soluție: Scalați memoria containerului Qdrant la minimum 4GB RAM.
- **Gemini Rate Limits:** Dacă se atinge limita de tokeni, endpoint-ul de RAG va returna latență crescută. Retry-ul este gestionat intern.

### How to Drain Traffic
Pentru a scoate un nod din load balancer (draining):
1. Returnați status 503 manual din healthcheck: `curl -X PUT http://localhost:8080/v1/health/drain` (necesită implementare la nivel de proxy/Nginx).
2. Așteptați ca request-urile active (background tasks) să se finalizeze (monitorizați cozile IDEMPOTENCY_CACHE).

### How to Roll Back
Dacă versiunea nouă are probleme:
1. `git checkout v<versiunea_anterioara>`
2. `docker compose down`
3. `docker compose up -d --build` (Qdrant volume va persista datele indexate).

### How to Rotate API Keys
1. Revocați `OPENAI_API_KEY` din consola Google Cloud.
2. Generați o cheie nouă și actualizați fișierul `.env` / secret manager-ul.
3. Reporniți serviciul (zero-downtime prin docker swarm/kubernetes, sau restart manual: `docker restart lex-advisor-api`).