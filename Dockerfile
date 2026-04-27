# 1. Etapa de Build (Builder Stage) - conform cerințelor Multi-Stage
FROM python:3.12-slim AS builder

WORKDIR /app
COPY requirements.txt .
RUN pip wheel --no-cache-dir --no-deps --wheel-dir /app/wheels -r requirements.txt

# 2. Etapa de Runtime (Final Image)
FROM python:3.12-slim

# Creăm utilizatorul non-root cerut (uid 1000, numit appuser)
RUN useradd -m -u 1000 appuser

WORKDIR /app

# Copiem fișierele compilate din etapa 1
COPY --from=builder /app/wheels /wheels
COPY --from=builder /app/requirements.txt .

# Instalăm pachetele pre-compilate
RUN pip install --no-cache /wheels/*

# Copiem codul sursă
COPY . .

# Ne asigurăm că utilizatorul corect deține fișierele
RUN chown -R appuser:appuser /app

# Trecem pe utilizatorul non-root
USER appuser

# Expunem portul cerut de specificații
EXPOSE 8080

# Definim Healthcheck-ul obligatoriu
HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
  CMD curl -f http://localhost:8080/v1/health || exit 1

# Comanda de pornire a serverului (fără reload în producție)
CMD ["opentelemetry-instrument", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]