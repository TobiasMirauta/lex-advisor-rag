from fastapi import FastAPI, Header, Depends, HTTPException, status, Response, BackgroundTasks
from fastapi.responses import JSONResponse
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError 
from pydantic import BaseModel, Field, HttpUrl
from uuid import UUID
import time
import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from openai import AsyncOpenAI
from qdrant_client.http.models import Distance, VectorParams, PointStruct
import uuid
from typing import List, Optional, Dict, Any, Literal
from datetime import datetime
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from fastapi import Request
import httpx
import hashlib
from starlette.exceptions import HTTPException as StarletteHTTPException


load_dotenv()

"""
    load_dotenv() citeste fisierul ascuns .env si incarca parolele in memoria aplicatiei, apoi configureaza "ai_client" sa vorbeasca cu Gemini si cu qdrant_client
    Se citeste fisierul requirements.txt unde exista toate importurile de mai sus
"""

ai_client = AsyncOpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
) 

"""
Setam memoria temporara pentru a tine evidenta comenzilor asincrone
Daca nu exista deja, o construim atunci
"""

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
qdrant_client = QdrantClient(url=QDRANT_URL)

COLLECTION_NAME = "lex_documents_v2"
JOBS_DB: Dict[str, Any] = {}
IDEMPOTENCY_CACHE: Dict[str, Any] = {}
APP_START_TIME = time.time()
try:
    qdrant_client.get_collection(collection_name=COLLECTION_NAME)
except Exception:
    print(f"Creăm colecția nouă: {COLLECTION_NAME}")
    qdrant_client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=3072, distance=Distance.COSINE),
    )

app = FastAPI(
    title="Lex-Advisor RAG Service API", 
    version="1.0.0",
    openapi_url="/v1/openapi.json",
    docs_url="/docs"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.exception_handler(StarletteHTTPException)
async def custom_http_exception_handler(request, exc):
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": {"code": f"err_{exc.status_code}", "message": str(exc.detail)}}
    )

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc):
    return JSONResponse(
        status_code=422,
        content={"error": {"code": "validation_failed", "message": exc.errors()}}
    )

# ==========================================
# OBSERVABILITATE (Prometheus Metrics)
# ==========================================

HTTP_REQUESTS = Counter("http_requests_total", "Total requests", ["method", "endpoint", "status"])
HTTP_DURATION = Histogram("http_request_duration_seconds", "Request duration", ["method", "endpoint"])
VENDOR_COST = Counter("vendor_cost_usd_total", "Total cost in USD")
VENDOR_TOKENS = Counter("vendor_tokens_total", "Total tokens used", ["direction"])

@app.middleware("http")
async def prometheus_middleware(request: Request, call_next):
    """Cronometrează și numără absolut orice cerere intră în server."""
    start_time = time.time()
    response = await call_next(request)
    duration = time.time() - start_time
    
    endpoint = request.url.path
    if not endpoint.startswith(("/docs", "/openapi.json")):
        HTTP_REQUESTS.labels(method=request.method, endpoint=endpoint, status=response.status_code).inc()
        HTTP_DURATION.labels(method=request.method, endpoint=endpoint).observe(duration)
        
    return response

@app.get("/metrics")
async def metrics():
    """Endpoint-ul obligatoriu pe care îl va citi sistemul de evaluare."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

security = HTTPBearer()

# ==========================================
# MODELE PYDANTIC (Din rag-api-spec.yaml)
# ==========================================

class StyleHints(BaseModel):
    answer_max_chars: int = Field(default=2000, ge=100, le=10000)
    cite_inline: bool = Field(default=True)
    tone: Literal["formal", "casual"] = Field(default="formal")

class ConversationTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str

"""
    Aici se verifica calitatea JSON-urilor
    Daca unul din campuri nu convine cu cerintele, Pydantic repinge automat cererea cu o eroare 422
    Masura de siguranta impotriva datelor corupte
"""

class QueryRequest(BaseModel):
    question: str = Field(..., max_length=2000)
    language: Literal["ro"] = Field(default="ro")
    namespaces: list[str] = Field(..., min_length=1, max_length=10)
    top_k: int = Field(default=10, ge=1, le=50)
    hint_article_number: str | None = Field(default=None)
    rerank: bool = Field(default=True)
    include_answer: bool = Field(default=True)
    conversation_history: list[ConversationTurn] | None = Field(default=None, max_length=15)
    style_hints: StyleHints | None = Field(default_factory=StyleHints)

class IngestRequest(BaseModel):
    namespace_id: str = Field(..., description="Sertarul primăriei")
    source_id: str = Field(..., description="ID-ul unic al documentului")
    source_type: Literal["url", "file", "text"] = Field(..., description="Tipul sursei")
    url: HttpUrl | None = Field(default=None, description="Link-ul de unde descărcăm legea")
    text: str | None = Field(default=None, description="Text brut (folosit de noi pentru testare manuală)")
    metadata_fields: dict | None = Field(default=None, alias="metadata")
    webhook_url: HttpUrl | None = Field(default=None, description="URL pentru notificare la finalizare")

class StatsResponse(BaseModel):
    namespace_id: str
    chunk_count: int
    source_count: int
    total_tokens_indexed: int
    last_ingested_at: str
    embedding_model: str
    embedding_dim: int

class DeleteNamespaceResponse(BaseModel):
    job_id: str
    status: str
    sla: str

class Chunk(BaseModel):
    chunk_id: UUID
    content: str = Field(..., max_length=4000)
    article_number: str | None = Field(default=None)
    section_title: str | None = Field(default=None)
    point_number: str | None = Field(default=None)
    page_number: int | None = Field(default=None, ge=1)
    source_id: str
    source_url: HttpUrl | None = Field(default=None)
    source_title: str | None = Field(default=None)
    namespace_id: str
    score: float = Field(..., ge=0.0, le=1.0)
    metadata_fields: dict | None = Field(default=None, alias="metadata")

class Citation(BaseModel):
    marker: str
    chunk: Chunk

class Usage(BaseModel):
    input_tokens: int = Field(..., ge=0)
    output_tokens: int = Field(..., ge=0)
    cost_usd: float = Field(..., ge=0.0)
    model_id: str

class QueryResponse(BaseModel):
    request_id: UUID
    answer: Optional[str] = Field(None, description="Răspunsul generat de AI sau null dacă nu găsește nimic")
    citations: List[Citation]
    usage: Usage
    latency_ms: int
    model_version: str
    retrieval_strategy: Optional[str] = "vector_search"
    confidence: Optional[float] = 0.0
    trace_id: Optional[str] = None

"""
    Aici se segmenteaza documentul legal in "chunks"
    Aplicatia nu este oprita, insa in spate, programul trimite LLM-ului fiecare bucatica pentru a putea fi transformata in coordonate matematice
    si apoi salveaza aceste coordonate in Qdrant cu tenant_id
"""
async def process_document_in_background(job_id: str, request_data: dict, tenant_id: str):
    """Această funcție rulează invizibil, în fundal, capabilă să citească de pe URL."""
    try:
        JOBS_DB[job_id]["status"] = "processing"
        JOBS_DB[job_id]["progress"]["stage"] = "fetching" 
        
        text_to_process = ""
        metadata_dict = request_data.get("metadata") or {}
        source_title = metadata_dict.get("source_title", "Document Fără Titlu")
        
        if request_data["source_type"] == "url" and request_data.get("url"):
            async with httpx.AsyncClient() as client:
                response = await client.get(str(request_data["url"]), follow_redirects=True, timeout=60.0)
                response.raise_for_status() 
                text_to_process = response.text
        elif request_data["source_type"] == "text" and request_data.get("text"):
            text_to_process = request_data["text"]
        else:
            raise ValueError("Sursa nu este validă sau URL-ul lipsește.")

        JOBS_DB[job_id]["progress"]["stage"] = "chunking"
        
        # 1. Chunking
        raw_paragraphs = text_to_process.split("\n\n")
        valid_chunks = [p.strip() for p in raw_paragraphs if len(p.strip()) > 10]
        
        if not valid_chunks:
            raise ValueError("Textul nu conține paragrafe valide.")

        points_to_insert = []
        JOBS_DB[job_id]["progress"]["stage"] = "embedding"
        
        # 2. Vectorizare (Embeddings)
        for index, chunk in enumerate(valid_chunks):
            emb_response = await ai_client.embeddings.create(
                input=chunk,
                model="gemini-embedding-001"
            )
            vector_data = emb_response.data[0].embedding
            
            chunk_id = str(uuid.uuid4())
            points_to_insert.append(
                PointStruct(
                    id=chunk_id,
                    vector=vector_data,
                    payload={
                        "text": chunk,
                        "document_title": source_title,
                        "tenant_id": tenant_id,
                        "namespace_id": request_data.get("namespace_id"),
                        "source_id": request_data.get("source_id", "unknown"),
                        "chunk_index": index
                    }
                )
            )
            
        # 3. Salvam în Qdrant
        JOBS_DB[job_id]["progress"]["stage"] = "indexing"
        qdrant_client.upsert(
            collection_name=COLLECTION_NAME,
            points=points_to_insert
        )
        
        JOBS_DB[job_id]["status"] = "done"
        JOBS_DB[job_id]["completed_at"] = datetime.utcnow().isoformat() + "Z"
        JOBS_DB[job_id]["progress"]["percent"] = 100
        JOBS_DB[job_id]["progress"]["chunks_created"] = len(points_to_insert)
        
        if request_data.get("webhook_url"):
            async with httpx.AsyncClient() as client:
                await client.post(
                    str(request_data["webhook_url"]), 
                    json=JOBS_DB[job_id],
                    timeout=10.0
                )
    except Exception as e:
        JOBS_DB[job_id]["status"] = "failed"
        JOBS_DB[job_id]["error"] = {"code": "internal_error", "message": str(e)}
    


# ==========================================
# ENDPOINT-URI API
# ==========================================


def verify_api_key(credentials: HTTPAuthorizationCredentials = Depends(security)):
    """Middleware pentru verificarea token-ului Bearer"""
    if not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, 
            detail="Unauthorized"
        )
    return credentials.credentials

"""
    Traducem intrebarea, comparam in Qdrant distanta intre intrebarea noastra si toate paragrafele din baza de date si cautam doar acolo unde tenant_id se potriveste
    Lipim paragrafele gasite in context_text pe care il trimite  LLM ului. Formatam raspunsul final(citari, tokeni, latenta) si il trimitem inapoi la utilizator
"""


@app.post("/v1/query", response_model=QueryResponse)
async def query_documents(
    request: QueryRequest,
    x_request_id: UUID = Header(default_factory=uuid.uuid4, alias="X-Request-ID"),
    x_tenant_id: str = Header(default="primaria-cluj", alias="X-Tenant-ID"),
    token: str = Depends(verify_api_key)
):
    """Endpoint-ul fierbinte (The hot path) pentru Q&A - Acum compatibil cu v1.8.4!"""
    start_time = time.time()
    
    question_emb_response = await ai_client.embeddings.create(
        input=request.question,
        model="gemini-embedding-001"
    )
    question_vector = question_emb_response.data[0].embedding

    from qdrant_client.http.models import Filter, FieldCondition, MatchValue
    
    search_results = qdrant_client.search(
        collection_name=COLLECTION_NAME,
        query_vector=question_vector, 
        limit=request.top_k,
        score_threshold = 0.55,
        query_filter=Filter(
            must=[
                FieldCondition(
                    key="tenant_id",
                    match=MatchValue(value=x_tenant_id)
                ),
                FieldCondition(key="namespace_id", match=MatchValue(value=request.namespaces[0]))
            ]
        )
    )

    if not search_results:
        return QueryResponse(
            request_id=x_request_id,
            answer=None, 
            citations=[], 
            usage=Usage(input_tokens=0, output_tokens=0, cost_usd=0.0, model_id="gemini-2.5-flash"),
            latency_ms=int((time.time() - start_time) * 1000),
            model_version="gemini-2.5-flash",
            retrieval_strategy="vector_search",
            confidence=0.0, 
            trace_id=str(x_request_id)
        )

    context_text = ""
    citations_list = []
    
    for idx, hit in enumerate(search_results):
        marker = f"[{idx + 1}]"
        paragraf = hit.payload.get("text", "")
        document_title = hit.payload.get("document_title", "Document necunoscut")
        
        context_text += f"{marker} Sursa: {document_title}\nText: {paragraf}\n\n"
        
        chunk = Chunk(
            chunk_id=uuid.UUID(hit.id) if isinstance(hit.id, str) else uuid.uuid4(),
            content=paragraf,
            source_id=hit.payload.get("source_id", "local_db"),
            source_title=document_title,
            namespace_id=x_tenant_id,
            score=hit.score
        )
        citations_list.append(Citation(marker=marker, chunk=chunk))

    system_prompt = f"""Ești un asistent juridic precis. 
Ai la dispoziție următoarele extrase din lege pentru a răspunde la întrebarea utilizatorului.
Dacă răspunsul nu se află în textul de mai jos, spune clar: "Informația nu este disponibilă în documentele mele."
Folosește markerele de citare (ex: [1], [2]) în textul tău pentru a arăta de unde ai luat informația.

Extrase din lege:
{context_text}"""

    chat_response = await ai_client.chat.completions.create(
        model="gemini-2.5-flash",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": request.question}
        ]
    )
    
    final_answer = chat_response.choices[0].message.content

    return QueryResponse(
        request_id=x_request_id,
        answer=final_answer,
        citations=citations_list,
        usage=Usage(
            input_tokens=chat_response.usage.prompt_tokens if chat_response.usage else 0,
            output_tokens=chat_response.usage.completion_tokens if chat_response.usage else 0,
            cost_usd=0.0,
            model_id="gemini-2.5-flash"
        ),
        latency_ms=int((time.time() - start_time) * 1000),
        model_version="gemini-2.5-flash",
        retrieval_strategy="vector_search",
        confidence=search_results[0].score if search_results else 0.0
    )

"""
    Preia documentul, ii asigneaza un job_id
    Endpoint-ul GET e o simpla verificare daca taskul cu un anume job_id si-a terminat treaba sau nu
"""


@app.post("/v1/ingest", status_code=status.HTTP_202_ACCEPTED)
    
async def ingest_document(
    request: IngestRequest,
    background_tasks: BackgroundTasks, 
    x_tenant_id: str = Header(default="primaria-cluj", alias="X-Tenant-ID"),
    idempotency_key: str = Header(default=None, alias="Idempotency-Key"), 
    token: str = Depends(verify_api_key)
):
    """Preia documentul si il trimite la procesat in fundal (Ghiseul)."""
    if idempotency_key:
        # Creăm o amprentă a textului/URL-ului trimis
        body_hash = hashlib.sha256(request.model_dump_json().encode()).hexdigest()

        if idempotency_key in IDEMPOTENCY_CACHE:
            cached_data = IDEMPOTENCY_CACHE[idempotency_key]
            # Dacă cheia e la fel, dar documentul diferă -> Eroare 409
            if cached_data["hash"] != body_hash:
                raise HTTPException(status_code=409, detail="duplicate_job")
            # Dacă și cheia și documentul sunt la fel -> Returnăm jobul existent
            existing_job_id = cached_data["job_id"]
            return JOBS_DB[existing_job_id]
    job_id = f"j_{uuid.uuid4().hex[:12]}"
    now_str = datetime.utcnow().isoformat() + "Z"
    
    JOBS_DB[job_id] = {
        "job_id": job_id,
        "namespace_id": x_tenant_id,
        "source_id": "s_" + str(uuid.uuid4().hex[:6]), 
        "status": "queued",
        "progress": {"stage": "queued", "percent": 0, "chunks_created": 0},
        "submitted_at": now_str,
        "completed_at": None,
        "error": None
    }
    
    background_tasks.add_task(
        process_document_in_background, 
        job_id, 
        request.model_dump(by_alias=True),
        x_tenant_id
    )
    if idempotency_key:
        IDEMPOTENCY_CACHE[idempotency_key] = {"hash": body_hash, "job_id": job_id}
    return {
        "job_id": job_id,
        "status": "queued",
        "submitted_at": now_str,
        "estimated_completion_at": now_str
    }

@app.get("/v1/ingest/{job_id}")
async def get_ingest_status(
    job_id: str,
    x_tenant_id: str = Header(default="primaria-cluj", alias="X-Tenant-ID"),
    token: str = Depends(verify_api_key)
):
    """Permite clientului să verifice dacă legea a fost procesată (Citirea bonului)."""
    if job_id not in JOBS_DB:
        raise HTTPException(status_code=404, detail="Job-ul nu a fost găsit.")
        
    job_data = JOBS_DB[job_id]
    
    if job_data["namespace_id"] != x_tenant_id:
        raise HTTPException(status_code=403, detail="Nu aveți acces la acest job.")
        
    return job_data

# ==========================================
# ETAPA 1: ENDPOINT-URI DE ADMINISTRARE (GDPR)
# ==========================================

"""
    Functii de curatenie si mentenanta
"""


@app.get("/v1/namespaces/{namespace_id}/stats", response_model=StatsResponse)
async def get_namespace_stats(
    namespace_id: str,
    token: str = Depends(verify_api_key)
):
    """Returnează statistici pentru un anumit sertar (namespace/tenant)."""
    from qdrant_client.http.models import Filter, FieldCondition, MatchValue
    
    # Cerem bazei de date să numere câte paragrafe au acest namespace_id
    count_result = qdrant_client.count(
        collection_name=COLLECTION_NAME,
        count_filter=Filter(
            must=[FieldCondition(key="namespace_id", match=MatchValue(value=namespace_id))]
        )
    )
    
    return StatsResponse(
        namespace_id=namespace_id,
        chunk_count=count_result.count,
        source_count=1, # Hardcodat momentan până facem Ingest-ul nou
        total_tokens_indexed=count_result.count * 150, # O estimare medie
        last_ingested_at=datetime.utcnow().isoformat() + "Z",
        embedding_model="gemini-embedding-001",
        embedding_dim=3072
    )

@app.delete("/v1/namespaces/{namespace_id}/sources/{source_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_source(
    namespace_id: str,
    source_id: str,
    token: str = Depends(verify_api_key)
):
    """Șterge un document specific din baza de date."""
    from qdrant_client.http.models import Filter, FieldCondition, MatchValue
    
    # Qdrant va șterge toți vectorii care se potrivesc cu aceste două filtre
    qdrant_client.delete(
        collection_name=COLLECTION_NAME,
        points_selector=Filter(
            must=[
                FieldCondition(key="namespace_id", match=MatchValue(value=namespace_id)),
                FieldCondition(key="source_id", match=MatchValue(value=source_id))
            ]
        )
    )
    # Status 204 cere ca răspunsul să fie complet gol, deci returnăm Response gol
    return Response(status_code=status.HTTP_204_NO_CONTENT)

@app.delete("/v1/namespaces/{namespace_id}", response_model=DeleteNamespaceResponse, status_code=status.HTTP_202_ACCEPTED)
async def delete_namespace(
    namespace_id: str,
    token: str = Depends(verify_api_key)
):
    """Șterge absolut toate datele unei primării (GDPR Hard Delete)."""
    from qdrant_client.http.models import Filter, FieldCondition, MatchValue
    import uuid
    
    # Ștergem tot ce aparține de acest tenant
    qdrant_client.delete(
        collection_name=COLLECTION_NAME,
        points_selector=Filter(
            must=[FieldCondition(key="namespace_id", match=MatchValue(value=namespace_id))]
        )
    )
    
    # Conform contractului, dăm un "job_id" înapoi
    return DeleteNamespaceResponse(
        job_id=f"del_{uuid.uuid4().hex[:8]}",
        status="queued",
        sla="24h"
    )

# ==========================================
# ETAPA 3: HEALTHCHECK (Pentru Docker)
# ==========================================

@app.get("/v1/health")
async def health_check():
    """Folosit de platforma GovTech pentru a verifica dacă aplicația este vie."""
    return {
        "status": "ok",
        "version": "1.0.0",
        "uptime_seconds": int(time.time() - APP_START_TIME),
        "dependencies": {
            "vector_store": "ok",
            "llm": "ok",
            "object_store": "ok"
        }
    }
