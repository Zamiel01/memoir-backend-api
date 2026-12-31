# Memoir Search Backend API

FastAPI service that powers semantic mood/moment search for the Memoir event platform. Users can search events by natural language (e.g. `"bride dancing"`, `"cutting of the cake"`) and get back matching media items ranked by semantic similarity.

## Stack

- **FastAPI** — web framework
- **FastEmbed (ONNX Runtime)** — `BAAI/bge-small-en-v1.5` produces 384-dim semantic vectors for text, enabling semantic search on captions and tags (~45 MB model download, no PyTorch, no CUDA)
- **JSON file** — local vector store (`vectors.json`)

## File layout

```
memoir-backend-api/
├── main.py            # FastAPI app + endpoints
├── embedder.py        # UniversalEmbedder wrapper (FastEmbed text)
├── store.py           # JSON vector store + cosine similarity
├── models.py          # Pydantic request/response schemas
├── download_models.py # Pre-download FastEmbed model
├── requirements.txt   # Python dependencies
├── vectors.json       # created at runtime (vector store)
└── README.md
```

## Local setup

```bash
# 1. Create venv (optional but recommended)
python -m venv .venv
source .venv/bin/activate   # Linux/macOS
# .\.venv\Scripts\Activate.ps1   # Windows PowerShell

# 2. Install dependencies
pip install -r requirements.txt

# 3. Pre-download the FastEmbed model (~45 MB)
python download_models.py

# 4. Start the server
uvicorn main:app --host 0.0.0.0 --port 8000
```

The API is now at `http://localhost:8000`.

## AWS EC2 deployment

1. Launch an EC2 instance (Ubuntu) and note its **public IP**.
2. In the EC2 Security Group, add an inbound rule:
   - Type: Custom TCP
   - Port range: `8000`
   - Source: `0.0.0.0/0` (or restrict to your IP)
3. SSH into the instance, install Python + pip, clone this repo.
4. Run `pip install -r requirements.txt` and `python download_models.py`.
5. Start with `nohup uvicorn main:app --host 0.0.0.0 --port 8000 &` (or use systemd).
6. Call it from your Memoir frontend: `http://<aws-public-ip>:8000/search`

## API reference

### `GET /health`
Health check. Returns `{"status": "ok", "model_loaded": true}`.

### `POST /search`
Semantic search.

**Request:**
```json
{
  "query": "bride dancing",
  "event_id": "optional-event-id",
  "limit": 10
}
```

**Response:**
```json
{
  "query": "bride dancing",
  "results": [
    {
      "media_id": "media-123",
      "event_id": "evt-abc",
      "score": 0.87,
      "caption": "Bride on the dance floor",
      "tags": ["dance", "reception"],
      "taken_at": 1735689600
    }
  ],
  "total": 5
}
```

### `POST /index`
Index media items for an event. The caption and tags are combined and embedded semantically.

**Request:**
```json
{
  "event_id": "evt-abc",
  "media_items": [
    {
      "id": "media-123",
      "caption": "Bride on the dance floor",
      "tags": ["dance", "reception", "bride"],
      "taken_at": 1735689600
    }
  ]
}
```

**Response:**
```json
{ "event_id": "evt-abc", "indexed": 1, "skipped": 0 }
```

### `GET /stats`
Store statistics:
```json
{ "total_vectors": 42, "embedding_dimension": 384, "model": "BAAI/bge-small-en-v1.5" }
```

### `DELETE /index/{event_id}`
Remove all embeddings for an event.

## Notes

- `vectors.json` persists embeddings between restarts. Delete it to reset the index.
- Search is semantic on caption + tags text, so `"bride dancing"` will match items tagged with `bride`, `dance`, `reception`, etc. — even if the exact words differ.
- CORS is set to `allow_origins=["*"]` — restrict this to your frontend domain/IP before production use.
- If you later switch back to CLIP/MediaPipe, replace `embedder.py` — the store and API stay the same.
