# Agno Multi-Agent Service

AI-powered message batch processing service using a multi-agent architecture for intelligent conversation analysis.

## 🤖 Agents

| Agent | Model | Purpose |
|-------|-------|---------|
| **Sentinel** | gpt-4o | Detects crises, complaints, and churn risk |
| **Observer** | gpt-4o | Detects legal risks, data leaks, and fraud |
| **Summarizer** | gpt-4o-mini | Generates summaries and highlights |

## 🚀 Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Set environment variables
cp .env.example .env
# Edit .env with your credentials

# Run locally
python main.py
```

## 📋 Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `SUPABASE_URL` | ✅ | Supabase project URL |
| `SUPABASE_SERVICE_KEY` | ✅ | Supabase service role key |
| `OPENAI_API_KEY` | ✅ | OpenAI API key |
| `POLL_INTERVAL_SECONDS` | ❌ | Polling interval (default: 30) |
| `BATCH_LOCK_TIMEOUT_MINUTES` | ❌ | Lock timeout (default: 10) |

## 🌐 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check with agent list |
| `/stats` | GET | Processing statistics |
| `/v1/process-batch` | POST | Process batch via API |
| `/process/trigger` | POST | Manual processing trigger |

## 🐳 Docker

```bash
docker build -t agno-service .
docker run -p 8000:8000 --env-file .env agno-service
```

## 🚂 Railway Deployment

The service is configured for Railway deployment:

1. Create a new Railway project
2. Link and deploy: `railway up`
3. Add environment variables in Railway dashboard
4. Generate domain: `railway domain`

## 📊 Processing Flow

```
Pending Batch → Acquire Lock → Fetch Messages
       ↓
  ┌────┴────┬────────┐
  ↓         ↓        ↓
Sentinel  Observer  Summarizer
  ↓         ↓        ↓
  └────┬────┴────────┘
       ↓
 Merge Results → Save to DB → Release Lock
```

## 📁 Project Structure

```
agno-service/
├── main.py           # Multi-agent FastAPI service
├── requirements.txt  # Python dependencies
├── Dockerfile        # Docker configuration
├── railway.toml      # Railway deployment config
└── .env.example      # Environment template
```

## 📄 License

MIT
