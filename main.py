"""
Agno Consumer Service - Multi-Agent AI-powered message batch processing
Processes pending message batches using specialized AI agents:
- Sentinel: Detects crises, complaints, and churn risk
- Observer: Detects legal risks, data leaks, and fraud
"""
import os
import json
import asyncio
import logging
from datetime import datetime, timezone
from typing import Optional, List, Dict, Any
from uuid import uuid4

from fastapi import FastAPI, BackgroundTasks
from pydantic import BaseModel
from supabase import create_client, Client
from dotenv import load_dotenv
from agno.agent import Agent
from agno.models.openai import OpenAIChat

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("agno-consumer")

# Environment variables
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_SERVICE_KEY = os.getenv("SUPABASE_SERVICE_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
WORKER_ID = os.getenv("RAILWAY_REPLICA_ID", f"worker-{uuid4().hex[:8]}")
POLL_INTERVAL_SECONDS = int(os.getenv("POLL_INTERVAL_SECONDS", "30"))
BATCH_LOCK_TIMEOUT_MINUTES = int(os.getenv("BATCH_LOCK_TIMEOUT_MINUTES", "10"))

# Initialize Supabase client
supabase: Optional[Client] = None

# FastAPI app
app = FastAPI(
    title="Agno Consumer Service",
    description="Multi-Agent AI-powered message batch processing for IgnoHub",
    version="2.0.0"
)

# =============================================================================
# MULTI-AGENT DEFINITIONS
# =============================================================================

def create_sentinel_agent() -> Agent:
    """
    Sentinel Agent - Business Risk Detection
    Detects crises, complaints, and churn risk in conversations.
    """
    return Agent(
        name="Sentinel",
        model=OpenAIChat(id="gpt-4o", api_key=OPENAI_API_KEY),
        instructions=[
            "Você é o Sentinel, um agente especializado em detectar riscos de negócio.",
            "Analise conversas para identificar:",
            "- Crises: situações urgentes que exigem ação imediata",
            "- Reclamações: insatisfações de clientes ou membros do grupo",
            "- Risco de Churn: sinais de que alguém pode abandonar o serviço/grupo",
            "Classifique a severidade como: low, medium, high, critical",
            "Sempre responda em JSON válido no formato especificado."
        ],
        markdown=True
    )


def create_observer_agent() -> Agent:
    """
    Observer Agent - Compliance & Security Detection
    Detects legal risks, data leaks, and fraud.
    """
    return Agent(
        name="Observer",
        model=OpenAIChat(id="gpt-4o", api_key=OPENAI_API_KEY),
        instructions=[
            "Você é o Observer, um agente especializado em compliance e segurança.",
            "Analise conversas para identificar:",
            "- Riscos Jurídicos: menções a processos, ameaças legais, questões trabalhistas",
            "- Vazamento de Dados: compartilhamento de informações sensíveis (CPF, senhas, dados pessoais)",
            "- Fraudes: tentativas de golpe, phishing, engenharia social",
            "Classifique a severidade como: low, medium, high, critical",
            "Sempre responda em JSON válido no formato especificado."
        ],
        markdown=True
    )


def create_summarizer_agent() -> Agent:
    """
    Summarizer Agent - Content Summarization
    Generates comprehensive summaries of conversations.
    """
    return Agent(
        name="Summarizer",
        model=OpenAIChat(id="gpt-4o-mini", api_key=OPENAI_API_KEY),
        instructions=[
            "Você é um especialista em criar resumos de conversas.",
            "Gere resumos concisos mas completos que capturam:",
            "- Os principais tópicos discutidos",
            "- Decisões tomadas",
            "- Itens de ação identificados",
            "- Perguntas levantadas",
            "Sempre responda em JSON válido no formato especificado."
        ],
        markdown=True
    )


# =============================================================================
# PYDANTIC MODELS
# =============================================================================

class HealthResponse(BaseModel):
    status: str
    worker_id: str
    timestamp: str
    agents: List[str]

class ProcessingStats(BaseModel):
    batches_processed: int = 0
    summaries_created: int = 0
    alerts_created: int = 0
    sentinel_alerts: int = 0
    observer_alerts: int = 0
    errors: int = 0

class BatchPayload(BaseModel):
    batch_id: str
    messages: List[Dict[str, Any]]
    group_name: Optional[str] = None
    organization_id: Optional[str] = None
    group_id: Optional[str] = None

# Global stats
stats = ProcessingStats()
is_running = False


# =============================================================================
# DATABASE FUNCTIONS
# =============================================================================

def get_supabase() -> Client:
    """Get or create Supabase client."""
    global supabase
    if not supabase:
        if not SUPABASE_URL or not SUPABASE_SERVICE_KEY:
            raise ValueError("SUPABASE_URL and SUPABASE_SERVICE_KEY must be set")
        supabase = create_client(SUPABASE_URL, SUPABASE_SERVICE_KEY)
    return supabase


async def acquire_batch_lock(batch_id: str) -> bool:
    """Attempt to acquire a lock on a batch for processing."""
    try:
        db = get_supabase()
        now = datetime.now(timezone.utc).isoformat()
        
        result = db.table("message_batches").update({
            "locked_by": WORKER_ID,
            "locked_at": now,
            "status": "processing"
        }).eq("id", batch_id).eq("status", "pending").execute()
        
        return len(result.data) > 0
    except Exception as e:
        logger.error(f"Failed to acquire lock for batch {batch_id}: {e}")
        return False


async def release_batch_lock(batch_id: str, status: str = "pending", error: Optional[str] = None):
    """Release lock on a batch."""
    try:
        db = get_supabase()
        update_data = {
            "locked_by": None,
            "locked_at": None,
            "status": status
        }
        if error:
            update_data["error"] = error
        if status == "processed":
            update_data["processed_at"] = datetime.now(timezone.utc).isoformat()
        
        db.table("message_batches").update(update_data).eq("id", batch_id).execute()
    except Exception as e:
        logger.error(f"Failed to release lock for batch {batch_id}: {e}")


async def get_pending_batches(limit: int = 5) -> List[Dict[str, Any]]:
    """Fetch pending batches that are ready for processing."""
    try:
        db = get_supabase()
        
        result = db.table("message_batches")\
            .select("*")\
            .eq("status", "pending")\
            .is_("locked_by", "null")\
            .order("created_at", desc=False)\
            .limit(limit)\
            .execute()
        
        return result.data or []
    except Exception as e:
        logger.error(f"Failed to fetch pending batches: {e}")
        return []


async def get_batch_messages(batch_id: str) -> List[Dict[str, Any]]:
    """Fetch all messages for a specific batch."""
    try:
        db = get_supabase()
        
        result = db.table("messages")\
            .select("*")\
            .eq("batch_id", batch_id)\
            .order("message_ts", desc=False)\
            .execute()
        
        return result.data or []
    except Exception as e:
        logger.error(f"Failed to fetch messages for batch {batch_id}: {e}")
        return []


async def get_group_info(group_id: str) -> Optional[Dict[str, Any]]:
    """Fetch group information."""
    try:
        db = get_supabase()
        result = db.table("groups").select("*").eq("id", group_id).single().execute()
        return result.data
    except Exception as e:
        logger.error(f"Failed to fetch group {group_id}: {e}")
        return None


# =============================================================================
# MULTI-AGENT ANALYSIS FUNCTIONS
# =============================================================================

def format_messages_for_analysis(messages: List[Dict[str, Any]]) -> str:
    """Format messages into a text block for AI analysis."""
    lines = []
    for msg in messages:
        author = msg.get("author_hash", "unknown")[:8]
        timestamp = msg.get("message_ts", "")
        content = msg.get("content_text", "")
        lines.append(f"[{timestamp}] {author}: {content}")
    return "\n".join(lines)


def parse_agent_response(response_text: str) -> Dict[str, Any]:
    """Parse and clean agent JSON response."""
    try:
        # Clean up the response (remove markdown code blocks if present)
        if "```json" in response_text:
            response_text = response_text.split("```json")[1].split("```")[0]
        elif "```" in response_text:
            response_text = response_text.split("```")[1].split("```")[0]
        
        return json.loads(response_text.strip())
    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse agent response: {e}")
        return {}


async def run_sentinel_analysis(conversation_text: str, group_name: str) -> Dict[str, Any]:
    """Run Sentinel agent analysis for business risks."""
    try:
        sentinel = create_sentinel_agent()
        
        prompt = f"""
Analise a seguinte conversa do grupo "{group_name}" para detectar RISCOS DE NEGÓCIO.

CONVERSA:
{conversation_text}

Responda APENAS com JSON válido no seguinte formato:
{{
    "alerts": [
        {{
            "type": "crisis|complaint|churn_risk",
            "severity": "low|medium|high|critical",
            "title": "Título curto do alerta",
            "summary": "Descrição breve do problema",
            "evidence_excerpt": "Trecho relevante da conversa",
            "score": 0.0-1.0,
            "recommended_actions": ["ação1", "ação2"]
        }}
    ],
    "risk_score": 0.0-1.0,
    "analysis_notes": "Observações gerais sobre riscos de negócio"
}}

Se não houver alertas, retorne um array vazio para "alerts".
"""
        
        response = sentinel.run(prompt)
        response_text = response.content if hasattr(response, 'content') else str(response)
        
        result = parse_agent_response(response_text)
        result["agent"] = "sentinel"
        return result
        
    except Exception as e:
        logger.error(f"Sentinel analysis failed: {e}")
        return {"agent": "sentinel", "alerts": [], "error": str(e)}


async def run_observer_analysis(conversation_text: str, group_name: str) -> Dict[str, Any]:
    """Run Observer agent analysis for compliance and security."""
    try:
        observer = create_observer_agent()
        
        prompt = f"""
Analise a seguinte conversa do grupo "{group_name}" para detectar RISCOS DE COMPLIANCE E SEGURANÇA.

CONVERSA:
{conversation_text}

Responda APENAS com JSON válido no seguinte formato:
{{
    "alerts": [
        {{
            "type": "legal_risk|data_leak|fraud",
            "severity": "low|medium|high|critical",
            "title": "Título curto do alerta",
            "summary": "Descrição breve do problema",
            "evidence_excerpt": "Trecho relevante da conversa",
            "score": 0.0-1.0,
            "recommended_actions": ["ação1", "ação2"]
        }}
    ],
    "compliance_score": 0.0-1.0,
    "analysis_notes": "Observações gerais sobre compliance e segurança"
}}

Se não houver alertas, retorne um array vazio para "alerts".
"""
        
        response = observer.run(prompt)
        response_text = response.content if hasattr(response, 'content') else str(response)
        
        result = parse_agent_response(response_text)
        result["agent"] = "observer"
        return result
        
    except Exception as e:
        logger.error(f"Observer analysis failed: {e}")
        return {"agent": "observer", "alerts": [], "error": str(e)}


async def run_summarizer_analysis(conversation_text: str, group_name: str) -> Dict[str, Any]:
    """Run Summarizer agent to generate conversation summary."""
    try:
        summarizer = create_summarizer_agent()
        
        prompt = f"""
Crie um resumo da seguinte conversa do grupo "{group_name}".

CONVERSA:
{conversation_text}

Responda APENAS com JSON válido no seguinte formato:
{{
    "summary": "Resumo de 2-3 parágrafos dos principais tópicos discutidos",
    "highlights": {{
        "key_topics": ["tópico1", "tópico2"],
        "decisions_made": ["decisão1"],
        "action_items": ["ação1"],
        "questions_raised": ["pergunta1"]
    }},
    "sentiment_score": 0.0-1.0,
    "participant_count_estimate": 0
}}
"""
        
        response = summarizer.run(prompt)
        response_text = response.content if hasattr(response, 'content') else str(response)
        
        result = parse_agent_response(response_text)
        result["agent"] = "summarizer"
        return result
        
    except Exception as e:
        logger.error(f"Summarizer analysis failed: {e}")
        return {"agent": "summarizer", "summary": f"Failed: {str(e)}", "highlights": {}}


async def analyze_batch_with_multi_agents(
    batch: Dict[str, Any], 
    messages: List[Dict[str, Any]], 
    group: Optional[Dict[str, Any]]
) -> Dict[str, Any]:
    """Run all agents in parallel to analyze the message batch."""
    conversation_text = format_messages_for_analysis(messages)
    group_name = group.get("name", "Unknown Group") if group else "Unknown Group"
    
    # Run all agents in parallel
    sentinel_task = run_sentinel_analysis(conversation_text, group_name)
    observer_task = run_observer_analysis(conversation_text, group_name)
    summarizer_task = run_summarizer_analysis(conversation_text, group_name)
    
    sentinel_result, observer_result, summarizer_result = await asyncio.gather(
        sentinel_task, observer_task, summarizer_task,
        return_exceptions=True
    )
    
    # Handle any exceptions
    if isinstance(sentinel_result, Exception):
        sentinel_result = {"agent": "sentinel", "alerts": [], "error": str(sentinel_result)}
    if isinstance(observer_result, Exception):
        observer_result = {"agent": "observer", "alerts": [], "error": str(observer_result)}
    if isinstance(summarizer_result, Exception):
        summarizer_result = {"agent": "summarizer", "summary": "", "highlights": {}, "error": str(summarizer_result)}
    
    # Combine all alerts
    all_alerts = []
    all_alerts.extend(sentinel_result.get("alerts", []))
    all_alerts.extend(observer_result.get("alerts", []))
    
    return {
        "summary": summarizer_result.get("summary", ""),
        "highlights": summarizer_result.get("highlights", {}),
        "sentiment_score": summarizer_result.get("sentiment_score", 0.5),
        "alerts": all_alerts,
        "sentinel": sentinel_result,
        "observer": observer_result,
        "summarizer": summarizer_result
    }


# =============================================================================
# SAVE RESULTS TO DATABASE
# =============================================================================

async def save_summary(batch: Dict[str, Any], analysis: Dict[str, Any]) -> Optional[str]:
    """Save the generated summary to the database."""
    try:
        db = get_supabase()
        
        summary_data = {
            "organization_id": batch["organization_id"],
            "group_id": batch["group_id"],
            "batch_id": batch["id"],
            "period_start": batch["start_ts"],
            "period_end": batch["end_ts"],
            "summary_text": analysis.get("summary", ""),
            "highlights": analysis.get("highlights", {})
        }
        
        result = db.table("summaries").insert(summary_data).execute()
        
        if result.data:
            logger.info(f"Created summary for batch {batch['id']}")
            return result.data[0]["id"]
        return None
        
    except Exception as e:
        logger.error(f"Failed to save summary for batch {batch['id']}: {e}")
        return None


async def save_alerts(batch: Dict[str, Any], alerts: List[Dict[str, Any]], agent_name: str) -> int:
    """Save alerts generated from the analysis."""
    saved_count = 0
    
    if not alerts:
        return saved_count
    
    try:
        db = get_supabase()
        
        for alert in alerts:
            alert_data = {
                "organization_id": batch["organization_id"],
                "group_id": batch["group_id"],
                "batch_id": batch["id"],
                "agent": agent_name,
                "type": alert.get("type", "other"),
                "severity": alert.get("severity", "low"),
                "title": alert.get("title", "Untitled Alert"),
                "summary": alert.get("summary"),
                "evidence_excerpt": alert.get("evidence_excerpt"),
                "score": alert.get("score"),
                "recommended_actions": alert.get("recommended_actions", [])
            }
            
            result = db.table("alerts").insert(alert_data).execute()
            if result.data:
                saved_count += 1
                logger.info(f"Created {agent_name} alert: {alert_data['title']}")
        
    except Exception as e:
        logger.error(f"Failed to save alerts for batch {batch['id']}: {e}")
    
    return saved_count


# =============================================================================
# BATCH PROCESSING
# =============================================================================

async def process_batch(batch: Dict[str, Any]) -> bool:
    """Process a single message batch with multi-agent analysis."""
    batch_id = batch["id"]
    logger.info(f"Processing batch {batch_id} with multi-agent system")
    
    try:
        # Acquire lock
        if not await acquire_batch_lock(batch_id):
            logger.warning(f"Could not acquire lock for batch {batch_id}")
            return False
        
        # Fetch messages
        messages = await get_batch_messages(batch_id)
        if not messages:
            logger.warning(f"No messages found for batch {batch_id}")
            await release_batch_lock(batch_id, "processed")
            return True
        
        # Fetch group info
        group = await get_group_info(batch["group_id"])
        
        # Run multi-agent analysis
        analysis = await analyze_batch_with_multi_agents(batch, messages, group)
        
        # Save summary
        summary_id = await save_summary(batch, analysis)
        if summary_id:
            stats.summaries_created += 1
        
        # Save Sentinel alerts
        sentinel_alerts = analysis.get("sentinel", {}).get("alerts", [])
        sentinel_count = await save_alerts(batch, sentinel_alerts, "sentinel")
        stats.sentinel_alerts += sentinel_count
        stats.alerts_created += sentinel_count
        
        # Save Observer alerts
        observer_alerts = analysis.get("observer", {}).get("alerts", [])
        observer_count = await save_alerts(batch, observer_alerts, "observer")
        stats.observer_alerts += observer_count
        stats.alerts_created += observer_count
        
        # Mark batch as processed
        await release_batch_lock(batch_id, "processed")
        stats.batches_processed += 1
        
        logger.info(f"Successfully processed batch {batch_id} - Sentinel: {sentinel_count} alerts, Observer: {observer_count} alerts")
        return True
        
    except Exception as e:
        logger.error(f"Error processing batch {batch_id}: {e}")
        await release_batch_lock(batch_id, "error", str(e))
        stats.errors += 1
        return False


async def processing_loop():
    """Main processing loop that continuously polls for new batches."""
    global is_running
    is_running = True
    
    logger.info(f"Starting multi-agent processing loop (worker: {WORKER_ID}, interval: {POLL_INTERVAL_SECONDS}s)")
    logger.info("Agents active: Sentinel, Observer, Summarizer")
    
    while is_running:
        try:
            # Fetch pending batches
            batches = await get_pending_batches(limit=3)
            
            if batches:
                logger.info(f"Found {len(batches)} pending batches")
                for batch in batches:
                    await process_batch(batch)
            else:
                logger.debug("No pending batches found")
            
            # Wait before next poll
            await asyncio.sleep(POLL_INTERVAL_SECONDS)
            
        except Exception as e:
            logger.error(f"Error in processing loop: {e}")
            await asyncio.sleep(POLL_INTERVAL_SECONDS)
    
    logger.info("Processing loop stopped")


# =============================================================================
# API ENDPOINTS
# =============================================================================

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="ok" if is_running else "starting",
        worker_id=WORKER_ID,
        timestamp=datetime.now(timezone.utc).isoformat(),
        agents=["sentinel", "observer", "summarizer"]
    )


@app.get("/stats")
async def get_stats():
    """Get processing statistics."""
    return {
        "worker_id": WORKER_ID,
        "is_running": is_running,
        "agents": ["sentinel", "observer", "summarizer"],
        "stats": stats.model_dump(),
        "timestamp": datetime.now(timezone.utc).isoformat()
    }


@app.post("/v1/process-batch")
async def process_batch_endpoint(payload: BatchPayload):
    """
    Process a batch directly via API (for manual/external triggers).
    The Agno multi-agents analyze the batch and return structured results.
    """
    try:
        conversation_text = format_messages_for_analysis(payload.messages)
        group_name = payload.group_name or "Unknown Group"
        
        # Run multi-agent analysis
        sentinel_task = run_sentinel_analysis(conversation_text, group_name)
        observer_task = run_observer_analysis(conversation_text, group_name)
        summarizer_task = run_summarizer_analysis(conversation_text, group_name)
        
        sentinel_result, observer_result, summarizer_result = await asyncio.gather(
            sentinel_task, observer_task, summarizer_task,
            return_exceptions=True
        )
        
        # Handle exceptions
        if isinstance(sentinel_result, Exception):
            sentinel_result = {"agent": "sentinel", "alerts": [], "error": str(sentinel_result)}
        if isinstance(observer_result, Exception):
            observer_result = {"agent": "observer", "alerts": [], "error": str(observer_result)}
        if isinstance(summarizer_result, Exception):
            summarizer_result = {"agent": "summarizer", "summary": "", "error": str(summarizer_result)}
        
        return {
            "status": "processed",
            "batch_id": payload.batch_id,
            "summary": summarizer_result.get("summary", ""),
            "highlights": summarizer_result.get("highlights", {}),
            "sentinel": sentinel_result,
            "observer": observer_result,
            "total_alerts": len(sentinel_result.get("alerts", [])) + len(observer_result.get("alerts", []))
        }
        
    except Exception as e:
        logger.error(f"Error in process_batch_endpoint: {e}")
        return {"status": "error", "error": str(e)}


@app.post("/process/trigger")
async def trigger_processing(background_tasks: BackgroundTasks):
    """Manually trigger batch processing (for testing)."""
    batches = await get_pending_batches(limit=1)
    
    if not batches:
        return {"status": "no_pending_batches"}
    
    batch = batches[0]
    success = await process_batch(batch)
    
    return {
        "status": "processed" if success else "failed",
        "batch_id": batch["id"],
        "agents_used": ["sentinel", "observer", "summarizer"]
    }


# =============================================================================
# STARTUP & SHUTDOWN
# =============================================================================

@app.on_event("startup")
async def startup_event():
    """Start background processing on app startup."""
    logger.info("Agno Multi-Agent Consumer Service starting...")
    logger.info("Agents: Sentinel (business risks), Observer (compliance), Summarizer")
    
    # Verify configuration
    if not SUPABASE_URL or not SUPABASE_SERVICE_KEY:
        logger.error("Missing SUPABASE_URL or SUPABASE_SERVICE_KEY")
        return
    
    if not OPENAI_API_KEY:
        logger.error("Missing OPENAI_API_KEY")
        return
    
    # Test Supabase connection
    try:
        db = get_supabase()
        db.table("message_batches").select("id").limit(1).execute()
        logger.info("Supabase connection successful")
    except Exception as e:
        logger.error(f"Supabase connection failed: {e}")
        return
    
    # Start background processing loop
    asyncio.create_task(processing_loop())
    logger.info("Multi-agent processing loop started")


@app.on_event("shutdown")
async def shutdown_event():
    """Graceful shutdown."""
    global is_running
    is_running = False
    logger.info("Agno Multi-Agent Consumer Service shutting down...")


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
