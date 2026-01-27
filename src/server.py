import asyncio
import logging
import os
import time
from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .inference import (
    GenerationConfig,
    GenerationOutput,
    LLaDAInference,
    get_inference_engine,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


class ServerConfig:
    MODEL_NAME: str = os.getenv(
        "LLADA_MODEL_NAME",
        "inclusionAI/LLaDA-MoE-7B-A1B-Base"
    )
    DEVICE: str = os.getenv("LLADA_DEVICE", "cuda")
    LOAD_IN_4BIT: bool = os.getenv("LLADA_4BIT", "false").lower() == "true"
    LOAD_IN_8BIT: bool = os.getenv("LLADA_8BIT", "false").lower() == "true"
    HOST: str = os.getenv("LLADA_HOST", "0.0.0.0")
    PORT: int = int(os.getenv("LLADA_PORT", "8000"))
    MAX_CONCURRENT_REQUESTS: int = int(os.getenv("LLADA_MAX_CONCURRENT", "5"))


config = ServerConfig()

request_semaphore: Optional[asyncio.Semaphore] = None
inference_engine: Optional[LLaDAInference] = None


class GenerateRequest(BaseModel):
    prompt: str = Field(
        ...,
        description="Input text/code prompt",
        examples=["def fibonacci(n):"],
    )
    max_new_tokens: int = Field(default=128, ge=1, le=512)
    steps: int = Field(default=128, ge=1, le=256)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    cfg_scale: float = Field(default=0.0, ge=0.0, le=5.0)
    remasking_strategy: str = Field(default="low_confidence")
    
    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "prompt": "def fibonacci(n):",
                    "max_new_tokens": 128,
                    "steps": 64,
                    "temperature": 0.0,
                }
            ]
        }
    }


class GenerateResponse(BaseModel):
    generated_text: str
    input_text: str
    full_text: str
    num_tokens_generated: int
    generation_time_ms: float
    tokens_per_second: float


class BatchGenerateRequest(BaseModel):
    prompts: List[str] = Field(..., min_length=1, max_length=10)
    max_new_tokens: int = Field(default=128, ge=1, le=512)
    steps: int = Field(default=128, ge=1, le=256)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)


class BatchGenerateResponse(BaseModel):
    results: List[GenerateResponse]
    total_time_ms: float
    average_time_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str
    uptime_seconds: float


class ModelInfoResponse(BaseModel):
    loaded: bool
    model_name: str
    device: Optional[str] = None
    dtype: Optional[str] = None
    total_parameters: Optional[int] = None
    total_parameters_human: Optional[str] = None
    quantization: Optional[str] = None


server_start_time: float = 0.0


@asynccontextmanager
async def lifespan(app: FastAPI):
    global inference_engine, request_semaphore, server_start_time
    
    server_start_time = time.time()
    request_semaphore = asyncio.Semaphore(config.MAX_CONCURRENT_REQUESTS)
    
    logger.info("=" * 60)
    logger.info("Starting LLaDA Code Completion Server")
    logger.info("=" * 60)
    logger.info(f"Model: {config.MODEL_NAME}")
    logger.info(f"Device: {config.DEVICE}")
    logger.info(f"4-bit quantization: {config.LOAD_IN_4BIT}")
    logger.info(f"8-bit quantization: {config.LOAD_IN_8BIT}")
    logger.info(f"Max concurrent requests: {config.MAX_CONCURRENT_REQUESTS}")
    
    try:
        inference_engine = LLaDAInference(
            model_name=config.MODEL_NAME,
            device=config.DEVICE,
            load_in_4bit=config.LOAD_IN_4BIT,
            load_in_8bit=config.LOAD_IN_8BIT,
        )
        inference_engine.load_model()
        logger.info("Model loaded successfully!")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        inference_engine = None
    
    logger.info(f"Server ready at http://{config.HOST}:{config.PORT}")
    logger.info("=" * 60)
    
    yield
    
    logger.info("Shutting down server...")
    if inference_engine is not None:
        inference_engine.model = None
        inference_engine.tokenizer = None


app = FastAPI(
    title="LLaDA Code Completion API",
    description="REST API for LLaDA-MoE diffusion language model for code completion.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", response_model=dict)
async def root():
    return {
        "name": "LLaDA Code Completion API",
        "version": "1.0.0",
        "model": config.MODEL_NAME,
        "docs_url": "/docs",
        "health_url": "/health",
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(
        status="healthy" if inference_engine and inference_engine.is_loaded() else "degraded",
        model_loaded=inference_engine is not None and inference_engine.is_loaded(),
        model_name=config.MODEL_NAME,
        uptime_seconds=time.time() - server_start_time,
    )


@app.get("/model/info", response_model=ModelInfoResponse)
async def model_info():
    if inference_engine is None:
        return ModelInfoResponse(loaded=False, model_name=config.MODEL_NAME)
    
    info = inference_engine.get_model_info()
    return ModelInfoResponse(**info)


@app.post("/generate", response_model=GenerateResponse)
async def generate(request: GenerateRequest):
    if inference_engine is None or not inference_engine.is_loaded():
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please wait for model initialization.",
        )
    
    async with request_semaphore:
        try:
            gen_config = GenerationConfig(
                max_new_tokens=request.max_new_tokens,
                steps=request.steps,
                temperature=request.temperature,
                cfg_scale=request.cfg_scale,
                remasking_strategy=request.remasking_strategy,
            )
            
            loop = asyncio.get_event_loop()
            output = await loop.run_in_executor(
                None,
                lambda: inference_engine.generate(request.prompt, gen_config),
            )
            
            return GenerateResponse(
                generated_text=output.generated_text,
                input_text=output.input_text,
                full_text=output.full_text,
                num_tokens_generated=output.num_tokens_generated,
                generation_time_ms=output.generation_time_ms,
                tokens_per_second=output.tokens_per_second,
            )
            
        except Exception as e:
            logger.error(f"Generation error: {e}")
            raise HTTPException(
                status_code=500,
                detail=f"Generation failed: {str(e)}",
            )


@app.post("/generate/batch", response_model=BatchGenerateResponse)
async def generate_batch(request: BatchGenerateRequest):
    if inference_engine is None or not inference_engine.is_loaded():
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please wait for model initialization.",
        )
    
    async with request_semaphore:
        try:
            gen_config = GenerationConfig(
                max_new_tokens=request.max_new_tokens,
                steps=request.steps,
                temperature=request.temperature,
            )
            
            start_time = time.time()
            
            loop = asyncio.get_event_loop()
            outputs = await loop.run_in_executor(
                None,
                lambda: [
                    inference_engine.generate(prompt, gen_config)
                    for prompt in request.prompts
                ],
            )
            
            total_time = (time.time() - start_time) * 1000
            
            results = [
                GenerateResponse(
                    generated_text=o.generated_text,
                    input_text=o.input_text,
                    full_text=o.full_text,
                    num_tokens_generated=o.num_tokens_generated,
                    generation_time_ms=o.generation_time_ms,
                    tokens_per_second=o.tokens_per_second,
                )
                for o in outputs
            ]
            
            return BatchGenerateResponse(
                results=results,
                total_time_ms=total_time,
                average_time_ms=total_time / len(request.prompts),
            )
            
        except Exception as e:
            logger.error(f"Batch generation error: {e}")
            raise HTTPException(
                status_code=500,
                detail=f"Batch generation failed: {str(e)}",
            )


@app.post("/complete", response_model=GenerateResponse)
async def complete_code(request: GenerateRequest):
    return await generate(request)


@app.get("/metrics")
async def metrics():
    uptime = time.time() - server_start_time
    model_loaded = 1 if (inference_engine and inference_engine.is_loaded()) else 0
    
    metrics_text = f"""# HELP llada_uptime_seconds Server uptime in seconds
# TYPE llada_uptime_seconds gauge
llada_uptime_seconds {uptime:.2f}

# HELP llada_model_loaded Whether the model is loaded (1) or not (0)
# TYPE llada_model_loaded gauge
llada_model_loaded {model_loaded}
"""
    
    return JSONResponse(
        content=metrics_text,
        media_type="text/plain",
    )


def main():
    import uvicorn
    import sys
    import os
    
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    uvicorn.run(
        "src.server:app",
        host=config.HOST,
        port=config.PORT,
        workers=1,
        log_level="info",
    )


if __name__ == "__main__":
    main()
