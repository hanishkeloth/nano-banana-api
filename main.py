from fastapi import FastAPI, HTTPException, UploadFile, File, BackgroundTasks, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from pydantic import BaseModel, Field, validator
from typing import Optional, List, Dict, Any
import torch
import io
import base64
import uuid
import os
import asyncio
import time
import logging
from datetime import datetime
from pathlib import Path
import json
import traceback

from model_loader import ModelManager
from config import settings

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

model_manager = None
generation_queue = asyncio.Queue(maxsize=settings.MAX_QUEUE_SIZE)
active_generations = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model_manager
    try:
        logger.info("Starting up FastAPI application...")
        logger.info(f"GPU Available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            logger.info(f"GPU Device: {torch.cuda.get_device_name(0)}")
            logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        
        model_manager = ModelManager()
        await model_manager.initialize()
        
        logger.info("Model warm-up in progress...")
        if settings.WARM_UP_ON_START:
            await model_manager.warmup()
        
        logger.info("Application startup complete!")
        
    except Exception as e:
        logger.error(f"Failed to start application: {str(e)}")
        raise
    
    yield
    
    logger.info("Shutting down application...")
    if model_manager:
        await model_manager.cleanup()
    logger.info("Application shutdown complete!")

app = FastAPI(
    title="Nano-Banana Image Generation API",
    description="High-performance local GPU image generation API",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ImageGenerationRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=2000, description="Text prompt for image generation")
    negative_prompt: Optional[str] = Field(None, max_length=1000, description="Negative prompt to avoid certain features")
    width: Optional[int] = Field(512, ge=64, le=2048, description="Image width in pixels")
    height: Optional[int] = Field(512, ge=64, le=2048, description="Image height in pixels")
    num_inference_steps: Optional[int] = Field(50, ge=1, le=500, description="Number of denoising steps")
    guidance_scale: Optional[float] = Field(7.5, ge=1.0, le=20.0, description="Guidance scale for generation")
    seed: Optional[int] = Field(None, description="Random seed for reproducibility")
    num_images: Optional[int] = Field(1, ge=1, le=4, description="Number of images to generate")
    scheduler: Optional[str] = Field("PNDM", description="Scheduler type (PNDM, DDIM, DPM, etc.)")
    output_format: Optional[str] = Field("base64", description="Output format: base64, url, or bytes")
    
    @validator('width', 'height')
    def validate_dimensions(cls, v):
        if v % 8 != 0:
            raise ValueError('Width and height must be divisible by 8')
        return v

class ImageEditRequest(BaseModel):
    image_base64: str = Field(..., description="Base64 encoded input image")
    prompt: str = Field(..., min_length=1, max_length=2000, description="Edit instruction prompt")
    mask_base64: Optional[str] = Field(None, description="Base64 encoded mask image for inpainting")
    strength: Optional[float] = Field(0.8, ge=0.0, le=1.0, description="Strength of the edit")
    guidance_scale: Optional[float] = Field(7.5, ge=1.0, le=20.0, description="Guidance scale")
    num_inference_steps: Optional[int] = Field(50, ge=1, le=500, description="Number of steps")
    seed: Optional[int] = Field(None, description="Random seed")

class GenerationResponse(BaseModel):
    request_id: str
    status: str
    images: Optional[List[Dict[str, Any]]] = None
    error: Optional[str] = None
    generation_time: Optional[float] = None
    metadata: Optional[Dict[str, Any]] = None

class SystemStatus(BaseModel):
    status: str
    gpu_available: bool
    gpu_name: Optional[str]
    gpu_memory_total: Optional[float]
    gpu_memory_used: Optional[float]
    model_loaded: bool
    queue_size: int
    active_generations: int
    uptime_seconds: float

@app.get("/", response_model=Dict[str, str])
async def root():
    return {
        "message": "Nano-Banana Image Generation API is running!",
        "documentation": "/docs",
        "health": "/health"
    }

@app.get("/health", response_model=SystemStatus)
async def health_check():
    uptime = time.time() - app.state.start_time if hasattr(app.state, 'start_time') else 0
    
    gpu_info = {}
    if torch.cuda.is_available():
        gpu_info = {
            "gpu_available": True,
            "gpu_name": torch.cuda.get_device_name(0),
            "gpu_memory_total": torch.cuda.get_device_properties(0).total_memory / 1e9,
            "gpu_memory_used": torch.cuda.memory_allocated(0) / 1e9
        }
    else:
        gpu_info = {
            "gpu_available": False,
            "gpu_name": None,
            "gpu_memory_total": None,
            "gpu_memory_used": None
        }
    
    return SystemStatus(
        status="healthy" if model_manager and model_manager.is_ready else "initializing",
        model_loaded=model_manager.is_ready if model_manager else False,
        queue_size=generation_queue.qsize(),
        active_generations=len(active_generations),
        uptime_seconds=uptime,
        **gpu_info
    )

@app.post("/generate", response_model=GenerationResponse)
async def generate_image(request: ImageGenerationRequest, background_tasks: BackgroundTasks):
    if not model_manager or not model_manager.is_ready:
        raise HTTPException(status_code=503, detail="Model is not ready yet")
    
    request_id = str(uuid.uuid4())
    start_time = time.time()
    
    try:
        logger.info(f"Processing generation request {request_id}: {request.prompt[:50]}...")
        
        if generation_queue.full():
            raise HTTPException(status_code=429, detail="Generation queue is full. Please try again later.")
        
        generation_params = request.dict()
        generation_params['request_id'] = request_id
        
        await generation_queue.put(generation_params)
        active_generations[request_id] = {"status": "queued", "start_time": start_time}
        
        images = await model_manager.generate(generation_params)
        
        generation_time = time.time() - start_time
        
        if request.output_format == "base64":
            formatted_images = []
            for img in images:
                buffered = io.BytesIO()
                img.save(buffered, format="PNG")
                img_base64 = base64.b64encode(buffered.getvalue()).decode()
                formatted_images.append({
                    "base64": img_base64,
                    "format": "PNG"
                })
        else:
            formatted_images = [{"url": f"/image/{request_id}_{i}.png"} for i in range(len(images))]
        
        active_generations[request_id] = {
            "status": "completed",
            "images": images,
            "generation_time": generation_time
        }
        
        return GenerationResponse(
            request_id=request_id,
            status="completed",
            images=formatted_images,
            generation_time=generation_time,
            metadata={
                "prompt": request.prompt,
                "model": settings.MODEL_NAME,
                "dimensions": f"{request.width}x{request.height}",
                "steps": request.num_inference_steps
            }
        )
        
    except Exception as e:
        logger.error(f"Generation failed for {request_id}: {str(e)}\n{traceback.format_exc()}")
        active_generations[request_id] = {"status": "failed", "error": str(e)}
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")

@app.post("/edit", response_model=GenerationResponse)
async def edit_image(request: ImageEditRequest):
    if not model_manager or not model_manager.is_ready:
        raise HTTPException(status_code=503, detail="Model is not ready yet")
    
    request_id = str(uuid.uuid4())
    start_time = time.time()
    
    try:
        logger.info(f"Processing edit request {request_id}: {request.prompt[:50]}...")
        
        image_bytes = base64.b64decode(request.image_base64)
        image = Image.open(io.BytesIO(image_bytes))
        
        mask = None
        if request.mask_base64:
            mask_bytes = base64.b64decode(request.mask_base64)
            mask = Image.open(io.BytesIO(mask_bytes))
        
        edited_images = await model_manager.edit(
            image=image,
            prompt=request.prompt,
            mask=mask,
            strength=request.strength,
            guidance_scale=request.guidance_scale,
            num_inference_steps=request.num_inference_steps,
            seed=request.seed
        )
        
        generation_time = time.time() - start_time
        
        formatted_images = []
        for img in edited_images:
            buffered = io.BytesIO()
            img.save(buffered, format="PNG")
            img_base64 = base64.b64encode(buffered.getvalue()).decode()
            formatted_images.append({
                "base64": img_base64,
                "format": "PNG"
            })
        
        return GenerationResponse(
            request_id=request_id,
            status="completed",
            images=formatted_images,
            generation_time=generation_time,
            metadata={
                "prompt": request.prompt,
                "edit_strength": request.strength,
                "steps": request.num_inference_steps
            }
        )
        
    except Exception as e:
        logger.error(f"Edit failed for {request_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Edit failed: {str(e)}")

@app.post("/upload-generate")
async def upload_and_generate(
    file: UploadFile = File(...),
    prompt: str = "",
    style: Optional[str] = None
):
    if not model_manager or not model_manager.is_ready:
        raise HTTPException(status_code=503, detail="Model is not ready yet")
    
    request_id = str(uuid.uuid4())
    
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        
        generation_params = {
            "prompt": prompt or "Transform this image",
            "style": style,
            "input_image": image
        }
        
        results = await model_manager.generate_with_style(generation_params)
        
        formatted_images = []
        for img in results:
            buffered = io.BytesIO()
            img.save(buffered, format="PNG")
            img_base64 = base64.b64encode(buffered.getvalue()).decode()
            formatted_images.append({
                "base64": img_base64,
                "format": "PNG"
            })
        
        return GenerationResponse(
            request_id=request_id,
            status="completed",
            images=formatted_images
        )
        
    except Exception as e:
        logger.error(f"Upload generation failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")

@app.get("/status/{request_id}", response_model=GenerationResponse)
async def get_generation_status(request_id: str):
    if request_id not in active_generations:
        raise HTTPException(status_code=404, detail="Request ID not found")
    
    generation = active_generations[request_id]
    return GenerationResponse(
        request_id=request_id,
        status=generation["status"],
        error=generation.get("error"),
        generation_time=generation.get("generation_time")
    )

@app.delete("/cancel/{request_id}")
async def cancel_generation(request_id: str):
    if request_id not in active_generations:
        raise HTTPException(status_code=404, detail="Request ID not found")
    
    if active_generations[request_id]["status"] == "completed":
        return {"message": "Generation already completed"}
    
    active_generations[request_id]["status"] = "cancelled"
    return {"message": f"Generation {request_id} cancelled"}

@app.get("/models")
async def list_models():
    if not model_manager:
        raise HTTPException(status_code=503, detail="Model manager not initialized")
    
    return {
        "current_model": settings.MODEL_NAME,
        "available_models": model_manager.get_available_models(),
        "supported_schedulers": ["PNDM", "DDIM", "DPM", "Euler", "EulerAncestral", "LMS"]
    }

@app.post("/models/switch")
async def switch_model(model_name: str):
    if not model_manager:
        raise HTTPException(status_code=503, detail="Model manager not initialized")
    
    try:
        await model_manager.switch_model(model_name)
        return {"message": f"Successfully switched to model: {model_name}"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to switch model: {str(e)}")

@app.on_event("startup")
async def startup_event():
    app.state.start_time = time.time()
    logger.info("FastAPI application started")

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception: {str(exc)}\n{traceback.format_exc()}")
    return JSONResponse(
        status_code=500,
        content={"detail": "An unexpected error occurred. Please try again later."}
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=settings.PORT,
        reload=settings.DEBUG,
        log_level="info",
        workers=1
    )