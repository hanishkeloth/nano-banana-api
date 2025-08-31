import torch
from diffusers import (
    StableDiffusionPipeline,
    StableDiffusionImg2ImgPipeline,
    StableDiffusionInpaintPipeline,
    DiffusionPipeline,
    DPMSolverMultistepScheduler,
    DDIMScheduler,
    PNDMScheduler,
    EulerDiscreteScheduler,
    EulerAncestralDiscreteScheduler,
    LMSDiscreteScheduler,
    AutoPipelineForText2Image,
    AutoPipelineForImage2Image
)
from transformers import CLIPTextModel, CLIPTokenizer
from PIL import Image
import asyncio
import logging
import gc
import os
from typing import Optional, List, Dict, Any, Union
from pathlib import Path
import numpy as np
from huggingface_hub import snapshot_download, login
from config import settings
import warnings
warnings.filterwarnings("ignore")

logger = logging.getLogger(__name__)

class ModelManager:
    def __init__(self):
        self.device = self._get_device()
        self.dtype = torch.float16 if self.device != "cpu" else torch.float32
        self.pipeline = None
        self.img2img_pipeline = None
        self.inpaint_pipeline = None
        self.is_ready = False
        self.current_model = None
        self.scheduler_map = {
            "PNDM": PNDMScheduler,
            "DDIM": DDIMScheduler,
            "DPM": DPMSolverMultistepScheduler,
            "Euler": EulerDiscreteScheduler,
            "EulerAncestral": EulerAncestralDiscreteScheduler,
            "LMS": LMSDiscreteScheduler
        }
        
    def _get_device(self) -> str:
        if torch.cuda.is_available():
            device = "cuda"
            logger.info(f"Using CUDA device: {torch.cuda.get_device_name(0)}")
        elif torch.backends.mps.is_available():
            device = "mps"
            logger.info("Using Apple Metal Performance Shaders")
        else:
            device = "cpu"
            logger.warning("No GPU detected, using CPU (will be slower)")
        return device
    
    async def initialize(self):
        try:
            logger.info(f"Initializing model: {settings.MODEL_NAME}")
            
            if settings.HF_TOKEN:
                login(token=settings.HF_TOKEN)
                logger.info("Logged in to Hugging Face")
            
            await self._load_model(settings.MODEL_NAME)
            
            self.is_ready = True
            logger.info("Model manager initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize model: {str(e)}")
            raise
    
    async def _load_model(self, model_name: str):
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self._load_model_sync, model_name)
    
    def _load_model_sync(self, model_name: str):
        try:
            logger.info(f"Loading model: {model_name}")
            
            model_path = self._get_model_path(model_name)
            
            pipeline_kwargs = {
                "torch_dtype": self.dtype,
                "safety_checker": None if settings.DISABLE_SAFETY_CHECKER else "default",
                "requires_safety_checker": not settings.DISABLE_SAFETY_CHECKER,
            }
            
            if settings.USE_XFORMERS and self.device == "cuda":
                pipeline_kwargs["enable_xformers"] = True
            
            if "flux" in model_name.lower():
                from diffusers import FluxPipeline
                self.pipeline = FluxPipeline.from_pretrained(
                    model_path,
                    **pipeline_kwargs
                ).to(self.device)
            elif "sdxl" in model_name.lower():
                from diffusers import StableDiffusionXLPipeline
                self.pipeline = StableDiffusionXLPipeline.from_pretrained(
                    model_path,
                    **pipeline_kwargs
                ).to(self.device)
            else:
                self.pipeline = StableDiffusionPipeline.from_pretrained(
                    model_path,
                    **pipeline_kwargs
                ).to(self.device)
                
                self.img2img_pipeline = StableDiffusionImg2ImgPipeline(
                    vae=self.pipeline.vae,
                    text_encoder=self.pipeline.text_encoder,
                    tokenizer=self.pipeline.tokenizer,
                    unet=self.pipeline.unet,
                    scheduler=self.pipeline.scheduler,
                    safety_checker=self.pipeline.safety_checker,
                    feature_extractor=self.pipeline.feature_extractor,
                    requires_safety_checker=not settings.DISABLE_SAFETY_CHECKER
                ).to(self.device)
                
                self.inpaint_pipeline = StableDiffusionInpaintPipeline(
                    vae=self.pipeline.vae,
                    text_encoder=self.pipeline.text_encoder,
                    tokenizer=self.pipeline.tokenizer,
                    unet=self.pipeline.unet,
                    scheduler=self.pipeline.scheduler,
                    safety_checker=self.pipeline.safety_checker,
                    feature_extractor=self.pipeline.feature_extractor,
                    requires_safety_checker=not settings.DISABLE_SAFETY_CHECKER
                ).to(self.device)
            
            if settings.ENABLE_ATTENTION_SLICING:
                self.pipeline.enable_attention_slicing()
                if self.img2img_pipeline:
                    self.img2img_pipeline.enable_attention_slicing()
                if self.inpaint_pipeline:
                    self.inpaint_pipeline.enable_attention_slicing()
            
            if settings.ENABLE_VAE_SLICING:
                self.pipeline.enable_vae_slicing()
                if self.img2img_pipeline:
                    self.img2img_pipeline.enable_vae_slicing()
                if self.inpaint_pipeline:
                    self.inpaint_pipeline.enable_vae_slicing()
            
            if settings.USE_XFORMERS and self.device == "cuda":
                try:
                    self.pipeline.enable_xformers_memory_efficient_attention()
                    if self.img2img_pipeline:
                        self.img2img_pipeline.enable_xformers_memory_efficient_attention()
                    if self.inpaint_pipeline:
                        self.inpaint_pipeline.enable_xformers_memory_efficient_attention()
                    logger.info("xFormers memory efficient attention enabled")
                except Exception as e:
                    logger.warning(f"Could not enable xFormers: {e}")
            
            if settings.COMPILE_MODEL and self.device == "cuda":
                try:
                    self.pipeline.unet = torch.compile(self.pipeline.unet, mode="reduce-overhead")
                    logger.info("Model compiled with torch.compile")
                except Exception as e:
                    logger.warning(f"Could not compile model: {e}")
            
            self.current_model = model_name
            logger.info(f"Model loaded successfully: {model_name}")
            
        except Exception as e:
            logger.error(f"Failed to load model: {str(e)}")
            raise
    
    def _get_model_path(self, model_name: str) -> str:
        if os.path.exists(model_name):
            return model_name
        
        cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
        local_path = cache_dir / model_name.replace("/", "--")
        
        if local_path.exists():
            return str(local_path)
        
        return model_name
    
    async def generate(self, params: Dict[str, Any]) -> List[Image.Image]:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._generate_sync, params)
    
    def _generate_sync(self, params: Dict[str, Any]) -> List[Image.Image]:
        try:
            prompt = params.get("prompt", "")
            negative_prompt = params.get("negative_prompt", settings.DEFAULT_NEGATIVE_PROMPT)
            width = params.get("width", 512)
            height = params.get("height", 512)
            num_inference_steps = params.get("num_inference_steps", 50)
            guidance_scale = params.get("guidance_scale", 7.5)
            seed = params.get("seed")
            num_images = params.get("num_images", 1)
            scheduler_name = params.get("scheduler", "PNDM")
            
            if seed is not None:
                generator = torch.Generator(device=self.device).manual_seed(seed)
            else:
                generator = None
            
            if scheduler_name in self.scheduler_map:
                scheduler_class = self.scheduler_map[scheduler_name]
                self.pipeline.scheduler = scheduler_class.from_config(
                    self.pipeline.scheduler.config
                )
            
            with torch.inference_mode():
                with torch.cuda.amp.autocast(enabled=(self.device == "cuda")):
                    output = self.pipeline(
                        prompt=prompt,
                        negative_prompt=negative_prompt,
                        width=width,
                        height=height,
                        num_inference_steps=num_inference_steps,
                        guidance_scale=guidance_scale,
                        generator=generator,
                        num_images_per_prompt=num_images,
                        return_dict=True
                    )
            
            images = output.images
            
            if self.device == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            
            return images
            
        except Exception as e:
            logger.error(f"Generation failed: {str(e)}")
            raise
    
    async def edit(
        self,
        image: Image.Image,
        prompt: str,
        mask: Optional[Image.Image] = None,
        strength: float = 0.8,
        guidance_scale: float = 7.5,
        num_inference_steps: int = 50,
        seed: Optional[int] = None
    ) -> List[Image.Image]:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            self._edit_sync,
            image, prompt, mask, strength, guidance_scale, num_inference_steps, seed
        )
    
    def _edit_sync(
        self,
        image: Image.Image,
        prompt: str,
        mask: Optional[Image.Image],
        strength: float,
        guidance_scale: float,
        num_inference_steps: int,
        seed: Optional[int]
    ) -> List[Image.Image]:
        try:
            if seed is not None:
                generator = torch.Generator(device=self.device).manual_seed(seed)
            else:
                generator = None
            
            if mask and self.inpaint_pipeline:
                with torch.inference_mode():
                    with torch.cuda.amp.autocast(enabled=(self.device == "cuda")):
                        output = self.inpaint_pipeline(
                            prompt=prompt,
                            image=image,
                            mask_image=mask,
                            strength=strength,
                            guidance_scale=guidance_scale,
                            num_inference_steps=num_inference_steps,
                            generator=generator,
                            return_dict=True
                        )
            elif self.img2img_pipeline:
                with torch.inference_mode():
                    with torch.cuda.amp.autocast(enabled=(self.device == "cuda")):
                        output = self.img2img_pipeline(
                            prompt=prompt,
                            image=image,
                            strength=strength,
                            guidance_scale=guidance_scale,
                            num_inference_steps=num_inference_steps,
                            generator=generator,
                            return_dict=True
                        )
            else:
                raise ValueError("Image editing pipelines not available")
            
            images = output.images
            
            if self.device == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            
            return images
            
        except Exception as e:
            logger.error(f"Edit failed: {str(e)}")
            raise
    
    async def generate_with_style(self, params: Dict[str, Any]) -> List[Image.Image]:
        prompt = params.get("prompt", "")
        style = params.get("style", "")
        input_image = params.get("input_image")
        
        if style:
            prompt = f"{prompt}, in {style} style"
        
        if input_image:
            return await self.edit(
                image=input_image,
                prompt=prompt,
                strength=0.75,
                guidance_scale=7.5,
                num_inference_steps=50
            )
        else:
            params["prompt"] = prompt
            return await self.generate(params)
    
    async def warmup(self):
        logger.info("Warming up model...")
        try:
            warmup_params = {
                "prompt": "A test image",
                "width": 512,
                "height": 512,
                "num_inference_steps": 1,
                "num_images": 1
            }
            await self.generate(warmup_params)
            logger.info("Model warmup complete")
        except Exception as e:
            logger.warning(f"Warmup failed: {e}")
    
    def get_available_models(self) -> List[str]:
        return [
            "runwayml/stable-diffusion-v1-5",
            "stabilityai/stable-diffusion-2-1",
            "stabilityai/stable-diffusion-xl-base-1.0",
            "segmind/SSD-1B",
            "black-forest-labs/FLUX.1-dev",
            "CompVis/stable-diffusion-v1-4",
            "prompthero/openjourney-v4",
            "dreamlike-art/dreamlike-diffusion-1.0"
        ]
    
    async def switch_model(self, model_name: str):
        logger.info(f"Switching to model: {model_name}")
        
        self.pipeline = None
        self.img2img_pipeline = None
        self.inpaint_pipeline = None
        
        if self.device == "cuda":
            torch.cuda.empty_cache()
        gc.collect()
        
        await self._load_model(model_name)
        self.is_ready = True
        
        logger.info(f"Successfully switched to: {model_name}")
    
    async def cleanup(self):
        logger.info("Cleaning up model resources...")
        
        self.pipeline = None
        self.img2img_pipeline = None
        self.inpaint_pipeline = None
        
        if self.device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        
        gc.collect()
        
        logger.info("Model cleanup complete")