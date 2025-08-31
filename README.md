# 🍌 Nano-Banana FastAPI - Local GPU Image Generation API

A high-performance, production-ready FastAPI server for hosting image generation models locally on your GPU. Supports multiple models including Stable Diffusion, SDXL, and FLUX with full GPU acceleration.

## Features

- **GPU Acceleration**: Full CUDA support with automatic GPU detection
- **Multiple Models**: Support for Stable Diffusion 1.5, 2.1, SDXL, FLUX, and more
- **High Performance**: Optimized with xFormers, attention slicing, and torch.compile
- **Production Ready**: Docker support, health checks, metrics, and logging
- **Flexible API**: Text-to-image, image-to-image, and inpainting endpoints
- **Queue Management**: Async request handling with configurable queue size
- **Memory Efficient**: Automatic memory management and optimization
- **Real-time Status**: Track generation progress and system health

## Quick Start

### 1. Clone and Setup

```bash
# Clone the repository (or create these files)
git clone <your-repo>
cd nano-banana

# Run automated setup
chmod +x deploy.sh
./deploy.sh setup
```

### 2. Configure Environment

Edit `.env` file with your settings:

```env
MODEL_NAME=runwayml/stable-diffusion-v1-5
HF_TOKEN=your_huggingface_token_here  # Optional, for gated models
API_KEY=your_api_key  # Optional, for authentication
```

### 3. Run the API

```bash
# Development mode with auto-reload
./deploy.sh dev

# Production mode
./deploy.sh production

# Using Docker (recommended for deployment)
./deploy.sh docker
```

The API will be available at:
- API: `http://localhost:8000`
- Documentation: `http://localhost:8000/docs`
- Health: `http://localhost:8000/health`

## API Endpoints

### Generate Image

```bash
curl -X POST "http://localhost:8000/generate" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "A beautiful sunset over mountains, highly detailed, 4k",
    "negative_prompt": "low quality, blurry",
    "width": 512,
    "height": 512,
    "num_inference_steps": 50,
    "guidance_scale": 7.5
  }'
```

### Edit Image

```bash
curl -X POST "http://localhost:8000/edit" \
  -H "Content-Type: application/json" \
  -d '{
    "image_base64": "...",
    "prompt": "Add a rainbow to the sky",
    "strength": 0.8
  }'
```

### Upload and Generate

```bash
curl -X POST "http://localhost:8000/upload-generate" \
  -F "file=@input.jpg" \
  -F "prompt=Transform to cyberpunk style" \
  -F "style=cyberpunk"
```

### Check Health

```bash
curl http://localhost:8000/health
```

## Supported Models

- `runwayml/stable-diffusion-v1-5` (Default)
- `stabilityai/stable-diffusion-2-1`
- `stabilityai/stable-diffusion-xl-base-1.0`
- `black-forest-labs/FLUX.1-dev` (Requires HF token)
- `segmind/SSD-1B`
- `prompthero/openjourney-v4`
- Custom models from Hugging Face

## Performance Optimization

### GPU Memory Management

```python
# In config.py, adjust these settings:
ENABLE_ATTENTION_SLICING = True  # Reduces memory usage
ENABLE_VAE_SLICING = True  # Further memory optimization
USE_XFORMERS = True  # Faster attention (NVIDIA GPUs)
COMPILE_MODEL = True  # torch.compile for faster inference
```

### Batch Processing

The API supports batch generation:

```json
{
  "prompt": "A cat",
  "num_images": 4
}
```

## Docker Deployment

### Build and Run

```bash
# Build image
docker build -t nano-banana .

# Run with GPU support
docker run --gpus all -p 8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -e MODEL_NAME=runwayml/stable-diffusion-v1-5 \
  nano-banana
```

### Docker Compose

```bash
# Start all services (API, Redis, Nginx)
docker-compose up -d

# View logs
docker-compose logs -f nano-banana

# Stop services
docker-compose down
```

## Production Deployment

### 1. Cloud GPU Providers

**RunPod:**
```bash
# Use the provided Docker image
docker pull your-registry/nano-banana:latest
# Deploy via RunPod template
```

**AWS EC2 (with GPU):**
```bash
# Launch g4dn.xlarge or p3.2xlarge instance
# Install NVIDIA drivers and Docker
# Run deployment script
```

### 2. Nginx Configuration

Create `nginx.conf` for reverse proxy:

```nginx
upstream nano_banana {
    server nano-banana:8000;
}

server {
    listen 80;
    server_name your-domain.com;
    
    location / {
        proxy_pass http://nano_banana;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }
}
```

### 3. SSL/HTTPS

Use Certbot for SSL certificates:

```bash
certbot --nginx -d your-domain.com
```

## Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `MODEL_NAME` | Hugging Face model ID | `runwayml/stable-diffusion-v1-5` |
| `HF_TOKEN` | Hugging Face API token | None |
| `API_KEY` | API authentication key | None |
| `PORT` | Server port | 8000 |
| `USE_XFORMERS` | Enable xFormers optimization | true |
| `COMPILE_MODEL` | Use torch.compile | false |
| `MAX_QUEUE_SIZE` | Maximum request queue size | 100 |
| `DISABLE_SAFETY_CHECKER` | Disable NSFW filter | false |

## Monitoring

### Prometheus Metrics

Metrics available at `http://localhost:9090/metrics`:
- Request count and latency
- GPU memory usage
- Queue size
- Generation success/failure rate

### Logging

Logs are stored in `./logs/`:
- `access.log` - API access logs
- `error.log` - Error logs
- Application logs with structured format

## API Authentication

Enable authentication by setting `API_KEY` in `.env`:

```bash
# With API key
curl -X POST "http://localhost:8000/generate" \
  -H "Authorization: Bearer your_api_key" \
  -H "Content-Type: application/json" \
  -d '{"prompt": "..."}'
```

## Troubleshooting

### Out of Memory

- Enable attention slicing: `ENABLE_ATTENTION_SLICING=true`
- Reduce batch size: `MAX_BATCH_SIZE=1`
- Use smaller models (SSD-1B instead of SDXL)
- Enable CPU offloading: `ENABLE_SEQUENTIAL_CPU_OFFLOAD=true`

### Slow Generation

- Ensure GPU is detected: Check `/health` endpoint
- Enable xFormers: `USE_XFORMERS=true`
- Use torch.compile: `COMPILE_MODEL=true`
- Reduce image resolution

### Model Loading Issues

- Check Hugging Face token for gated models
- Ensure sufficient disk space for model cache
- Verify network connectivity

## Development

### Testing

```bash
# Run tests
pytest tests/

# Test specific endpoint
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d @test_request.json
```

### Adding New Models

1. Add model to `get_available_models()` in `model_loader.py`
2. Update model loading logic if needed
3. Test with different schedulers and settings

## System Requirements

### Minimum
- Python 3.8+
- 8GB RAM
- NVIDIA GPU with 6GB VRAM (GTX 1060)
- 20GB disk space

### Recommended
- Python 3.10+
- 16GB RAM
- NVIDIA GPU with 12GB+ VRAM (RTX 3060 or better)
- 50GB disk space for multiple models
- CUDA 11.8 or 12.1

## License

MIT License - See LICENSE file for details

## Support

- GitHub Issues: Report bugs and request features
- Documentation: `/docs` endpoint for API documentation
- Logs: Check `./logs/` for debugging

## Acknowledgments

Built with:
- [FastAPI](https://fastapi.tiangolo.com/)
- [Hugging Face Diffusers](https://github.com/huggingface/diffusers)
- [PyTorch](https://pytorch.org/)
- Google's Gemini 2.5 Flash Image (Nano-Banana) inspiration