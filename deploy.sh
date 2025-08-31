#!/bin/bash

set -e

echo "🍌 Nano-Banana Deployment Script"
echo "================================"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

check_gpu() {
    echo -e "${YELLOW}Checking GPU availability...${NC}"
    if command -v nvidia-smi &> /dev/null; then
        nvidia-smi
        echo -e "${GREEN}✓ GPU detected${NC}"
        return 0
    else
        echo -e "${RED}✗ No GPU detected. The API will run on CPU (slower performance)${NC}"
        return 1
    fi
}

check_dependencies() {
    echo -e "${YELLOW}Checking dependencies...${NC}"
    
    if ! command -v python3 &> /dev/null; then
        echo -e "${RED}✗ Python 3 is not installed${NC}"
        exit 1
    fi
    echo -e "${GREEN}✓ Python 3 found${NC}"
    
    if ! command -v pip3 &> /dev/null; then
        echo -e "${RED}✗ pip3 is not installed${NC}"
        exit 1
    fi
    echo -e "${GREEN}✓ pip3 found${NC}"
    
    if ! command -v git &> /dev/null; then
        echo -e "${RED}✗ git is not installed${NC}"
        exit 1
    fi
    echo -e "${GREEN}✓ git found${NC}"
}

setup_environment() {
    echo -e "${YELLOW}Setting up Python environment...${NC}"
    
    if [ ! -d "venv" ]; then
        python3 -m venv venv
        echo -e "${GREEN}✓ Virtual environment created${NC}"
    else
        echo -e "${GREEN}✓ Virtual environment already exists${NC}"
    fi
    
    source venv/bin/activate
    
    pip install --upgrade pip setuptools wheel
    echo -e "${GREEN}✓ pip updated${NC}"
}

install_requirements() {
    echo -e "${YELLOW}Installing requirements...${NC}"
    
    if check_gpu; then
        pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
        pip install xformers --index-url https://download.pytorch.org/whl/cu121
    else
        pip install torch torchvision
    fi
    
    pip install -r requirements.txt
    echo -e "${GREEN}✓ Requirements installed${NC}"
}

setup_model_cache() {
    echo -e "${YELLOW}Setting up model cache directory...${NC}"
    mkdir -p ~/.cache/huggingface/hub
    mkdir -p generated_images temp logs profiles
    echo -e "${GREEN}✓ Directories created${NC}"
}

create_env_file() {
    if [ ! -f ".env" ]; then
        echo -e "${YELLOW}Creating .env file...${NC}"
        cat > .env << EOF
# Nano-Banana Configuration
MODEL_NAME=runwayml/stable-diffusion-v1-5
HF_TOKEN=
DEBUG=false
DISABLE_SAFETY_CHECKER=false
API_KEY=
PORT=8000
USE_XFORMERS=true
COMPILE_MODEL=false
ENABLE_ATTENTION_SLICING=true
WARM_UP_ON_START=true
MAX_QUEUE_SIZE=100
EOF
        echo -e "${GREEN}✓ .env file created${NC}"
        echo -e "${YELLOW}⚠ Please edit .env file to add your Hugging Face token if needed${NC}"
    else
        echo -e "${GREEN}✓ .env file already exists${NC}"
    fi
}

download_model() {
    echo -e "${YELLOW}Do you want to pre-download the model? (y/n)${NC}"
    read -r response
    if [[ "$response" =~ ^[Yy]$ ]]; then
        echo -e "${YELLOW}Downloading model...${NC}"
        python3 -c "
from huggingface_hub import snapshot_download
import os
model = os.getenv('MODEL_NAME', 'runwayml/stable-diffusion-v1-5')
print(f'Downloading {model}...')
snapshot_download(repo_id=model, cache_dir='~/.cache/huggingface/hub')
print('Model downloaded successfully!')
"
        echo -e "${GREEN}✓ Model downloaded${NC}"
    fi
}

run_locally() {
    echo -e "${YELLOW}Starting Nano-Banana API locally...${NC}"
    echo -e "${GREEN}API will be available at: http://localhost:8000${NC}"
    echo -e "${GREEN}Documentation at: http://localhost:8000/docs${NC}"
    echo -e "${YELLOW}Press Ctrl+C to stop${NC}"
    
    if [ "$1" == "dev" ]; then
        uvicorn main:app --host 0.0.0.0 --port 8000 --reload
    else
        uvicorn main:app --host 0.0.0.0 --port 8000 --workers 1
    fi
}

run_with_docker() {
    echo -e "${YELLOW}Starting with Docker...${NC}"
    
    if ! command -v docker &> /dev/null; then
        echo -e "${RED}✗ Docker is not installed${NC}"
        exit 1
    fi
    
    if ! command -v docker-compose &> /dev/null; then
        echo -e "${YELLOW}Using docker compose (v2)...${NC}"
        docker compose up --build
    else
        echo -e "${YELLOW}Using docker-compose (v1)...${NC}"
        docker-compose up --build
    fi
}

run_production() {
    echo -e "${YELLOW}Starting in production mode with Gunicorn...${NC}"
    source venv/bin/activate
    gunicorn main:app \
        --bind 0.0.0.0:8000 \
        --workers 1 \
        --worker-class uvicorn.workers.UvicornWorker \
        --timeout 300 \
        --keep-alive 5 \
        --access-logfile logs/access.log \
        --error-logfile logs/error.log \
        --log-level info
}

show_help() {
    echo "Usage: ./deploy.sh [OPTION]"
    echo ""
    echo "Options:"
    echo "  setup       - Set up the environment and install dependencies"
    echo "  run         - Run the API locally"
    echo "  dev         - Run the API in development mode with auto-reload"
    echo "  docker      - Run the API using Docker"
    echo "  production  - Run the API in production mode with Gunicorn"
    echo "  help        - Show this help message"
    echo ""
    echo "Examples:"
    echo "  ./deploy.sh setup    # First time setup"
    echo "  ./deploy.sh run      # Run locally"
    echo "  ./deploy.sh docker   # Run with Docker"
}

main() {
    case "$1" in
        setup)
            check_dependencies
            check_gpu
            setup_environment
            install_requirements
            setup_model_cache
            create_env_file
            download_model
            echo -e "${GREEN}✓ Setup complete! Run './deploy.sh run' to start the API${NC}"
            ;;
        run)
            source venv/bin/activate
            run_locally
            ;;
        dev)
            source venv/bin/activate
            run_locally "dev"
            ;;
        docker)
            run_with_docker
            ;;
        production)
            run_production
            ;;
        help|--help|-h)
            show_help
            ;;
        *)
            echo -e "${YELLOW}Running full setup and starting API...${NC}"
            check_dependencies
            check_gpu
            setup_environment
            install_requirements
            setup_model_cache
            create_env_file
            run_locally
            ;;
    esac
}

main "$@"