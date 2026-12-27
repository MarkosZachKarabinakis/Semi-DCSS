# Docker setup for Semi-DCSS. Run `make` to list the commands.

IMAGE         := semi-dcss
CPU_CONTAINER := semi-dcss-cpu
GPU_CONTAINER := semi-dcss-gpu
PORT          := 8888

.PHONY: help setup-cpu setup-gpu build start-cpu start-gpu check-docker

help:
	@echo "First-time setup (build the image, then start JupyterLab):"
	@echo "  make setup-cpu    CPU only"
	@echo "  make setup-gpu    with an NVIDIA GPU"
	@echo ""
	@echo "Separate steps:"
	@echo "  make build        build (or rebuild) the Docker image"
	@echo "  make start-cpu    start JupyterLab on the CPU"
	@echo "  make start-gpu    start JupyterLab with the GPU"

# First-time setup: build the image, then start the container
setup-cpu: build
	@$(MAKE) --no-print-directory start-cpu

setup-gpu: build
	@$(MAKE) --no-print-directory start-gpu

build: check-docker
	docker build -t $(IMAGE) .

# Start: create the container the first time, restart the same container after that
start-cpu: check-docker
	@if docker container inspect $(CPU_CONTAINER) > /dev/null 2>&1; then \
		echo "Restarting existing container $(CPU_CONTAINER)"; \
		docker start -a $(CPU_CONTAINER); \
	else \
		echo "Creating container $(CPU_CONTAINER)"; \
		docker run --name $(CPU_CONTAINER) -p $(PORT):8888 -v "$(CURDIR):/app" $(IMAGE); \
	fi

start-gpu: check-docker
	@if docker container inspect $(GPU_CONTAINER) > /dev/null 2>&1; then \
		echo "Restarting existing container $(GPU_CONTAINER)"; \
		docker start -a $(GPU_CONTAINER); \
	else \
		echo "Creating container $(GPU_CONTAINER)"; \
		docker run --gpus all --name $(GPU_CONTAINER) -p $(PORT):8888 -v "$(CURDIR):/app" $(IMAGE); \
	fi

check-docker:
	@docker info > /dev/null 2>&1 || { echo "Docker is not running. Start Docker Desktop and try again."; exit 1; }
