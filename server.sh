#!/bin/bash

#############################################
# Maya1 TTS Server Management Script
# Usage: ./server.sh [start|stop|restart|status]
#############################################

set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

# Configuration
VENV_PATH="$PROJECT_ROOT/venv"
LOG_DIR="$PROJECT_ROOT/logs"
LOG_FILE="$LOG_DIR/server.log"
PID_FILE="$PROJECT_ROOT/.server.pid"
SNAC_WORKERS_PID_FILE="$PROJECT_ROOT/.snac_workers.pids"
HOST="0.0.0.0"
PORT="8000"

# SNAC Worker Configuration
# Number of SNAC decoder workers (default: 4)
SNAC_WORKER_COUNT="${SNAC_WORKER_COUNT:-4}"
# GPU for vLLM (default: 0)
VLLM_GPU="${VLLM_GPU:-0}"
# GPU for SNAC workers (default: 1, or same as vLLM if only one GPU)
SNAC_GPU="${SNAC_GPU:-1}"
# Base port for SNAC workers (default: 9000)
SNAC_BASE_PORT="${SNAC_BASE_PORT:-9000}"

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
BLUE='\033[0;34m'
NC='\033[0m'

log_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[OK]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Activate virtual environment
activate_venv() {
    if [ ! -d "$VENV_PATH" ]; then
        log_error "Virtual environment not found at $VENV_PATH"
        log_info "Run: python3 -m venv venv && source venv/bin/activate && pip install -r requirements.txt"
        exit 1
    fi
    source "$VENV_PATH/bin/activate"
}

# Stop SNAC workers
stop_snac_workers() {
    log_info "Stopping SNAC decoder workers..."
    
    # Kill by PID file
    if [ -f "$SNAC_WORKERS_PID_FILE" ]; then
        while read -r PID; do
            if [ ! -z "$PID" ] && ps -p "$PID" > /dev/null 2>&1; then
                kill -9 "$PID" 2>/dev/null || true
            fi
        done < "$SNAC_WORKERS_PID_FILE"
        rm -f "$SNAC_WORKERS_PID_FILE"
        sleep 1
    fi
    
    # Kill any snac_worker processes
    SNAC_PIDS=$(pgrep -f "snac_worker" || true)
    if [ ! -z "$SNAC_PIDS" ]; then
        echo "$SNAC_PIDS" | xargs kill -9 2>/dev/null || true
        sleep 1
    fi
}

# Stop server
stop_server() {
    log_info "Stopping Maya1 TTS Server..."
    
    # Stop SNAC workers first
    stop_snac_workers
    
    # Kill by PID file
    if [ -f "$PID_FILE" ]; then
        PID=$(cat "$PID_FILE")
        if ps -p "$PID" > /dev/null 2>&1; then
            kill -9 "$PID" 2>/dev/null || true
            sleep 1
        fi
        rm -f "$PID_FILE"
    fi
    
    # Kill any uvicorn processes
    UVICORN_PIDS=$(pgrep -f "uvicorn.*api" || true)
    if [ ! -z "$UVICORN_PIDS" ]; then
        echo "$UVICORN_PIDS" | xargs kill -9 2>/dev/null || true
        sleep 1
    fi
    
    # Kill VLLM processes
    VLLM_PIDS=$(pgrep -f "VLLM::EngineCore" || true)
    if [ ! -z "$VLLM_PIDS" ]; then
        pkill -9 -f "VLLM::EngineCore" 2>/dev/null || true
        sleep 1
    fi
    
    log_success "Server stopped"
}

# Start SNAC workers
start_snac_workers() {
    log_info "Starting $SNAC_WORKER_COUNT SNAC decoder workers on GPU $SNAC_GPU..."
    
    # Clear PID file
    > "$SNAC_WORKERS_PID_FILE"
    
    # Activate virtual environment
    activate_venv
    
    # Start each worker
    for i in $(seq 0 $((SNAC_WORKER_COUNT - 1))); do
        WORKER_PORT=$((SNAC_BASE_PORT + i))
        WORKER_LOG="$LOG_DIR/snac_worker_${WORKER_PORT}.log"
        
        log_info "Starting SNAC worker $((i + 1))/$SNAC_WORKER_COUNT on port $WORKER_PORT..."
        
        # Set CUDA_VISIBLE_DEVICES to pin worker to specific GPU
        # This makes the worker see only that GPU as device 0
        CUDA_VISIBLE_DEVICES=$SNAC_GPU PORT=$WORKER_PORT \
            nohup python snac_worker.py > "$WORKER_LOG" 2>&1 &
        
        WORKER_PID=$!
        echo "$WORKER_PID" >> "$SNAC_WORKERS_PID_FILE"
        
        log_info "  Worker $((i + 1)) started (PID: $WORKER_PID, Port: $WORKER_PORT)"
    done
    
    # Wait for workers to initialize
    log_info "Waiting for SNAC workers to initialize..."
    sleep 3
    
    # Verify workers are running
    FAILED=0
    while read -r PID; do
        if [ ! -z "$PID" ] && ! ps -p "$PID" > /dev/null 2>&1; then
            log_error "SNAC worker (PID: $PID) failed to start"
            FAILED=$((FAILED + 1))
        fi
    done < "$SNAC_WORKERS_PID_FILE"
    
    if [ $FAILED -eq 0 ]; then
        log_success "All $SNAC_WORKER_COUNT SNAC workers started"
    else
        log_error "$FAILED SNAC worker(s) failed to start"
    fi
}

# Start server
start_server() {
    log_info "Starting Maya1 TTS Server..."
    
    # Check if already running
    if [ -f "$PID_FILE" ]; then
        PID=$(cat "$PID_FILE")
        if ps -p "$PID" > /dev/null 2>&1; then
            log_error "Server already running (PID: $PID)"
            exit 1
        fi
    fi
    
    # Create logs directory
    mkdir -p "$LOG_DIR"
    
    # Activate virtual environment
    activate_venv
    
    # Start SNAC workers first
    start_snac_workers
    
    # Build SNAC worker URLs
    SNAC_WORKER_URLS=""
    for i in $(seq 0 $((SNAC_WORKER_COUNT - 1))); do
        WORKER_PORT=$((SNAC_BASE_PORT + i))
        if [ -z "$SNAC_WORKER_URLS" ]; then
            SNAC_WORKER_URLS="http://127.0.0.1:$WORKER_PORT"
        else
            SNAC_WORKER_URLS="$SNAC_WORKER_URLS,http://127.0.0.1:$WORKER_PORT"
        fi
    done
    
    # Start main API server (vLLM on GPU 0)
    log_info "Starting main API server on http://$HOST:$PORT (vLLM on GPU $VLLM_GPU)..."
    
    # Set CUDA_VISIBLE_DEVICES for vLLM and SNAC_WORKER_URLS for decoder client
    CUDA_VISIBLE_DEVICES=$VLLM_GPU SNAC_WORKER_URLS="$SNAC_WORKER_URLS" \
        nohup python -m uvicorn maya1.api_v2:app \
        --host "$HOST" \
        --port "$PORT" \
        --log-level info \
        > "$LOG_FILE" 2>&1 &
    
    SERVER_PID=$!
    echo "$SERVER_PID" > "$PID_FILE"
    
    # Wait for startup
    sleep 5
    
    # Verify running
    if ps -p "$SERVER_PID" > /dev/null 2>&1; then
        log_success "Server started (PID: $SERVER_PID)"
        log_info "API: http://localhost:$PORT"
        log_info "vLLM: GPU $VLLM_GPU"
        log_info "SNAC Workers: $SNAC_WORKER_COUNT workers on GPU $SNAC_GPU (ports $SNAC_BASE_PORT-$((SNAC_BASE_PORT + SNAC_WORKER_COUNT - 1)))"
        log_info "Logs: tail -f $LOG_FILE"
    else
        log_error "Failed to start. Check: $LOG_FILE"
        rm -f "$PID_FILE"
        stop_snac_workers
        exit 1
    fi
}

# Check status
check_status() {
    if [ -f "$PID_FILE" ]; then
        PID=$(cat "$PID_FILE")
        if ps -p "$PID" > /dev/null 2>&1; then
            log_success "Server running (PID: $PID)"
            log_info "URL: http://localhost:$PORT"
            nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv 2>/dev/null || true
            exit 0
        else
            rm -f "$PID_FILE"
        fi
    fi
    
    log_error "Server not running"
    exit 1
}

# Main
case "${1:-}" in
    start)
        start_server
        ;;
    stop)
        stop_server
        ;;
    restart)
        log_info "Restarting..."
        stop_server
        sleep 2
        start_server
        ;;
    status)
        check_status
        ;;
    *)
        echo "Maya1 TTS Server"
        echo ""
        echo "Usage: ./server.sh [start|stop|restart|status]"
        echo ""
        echo "Commands:"
        echo "  start    Start the server and SNAC workers"
        echo "  stop     Stop the server and SNAC workers"
        echo "  restart  Restart the server and SNAC workers"
        echo "  status   Check server status"
        echo ""
        echo "Configuration (environment variables):"
        echo "  SNAC_WORKER_COUNT  Number of SNAC workers (default: 4)"
        echo "  VLLM_GPU           GPU for vLLM (default: 0)"
        echo "  SNAC_GPU           GPU for SNAC workers (default: 1)"
        echo "  SNAC_BASE_PORT     Base port for SNAC workers (default: 9000)"
        echo ""
        echo "Examples:"
        echo "  ./server.sh start"
        echo "  SNAC_WORKER_COUNT=8 SNAC_GPU=1 ./server.sh start"
        echo "  ./server.sh status"
        echo "  ./server.sh stop"
        echo ""
        exit 1
        ;;
esac
