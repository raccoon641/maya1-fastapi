# SNAC Decoder Workers Setup

This document explains the parallel SNAC decoder worker architecture implemented to handle concurrent requests efficiently.

## Problem

The original implementation had vLLM and SNAC decoder running in the same process on the same GPU, causing:
- GPU contention between vLLM inference and SNAC decoding
- Serialized decoding when handling multiple concurrent requests
- High tail latency under load

## Solution

We've separated SNAC decoding into independent worker processes that can run on separate GPUs:

- **vLLM** runs on GPU 0 (or configured GPU)
- **SNAC Workers** run on GPU 1 (or configured GPU) as separate microservices
- Multiple SNAC workers can decode requests in parallel
- Main API routes decode requests to workers via HTTP

## Architecture

```
┌─────────────────┐
│  FastAPI API    │  (GPU 0 - vLLM)
│  (Port 8000)    │
└────────┬────────┘
         │ HTTP requests
         │ (round-robin)
         ▼
┌─────────────────┬─────────────────┬─────────────────┐
│ SNAC Worker 1   │ SNAC Worker 2   │ SNAC Worker N   │  (GPU 1)
│ (Port 9000)     │ (Port 9001)     │ (Port 9000+N)    │
└─────────────────┴─────────────────┴─────────────────┘
```

## Configuration

### Environment Variables

Set these before running `./server.sh start`:

- `SNAC_WORKER_COUNT`: Number of SNAC decoder workers (default: 4)
- `VLLM_GPU`: GPU ID for vLLM (default: 0)
- `SNAC_GPU`: GPU ID for SNAC workers (default: 1)
- `SNAC_BASE_PORT`: Base port for SNAC workers (default: 9000)

### Examples

**Default setup (4 workers on GPU 1):**
```bash
./server.sh start
```

**8 workers on GPU 1:**
```bash
SNAC_WORKER_COUNT=8 ./server.sh start
```

**Single GPU setup (both on GPU 0):**
```bash
VLLM_GPU=0 SNAC_GPU=0 SNAC_WORKER_COUNT=4 ./server.sh start
```

**Multi-GPU setup (vLLM on GPU 0, workers on GPU 1-2):**
```bash
VLLM_GPU=0 SNAC_GPU=1 SNAC_WORKER_COUNT=8 ./server.sh start
```

## How It Works

1. **Startup**: `server.sh` starts:
   - N SNAC worker processes (each pinned to `SNAC_GPU` via `CUDA_VISIBLE_DEVICES`)
   - Main FastAPI server (pinned to `VLLM_GPU`)
   - Sets `SNAC_WORKER_URLS` environment variable with worker URLs

2. **Request Flow**:
   - Client sends TTS request to FastAPI (port 8000)
   - FastAPI calls vLLM to generate tokens
   - FastAPI routes decode request to SNAC worker (round-robin)
   - SNAC worker decodes tokens to audio
   - FastAPI returns audio to client

3. **Load Balancing**: Requests are distributed across workers using round-robin

## Files

- `snac_worker.py`: SNAC decoder microservice (runs in separate process)
- `maya1/snac_decoder_client.py`: Client wrapper for remote workers
- `server.sh`: Updated to start/stop workers
- `maya1/api_v2.py`: Updated to use remote decoder client

## Benefits

- ✅ True parallelism: Multiple workers decode concurrently
- ✅ GPU isolation: vLLM and decoders don't contend for GPU resources
- ✅ Scalability: Add more workers to handle more concurrent requests
- ✅ Fault tolerance: If one worker fails, others continue serving
- ✅ Backward compatible: Falls back to local decoder if `SNAC_WORKER_URLS` not set

## Monitoring

Check worker status:
```bash
# Check if workers are running
ps aux | grep snac_worker

# Check worker logs
tail -f logs/snac_worker_9000.log
tail -f logs/snac_worker_9001.log

# Check GPU usage
nvidia-smi
```

## Troubleshooting

**Workers not starting:**
- Check GPU availability: `nvidia-smi`
- Check logs: `tail -f logs/snac_worker_*.log`
- Verify CUDA_VISIBLE_DEVICES is set correctly

**High latency:**
- Increase `SNAC_WORKER_COUNT` to handle more concurrent requests
- Ensure workers are on a different GPU than vLLM
- Check GPU memory usage (each worker loads SNAC model)

**Out of memory:**
- Reduce `SNAC_WORKER_COUNT` if GPU memory is limited
- Each SNAC worker uses ~1-2GB VRAM (depends on model size)

## Performance Tuning

- **Optimal worker count**: Start with 4-8 workers, measure latency, adjust based on:
  - Number of concurrent requests expected
  - GPU memory available
  - Decode latency vs. vLLM latency ratio

- **GPU assignment**: 
  - Best: Separate GPUs for vLLM and SNAC workers
  - Acceptable: Same GPU with enough VRAM (will have some contention)
  - Use CUDA MPS if only one GPU available (not implemented yet)


