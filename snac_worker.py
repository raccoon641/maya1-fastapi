"""
SNAC Decoder Worker Microservice
Runs SNAC decoder in a separate process to avoid GPU contention with vLLM.
Each worker loads its own SNAC model and handles decode requests via HTTP.
"""

import os
import sys
import torch
import numpy as np
import base64
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from maya1.snac_decoder import SNACDecoder
from maya1.constants import SNAC_SAMPLE_RATE

app = FastAPI(title="SNAC Decoder Worker")

# Global decoder instance
decoder: Optional[SNACDecoder] = None


class DecodeRequest(BaseModel):
    """Request model for decode endpoint."""
    tokens: List[int]
    trim_warmup: bool = True
    use_sliding_window: bool = False


class DecodeResponse(BaseModel):
    """Response model for decode endpoint."""
    audio_bytes: str  # Base64 encoded int16 PCM audio
    sample_rate: int = SNAC_SAMPLE_RATE


@app.on_event("startup")
async def startup_event():
    """Initialize SNAC decoder on startup."""
    global decoder
    
    # Get device from environment or default to cuda:0
    device = os.environ.get("SNAC_DEVICE", "cuda")
    
    # If CUDA_VISIBLE_DEVICES is set, device 0 refers to that GPU
    if device.startswith("cuda"):
        device_id = int(device.split(":")[1]) if ":" in device else 0
        if torch.cuda.is_available():
            torch.cuda.set_device(device_id)
            print(f"SNAC worker pinned to GPU {device_id}")
            print(f"CUDA device name: {torch.cuda.get_device_name(device_id)}")
    
    print(f"Loading SNAC decoder on {device}...")
    
    # Initialize decoder (no batching needed in worker, handled by main service)
    decoder = SNACDecoder(
        device=device,
        compile_decoder=False,  # Can enable if needed
        enable_batching=False,  # Workers handle one request at a time
    )
    
    print(f"SNAC decoder worker ready on {device}")


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown."""
    global decoder
    if decoder and decoder.is_running:
        await decoder.stop_batch_processor()
    print("SNAC decoder worker shutting down")


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "device": str(decoder.device) if decoder else "not_initialized",
        "cuda_available": torch.cuda.is_available(),
    }


@app.post("/decode", response_model=DecodeResponse)
async def decode_tokens(request: DecodeRequest):
    """
    Decode SNAC tokens to audio.
    
    Args:
        request: DecodeRequest with tokens and options
        
    Returns:
        DecodeResponse with base64-encoded audio bytes
    """
    if decoder is None:
        raise HTTPException(status_code=503, detail="Decoder not initialized")
    
    try:
        # Decode tokens to audio bytes
        audio_bytes = decoder.decode_to_bytes(
            snac_tokens=request.tokens,
            trim_warmup=request.trim_warmup,
            use_sliding_window=request.use_sliding_window,
        )
        
        if audio_bytes is None:
            raise HTTPException(
                status_code=400,
                detail=f"Decode failed: not enough tokens ({len(request.tokens)})"
            )
        
        # Encode to base64 for JSON transport
        audio_base64 = base64.b64encode(audio_bytes).decode('utf-8')
        
        return DecodeResponse(
            audio_bytes=audio_base64,
            sample_rate=SNAC_SAMPLE_RATE,
        )
    
    except Exception as e:
        print(f"Decode error: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 9000))
    host = os.environ.get("HOST", "0.0.0.0")
    
    print(f"Starting SNAC decoder worker on {host}:{port}")
    print(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', 'not set')}")
    
    uvicorn.run(
        "snac_worker:app",
        host=host,
        port=port,
        log_level="info",
    )


