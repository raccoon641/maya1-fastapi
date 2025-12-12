"""
SNAC Decoder Client
Client wrapper that routes decode requests to remote SNAC worker processes.
This allows multiple decoder workers to run in parallel on separate GPUs.
"""

import base64
import asyncio
import itertools
from typing import List, Optional
import aiohttp
from .constants import SNAC_SAMPLE_RATE


class SNACDecoderClient:
    """
    Client for remote SNAC decoder workers.
    Routes decode requests to worker pool using round-robin load balancing.
    """
    
    def __init__(
        self,
        worker_urls: List[str],
        timeout: float = 30.0,
    ):
        """
        Initialize SNAC decoder client.
        
        Args:
            worker_urls: List of SNAC worker HTTP endpoints (e.g., ["http://127.0.0.1:9000"])
            timeout: Request timeout in seconds
        """
        if not worker_urls:
            raise ValueError("At least one worker URL required")
        
        self.worker_urls = worker_urls
        self.timeout = timeout
        self.worker_cycle = itertools.cycle(worker_urls)
        self._session: Optional[aiohttp.ClientSession] = None
        
        print(f"SNAC decoder client initialized with {len(worker_urls)} workers:")
        for url in worker_urls:
            print(f"  - {url}")
    
    async def _get_session(self) -> aiohttp.ClientSession:
        """Get or create aiohttp session."""
        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(total=self.timeout)
            self._session = aiohttp.ClientSession(timeout=timeout)
        return self._session
    
    async def close(self):
        """Close HTTP session."""
        if self._session and not self._session.closed:
            await self._session.close()
    
    async def decode_to_bytes(
        self,
        snac_tokens: List[int],
        trim_warmup: bool = True,
        use_sliding_window: bool = False,
    ) -> Optional[bytes]:
        """
        Decode SNAC tokens to audio bytes via remote worker.
        
        Args:
            snac_tokens: List of SNAC token IDs
            trim_warmup: Whether to trim SNAC warmup samples
            use_sliding_window: If True, only return middle 2048 samples
            
        Returns:
            Audio bytes (int16 PCM, 24kHz mono) or None if decode fails
        """
        # Round-robin to next worker
        worker_url = next(self.worker_cycle)
        decode_url = f"{worker_url}/decode"
        
        # Prepare request
        payload = {
            "tokens": snac_tokens,
            "trim_warmup": trim_warmup,
            "use_sliding_window": use_sliding_window,
        }
        
        try:
            session = await self._get_session()
            
            async with session.post(decode_url, json=payload) as resp:
                if resp.status != 200:
                    error_text = await resp.text()
                    print(f"Decode request failed (status {resp.status}): {error_text}")
                    return None
                
                result = await resp.json()
                audio_base64 = result.get("audio_bytes")
                
                if not audio_base64:
                    print("No audio_bytes in response")
                    return None
                
                # Decode base64 to bytes
                audio_bytes = base64.b64decode(audio_base64)
                return audio_bytes
        
        except asyncio.TimeoutError:
            print(f"Decode request timeout after {self.timeout}s")
            return None
        except Exception as e:
            print(f"Decode request error: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    async def decode_single_async(
        self,
        snac_tokens: List[int],
        trim_warmup: bool = True,
        use_sliding_window: bool = False,
    ) -> Optional[bytes]:
        """
        Async decode for compatibility with existing pipeline code.
        Same as decode_to_bytes, kept for API compatibility.
        
        Args:
            snac_tokens: List of SNAC token IDs
            trim_warmup: Whether to trim SNAC warmup samples
            use_sliding_window: If True, only return middle 2048 samples
            
        Returns:
            Audio bytes (int16 PCM, 24kHz mono) or None if decode fails
        """
        return await self.decode_to_bytes(
            snac_tokens=snac_tokens,
            trim_warmup=trim_warmup,
            use_sliding_window=use_sliding_window,
        )
    
    @property
    def is_running(self) -> bool:
        """Compatibility property - always True for client."""
        return True
    
    async def start_batch_processor(self):
        """Compatibility method - no-op for client."""
        pass
    
    async def stop_batch_processor(self):
        """Cleanup method - closes HTTP session."""
        await self.close()


