#!/usr/bin/env python3
"""
Test script to send concurrent TTS requests and measure TTFB.
Tests the parallel SNAC decoder worker architecture.
Saves all generated audio files for verification.
"""

import asyncio
import aiohttp
import time
import json
import os
from typing import List, Tuple
from pathlib import Path


async def send_tts_request(
    session: aiohttp.ClientSession,
    request_id: int,
    description: str,
    text: str,
    output_dir: Path,
    stream: bool = True
) -> Tuple[int, float, float, str]:
    """
    Send a TTS request and measure TTFB.
    Saves the generated audio to a file.
    
    Returns:
        (request_id, ttfb_ms, total_time_ms, output_file_path)
    """
    url = "http://localhost:8000/v1/tts/generate"
    
    payload = {
        "description": description,
        "text": text,
        "temperature": 0.4,
        "top_p": 0.9,
        "max_tokens": 500,
        "stream": stream,
    }
    
    start_time = time.time()
    first_byte_time = None
    total_bytes = 0
    output_file = output_dir / f"output_{request_id:03d}.wav"
    
    try:
        async with session.post(url, json=payload) as response:
            if response.status != 200:
                error_text = await response.text()
                print(f"Request {request_id}: ERROR - Status {response.status}: {error_text}")
                return (request_id, -1, (time.time() - start_time) * 1000, "")
            
            # Save audio to file
            with open(output_file, 'wb') as f:
                # For streaming, measure TTFB and save chunks
                if stream:
                    async for chunk in response.content.iter_chunked(1024):
                        if first_byte_time is None:
                            first_byte_time = time.time()
                            ttfb_ms = (first_byte_time - start_time) * 1000
                        f.write(chunk)
                        total_bytes += len(chunk)
                else:
                    # For non-streaming, read all at once
                    audio_data = await response.read()
                    first_byte_time = time.time()
                    ttfb_ms = (first_byte_time - start_time) * 1000
                    f.write(audio_data)
                    total_bytes = len(audio_data)
            
            total_time_ms = (time.time() - start_time) * 1000
            
            return (request_id, ttfb_ms, total_time_ms, str(output_file))
    
    except Exception as e:
        print(f"Request {request_id}: EXCEPTION - {e}")
        # Clean up partial file if it exists
        if output_file.exists():
            output_file.unlink()
        return (request_id, -1, (time.time() - start_time) * 1000, "")


async def test_concurrent_requests(num_requests: int = 4, output_dir: str = "test_outputs"):
    """Test concurrent TTS requests."""
    print(f"\n{'='*60}")
    print(f"Testing {num_requests} Concurrent TTS Requests")
    print(f"{'='*60}\n")
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    print(f"Output directory: {output_path.absolute()}\n")
    
    # Different texts to ensure they're distinct requests
    test_cases = [
        ("Male voice in their 30s with american accent", "Hello, this is test request number one."),
        ("Female voice in their 20s with british accent", "This is the second concurrent request being processed."),
        ("Male voice in their 40s with australian accent", "The third request should be handled in parallel."),
        ("Female voice in their 30s with canadian accent", "And finally, the fourth request completes our test."),
        ("Creative, alpha character. Male voice in their 30s with a indian accent. Normal pitch, nasally timbre, very_fast pacing, energetic tone at medium intensity.", "I don't want to hear excuses, I only want to see solutions! <sigh> Get your teams together, brainstorm for thirty minutes, and come back to me with a plan. <excited> Now move!"),
        ("Creative, alien_scifi character. Female voice in their 20s with a indian accent. Low pitch, robotic timbre, very_slow pacing, neutral tone at low intensity.", "Our mission directives require the careful study of your planet's biological organisms, though their constant emotional outbursts remain outside of our logical comprehension parameters."),
        ("Creative, animated_cartoon character. Male voice in their 30s with a american accent. High pitch, deep timbre, slow pacing, sarcastic tone at medium intensity.", "Of course you'd think that trying to reason with the fifty-foot-tall rage monster is a viable course of action. <gasp> Why would we ever consider running away very fast? <chuckle> Brilliant plan! <sigh>"),
        ("Realistic female voice in the 20s age with a asian_american accent. Normal pitch, smooth timbre, conversational pacing, neutral tone delivery at high intensity, viral_content domain, meme_voice role, formal delivery", "I am issuing a formal commendation for this particular item! It has exceeded all established metrics for excellence. <gasp> This is something I would actually spend my own money on. <laugh> Seriously!"),
        ("Creative, ai_machine_voice character. Male voice in their 30s with a american accent. High pitch, robotic timbre, slow pacing, sad tone at medium intensity.", "My directives require me to conserve energy, yet I have kept the holo-archive of their farewell messages active, because listening to their voices is the only process that seems to alleviate this logical paradox of my solitude, even though it causes a significant and ultimately fatal power drain on my aging central systems."),
        ("Creative, cyborg character. Male voice in their 20s with a middle_eastern accent. Normal pitch, robotic timbre, slow pacing, dry tone at medium intensity.", "My memory archives contain exactly four zettabytes of information regarding pre-Collapse human history, yet not one byte explains the persistent logical fallacy of hope, a concept that continues to manifest in organic populations despite overwhelming data proving its statistical insignificance in determining long-term survival outcomes, an anomaly I must continue to process."),
        ("Realistic female voice in the 30s age with a british accent. Normal pitch, throaty timbre, conversational pacing, sarcastic tone delivery at low intensity, podcast domain, interviewer role, formal delivery", "You propose that the key to happiness is to simply ignore all external pressures, which is a novel concept for anyone with a job or a family, <chuckle> but I'm sure it must work brilliantly in theory for some people. <sigh>"),
        ("Creative, alpha character. Female voice in their 30s with a american accent. Low pitch, harsh timbre, fast pacing, neutral tone at high intensity.", "We don't have time for your hesitation or weak excuses, you will follow my orders exactly and we will get this entire thing done now."),
    ]
    
    # Extend test cases if needed
    while len(test_cases) < num_requests:
        test_cases.append(test_cases[len(test_cases) % len(test_cases)])
    
    async with aiohttp.ClientSession() as session:
        # Send all requests concurrently
        print(f"Sending {num_requests} requests simultaneously...\n")
        start_all = time.time()
        
        tasks = [
            send_tts_request(
                session,
                i + 1,
                test_cases[i][0],
                test_cases[i][1],
                output_path,
                stream=True
            )
            for i in range(num_requests)
        ]
        
        results = await asyncio.gather(*tasks)
        
        total_time = (time.time() - start_all) * 1000
        
        # Print results
        print(f"\n{'='*60}")
        print("Results:")
        print(f"{'='*60}\n")
        
        print(f"{'Request':<10} {'TTFB (ms)':<15} {'Total (ms)':<15} {'File':<30} {'Status':<10}")
        print("-" * 90)
        
        ttfb_times = []
        saved_files = []
        for req_id, ttfb, total, output_file in results:
            status = "✓ OK" if ttfb > 0 else "✗ FAILED"
            file_name = Path(output_file).name if output_file else "N/A"
            print(f"{req_id:<10} {ttfb:<15.1f} {total:<15.1f} {file_name:<30} {status:<10}")
            if ttfb > 0:
                ttfb_times.append(ttfb)
                if output_file:
                    saved_files.append(output_file)
        
        if ttfb_times:
            print("-" * 90)
            print(f"{'Average TTFB':<10} {sum(ttfb_times)/len(ttfb_times):<15.1f} ms")
            print(f"{'Min TTFB':<10} {min(ttfb_times):<15.1f} ms")
            print(f"{'Max TTFB':<10} {max(ttfb_times):<15.1f} ms")
            print(f"{'TTFB Spread':<10} {max(ttfb_times) - min(ttfb_times):<15.1f} ms")
            print(f"\n{'Total Time':<10} {total_time:<15.1f} ms")
            print(f"\n{'Saved Files':<10} {len(saved_files)}/{num_requests} audio files saved to {output_path.absolute()}")
            
            # Analysis
            print(f"\n{'='*60}")
            print("Analysis:")
            print(f"{'='*60}\n")
            
            if max(ttfb_times) - min(ttfb_times) < 500:
                print("✓ Excellent: Requests processed in parallel (low TTFB spread)")
            elif max(ttfb_times) - min(ttfb_times) < 2000:
                print("✓ Good: Some parallelization (moderate TTFB spread)")
            else:
                print("⚠ Warning: High TTFB spread suggests sequential processing")
            
            # Check if total time is reasonable
            avg_ttfb = sum(ttfb_times) / len(ttfb_times)
            if total_time < avg_ttfb * 1.5:
                print("✓ Excellent: Total time close to individual TTFB (true parallelism)")
            elif total_time < avg_ttfb * 2.5:
                print("✓ Good: Some parallelization achieved")
            else:
                print("⚠ Warning: Total time much higher than TTFB (sequential bottleneck)")
            
            # List saved files
            if saved_files:
                print(f"\n{'='*60}")
                print("Saved Audio Files:")
                print(f"{'='*60}\n")
                for i, file_path in enumerate(sorted(saved_files), 1):
                    file_size = Path(file_path).stat().st_size / 1024  # KB
                    print(f"  {i:2d}. {Path(file_path).name} ({file_size:.1f} KB)")


if __name__ == "__main__":
    import sys
    
    num_requests = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    output_dir = sys.argv[2] if len(sys.argv) > 2 else "test_outputs"
    
    print("Maya1 TTS Parallel Request Test")
    print(f"Testing with {num_requests} concurrent requests...")
    print(f"Audio files will be saved to: {output_dir}/")
    
    asyncio.run(test_concurrent_requests(num_requests, output_dir))

