#!/usr/bin/env python3
"""
Magenta RT Audio Streaming Server

A FastAPI-based server that generates real-time audio from text prompts
using Magenta RT and streams the output as MP3.
"""

import asyncio
import base64
import concurrent.futures
import functools
import io
import queue
import threading
import time
from dataclasses import asdict
from typing import Any, Dict, List, Optional

import numpy as np
import fastapi
from fastapi import FastAPI, Request, Response
from fastapi.responses import StreamingResponse
import uvicorn
from pydub import AudioSegment
import jax

from magenta_rt import system, audio


class AudioFade:
    """Handles the cross fade between audio chunks.
    
    Args:
        chunk_size: Number of audio samples per predicted frame (current
            SpectroStream models produces 25Hz frames corresponding to 1920 audio
            samples at 48kHz)
        num_chunks: Number of audio chunks to fade between.
        stereo: Whether the predicted audio is stereo or mono.
    """
    
    def __init__(self, chunk_size: int, num_chunks: int, stereo: bool):
        fade_size = chunk_size * num_chunks
        self.fade_size = fade_size
        self.num_chunks = num_chunks
        
        self.previous_chunk = np.zeros(fade_size)
        self.ramp = np.sin(np.linspace(0, np.pi / 2, fade_size)) ** 2
        
        if stereo:
            self.previous_chunk = self.previous_chunk[:, np.newaxis]
            self.ramp = self.ramp[:, np.newaxis]
    
    def reset(self):
        self.previous_chunk = np.zeros_like(self.previous_chunk)
    
    def __call__(self, chunk: np.ndarray) -> np.ndarray:
        chunk[: self.fade_size] *= self.ramp
        chunk[: self.fade_size] += self.previous_chunk
        self.previous_chunk = chunk[-self.fade_size :] * np.flip(self.ramp)
        return chunk[: -self.fade_size]


class MagentaRTGenerator:
    """Server-side audio generator for Magenta RT with optimized memory management."""
    
    def __init__(self, magenta_system: system.MagentaRTBase):
        self.system = magenta_system
        self.fade = AudioFade(chunk_size=1920, num_chunks=1, stereo=True)
        self.state = None
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)
        
        # Current generation parameters
        self.current_prompts = []
        self.current_weights = []
        self.sampling_params = {
            "temperature": 1.3,
            "topk": 40,
            "guidance_weight": 5.0
        }
        self.playback_speed = 1.0  # 1.0 = normal speed, 0.8 = 20% slower
        
        # Thread safety
        self.params_lock = threading.RLock()
        
        # Audio streaming with smaller buffer to reduce memory usage
        self.audio_queue = queue.Queue(maxsize=20)  # Reduced from 50
        self.is_generating = False
        self.generation_thread = None
        
        # Performance monitoring
        self.chunk_generation_times = []
        self.max_timing_samples = 50  # Reduced from 100
        self.target_chunk_time = 1920 / 48000  # ~40ms per chunk
        self.performance_stats = {
            "avg_generation_time": 0.0,
            "is_realtime": True,
            "queue_underruns": 0,
            "queue_overruns": 0,
            "total_chunks_generated": 0,
            "dropped_chunks": 0,
            "jax_cache_clears": 0
        }
        
        # Style embedding cache with limited size
        self._embedding_cache = {}
        self._max_cache_size = 10
    
    def embed_style(self, style: str):
        """Cache style embeddings for efficiency with memory limit."""
        if style in self._embedding_cache:
            return self._embedding_cache[style]
        
        # Clear cache if it's too large
        if len(self._embedding_cache) >= self._max_cache_size:
            oldest = next(iter(self._embedding_cache))
            del self._embedding_cache[oldest]
        
        future = self.executor.submit(self.system.embed_style, style)
        self._embedding_cache[style] = future
        return future
    
    def update_params(self, prompts: List[str], weights: List[float], 
                     sampling_params: Optional[Dict] = None, playback_speed: Optional[float] = None):
        """Update generation parameters thread-safely."""
        with self.params_lock:
            self.current_prompts = prompts.copy()
            self.current_weights = weights.copy()
            if sampling_params:
                self.sampling_params.update(sampling_params)
            if playback_speed is not None:
                self.playback_speed = max(0.1, min(2.0, playback_speed))  # Clamp between 0.1x and 2.0x
    
    def get_style_embedding(self, force_wait: bool = False) -> np.ndarray:
        """Generate weighted style embedding from current prompts."""
        with self.params_lock:
            prompts = self.current_prompts.copy()
            weights = self.current_weights.copy()
        
        if not prompts:
            return np.zeros((768,), dtype=np.float32)
        
        weighted_embedding = np.zeros((768,), dtype=np.float32)
        total_weight = 0.0
        
        for prompt, weight in zip(prompts, weights):
            if not weight or not prompt.strip():
                continue
                
            embedding_future = self.embed_style(prompt.strip())
            
            if force_wait:
                embedding_future.result()
            
            if embedding_future.done():
                weighted_embedding += embedding_future.result() * weight
                total_weight += weight
        
        if total_weight:
            weighted_embedding /= total_weight
        
        return weighted_embedding
    
    def generate_audio_chunk(self) -> Optional[np.ndarray]:
        """Generate a single audio chunk with performance monitoring."""
        start_time = time.time()
        
        try:
            with self.params_lock:
                params = self.sampling_params.copy()
            
            # Get style embedding
            style_embedding = self.get_style_embedding()
            
            # Generate chunk
            chunk, self.state = self.system.generate_chunk(
                state=self.state,
                style=style_embedding,
                seed=None,
                **params,
            )
            
            # Apply crossfade
            faded_chunk = self.fade(chunk.samples)
            
            # Clean up chunk object immediately
            chunk_samples = chunk.samples  # Keep reference to samples
            del chunk  # Delete the chunk wrapper
            
            # Track performance
            generation_time = time.time() - start_time
            self.update_performance_stats(generation_time)
            
            # Clear JAX cache periodically
            if self.performance_stats["total_chunks_generated"] % 50 == 0:
                jax.clear_caches()
                self.performance_stats["jax_cache_clears"] += 1
            
            return faded_chunk
            
        except Exception as e:
            print(f"Error generating audio chunk: {e}")
            return None
    
    def update_performance_stats(self, generation_time: float):
        """Update performance statistics."""
        self.chunk_generation_times.append(generation_time)
        if len(self.chunk_generation_times) > self.max_timing_samples:
            self.chunk_generation_times.pop(0)
        
        # Calculate moving average
        avg_time = sum(self.chunk_generation_times) / len(self.chunk_generation_times)
        self.performance_stats["avg_generation_time"] = avg_time
        self.performance_stats["total_chunks_generated"] += 1
        
        # Check if we're keeping up with real-time
        self.performance_stats["is_realtime"] = avg_time < self.target_chunk_time
    
    def audio_generation_loop(self):
        """Continuous audio generation loop with memory-efficient handling."""
        print("Starting audio generation loop...")
        consecutive_failures = 0
        max_consecutive_failures = 3
        
        while self.is_generating:
            try:
                # Check queue state
                queue_size = self.audio_queue.qsize()
                
                # Don't generate if queue is too full
                if queue_size > self.audio_queue.maxsize * 0.8:
                    self.performance_stats["queue_overruns"] += 1
                    time.sleep(0.05)
                    continue
                
                # Generate chunk
                chunk = self.generate_audio_chunk()
                
                if chunk is not None:
                    consecutive_failures = 0
                    
                    # Convert to int16 for MP3 encoding
                    chunk_int16 = (chunk * 32767).astype(np.int16)
                    
                    try:
                        self.audio_queue.put(chunk_int16, timeout=0.01)
                    except queue.Full:
                        self.performance_stats["dropped_chunks"] += 1
                        print("Dropped chunk due to full queue")
                else:
                    consecutive_failures += 1
                    if consecutive_failures >= max_consecutive_failures:
                        print(f"Generation failing consistently. Pausing...")
                        time.sleep(0.1)
                
                # Track underruns
                if queue_size < 2:
                    self.performance_stats["queue_underruns"] += 1
                    
            except Exception as e:
                print(f"Error in generation loop: {e}")
                time.sleep(0.1)
        
        print("Audio generation loop stopped.")
    
    def start_generation(self):
        """Start the audio generation thread."""
        if not self.is_generating:
            self.is_generating = True
            self.generation_thread = threading.Thread(
                target=self.audio_generation_loop,
                daemon=True
            )
            self.generation_thread.start()
    
    def stop_generation(self):
        """Stop the audio generation thread."""
        self.is_generating = False
        if self.generation_thread:
            self.generation_thread.join(timeout=2.0)
    
    def reset(self):
        """Reset the generation state."""
        self.state = None
        self.fade.reset()
        # Clear audio queue
        while not self.audio_queue.empty():
            try:
                self.audio_queue.get_nowait()
            except queue.Empty:
                break
        # Clear embedding cache
        self._embedding_cache.clear()


# FastAPI Application
app = FastAPI(title="Magenta RT Streaming Server")

# Global generator instance
generator: Optional[MagentaRTGenerator] = None
system_instance: Optional[system.MagentaRTBase] = None


@app.get("/system_config")
async def system_config():
    """Get the system configuration."""
    if system_instance is None:
        raise fastapi.HTTPException(status_code=503, detail="System not initialized")
    return asdict(system_instance.config)


@app.post("/embed_style")
async def embed_style(request: Request):
    """Embed a style from text or audio."""
    if system_instance is None:
        raise fastapi.HTTPException(status_code=503, detail="System not initialized")
    
    data = await request.json()
    if "audio" in data:
        audio_bytes = base64.b64decode(data["audio"])
        style_input = audio.Waveform.from_file(io.BytesIO(audio_bytes))
    elif "text" in data:
        style_input = data["text"]
    else:
        raise fastapi.HTTPException(status_code=400, detail="Invalid request: must provide 'audio' or 'text'")
    
    embedding = system_instance.embed_style(style_input)
    return {"style": embedding.tolist()}


@app.post("/api/prompts")
async def update_prompts(request: Request):
    """Update the generation prompts and weights."""
    if generator is None:
        raise fastapi.HTTPException(status_code=503, detail="Generator not initialized")
    
    data = await request.json()
    
    prompts = data.get('prompts', [])
    weights = data.get('weights', [])
    sampling_params = data.get('sampling_params', {})
    playback_speed = data.get('playback_speed')
    
    if len(prompts) != len(weights):
        raise fastapi.HTTPException(
            status_code=400, 
            detail="Prompts and weights arrays must have same length"
        )
    
    generator.update_params(prompts, weights, sampling_params, playback_speed)
    
    return {
        'status': 'success',
        'prompts': prompts,
        'weights': weights,
        'sampling_params': generator.sampling_params,
        'playback_speed': generator.playback_speed
    }


@app.post("/api/reset")
async def reset_generation():
    """Reset the generation state."""
    if generator is None:
        raise fastapi.HTTPException(status_code=503, detail="Generator not initialized")
    
    generator.reset()
    return {'status': 'reset successful'}


@app.post("/api/playback_speed")
async def set_playback_speed(request: Request):
    """Set the playback speed (1.0 = normal, 0.8 = 20% slower, 1.2 = 20% faster)."""
    if generator is None:
        raise fastapi.HTTPException(status_code=503, detail="Generator not initialized")
    
    data = await request.json()
    speed = data.get('speed')
    
    if speed is None:
        raise fastapi.HTTPException(status_code=400, detail="Must provide 'speed' parameter")
    
    if not isinstance(speed, (int, float)) or speed <= 0:
        raise fastapi.HTTPException(status_code=400, detail="Speed must be a positive number")
    
    with generator.params_lock:
        generator.playback_speed = max(0.1, min(2.0, speed))
    
    return {
        'status': 'success',
        'playback_speed': generator.playback_speed
    }


@app.get("/api/status")
async def get_status():
    """Get current generator status including performance metrics."""
    if generator is None:
        raise fastapi.HTTPException(status_code=503, detail="Generator not initialized")
    
    return {
        'is_generating': generator.is_generating,
        'queue_size': generator.audio_queue.qsize(),
        'queue_max_size': generator.audio_queue.maxsize,
        'current_prompts': generator.current_prompts,
        'current_weights': generator.current_weights,
        'sampling_params': generator.sampling_params,
        'playback_speed': generator.playback_speed,
        'performance': generator.performance_stats
    }


@app.post("/api/queue/clear")
async def clear_queue():
    """Clear the audio queue in case of severe backup."""
    if generator is None:
        raise fastapi.HTTPException(status_code=503, detail="Generator not initialized")
    
    cleared_count = 0
    while not generator.audio_queue.empty():
        try:
            generator.audio_queue.get_nowait()
            cleared_count += 1
        except queue.Empty:
            break
    
    return {
        'status': 'queue cleared',
        'chunks_cleared': cleared_count
    }


async def generate_mp3_stream():
    """Generate MP3 audio stream from audio chunks."""
    base_sample_rate = 48000
    channels = 2
    
    while True:
        try:
            # Get audio chunk from queue
            chunk = await asyncio.get_event_loop().run_in_executor(
                None, generator.audio_queue.get, True, 1.0
            )
            
            # Adjust sample rate based on playback speed
            # Lower sample rate = slower playback when decoded at standard rate
            with generator.params_lock:
                effective_sample_rate = int(base_sample_rate * generator.playback_speed)
            
            # Convert numpy array to AudioSegment
            audio_segment = AudioSegment(
                chunk.tobytes(),
                frame_rate=effective_sample_rate,
                sample_width=2,  # 16-bit
                channels=channels
            )
            
            # Convert to MP3
            mp3_buffer = io.BytesIO()
            audio_segment.export(mp3_buffer, format="mp3", bitrate="128k")
            mp3_data = mp3_buffer.getvalue()
            
            yield mp3_data
            
        except queue.Empty:
            # No audio available, continue
            await asyncio.sleep(0.01)
        except Exception as e:
            print(f"Error in MP3 streaming: {e}")
            break


@app.get("/audio/stream.mp3")
async def stream_audio():
    """Stream generated audio as MP3."""
    if generator is None:
        raise fastapi.HTTPException(status_code=503, detail="Generator not initialized")
    
    if not generator.is_generating:
        generator.start_generation()
    
    return StreamingResponse(
        generate_mp3_stream(),
        media_type='audio/mpeg',
        headers={
            'Cache-Control': 'no-cache',
            'Connection': 'keep-alive',
        }
    )


@app.post("/audio/stop")
async def stop_audio():
    """Stop audio generation."""
    if generator is None:
        raise fastapi.HTTPException(status_code=503, detail="Generator not initialized")
    
    generator.stop_generation()
    return {'status': 'audio generation stopped'}


@app.post("/generate_chunk")
async def generate_chunk(request: Request):
    """Generate a single audio chunk (for compatibility with serve.py)."""
    if system_instance is None:
        raise fastapi.HTTPException(status_code=503, detail="System not initialized")
    
    data = await request.json()
    
    # Convert style_embedding from list back to numpy array if present
    if "style" in data and data["style"] is not None:
        data["style"] = np.array(data["style"], dtype=np.float32)
    
    # Convert state from dict back to MagentaRTState if present
    state = None
    if "state" in data and data["state"] is not None:
        data["state"] = system.MagentaRTState.from_dict(system_instance.config, data["state"])
    
    # Use default parameters if not provided
    data.setdefault("temperature", 1.3)
    data.setdefault("topk", 40)
    data.setdefault("guidance_weight", 5.0)
    
    # Generate
    audio_chunk, state = system_instance.generate_chunk(**data)
    
    # Crossfade
    fade = AudioFade(chunk_size=1920, num_chunks=1, stereo=True)
    audio_chunk.samples = fade(audio_chunk.samples)
    
    # Prepare response
    audio_bytes = io.BytesIO()
    audio_chunk.write(audio_bytes, format="WAV")
    audio_b64 = base64.b64encode(audio_bytes.getvalue()).decode("utf-8")
    
    return {
        "audio_b64": audio_b64,
        "state": state.to_dict() if state else None,
    }


@app.get("/")
async def index():
    """Basic status page."""
    return fastapi.responses.HTMLResponse("""
    <h1>Magenta RT Audio Streaming Server</h1>
    <p>A high-performance streaming server for real-time music generation</p>
    <h2>Endpoints:</h2>
    <ul>
        <li><code>GET /system_config</code> - Get system configuration</li>
        <li><code>POST /embed_style</code> - Embed a style from text or audio</li>
        <li><code>POST /api/prompts</code> - Update prompts and weights (supports playback_speed)</li>
        <li><code>POST /api/playback_speed</code> - Set playback speed (0.8 = 20% slower)</li>
        <li><code>POST /api/reset</code> - Reset generation state</li>
        <li><code>GET /api/status</code> - Get current status and performance metrics</li>
        <li><code>POST /api/queue/clear</code> - Clear audio queue</li>
        <li><code>GET /audio/stream.mp3</code> - Audio stream (MP3)</li>
        <li><code>POST /audio/stop</code> - Stop generation</li>
        <li><code>POST /generate_chunk</code> - Generate single chunk (compatibility)</li>
    </ul>
    <h2>Playback Speed Control:</h2>
    <p>Use the playback_speed parameter to compensate for slow generation:</p>
    <ul>
        <li><code>1.0</code> - Normal speed</li>
        <li><code>0.8</code> - 20% slower (recommended for slow generation)</li>
        <li><code>1.2</code> - 20% faster</li>
    </ul>
    """)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--mock", action="store_true", default=False, help="Use mock system")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind to")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind to")
    args = parser.parse_args()
    
    # Initialize system
    if args.mock:
        system_instance = system.MockMagentaRT()
    else:
        system_instance = system.MagentaRT(lazy=False)
    
    # Initialize generator
    generator = MagentaRTGenerator(system_instance)
    
    print(f"Starting Magenta RT Streaming Server on {args.host}:{args.port}")
    print(f"Using {'mock' if args.mock else 'real'} system")
    
    # Run server
    uvicorn.run(app, host=args.host, port=args.port)