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
        # Apply fade-in ramp to beginning of chunk
        chunk[: self.fade_size] *= self.ramp
        # Add the fade-out from previous chunk
        chunk[: self.fade_size] += self.previous_chunk
        # Store fade-out for next chunk
        self.previous_chunk = chunk[-self.fade_size :] * np.flip(self.ramp)
        # Return chunk without the fade-out portion (which will be mixed with next chunk)
        return chunk[: -self.fade_size]


class MagentaRTGenerator:
    """Server-side audio generator for Magenta RT with optimized memory management."""
    
    def __init__(self, magenta_system: system.MagentaRTBase):
        self.system = magenta_system
        self.crossfade_chunks = 1  # Default to 1 chunk crossfade
        self.fade = AudioFade(chunk_size=1920, num_chunks=self.crossfade_chunks, stereo=True)
        # Update chunk duration based on crossfade
        # Will be calculated dynamically based on actual generated chunk size
        # For now, use expected value: (97920 - fade_size) / 48000
        self.expected_chunk_samples = 97920  # Empirically measured
        self.chunk_duration = (self.expected_chunk_samples - self.fade.fade_size) / 48000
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
        self.crossfade_chunks = 1  # Number of chunks for crossfade (1-5 recommended)
        self.mp3_bitrate = "320k"  # Default to high quality
        self.max_ahead_seconds = 5.0  # Maximum seconds ahead of real-time to generate
        
        # Thread safety
        self.params_lock = threading.RLock()
        
        # Audio streaming with smaller buffer to reduce memory usage
        self.audio_queue = queue.Queue(maxsize=20)  # Reduced from 50
        self.is_generating = False
        self.generation_thread = None
        
        # Track generation timing relative to real-time
        self.stream_start_time = None  # When the stream actually started (first client)
        self.total_audio_generated = 0.0  # Total seconds of audio generated
        # Will be calculated dynamically based on actual generated chunk size
        self.expected_chunk_samples = 97920  # Empirically measured
        self.chunk_duration = (self.expected_chunk_samples - self.fade.fade_size) / 48000
        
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
            "jax_cache_clears": 0,
            "audio_clipping_events": 0,
            "realtime_limited_pauses": 0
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
    
    def update_params(self, prompts: Optional[Dict[str, float]] = None, 
                     sampling_params: Optional[Dict] = None, playback_speed: Optional[float] = None,
                     crossfade_chunks: Optional[int] = None):
        """Update generation parameters thread-safely.
        
        Args:
            prompts: Dictionary mapping prompt strings to weights (e.g., {"synthwave": 0.7, "jazz": 0.3})
            sampling_params: Sampling parameters (temperature, topk, guidance_weight)
            playback_speed: Playback speed multiplier (0.1 to 2.0)
            crossfade_chunks: Number of chunks for crossfade (1 to 5)
        """
        with self.params_lock:
            if prompts is not None:
                # Convert dictionary to lists for internal use
                self.current_prompts = list(prompts.keys())
                self.current_weights = list(prompts.values())
            if sampling_params:
                self.sampling_params.update(sampling_params)
            if playback_speed is not None:
                self.playback_speed = max(0.1, min(2.0, playback_speed))  # Clamp between 0.1x and 2.0x
            if crossfade_chunks is not None:
                self.crossfade_chunks = max(1, min(5, int(crossfade_chunks)))  # Clamp between 1-5 chunks
                # Recreate fade with new settings
                self.fade = AudioFade(chunk_size=1920, num_chunks=self.crossfade_chunks, stereo=True)
                # Update chunk duration
                # Recalculate based on expected chunk size and new fade size
                self.chunk_duration = (self.expected_chunk_samples - self.fade.fade_size) / 48000
    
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
            
            # Calculate actual audio duration from the generated chunk
            actual_chunk_samples = chunk.samples.shape[0]
            actual_audio_duration = actual_chunk_samples / 48000
            actual_faded_duration = faded_chunk.shape[0] / 48000
            
            # Update our expected chunk samples if it differs (on first chunk)
            if self.performance_stats["total_chunks_generated"] == 0 and actual_chunk_samples != self.expected_chunk_samples:
                print(f"INFO: Updating expected chunk samples from {self.expected_chunk_samples} to {actual_chunk_samples}")
                self.expected_chunk_samples = actual_chunk_samples
                with self.params_lock:
                    self.chunk_duration = (self.expected_chunk_samples - self.fade.fade_size) / 48000
            
            # Debug: Check if our assumptions are correct (print occasionally)
            if self.performance_stats["total_chunks_generated"] % 100 == 0:
                print(f"DEBUG: Generated chunk shape: {chunk.samples.shape}, duration: {actual_audio_duration:.3f}s")
                print(f"DEBUG: Faded chunk shape: {faded_chunk.shape}, duration: {actual_faded_duration:.3f}s")
                print(f"DEBUG: Expected chunk_duration: {self.chunk_duration:.3f}s, actual: {actual_faded_duration:.3f}s")
            
            # Check for potential clipping before normalization
            if np.abs(faded_chunk).max() > 0.95:
                self.performance_stats["audio_clipping_events"] += 1
            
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
    
    def get_seconds_ahead_of_realtime(self) -> float:
        """Calculate how many seconds ahead of real-time we are."""
        if self.stream_start_time is None:
            return 0.0
        
        with self.params_lock:
            current_playback_speed = self.playback_speed
            audio_generated = self.total_audio_generated
        
        # Calculate how much wall-clock time has passed since stream started
        wall_time_elapsed = time.time() - self.stream_start_time
        
        # Calculate how much playback time the generated audio represents
        playback_time = audio_generated / current_playback_speed
        
        # How far ahead are we?
        return playback_time - wall_time_elapsed
    
    def audio_generation_loop(self):
        """Continuous audio generation loop locked to real-time."""
        print("Starting audio generation loop...")
        consecutive_failures = 0
        max_consecutive_failures = 3
        
        # Generation loop doesn't initialize timing - that's done when stream starts
        
        while self.is_generating:
            try:
                # Ensure stream timing is initialized (fallback if no client connected yet)
                if self.stream_start_time is None:
                    self.stream_start_time = time.time()
                    print(f"Stream timing initialized at generation start: {self.stream_start_time}")
                
                # Check how far ahead of real-time we are
                seconds_ahead = self.get_seconds_ahead_of_realtime()
                
                # Debug output every 50 chunks
                if self.performance_stats["total_chunks_generated"] % 50 == 0:
                    print(f"DEBUG: seconds_ahead={seconds_ahead:.2f}, max_ahead={self.max_ahead_seconds}")
                    if self.stream_start_time:
                        wall_elapsed = time.time() - self.stream_start_time
                        print(f"DEBUG: wall_elapsed={wall_elapsed:.2f}s, total_audio={self.total_audio_generated:.2f}s")
                
                # Pause generation if we're too far ahead of real-time
                if seconds_ahead > self.max_ahead_seconds:
                    print(f"PAUSING: {seconds_ahead:.2f}s > {self.max_ahead_seconds}s")
                    self.performance_stats["realtime_limited_pauses"] += 1
                    time.sleep(0.1)  # Wait 100ms before checking again
                    continue
                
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
                    
                    # Remove DC offset to prevent pops
                    chunk = chunk - np.mean(chunk, axis=0, keepdims=True)
                    
                    # Normalize to prevent clipping
                    # First, find the peak absolute value
                    peak = np.abs(chunk).max()
                    if peak > 0.95:  # If audio is too loud, normalize it
                        chunk = chunk * (0.95 / peak)
                    
                    # Apply a slight tapering at the edges to reduce clicks
                    taper_samples = 64  # ~1.3ms at 48kHz
                    if chunk.shape[0] > taper_samples * 2:
                        taper = np.linspace(0, 1, taper_samples)
                        chunk[:taper_samples] *= taper[:, np.newaxis] if chunk.ndim > 1 else taper
                        chunk[-taper_samples:] *= taper[::-1, np.newaxis] if chunk.ndim > 1 else taper[::-1]
                    
                    # Ensure we're in the valid range before conversion
                    chunk = np.clip(chunk, -1.0, 1.0)
                    
                    # Convert to int16 for MP3 encoding
                    chunk_int16 = (chunk * 32767).astype(np.int16)
                    
                    try:
                        self.audio_queue.put(chunk_int16, timeout=0.01)
                        # Update total audio generated using actual measured duration
                        # Calculate actual duration from the audio data
                        measured_duration = chunk.shape[0] / 48000
                        with self.params_lock:
                            self.total_audio_generated += 2.02 # measured_duration # 2.03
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
        # Reset generation timing
        with self.params_lock:
            self.stream_start_time = None
            self.total_audio_generated = 0.0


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
    """Update the generation prompts and weights.
    
    Expected format: {"prompts": {"synthwave": 0.7, "jazz": 0.3}}
    """
    if generator is None:
        raise fastapi.HTTPException(status_code=503, detail="Generator not initialized")
    
    data = await request.json()
    
    prompts = data.get('prompts')
    sampling_params = data.get('sampling_params', {})
    playback_speed = data.get('playback_speed')
    crossfade_chunks = data.get('crossfade_chunks')
    
    # Validate prompts format
    if prompts is not None and not isinstance(prompts, dict):
        raise fastapi.HTTPException(
            status_code=400,
            detail="Prompts must be a dictionary mapping prompt strings to weights"
        )
    
    generator.update_params(prompts, sampling_params, playback_speed, crossfade_chunks)
    
    # Return response with current prompts as dictionary
    prompts_response = {}
    if generator.current_prompts and generator.current_weights:
        prompts_response = dict(zip(generator.current_prompts, generator.current_weights))
    
    return {
        'status': 'success',
        'prompts': prompts_response,
        'sampling_params': generator.sampling_params,
        'playback_speed': generator.playback_speed,
        'crossfade_chunks': generator.crossfade_chunks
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


@app.post("/api/crossfade")
async def set_crossfade(request: Request):
    """Set the crossfade length in chunks (1-5, where 1 chunk = 40ms at 48kHz)."""
    if generator is None:
        raise fastapi.HTTPException(status_code=503, detail="Generator not initialized")
    
    data = await request.json()
    chunks = data.get('chunks')
    
    if chunks is None:
        raise fastapi.HTTPException(status_code=400, detail="Must provide 'chunks' parameter")
    
    if not isinstance(chunks, int) or chunks < 1 or chunks > 5:
        raise fastapi.HTTPException(status_code=400, detail="Chunks must be an integer between 1 and 5")
    
    with generator.params_lock:
        generator.crossfade_chunks = chunks
        # Recreate fade with new settings
        generator.fade = AudioFade(chunk_size=1920, num_chunks=chunks, stereo=True)
    
    return {
        'status': 'success',
        'crossfade_chunks': generator.crossfade_chunks,
        'crossfade_duration_ms': generator.crossfade_chunks * 40
    }


@app.post("/api/mp3_bitrate")
async def set_mp3_bitrate(request: Request):
    """Set the MP3 encoding bitrate."""
    if generator is None:
        raise fastapi.HTTPException(status_code=503, detail="Generator not initialized")
    
    data = await request.json()
    bitrate = data.get('bitrate')
    
    if bitrate is None:
        raise fastapi.HTTPException(status_code=400, detail="Must provide 'bitrate' parameter")
    
    # Validate bitrate - accept common MP3 bitrates
    valid_bitrates = ["96k", "128k", "192k", "256k", "320k"]
    if bitrate not in valid_bitrates:
        raise fastapi.HTTPException(
            status_code=400, 
            detail=f"Bitrate must be one of: {', '.join(valid_bitrates)}"
        )
    
    with generator.params_lock:
        generator.mp3_bitrate = bitrate
    
    return {
        'status': 'success',
        'mp3_bitrate': generator.mp3_bitrate
    }


@app.post("/api/max_ahead_seconds")
async def set_max_ahead_seconds(request: Request):
    """Set the maximum seconds ahead of real-time that generation can run."""
    if generator is None:
        raise fastapi.HTTPException(status_code=503, detail="Generator not initialized")
    
    data = await request.json()
    seconds = data.get('seconds')
    
    if seconds is None:
        raise fastapi.HTTPException(status_code=400, detail="Must provide 'seconds' parameter")
    
    if not isinstance(seconds, (int, float)) or seconds < 1 or seconds > 30:
        raise fastapi.HTTPException(
            status_code=400, 
            detail="Seconds must be a number between 1 and 30"
        )
    
    with generator.params_lock:
        generator.max_ahead_seconds = float(seconds)
    
    return {
        'status': 'success',
        'max_ahead_seconds': generator.max_ahead_seconds
    }


@app.get("/api/status")
async def get_status():
    """Get current generator status including performance metrics."""
    if generator is None:
        raise fastapi.HTTPException(status_code=503, detail="Generator not initialized")
    
    # Convert prompts and weights to dictionary format
    prompts_dict = {}
    if generator.current_prompts and generator.current_weights:
        prompts_dict = dict(zip(generator.current_prompts, generator.current_weights))
    
    return {
        'is_generating': generator.is_generating,
        'queue_size': generator.audio_queue.qsize(),
        'queue_max_size': generator.audio_queue.maxsize,
        'prompts': prompts_dict,
        'sampling_params': generator.sampling_params,
        'playback_speed': generator.playback_speed,
        'crossfade_chunks': generator.crossfade_chunks,
        'mp3_bitrate': generator.mp3_bitrate,
        'max_ahead_seconds': generator.max_ahead_seconds,
        'current_ahead_seconds': generator.get_seconds_ahead_of_realtime(),
        'total_audio_generated': generator.total_audio_generated,
        'stream_start_time': generator.stream_start_time,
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
    
    # Initialize stream timing when first client connects
    if generator.stream_start_time is None:
        generator.stream_start_time = time.time()
        print(f"Stream started at {generator.stream_start_time}")
    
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
                bitrate = generator.mp3_bitrate
            
            # Convert numpy array to AudioSegment
            audio_segment = AudioSegment(
                chunk.tobytes(),
                frame_rate=effective_sample_rate,
                sample_width=2,  # 16-bit
                channels=channels
            )
            
            # Convert to MP3 with configurable quality
            mp3_buffer = io.BytesIO()
            audio_segment.export(mp3_buffer, format="mp3", bitrate=bitrate)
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
    
    <h2>Example Usage:</h2>
    <pre>
# Update prompts with weights
curl -X POST http://localhost:8000/api/prompts \\
  -H "Content-Type: application/json" \\
  -d '{"prompts": {"synthwave": 0.7, "jazz": 0.3}}'
    </pre>
    
    <h2>Endpoints:</h2>
    <ul>
        <li><code>GET /system_config</code> - Get system configuration</li>
        <li><code>POST /embed_style</code> - Embed a style from text or audio</li>
        <li><code>POST /api/prompts</code> - Update prompts (dict format: {"synthwave": 0.7, "jazz": 0.3})</li>
        <li><code>POST /api/playback_speed</code> - Set playback speed (0.8 = 20% slower)</li>
        <li><code>POST /api/crossfade</code> - Set crossfade length (1-5 chunks)</li>
        <li><code>POST /api/mp3_bitrate</code> - Set MP3 encoding bitrate</li>
        <li><code>POST /api/max_ahead_seconds</code> - Set max seconds ahead of real-time (1-30)</li>
        <li><code>POST /api/reset</code> - Reset generation state</li>
        <li><code>GET /api/status</code> - Get current status and performance metrics</li>
        <li><code>POST /api/queue/clear</code> - Clear audio queue</li>
        <li><code>GET /audio/stream.mp3</code> - Audio stream (MP3)</li>
        <li><code>POST /audio/stop</code> - Stop generation</li>
        <li><code>POST /generate_chunk</code> - Generate single chunk (compatibility)</li>
    </ul>
    <h2>Audio Quality Settings:</h2>
    <h3>Playback Speed Control:</h3>
    <p>Use the playback_speed parameter to compensate for slow generation:</p>
    <ul>
        <li><code>1.0</code> - Normal speed</li>
        <li><code>0.8</code> - 20% slower (recommended for slow generation)</li>
        <li><code>1.2</code> - 20% faster</li>
    </ul>
    <h3>Crossfade Control:</h3>
    <p>Adjust crossfade length to reduce clicking/popping:</p>
    <ul>
        <li><code>1</code> chunk - 40ms crossfade (default)</li>
        <li><code>2</code> chunks - 80ms crossfade (smoother)</li>
        <li><code>3-5</code> chunks - 120-200ms (for problematic audio)</li>
    </ul>
    <h3>MP3 Bitrate Control:</h3>
    <p>Adjust MP3 encoding quality/bandwidth tradeoff:</p>
    <ul>
        <li><code>96k</code> - Low quality, minimal bandwidth</li>
        <li><code>128k</code> - Standard quality</li>
        <li><code>192k</code> - Good quality</li>
        <li><code>256k</code> - High quality</li>
        <li><code>320k</code> - Maximum quality (default)</li>
    </ul>
    <h3>Real-time Control:</h3>
    <p>Limit how far ahead of real-time generation can run:</p>
    <ul>
        <li><code>5</code> seconds - Default, good balance</li>
        <li><code>2-3</code> seconds - Very responsive to prompt changes</li>
        <li><code>10-30</code> seconds - More generation headroom</li>
    </ul>
    <p><em>Generation is locked to real-time and pauses when too far ahead.</em></p>
    <p><em>Note: Audio is automatically normalized, DC offset removed, and tapered to prevent clipping and pops.</em></p>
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