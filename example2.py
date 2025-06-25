#!/usr/bin/env python3
"""
Magenta RT Audio Streaming Server

A Flask-based server that generates real-time audio from text prompts
using Magenta RT and streams the output as MP3.
"""

import asyncio
import concurrent.futures
import functools
import json
import threading
import time
from typing import Any, Dict, List, Optional
import queue
import io

import numpy as np
import flask
from flask import Flask, request, jsonify, Response
import pydub
from pydub import AudioSegment
import jax

# Assuming these imports work in your environment
from magenta_rt import system
# from magenta_rt.colab import utils


class AudioFade:
    """Handles the cross fade between audio chunks."""
    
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
    """Server-side audio generator for Magenta RT."""
    
    def __init__(self, magenta_system):
        self.system = magenta_system
        self.fade = AudioFade(chunk_size=1920, num_chunks=1, stereo=True)
        self.state = None
        self.executor = concurrent.futures.ThreadPoolExecutor()
        
        # Current generation parameters
        self.current_prompts = []
        self.current_weights = []
        self.sampling_params = {
            "temperature": 1.3,
            "topk": 40,
            "guidance_weight": 5.0
        }
        
        # Thread safety
        self.params_lock = threading.RLock()
        
        # Audio streaming with performance monitoring
        self.audio_queue = queue.Queue(maxsize=50)  # Buffer up to ~2 seconds
        self.is_generating = False
        self.generation_thread = None
        
        # Performance monitoring (without misleading adaptive quality)
        self.chunk_generation_times = []
        self.max_timing_samples = 100
        self.target_chunk_time = 1920 / 48000  # ~40ms per chunk
        self.performance_stats = {
            "avg_generation_time": 0.0,
            "is_realtime": True,
            "queue_underruns": 0,
            "queue_overruns": 0,
            "total_chunks_generated": 0,
            "dropped_chunks": 0,
            "silence_chunks_inserted": 0
        }
    
    @functools.cache
    def embed_style(self, style: str):
        """Cache style embeddings for efficiency."""
        return self.executor.submit(self.system.embed_style, style)
    
    def update_params(self, prompts: List[str], weights: List[float], 
                     sampling_params: Optional[Dict] = None):
        """Update generation parameters thread-safely."""
        with self.params_lock:
            self.current_prompts = prompts.copy()
            self.current_weights = weights.copy()
            if sampling_params:
                self.sampling_params.update(sampling_params)
    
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
                
            embedding = self.embed_style(prompt.strip())
            
            if force_wait:
                embedding.result()
            
            if embedding.done():
                weighted_embedding += embedding.result() * weight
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
            
            chunk, self.state = self.system.generate_chunk(
                state=self.state,
                style=self.get_style_embedding(),
                seed=None,
                **params,
            )
            
            faded_chunk = self.fade(chunk.samples)
            
            # Track performance
            generation_time = time.time() - start_time
            self.update_performance_stats(generation_time)
            
            # Explicitly delete the chunk object to free GPU memory
            del chunk
            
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
    
    def generate_silence_chunk(self) -> np.ndarray:
        """Generate a chunk of silence as fallback."""
        silence = np.zeros((1920 - self.fade.fade_size, 2), dtype=np.float32)
        self.performance_stats["silence_chunks_inserted"] += 1
        return silence
    
    def audio_generation_loop(self):
        """Continuous audio generation loop with robust handling of timing issues."""
        print("Starting audio generation loop...")
        consecutive_failures = 0
        max_consecutive_failures = 3
        last_chunk_time = time.time()
        
        while self.is_generating:
            current_time = time.time()
            time_since_last_chunk = current_time - last_chunk_time
            
            try:
                # Check queue state to determine generation strategy
                queue_size = self.audio_queue.qsize()
                max_queue_size = self.audio_queue.maxsize
                
                # SCENARIO 1: Over-generation (queue is filling up faster than consumption)
                if queue_size > max_queue_size * 0.8:  # Queue is 80% full
                    self.performance_stats["queue_overruns"] += 1
                    print(f"Queue overrun detected (size: {queue_size}). Slowing generation.")
                    time.sleep(0.05)  # Slow down generation
                    continue
                
                # SCENARIO 2: Normal generation
                chunk = self.generate_audio_chunk()
                
                # Periodically clear JAX's compilation cache to prevent memory buildup
                if self.performance_stats["total_chunks_generated"] % 100 == 0:
                    jax.clear_caches()
                
                if chunk is not None:
                    consecutive_failures = 0
                    chunk_int16 = (chunk * 32767).astype(np.int16)
                    
                    try:
                        # Non-blocking put with very short timeout
                        self.audio_queue.put(chunk_int16, timeout=0.001)
                        last_chunk_time = current_time
                        
                    except queue.Full:
                        # Queue is full despite our checks - drop oldest and retry once
                        self.performance_stats["queue_overruns"] += 1
                        try:
                            dropped_chunk = self.audio_queue.get_nowait()
                            self.performance_stats["dropped_chunks"] += 1
                            self.audio_queue.put(chunk_int16, timeout=0.001)
                            print("Dropped oldest chunk due to full queue")
                        except (queue.Empty, queue.Full):
                            # If we still can't add it, just drop this chunk entirely
                            self.performance_stats["dropped_chunks"] += 1
                            print("Dropped current chunk - queue management failed")
                
                else:
                    # SCENARIO 3: Generation failure (can't keep up)
                    consecutive_failures += 1
                    
                    if consecutive_failures >= max_consecutive_failures:
                        print(f"Generation failing consistently. Inserting silence chunk.")
                        
                        # Insert silence to maintain stream continuity
                        silence = self.generate_silence_chunk()
                        silence_int16 = (silence * 32767).astype(np.int16)
                        
                        try:
                            self.audio_queue.put(silence_int16, timeout=0.001)
                            last_chunk_time = current_time
                            consecutive_failures = 0  # Reset after successful silence insertion
                        except queue.Full:
                            # Even silence can't be queued - severe overrun condition
                            self.performance_stats["queue_overruns"] += 1
                    
                    # Brief pause before retrying generation
                    time.sleep(0.01)
                
                # SCENARIO 4: Under-generation (queue is draining faster than generation)
                if queue_size < max_queue_size * 0.2:  # Queue is less than 20% full
                    self.performance_stats["queue_underruns"] += 1
                    # Don't sleep - generate as fast as possible
                    continue
                
                # Adaptive sleep based on timing and queue state
                target_sleep = self.target_chunk_time - time_since_last_chunk
                if target_sleep > 0 and queue_size > 5:
                    time.sleep(min(target_sleep, 0.01))  # Cap sleep at 10ms
                    
            except Exception as e:
                print(f"Error in generation loop: {e}")
                consecutive_failures += 1
                time.sleep(0.02)  # Longer pause on unexpected errors
        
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


class AudioStreamer:
    """Handles MP3 streaming of generated audio."""
    
    def __init__(self, generator: MagentaRTGenerator):
        self.generator = generator
        self.sample_rate = 48000
        self.channels = 2
    
    def generate_mp3_stream(self):
        """Generate MP3 audio stream from audio chunks."""
        while True:
            try:
                # Get audio chunk (blocking)
                chunk = self.generator.audio_queue.get(timeout=1.0)
                
                # Convert numpy array to AudioSegment
                audio_segment = AudioSegment(
                    chunk.tobytes(),
                    frame_rate=self.sample_rate,
                    sample_width=2,  # 16-bit
                    channels=self.channels
                )
                
                # Convert to MP3
                mp3_buffer = io.BytesIO()
                audio_segment.export(mp3_buffer, format="mp3", bitrate="128k")
                mp3_data = mp3_buffer.getvalue()
                
                yield mp3_data
                
            except queue.Empty:
                # No audio available, yield silence or continue
                continue
            except Exception as e:
                print(f"Error in MP3 streaming: {e}")
                break


# Flask Application
app = Flask(__name__)

# Global generator instance (initialize with your Magenta system)
generator = None


@app.route('/api/prompts', methods=['POST'])
def update_prompts():
    """Update the generation prompts and weights."""
    try:
        data = request.get_json()
        
        prompts = data.get('prompts', [])
        weights = data.get('weights', [])
        sampling_params = data.get('sampling_params', {})
        
        if len(prompts) != len(weights):
            return jsonify({'error': 'Prompts and weights arrays must have same length'}), 400
        
        generator.update_params(prompts, weights, sampling_params)
        
        return jsonify({
            'status': 'success',
            'prompts': prompts,
            'weights': weights,
            'sampling_params': generator.sampling_params
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/reset', methods=['POST'])
def reset_generation():
    """Reset the generation state."""
    try:
        generator.reset()
        return jsonify({'status': 'reset successful'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/status', methods=['GET'])
def get_status():
    """Get current generator status including performance metrics."""
    return jsonify({
        'is_generating': generator.is_generating,
        'queue_size': generator.audio_queue.qsize(),
        'queue_max_size': generator.audio_queue.maxsize,
        'current_prompts': generator.current_prompts,
        'current_weights': generator.current_weights,
        'sampling_params': generator.sampling_params,
        'performance': generator.performance_stats
    })


@app.route('/api/queue/clear', methods=['POST'])
def clear_queue():
    """Clear the audio queue in case of severe backup."""
    try:
        cleared_count = 0
        while not generator.audio_queue.empty():
            try:
                generator.audio_queue.get_nowait()
                cleared_count += 1
            except queue.Empty:
                break
        
        return jsonify({
            'status': 'queue cleared',
            'chunks_cleared': cleared_count
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/audio/stream.mp3')
def stream_audio():
    """Stream generated audio as MP3."""
    if not generator.is_generating:
        generator.start_generation()
    
    streamer = AudioStreamer(generator)
    
    return Response(
        streamer.generate_mp3_stream(),
        mimetype='audio/mpeg',
        headers={
            'Cache-Control': 'no-cache',
            'Connection': 'keep-alive',
            'Content-Type': 'audio/mpeg',
        }
    )


@app.route('/audio/stop', methods=['POST'])
def stop_audio():
    """Stop audio generation."""
    generator.stop_generation()
    return jsonify({'status': 'audio generation stopped'})


@app.route('/')
def index():
    """Basic status page."""
    return """
    <h1>Magenta RT Audio Server</h1>
    <p>Endpoints:</p>
    <ul>
        <li>POST /api/prompts - Update prompts and weights</li>
        <li>POST /api/reset - Reset generation state</li>
        <li>GET /api/status - Get current status</li>
        <li>GET /audio/stream.mp3 - Audio stream</li>
        <li>POST /audio/stop - Stop generation</li>
    </ul>
    """


def initialize_server(magenta_system):
    """Initialize the server with a Magenta RT system."""
    global generator
    generator = MagentaRTGenerator(magenta_system)
    return app


if __name__ == '__main__':
    # You'll need to initialize your Magenta RT system here
    MRT = system.MagentaRT(lazy=False)  # Match serve.py initialization
    app = initialize_server(MRT)
    
    print("Starting Magenta RT Audio Server...")
    print("Note: You need to initialize the Magenta RT system before running")
    
    # For testing without Magenta RT
    app.run(host='0.0.0.0', port=5000, debug=True, threaded=True)
