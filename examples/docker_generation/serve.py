import base64
from dataclasses import asdict
import io
from typing import Optional

import fastapi
import numpy as np
import uvicorn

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

_APP = fastapi.FastAPI()
_SYSTEM: Optional[system.MagentaRTBase] = None
fade = AudioFade(chunk_size=1920, num_chunks=1, stereo=True)

@_APP.get("/system_config")
async def system_config():
    assert _SYSTEM is not None
    return asdict(_SYSTEM.config)


@_APP.post("/embed_style")
async def embed_style(request: fastapi.Request):
    assert _SYSTEM is not None
    data = await request.json()
    if "audio" in data:
        audio_bytes = base64.b64decode(data["audio"])
        style_input = audio.Waveform.from_file(io.BytesIO(audio_bytes))
    elif "text" in data:
        style_input = data["text"]
    else:
        raise ValueError("Invalid request")
    return {"style": _SYSTEM.embed_style(style_input).tolist()}


@_APP.post("/generate_chunk")
async def generate_chunk(request: fastapi.Request):
    assert _SYSTEM is not None
    data = await request.json()
    
    # Convert style_embedding from list back to numpy array if present
    if "style" in data and data["style"] is not None:
        data["style"] = np.array(data["style"], dtype=np.float32)
    
    # Convert state from dict back to MagentaRTState if present
    state = None
    if "state" in data and data["state"] is not None:
        data["state"] = system.MagentaRTState.from_dict(_SYSTEM.config, data["state"])

    data["temperature"] = 1.3
    data["topk"] = 40
    data["guidance_weight"] = 5.0

    # Generate
    audio, state = _SYSTEM.generate_chunk(**data)

    # Crossfade
    audio.samples = fade(audio.samples)

    # Prepare response
    audio_bytes = io.BytesIO()
    audio.write(audio_bytes, format="WAV")
    audio_b64 = base64.b64encode(audio_bytes.getvalue()).decode("utf-8")
    return {
        "audio_b64": audio_b64, 
        "state": state.to_dict(),
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mock", action="store_true", default=False, help="Use mock system")
    args = parser.parse_args()

    if args.mock:
        _SYSTEM = system.MockMagentaRT()
    else:
        _SYSTEM = system.MagentaRT(lazy=False)
    uvicorn.run(_APP, host="0.0.0.0", port=8000)
