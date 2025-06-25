# @title Run this cell to start demo

import concurrent.futures
import functools
from typing import Any, Sequence

import IPython.display as ipd
import ipywidgets as ipw
import numpy as np

from magenta_rt import system
from magenta_rt.colab import utils
from magenta_rt.colab import widgets

buffering_amount_seconds = 0 # @param {"type":"slider","min":0,"max":4,"step":0.1}
buffering_amount_samples = int(np.ceil(buffering_amount_seconds * 48000))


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


class MagentaRTStreamer:
  """Audio streamer class.

  This class holds a pretrained Magenta RT model, a cross fade state, a
  generation state and an asynchronous executor to handle the embedding of text
  prompt without interrupting the audio thread.

  Args:
    system: A MagentaRTBase instance.
  """

  def __init__(self, system: system.MagentaRTBase):
    self.system = system
    self.fade = AudioFade(chunk_size=1920, num_chunks=1, stereo=True)
    self.state = None
    self.executor = concurrent.futures.ThreadPoolExecutor()
    self.audio_streamer = None

  @functools.cache
  def embed_style(self, style: str):
    return self.executor.submit(self.system.embed_style, style)

  def get_style_embedding(
      self, params: dict[str, Any], force_wait: bool = False
  ):
    num_prompts = sum(map(lambda s: "prompt" in s, params.keys()))

    weighted_embedding = np.zeros((768,), dtype=np.float32)
    total_weight = 0.0

    for i in range(num_prompts):
      weight = params[f"prompt_{i}"]
      if not weight:
        continue
      text = params[f"style_{i}"]
      embedding = self.embed_style(text)

      if force_wait:
        embedding.result()

      if embedding.done():
        weighted_embedding += embedding.result() * weight
        total_weight += weight

    if total_weight:
      weighted_embedding /= total_weight

    return weighted_embedding

  def __call__(self, inputs):
    del inputs
    ui_params = utils.Parameters.get_values()

    chunk, self.state = self.system.generate_chunk(
        state=self.state,
        style=self.get_style_embedding(ui_params),
        seed=None,
        **ui_params,
    )
    chunk = self.fade(chunk.samples)
    return chunk

  def preflight(self):
    ui_params = utils.Parameters.get_values()
    self.get_style_embedding(ui_params, force_wait=False)
    self.get_style_embedding(ui_params, force_wait=True)
    self.audio_streamer.reset_ring_buffer()

  def reset(self):
    self.state = None
    self.fade.reset()
    if self.audio_streamer is not None:
      self.audio_streamer.reset_ring_buffer()

  def start(self):
    self.audio_streamer = utils.AudioStreamer(
        self,
        rate=48000,
        buffer_size=48000 * 2,
        warmup=True,
        num_output_channels=2,
        additional_buffered_samples=buffering_amount_samples,
        start_streaming_callback=self.preflight,
    )
    self.reset()


# BUILD UI


def build_prompt_ui(default_prompts: Sequence[str]):
  """Add interactive prompt widgets and register them."""
  prompts = []

  for p in default_prompts:
    prompts.append(widgets.Prompt())
    prompts[-1].text.value = p

  prompts[0].slider.value = 1.0

  utils.Parameters.register_ui_elements(
      display=False,
      **{f"prompt_{i}": p.slider for i, p in enumerate(prompts)},
      **{f"style_{i}": p.text for i, p in enumerate(prompts)},
  )
  return [p.get_widget() for p in prompts]


def build_sampling_option_ui():
  """Add interactive sampling option widgets and register them."""
  options = {
      "temperature": ipw.FloatSlider(
          min=0.0,
          max=4.0,
          step=0.01,
          value=1.3,
          description="temperature",
      ),
      "topk": ipw.IntSlider(
          min=0,
          max=1024,
          step=1,
          value=40,
          description="topk",
      ),
      "guidance_weight": ipw.FloatSlider(
          min=0.0,
          max=10.0,
          step=0.01,
          value=5.0,
          description="guidance",
      ),
  }

  utils.Parameters.register_ui_elements(display=False, **options)

  return list(options.values())


utils.Parameters.reset()


try:
  MRT
except NameError:
  print("Magenta RT not initialized. Please run the cell above.")


streamer = MagentaRTStreamer(MRT)


def _reset_state(*args, **kwargs):
  del args, kwargs
  streamer.reset()


reset_button = ipw.Button(description="reset")
reset_button.on_click(_reset_state)


# Building interactive UI
ipd.display(
    ipw.VBox([
        widgets.area(
            "sampling options",
            *build_sampling_option_ui(),
            reset_button,
        ),
        widgets.area(
            "prompts",
            *build_prompt_ui([
                "synthwave",
                "flamenco guitar",
                "",
                "",
            ]),
        ),
    ])
)

streamer.start()
