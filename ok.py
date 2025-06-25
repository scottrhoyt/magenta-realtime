from magenta_rt import audio, system
import soundfile as sf
import numpy as np

num_seconds = 10
print("Initializing MagentaRT...")
mrt = system.MagentaRT()
print("Embedding style 'funk'...")
style = mrt.embed_style('funk')

chunks = []
state = None
print(f"Generating {num_seconds} seconds of audio in chunks...")
for i in range(round(num_seconds / mrt.config.chunk_length)):
  print(f"  Generating chunk {i+1}/{round(num_seconds / mrt.config.chunk_length)}...")
  state, chunk = mrt.generate_chunk(state=state, style=style)
  chunks.append(chunk)

print("Concatenating chunks...")
generated = audio.concatenate(chunks, crossfade_time=mrt.crossfade_length)

# Save to file instead of display
output_filename = "generated_funk.wav"
print(f"Saving to {output_filename}...")
# Transpose to have shape (samples, channels) for soundfile
sf.write(output_filename, generated.samples.swapaxes(0, 1), mrt.sample_rate)
print(f"Audio saved to {output_filename} - {num_seconds} seconds of funk music!")
