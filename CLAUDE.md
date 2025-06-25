# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

### Installation
```bash
# For CPU-only development
pip install -e .

# For GPU development
pip install -e .[gpu]

# For TPU development
pip install -e .[tpu]

# Install test dependencies
pip install -e .[test]
```

### Running Tests
```bash
# Run all unit tests (using absltest, not pytest)
python -m absl.testing.absltest discover -s magenta_rt -p '*_test.py'

# Run specific unit test
python magenta_rt/audio_test.py

# Run end-to-end integration tests (these require model downloads)
python test/musiccoca_end2end_test.py
python test/spectrostream_end2end_test.py
python test/magenta_rt_end2end_test.py
```

### Docker Development
```bash
# Build GPU Docker image
docker build -f Dockerfile.gpu -t magenta/magenta-realtime .

# Run example server
docker build -f examples/docker_generation/Dockerfile -t magenta-realtime-example examples/docker_generation
docker run -p 8000:8000 -v $(pwd)/magenta_rt:/magenta-realtime/magenta_rt --gpus device=0 magenta-realtime-example

# Test with client
python examples/docker_generation/client.py --text_style "synthwave"
```

## Architecture Overview

Magenta RT is a real-time music generation system that operates in a streaming fashion, generating 2-second audio chunks with 10-second context windows. The system consists of three main AI models working together:

### Core Components

1. **SpectroStream** (`magenta_rt/spectrostream.py`) - A discrete audio codec that converts high-fidelity stereo audio (48kHz) into discrete tokens and back. This is the foundation for the token-based generation approach.

2. **MusicCoCa** (`magenta_rt/musiccoca.py`) - A contrastive learning model that creates joint embeddings of text descriptions and audio segments. This enables style control through text prompts, audio examples, or weighted combinations of both.

3. **Depthformer LLM** (`magenta_rt/depthformer/`) - An encoder-decoder transformer architecture that generates SpectroStream tokens conditioned on MusicCoCa embeddings. The model processes sequences of past tokens and generates new ones autoregressively.

4. **MagentaRT System** (`magenta_rt/system.py`) - The main orchestrator that:
   - Manages the chunk-based generation pipeline
   - Handles state management across chunks
   - Applies crossfading between chunks to minimize boundary artifacts
   - Coordinates the three models for real-time generation

### Key Design Patterns

- **Chunk-based Processing**: Audio is generated in 2-second chunks with 10-second context, enabling real-time streaming while maintaining temporal coherence.
- **Token-based Generation**: Audio is represented as discrete tokens via SpectroStream, allowing the use of language modeling techniques for music generation.
- **Multi-modal Conditioning**: Style control through both text and audio examples, with the ability to blend multiple styles using weighted embeddings.
- **JAX/Flax Implementation**: The entire system is built on JAX for efficient computation on TPUs and GPUs.

### Asset Management

Models are hosted on Google Cloud Storage and downloaded on-demand via the `asset.py` module. The system automatically manages model checkpoints and caches them locally at `~/.cache/magenta_rt/`.

### Testing Approach

The codebase uses Google's `absltest` framework with:
- Unit tests co-located with source files (`*_test.py`)
- End-to-end integration tests in `/test/` directory
- Tests can be run individually as Python scripts