# Chord Recognition with Transformer

A PyTorch implementation of a Transformer-based model for automatic chord recognition from audio files.

## Overview

This project implements a deep learning model that predicts musical chords from audio recordings. The model uses a Transformer encoder architecture to process mel-spectrogram features and classify chord labels for each time frame.

## Architecture

```
Input Audio → Mel-Spectrogram → Transformer Encoder → Classifier → Chord Labels
```

### Model Components

- **Input Projection**: Linear layer (128 → 256 dimensions)
- **Positional Encoding**: Sinusoidal encoding for temporal information
- **Transformer Encoder**: 6 layers, 8 attention heads, 1024 feedforward dim
- **Classification Head**: LayerNorm + MLP with dropout

## Dataset

The project uses the **Isophonics Beatles Dataset** with annotated chord progressions:

- 180+ tracks with chord annotations
- 200+ unique chord labels (maj, min, 7, maj7, etc.)
- Audio files in MP3 format (22.05 kHz sample rate)

## Project Structure

```
chord-recognition/
├── chord_transformer.ipynb    # Main Jupyter Notebook with model
├── data/
│   ├── audio/                 # Audio files (not in git)
│   └── data.json              # Chord annotations
├── pyproject.toml             # UV project configuration
├── uv.lock                    # Dependency lock file
└── README.md                  # This file
```

## Setup

### Prerequisites

- Python 3.11+
- UV package manager
- CUDA (optional, for GPU training)

### Installation

```bash
# Install UV if not already installed
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone the repository
git clone <repository-url>
cd chord-recognition

# Sync dependencies
uv sync

# Activate virtual environment
source .venv/bin/activate
```

### Running the Notebook

```bash
# Start Jupyter
uv run jupyter notebook

# Open chord_transformer.ipynb
```

## Usage

### Training

1. Open `chord_transformer.ipynb` in Jupyter
2. Run cells sequentially to:
   - Load and explore the dataset
   - Extract mel-spectrogram features
   - Initialize the Transformer model
   - Train the model
   - Evaluate on validation set

### Inference

```python
from chord_transformer import predict_chords

# Load trained model
model = ChordTransformer(...)
model.load_state_dict(torch.load('best_chord_model.pth')['model_state_dict'])

# Predict chords for audio file
chords, mel_spec = predict_chords(model, 'path/to/audio.mp3', chord_encoder, device)
```

## Hyperparameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| Batch Size | 16 | Training batch size |
| Learning Rate | 1e-4 | Initial learning rate |
| Epochs | 50 | Number of training epochs |
| Sequence Length | 128 | Frames per sequence |
| Mel Bins | 128 | Number of mel-frequency bins |
| Hop Length | 512 | STFT hop length |
| d_model | 256 | Transformer embedding dimension |
| nhead | 8 | Number of attention heads |
| num_layers | 6 | Number of transformer layers |
| dropout | 0.1 | Dropout probability |

## Results

Expected performance on validation set:

- **Frame-wise Accuracy**: ~60-70% (depends on training)
- **Chord Quality Accuracy**: Higher for major/minor chords
- **Training Time**: ~2-4 hours on GPU, longer on CPU

## Technical Details

### Feature Extraction

- **Librosa** for audio loading and mel-spectrogram computation
- **n_mels=128** frequency bins
- **hop_length=512** samples (23ms at 22.05kHz)
- Log-power mel-spectrogram in dB scale

### Data Processing

- Frame-wise chord labels extracted from time-stamped annotations
- Sequences of 128 frames with 50% overlap
- Label encoding for 200+ chord classes

### Training

- Cross-entropy loss with gradient clipping
- AdamW optimizer with weight decay
- ReduceLROnPlateau scheduler
- Best model checkpointing based on validation loss

## GPU Support

The model benefits significantly from GPU acceleration:

```bash
# Check CUDA availability
python -c "import torch; print(torch.cuda.is_available())"

# Training on GPU will be ~10-20x faster than CPU
```

If GPU is not available, the code will automatically fall back to CPU training.

## Future Improvements

1. **Data Augmentation**: Pitch shifting, time stretching, noise injection
2. **CRF Layer**: Add Conditional Random Field for smooth transitions
3. **Chord Reduction**: Map to simpler vocabulary (25 major/minor chords)
4. **Evaluation Metrics**: Chord symbol recall, segmentation metrics
5. **Model Optimization**: ONNX export, quantization for deployment

## References

- [Isophonics Dataset](http://isophonics.net/content/reference-annotations)
- [Transformer Architecture](https://arxiv.org/abs/1706.03762)
- [Librosa Documentation](https://librosa.org/doc/latest/)

## License

MIT License - See LICENSE file for details

## Acknowledgments

- Isophonics for the Beatles chord annotations
- PyTorch team for the deep learning framework
- Librosa contributors for audio processing tools
