# Arabic Sentiment Analysis with Cartesia TTS

A comprehensive Kaggle notebook for Arabic sentiment analysis using pre-trained BERT models and text-to-speech generation via Cartesia API.

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Kaggle Setup](#kaggle-setup)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Configuration](#configuration)
- [Outputs](#outputs)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)
- [License](#license)

## Overview

This project provides a complete pipeline for analyzing sentiment in Arabic text and generating corresponding audio using Cartesia's state-of-the-art text-to-speech API. It's designed to run seamlessly on Kaggle notebooks with GPU acceleration support.

### Key Capabilities

- **Arabic Sentiment Analysis**: Uses CAMeL-Lab's BERT-based Arabic sentiment model
- **Text-to-Speech**: Converts Arabic text to natural-sounding speech using Cartesia API
- **Comprehensive Visualization**: Generates detailed charts and statistics
- **Batch Processing**: Efficiently processes large datasets
- **Reproducible Results**: All outputs and configurations are saved for reproducibility

## Features

1. **Data Processing**
   - Automatic dataset loading from Hugging Face
   - Support for custom Arabic datasets
   - Text preprocessing and normalization
   - Arabic text display with proper BiDi support

2. **Sentiment Analysis**
   - Pre-trained BERT model for Arabic (CAMeL-Lab)
   - Batch prediction with confidence scores
   - Multi-class classification (Positive, Neutral, Negative)
   - Performance evaluation and metrics

3. **Text-to-Speech**
   - Cartesia API integration
   - Multilingual voice support
   - High-quality WAV output (44.1kHz)
   - Sentiment-specific audio generation

4. **Visualization & Reporting**
   - Sentiment distribution charts
   - Confusion matrices
   - Confidence score analysis
   - Text statistics visualization
   - Comprehensive JSON and CSV exports

## Prerequisites

### Required Accounts

1. **Kaggle Account**: Sign up at [kaggle.com](https://www.kaggle.com)
2. **Cartesia Account**: Get your API key from [play.cartesia.ai](https://play.cartesia.ai)

### System Requirements

- Python 3.8+
- Internet connection for package installation
- Kaggle GPU (optional but recommended for faster processing)

## Installation

### Local Environment (Optional)

If you want to run this locally before uploading to Kaggle:

```bash
# Clone the repository
git clone https://github.com/yourusername/ArabicDataset_SENT.git
cd ArabicDataset_SENT

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Kaggle Environment

All dependencies are installed automatically within the notebook using `!pip install` commands.

## Kaggle Setup

### Step 1: Upload the Notebook

1. Go to [kaggle.com/code](https://www.kaggle.com/code)
2. Click "New Notebook"
3. Upload `arabic_sentiment_cartesia.ipynb`

### Step 2: Configure Kaggle Secrets

To securely store your Cartesia API key:

1. In your Kaggle notebook, click on "Add-ons" in the right panel
2. Select "Secrets"
3. Click "Add a new secret"
4. **Label**: `CARTESIA_API_KEY`
5. **Value**: Paste your Cartesia API key from [play.cartesia.ai](https://play.cartesia.ai)
6. Click "Add"

![Kaggle Secrets Setup](https://i.imgur.com/example.png)

### Step 3: Enable Internet Access

1. Go to notebook settings (Settings icon in right panel)
2. Toggle "Internet" to ON
3. This is required to download models and access Cartesia API

### Step 4: Enable GPU (Optional)

For faster processing:

1. Go to notebook settings
2. Under "Accelerator", select "GPU T4 x2" or "GPU P100"
3. Save settings

### Step 5: Run the Notebook

Simply click "Run All" or execute cells sequentially.

## Usage

### Quick Start

1. Open the notebook in Kaggle
2. Ensure your Cartesia API key is set in Kaggle Secrets
3. Click "Run All" to execute all cells
4. Results will be saved in `/kaggle/working/outputs/`

### Step-by-Step Execution

The notebook is organized into 14 steps:

1. **Environment Setup**: Installs required libraries
2. **Import Libraries**: Loads all necessary packages
3. **Configuration**: Sets up Cartesia client and directories
4. **Load Dataset**: Fetches Arabic sentiment data
5. **Data Exploration**: Analyzes and visualizes the dataset
6. **Load Model**: Initializes the Arabic BERT model
7. **Sentiment Analysis**: Performs predictions on all samples
8. **Evaluation**: Calculates accuracy and metrics (if labels available)
9. **Cartesia Setup**: Configures TTS voices
10. **Audio Generation**: Creates audio samples
11. **Save Results**: Exports all data and metadata
12. **Visualizations**: Generates confidence distribution plots
13. **Final Report**: Creates comprehensive summary
14. **Audio Playback**: Displays audio players for samples

### Using Custom Datasets

To use your own Arabic dataset:

```python
# In Step 4, replace the dataset loading code with:
import pandas as pd

# Load your CSV file
df = pd.read_csv('/path/to/your/dataset.csv')

# Ensure it has these columns:
# - 'text': Arabic text
# - 'label': (optional) 0=negative, 1=neutral, 2=positive
```

### Customizing Audio Generation

To change the number of audio samples or voice:

```python
# In Step 10, modify the samples_to_generate loop
# Example: Generate audio for top 10 samples
for idx, row in df.head(10).iterrows():
    # ... generation code ...

# To use a different voice:
voice_id = "your-preferred-voice-id"
generate_audio(text, filename, voice_id=voice_id)
```

## Project Structure

```
ArabicDataset_SENT/
│
├── arabic_sentiment_cartesia.ipynb    # Main Kaggle notebook
├── README.md                           # This file
├── requirements.txt                    # Python dependencies
├── .gitignore                         # Git ignore rules
│
└── outputs/                           # Generated by notebook (on Kaggle)
    ├── audio/                         # WAV audio files
    │   ├── positive_0.wav
    │   ├── negative_1.wav
    │   └── ...
    │
    └── results/                       # Analysis results
        ├── sentiment_analysis_results.csv
        ├── audio_metadata.json
        ├── summary.json
        ├── final_report.txt
        ├── sentiment_distribution.png
        ├── confusion_matrix.png
        ├── text_statistics.png
        └── confidence_distribution.png
```

## Configuration

### API Configuration

The Cartesia API key is configured through Kaggle Secrets. If running locally, you can set it as an environment variable:

```bash
export CARTESIA_API_KEY="your-api-key-here"
```

### Model Configuration

Default model: `CAMeL-Lab/bert-base-arabic-camelbert-msa-sentiment`

To use a different model, modify Step 6:

```python
model_name = "your-preferred-model-name"
sentiment_analyzer = pipeline(
    "sentiment-analysis",
    model=model_name,
    tokenizer=model_name
)
```

### Audio Configuration

Default Cartesia TTS settings:

```python
output_format = {
    "container": "wav",
    "encoding": "pcm_f32le",
    "sample_rate": 44100
}
```

To change audio quality or format, modify the `generate_audio()` function in Step 10.

## Outputs

### CSV Files

**sentiment_analysis_results.csv**
- Columns: text, label, sentiment, predicted_label, confidence, text_length, word_count
- Encoding: UTF-8 with BOM (utf-8-sig)
- Compatible with Excel and other tools

### JSON Files

**summary.json**
```json
{
  "total_samples": 1000,
  "sentiment_distribution": {
    "Positive": 450,
    "Negative": 350,
    "Neutral": 200
  },
  "average_confidence": 0.9234,
  "audio_files_generated": 6,
  "model_used": "CAMeL-Lab/bert-base-arabic-camelbert-msa-sentiment",
  "accuracy": 0.89
}
```

**audio_metadata.json**
- Contains text, sentiment, and file path for each generated audio

### Visualizations

1. **sentiment_distribution.png**: Bar chart of sentiment counts
2. **confusion_matrix.png**: Model performance heatmap
3. **text_statistics.png**: Text length and word count distributions
4. **confidence_distribution.png**: Prediction confidence by sentiment

### Audio Files

- Format: WAV
- Sample Rate: 44.1 kHz
- Encoding: PCM Float 32-bit LE
- Naming: `{sentiment}_{index}.wav` or `sample_{index}.wav`

## Troubleshooting

### Common Issues

#### Issue: "Cartesia API key not found"

**Solution**:
- Verify the secret is named exactly `CARTESIA_API_KEY` in Kaggle Secrets
- Check that you've saved the secret
- Restart the notebook kernel

#### Issue: "Model download failed"

**Solution**:
- Enable Internet access in notebook settings
- Check Hugging Face is accessible
- Try using a different model or mirror

#### Issue: "Out of memory error"

**Solution**:
- Reduce batch size in Step 7: `batch_size = 8` instead of `16`
- Use CPU instead of GPU if GPU memory is limited
- Process fewer samples at once

#### Issue: "Audio generation fails"

**Solution**:
- Verify your Cartesia API key is valid
- Check your Cartesia account has available credits
- Ensure text is not empty or too long
- Try with a different voice ID

#### Issue: "Arabic text displays incorrectly"

**Solution**:
- Ensure `arabic-reshaper` and `python-bidi` are installed
- Use the `get_display()` function for matplotlib labels
- Verify UTF-8 encoding in CSV exports

### Error Messages

**"ModuleNotFoundError: No module named 'cartesia'"**
- Rerun Step 1 to install packages
- Check internet connectivity

**"403 Forbidden" from Cartesia API**
- Invalid API key
- Account suspended or out of credits

**"CUDA out of memory"**
- Switch to CPU or reduce batch size
- Close other notebooks using GPU

## Best Practices

### For Large Datasets

1. **Sampling**: Process a subset first to verify pipeline
```python
df_sample = df.sample(n=1000, random_state=42)
```

2. **Batching**: Use larger batches for faster processing (if memory allows)
```python
batch_size = 32  # or 64 for powerful GPUs
```

3. **Checkpointing**: Save intermediate results
```python
df.to_csv('checkpoint.csv', index=False)
```

### For Better Audio Quality

1. Use multilingual voices for Arabic
2. Clean text before TTS (remove special characters, URLs)
3. Limit text length (Cartesia has character limits)
4. Add punctuation for natural pauses

### For Reproducibility

1. Set random seeds:
```python
import random
import numpy as np
random.seed(42)
np.random.seed(42)
```

2. Document dataset sources and versions
3. Save model names and versions
4. Export all configurations to JSON

## Dataset Sources

Recommended Arabic sentiment datasets:

1. **ArSAS**: Arabic Speech-Act and Sentiment Corpus
   - Source: `HARD/ArSAS` on Hugging Face
   - Size: ~21k samples
   - Labels: Speech acts + sentiment

2. **AJGT**: Arabic Jordanian General Tweets
   - Source: `arabic_sentiment` on Hugging Face
   - Size: ~1.8k tweets
   - Labels: Positive, Negative, Neutral

3. **HARD**: Hotel Arabic Reviews Dataset
   - Source: Various sources
   - Domain-specific: Hotel reviews

4. **Custom**: Upload your own CSV
   - Required columns: `text`, optional `label`

## API Limits and Costs

### Cartesia API

- **Free Tier**: Limited characters/month
- **Paid Plans**: Check [cartesia.ai/pricing](https://cartesia.ai/pricing)
- **Rate Limits**: Varies by plan
- **Character Limits**: ~5000 characters per request

Monitor your usage in the Cartesia dashboard.

## Performance Benchmarks

Approximate execution times on Kaggle GPU P100:

| Step | Time | Notes |
|------|------|-------|
| Package Installation | 2-3 min | First run only |
| Model Loading | 30-60 sec | Cached after first load |
| Sentiment Analysis (1000 samples) | 1-2 min | Depends on batch size |
| Audio Generation (10 samples) | 30-60 sec | Depends on text length |
| Total (1000 samples, 10 audio) | 5-8 min | Full pipeline |

## Advanced Usage

### Batch Processing Multiple Datasets

```python
datasets = ['dataset1.csv', 'dataset2.csv', 'dataset3.csv']

for dataset_path in datasets:
    df = pd.read_csv(dataset_path)
    # Run analysis pipeline
    # Save results with unique names
```

### Custom Sentiment Models

```python
# Fine-tune on your own data
from transformers import TrainingArguments, Trainer

# Your training code here
# Then use the fine-tuned model for predictions
```

### Voice Emotion Mapping

```python
# Map sentiments to different voices
voice_mapping = {
    'Positive': 'happy-voice-id',
    'Negative': 'sad-voice-id',
    'Neutral': 'neutral-voice-id'
}

# Use in audio generation
voice_id = voice_mapping[sentiment]
```

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## Citation

If you use this project in your research, please cite:

```bibtex
@software{arabic_sentiment_cartesia,
  author = {Your Name},
  title = {Arabic Sentiment Analysis with Cartesia TTS},
  year = {2025},
  url = {https://github.com/yourusername/ArabicDataset_SENT}
}
```

## Acknowledgments

- **CAMeL Lab**: For the Arabic BERT model
- **Cartesia**: For the TTS API
- **Hugging Face**: For transformers library and datasets
- **Kaggle**: For free GPU compute

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Support

For questions or issues:

1. Check the [Troubleshooting](#troubleshooting) section
2. Search existing GitHub issues
3. Open a new issue with:
   - Error message
   - Steps to reproduce
   - Environment details (Kaggle/local, GPU/CPU)

## Changelog

### Version 1.0.0 (2025-11-09)
- Initial release
- Arabic sentiment analysis with BERT
- Cartesia TTS integration
- Comprehensive visualization and reporting
- Kaggle-optimized notebook

## Roadmap

Future enhancements:

- [ ] Support for more Arabic dialects
- [ ] Real-time streaming TTS
- [ ] Fine-tuning capabilities
- [ ] Multi-model ensemble
- [ ] Interactive Streamlit dashboard
- [ ] Emotion detection beyond sentiment
- [ ] Voice cloning support

---

**Happy Analyzing!** 🚀

For the latest updates, visit the [GitHub repository](https://github.com/yourusername/ArabicDataset_SENT).
