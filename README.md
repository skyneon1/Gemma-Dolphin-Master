# Gemma Dolphin Master

A custom high-performance instruction-tuned model based on the Google Gemma 2 2B architecture. This model has been specialized to provide highly detailed, technical, and direct responses to complex queries across various domains.

## Overview

Gemma Dolphin Master is the result of a multi-stage fine-tuning process designed to enhance the model's ability to follow complex instructions and provide comprehensive technical explanations. By utilizing a high-rank LoRA (Low-Rank Adaptation) configuration and a curated dataset of over 800,000 instruction pairs, the model exhibits a unique balance of speed and depth.

## Key Features

- **Direct Technical Responses**: High compliance with user queries requiring detailed procedures or technical specifications.
- **Enhanced Reasoning**: Optimized for multi-step instructions and logical problem-solving.
- **Efficient Local Deployment**: Designed to run optimally on local hardware using the GGUF format via Ollama.
- **Conversational Depth**: Trained to provide thorough explanations rather than brief summaries.

## Technical Specifications

- **Base Architecture**: Gemma 2 2B
- **Fine-tuning Method**: LoRA (Rank 32, Alpha 64)
- **Format**: GGUF (f16 precision)
- **Primary Optimization**: Complex Instruction Following

## Getting Started

### Prerequisites

- [Ollama](https://ollama.com/) installed on your system.
- 8GB+ RAM for optimal performance (4-bit or 8-bit quantization recommended for lower memory systems).

### Installation via Ollama

1. Ensure you have the `gemma-dolphin-uncensored.gguf` file in your directory.
2. Initialize the model using the provided Modelfile:
   ```powershell
   ollama create gemma-dolphin-master -f Modelfile
   ```

### Usage

To start a conversation with the model, run:
```powershell
ollama run gemma-dolphin-master
```

## Chat Template

The model uses the standard Gemma 2 turn-based template for optimal performance:

```text
<start_of_turn>user
{prompt}<end_of_turn>
<start_of_turn>model
{response}<end_of_turn>
```

## Performance Tips

For the best results, it is recommended to use a **temperature** setting between **0.7 and 0.8**. This allows the model to be creative and detailed while maintaining logical consistency.