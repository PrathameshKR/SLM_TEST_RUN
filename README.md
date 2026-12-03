# GPT-Style Small Language Model from Scratch

A decoder-only Transformer language model implemented using **PyTorch**, trained from scratch on the **TinyStories** dataset, with autoregressive text generation.

## Project Overview

This project explores the end-to-end development of a Small Language Model (SLM), covering dataset preparation, tokenization, Transformer architecture implementation, model training, evaluation, and text generation.

The model follows the GPT architecture and is trained using an autoregressive next-token prediction objective. Instead of loading pretrained GPT model weights, the Transformer parameters are initialized randomly and learned through training on TinyStories.

The GPT-2 Byte Pair Encoding (BPE) tokenizer is used to convert text into token IDs. Only the tokenizer is reused; the language model itself is implemented and trained from scratch.

### Key Highlights

- Implemented a GPT-style decoder-only Transformer using PyTorch.
- Approximately **30 million trainable parameters**.
- Trained on the TinyStories dataset.
- Implemented multi-head causal self-attention.
- Used token and positional embeddings with weight tying.
- Implemented next-token prediction using cross-entropy loss.
- Applied AdamW optimization, gradient accumulation, and gradient clipping.
- Implemented autoregressive text generation with temperature and top-k sampling support.

## Model Specifications

| Component | Configuration |
|---|---:|
| Architecture | Decoder-only Transformer (GPT-style) |
| Parameters | 29,995,392 (~30M) |
| Vocabulary size | 50,257 |
| Number of Transformer blocks | 6 |
| Attention heads per block | 6 |
| Embedding dimension | 384 |
| Head dimension | 64 |
| Context window | 128 tokens |
| MLP hidden dimension | 1,536 |
| Activation function | GELU |
| Normalization | LayerNorm |
| Dropout | 0.1 |
| Positional encoding | Learned positional embeddings |
| Tokenizer | GPT-2 BPE (`tiktoken`) |

## Architecture

The model follows a decoder-only Transformer architecture designed for autoregressive language generation.

### Architecture Flow

```text
                Input Text
                    |
                    v
             GPT-2 BPE Tokenizer
                    |
                    v
                Token IDs
                    |
                    v
             Token Embeddings
                    +
           Positional Embeddings
                    |
                    v
              Dropout Layer
                    |
                    v
        +---------------------------+
        |     Transformer Block 1   |
        |                           |
        |  LayerNorm                 |
        |       |                   |
        |  Causal Multi-Head         |
        |  Self-Attention            |
        |       |                   |
        |  Residual Connection       |
        |       |                   |
        |  LayerNorm                 |
        |       |                   |
        |  Feed-Forward MLP          |
        |       |                   |
        |  Residual Connection       |
        +---------------------------+
                    |
                    v
           Transformer Blocks
                2 to 6
                    |
                    v
               Final LayerNorm
                    |
                    v
              Language Model
                  Head
                    |
                    v
             Next-Token Logits
                    |
                    v
              Cross-Entropy
                  Loss
```

The output layer shares its weights with the token embedding layer through **weight tying**, reducing the number of independently learned parameters.

### 1. Token and Positional Embeddings

The tokenizer converts input text into a sequence of token IDs using GPT-2 BPE.

Each token ID is mapped to a 384-dimensional embedding vector. Since Transformers do not inherently encode token order, learned positional embeddings are added to the token embeddings.

The resulting representation is passed through the Transformer blocks.

### 2. Causal Multi-Head Self-Attention

Each Transformer block contains six attention heads.

The input representation is projected into three matrices:

- **Query (Q):** Represents what a token is looking for.
- **Key (K):** Represents the information used to calculate attention relevance.
- **Value (V):** Carries the information aggregated by attention.

Scaled dot-product attention is calculated as:

\[
Attention(Q,K,V) =
Softmax\left(\frac{QK^T}{\sqrt{d_k}}\right)V
\]

For this model:

\[
d_k = \frac{384}{6} = 64
\]

A causal mask prevents a token from attending to future positions. This ensures that the model learns to predict the next token using only preceding context.

The implementation uses PyTorch's `scaled_dot_product_attention` when available, with a manual masked-attention implementation as a fallback.

### 3. Feed-Forward Network

After attention, each Transformer block applies a feed-forward neural network independently to each sequence position.

```text
Input: 384 dimensions
       |
       v
Linear Layer
384 -> 1536
       |
       v
GELU Activation
       |
       v
Linear Layer
1536 -> 384
       |
       v
Dropout
```

### 4. Residual Connections and Layer Normalization

Each Transformer block uses a pre-LayerNorm arrangement.

Residual connections preserve information across layers and support gradient flow during training. Layer normalization helps stabilize the activations passed through the network.

## Dataset and Preprocessing

### Dataset

The model is trained using the TinyStories dataset from Hugging Face.

Dataset: [roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)

The notebook loads the dataset using:

```python
from datasets import load_dataset

ds = load_dataset("roneneldan/TinyStories")
```

### Tokenization

The GPT-2 BPE tokenizer is loaded through `tiktoken`.

```python
import tiktoken

enc = tiktoken.get_encoding("gpt2")

def process(example):
    ids = enc.encode_ordinary(example["text"])
    return {
        "ids": ids,
        "len": len(ids)
    }
```

The tokenizer maps text into a vocabulary of 50,257 token IDs.

### Binary Data Storage

After tokenization, the token IDs are concatenated and stored in binary files:

- `train.bin`
- `validation.bin`

NumPy memory mapping (`np.memmap`) is used with the `uint16` data type.

This allows the training pipeline to access portions of the tokenized dataset without loading the entire token stream into memory.

### Batch Generation

Training batches are generated by sampling random contiguous sequences from the binary data.

For a sequence of 128 tokens:

```text
Input X:  [t1, t2, t3, t4, t5]
Target Y: [t2, t3, t4, t5, t6]
```

The target sequence is shifted one position forward. This trains the model to predict the next token at every position.

## Training Methodology

### Training Objective

The model is trained using autoregressive next-token prediction.

For every input position, it predicts a probability distribution over the 50,257-token vocabulary.

Cross-entropy loss measures the difference between the predicted distribution and the actual next token.

### Training Configuration

| Hyperparameter | Value |
|---|---:|
| Optimizer | AdamW |
| Initial learning rate | 1e-4 |
| Weight decay | 0.1 |
| Adam betas | (0.9, 0.95) |
| Batch size | 32 |
| Block size | 128 |
| Gradient accumulation steps | 32 |
| Training loop iterations | 20,000 |
| Warmup iterations | 1,000 |
| Evaluation batches per split | 500 |
| Gradient clipping norm | 0.5 |
| Random seed | 42 |

### Optimization Techniques

**AdamW:** Used for adaptive parameter optimization with decoupled weight decay.

**Gradient Accumulation:** Gradients are accumulated over 32 mini-batches before an optimizer update. With a batch size of 32, this corresponds to a nominal effective batch size of 1,024 sequences per optimizer update.

**Gradient Clipping:** Gradient norm is clipped to 0.5 to help prevent excessively large gradients.

**Learning Rate Scheduling:** A linear warmup followed by cosine annealing was implemented using PyTorch learning-rate schedulers.

**Mixed Precision:** The code includes automatic mixed-precision support for CUDA, with a gradient scaler for float16 training.

**Validation Monitoring:** Training and validation losses are periodically estimated to monitor model learning and select the best saved model weights.

## Model Evaluation and Results

The notebook records a reduction in training and validation loss during the training run.

| Training iteration | Training loss | Validation loss |
|---:|---:|---:|
| 500 | 9.3795 | 9.3861 |
| 5,000 | 4.2930 | 4.2984 |
| 10,000 | 3.1749 | 3.1887 |
| 15,000 | 2.66 (approx.) | 2.67 (approx.) |
| 19,500 | 2.3951 | 2.3920 |

The training and validation losses decrease substantially and remain relatively close in the recorded evaluations.

The best model weights are saved to:

```text
best_model_params.pt
```

The checkpoint stores the model's `state_dict`.

## Autoregressive Text Generation

After training, the saved model weights are loaded into a newly instantiated model with the same architecture configuration.

A sample prompt is provided:

```python
sentence = "Once upon a time there was a pumpkin."

context = torch.tensor(
    enc.encode_ordinary(sentence)
).unsqueeze(dim=0)

y = model.generate(context, 200)

print(enc.decode(y.squeeze().tolist()))
```

The generation process follows these steps:

1. Convert the prompt into token IDs.
2. Pass the token sequence through the Transformer.
3. Obtain the next-token probability distribution.
4. Apply temperature scaling and optional top-k filtering.
5. Sample the next token using multinomial sampling.
6. Append the sampled token to the existing sequence.
7. Repeat until the requested number of new tokens is generated.

The generation implementation also supports limiting the context to the model's maximum block size of 128 tokens.

### Sampling Controls

- **Temperature:** Controls the randomness of token sampling. Lower values make sampling more conservative, while higher values increase variability.
- **Top-k sampling:** Restricts the candidate set to the k most probable next tokens before sampling.

### Sample Prompt

```text
Once upon a time there was a pumpkin.
```

The trained model generates a continuation in a story-like format. The generated text demonstrates learned language patterns, although grammatical consistency and semantic coherence remain limited.

## Implementation Details and Engineering Considerations

A few implementation details are important when reproducing or extending the current notebook:

1. The configured minimum learning rate (`5e-4`) is greater than the initial learning rate (`1e-4`). This is inconsistent with the intended cosine-decay schedule and should be corrected before a new training run.
2. The scheduler is stepped on every training-loop iteration, while the optimizer updates only after gradient accumulation. The scheduler should instead be stepped after optimizer updates, with its schedule defined in optimizer-update steps.
3. The 20,000 training-loop iterations with an accumulation factor of 32 correspond to approximately 625 optimizer updates, not 20,000 optimizer updates.
4. The notebook's saved checkpoint contains model weights only. It does not contain optimizer, scheduler, or training-step state for fully resuming training.
5. The notebook includes CUDA and mixed-precision support, but the recorded notebook environment has GPU acceleration disabled. GPU training should not be inferred from the presence of this code.
6. TinyStories is a relatively constrained story-generation dataset. The model's capabilities should therefore be understood in the context of its training data and scale.

These points are documented to make the experiment reproducible and to distinguish the current implementation from possible future improvements.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| PyTorch | Transformer implementation and training |
| Hugging Face Datasets | Dataset loading and preprocessing |
| tiktoken | GPT-2 BPE tokenization |
| NumPy | Binary token storage and memory mapping |
| Matplotlib | Training and validation loss visualization |
| tqdm | Training progress monitoring |

## Running the Project

### 1. Clone the Repository

```bash
git clone https://github.com/PrathameshKR/SLM_TEST_RUN.git
cd SLM_TEST_RUN
```

### 2. Install Dependencies

```bash
pip install torch datasets tiktoken numpy matplotlib tqdm
```

### 3. Open the Notebook

Open `slm-test-run.ipynb` in Jupyter Notebook, Google Colab, or Kaggle.

### 4. Execute the Notebook

Run the notebook cells in sequence:

1. Load TinyStories.
2. Tokenize the dataset.
3. Generate binary training and validation files.
4. Create training batches.
5. Initialize the GPT model.
6. Configure the optimizer and training process.
7. Train and evaluate the model.
8. Load the best saved weights.
9. Generate text using a prompt.

The initial dataset preparation and training stages can require substantial time and memory. A GPU-enabled environment is recommended for faster training.

## Project Structure

The current implementation is organized in a notebook. The following structure describes the main generated and source artifacts:

```text
GPT-Style-SLM/
│
├── slm-test-run.ipynb
│
├── train.bin
├── validation.bin
│
├── best_model_params.pt
│
└── README.md
```

- `slm-test-run.ipynb`: Dataset preparation, tokenizer, model architecture, training, evaluation, and inference.
- `train.bin`: Tokenized training data generated during preprocessing.
- `validation.bin`: Tokenized validation data generated during preprocessing.
- `best_model_params.pt`: Saved model parameters from the best recorded validation-loss evaluation.
- `README.md`: Project documentation.

The binary datasets and checkpoint are generated artifacts; they do not need to be committed to GitHub if they are too large. The notebook contains the code required to regenerate them.

## Learning Outcomes

Through this project, I explored:

- How decoder-only Transformer language models are structured.
- How tokenization and positional embeddings represent text.
- How Query, Key, and Value projections enable self-attention.
- Why causal masking is necessary for autoregressive generation.
- How next-token prediction is implemented using shifted input-target sequences.
- How gradient accumulation and gradient clipping affect training.
- How validation loss can be used to monitor model learning.
- How autoregressive sampling produces generated text.

## Scope and Limitations

This project is an educational implementation of a small GPT-style language model. It is not intended to be a production-ready conversational assistant or a general-purpose foundation model.

Its output quality is constrained by its approximately 30M parameters, context window, training compute, and the TinyStories dataset.

The project demonstrates the fundamental language-model development pipeline, from raw text to tokenization, Transformer training, and autoregressive inference.

## Acknowledgements

- [TinyStories Dataset – Hugging Face](https://huggingface.co/datasets/roneneldan/TinyStories)
- [tiktoken – OpenAI](https://github.com/openai/tiktoken)
- [nanoGPT – Andrej Karpathy](https://github.com/karpathy/nanoGPT)

Some data-preparation and training utility patterns were adapted from nanoGPT with modifications. The GPT-style model implementation is included in this project's notebook.

---

**Project:** GPT-Style Small Language Model from Scratch  
**Framework:** PyTorch  
**Model Size:** ~30M Parameters  
**Training Objective:** Autoregressive Next-Token Prediction
