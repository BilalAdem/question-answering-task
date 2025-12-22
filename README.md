# 🏥 Medical Question Answering with DistilBERT

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![HuggingFace](https://img.shields.io/badge/Hugging%20Face-Transformers-yellow)
![License](https://img.shields.io/badge/License-MIT-green)

## 📖 Project Overview

This project focuses on building an **Extractive Question Answering (QA)** system tailored for the medical domain. By fine-tuning a **DistilBERT** model on a specialized medical dataset, the system is capable of analyzing medical context passages and extracting precise answers to user queries.

This repository demonstrates the end-to-end pipeline of Natural Language Processing (NLP), including data preprocessing, token alignment, model fine-tuning, and rigorous evaluation using metrics like F1-score and Exact Match.


## 🎯 Key Features

* **Domain-Specific Fine-Tuning:** Adapted a pre-trained language model specifically for medical text comprehension.
* **Efficient Architecture:** Utilized `distilbert-base-uncased` to balance performance with computational efficiency.
* **Robust Preprocessing:** Implemented character-to-token alignment to handle edge cases where answers might be truncated or offset.
* **Comprehensive Evaluation:** Tracked multiple metrics including F1, Accuracy, Exact Match, and Cosine Similarity.

## 📊 Dataset

The model was trained on the **Medical Question Answering Dataset** (`Malikeh1375/medical-question-answering-datasets`).

* **Subset Used:** To demonstrate feasibility and rapid prototyping, a randomized subset of the data was used:
    * **Training Samples:** 1,000
    * **Evaluation Samples:** 100
* **Data Format:** Context (medical text), Question, and Answer (substring of context).

## 🛠️ Tech Stack

* **Language:** Python
* **Libraries:** * `transformers` (Hugging Face) for model architecture.
    * `datasets` for efficient data handling.
    * `scikit-learn` & `numpy` for metric calculation.
    * `evaluate` for standardized NLP scoring.
* **Infrastructure:** Trained using Mixed Precision (FP16) on GPU acceleration.

## 🧠 Methodology

### 1. Data Preprocessing
The raw text data was processed to match the input requirements of BERT models.
* **Tokenization:** Inputs were truncated and padded to a maximum length of 256 tokens.
* **Span Alignment:** A custom function mapped the character start/end positions of the answers to their corresponding token indices. This ensures the model learns to predict the specific *start* and *end* logits of the answer span within the tokenized sequence.


### 2. Model Architecture
We utilized **DistilBERT**, a distilled version of BERT that retains 97% of BERT's performance while being 40% lighter and 60% faster.
* **Base Model:** `distilbert-base-uncased`.
* **Task:** `DistilBertForQuestionAnswering` (Token Classification).

### 3. Training Configuration
The model was fine-tuned with the following hyperparameters:
* **Epochs:** 10
* **Batch Size:** 8
* **Learning Rate:** 2e-5
* **Optimizer:** AdamW with Weight Decay (0.01)

## 📈 Results

After 10 epochs of training, the model achieved the following performance metrics on the evaluation set:

| Metric | Score | Description |
| :--- | :--- | :--- |
| **Accuracy** | **99.0%** | Percentage of correctly predicted start/end tokens. |
| **Exact Match** | **98.0%** | The percentage of predictions that matched the ground truth exactly. |
| **F1 Macro** | **0.75** | The harmonic mean of precision and recall. |
| **Val Loss** | **0.072** | Final validation loss. |

*Note: The high accuracy and Exact Match scores on this specific subset indicate strong model convergence, though performance may vary on larger, more diverse unseen data.*

## 💻 Installation & Usage

To run this notebook locally, follow these steps:

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/your-username/medical-qa-bot.git](https://github.com/your-username/medical-qa-bot.git)
    cd medical-qa-bot
    ```

2.  **Install dependencies:**
    ```bash
    pip install transformers datasets peft scikit-learn evaluate
    ```

3.  **Run the Notebook:**
    Open `Medical Question Answering.ipynb` in Jupyter Lab, Google Colab, or VS Code.

## 🚀 Future Improvements

* **Scale Data:** Train on the full dataset rather than a subset to improve generalization.
* **Model Comparison:** Benchmark against `BioBERT` or `ClinicalBERT` for potentially better domain understanding.
* **Inference API:** Wrap the model in a FastAPI or Streamlit app to allow users to input their own medical questions.

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! Feel free to check the [issues page](link-to-issues).

## 📝 License

Distributed under the MIT License. See `LICENSE` for more information.
