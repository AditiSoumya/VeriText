# VeriText – AI-Generated Text Detection System

VeriText is a machine learning and deep learning-based text classification project designed to distinguish between human-written and AI-generated text.

The project uses Word2Vec for text representation and compares Artificial Neural Network (ANN) and Long Short-Term Memory (LSTM) models for classification.

## Project Overview

With the increasing use of generative AI tools, distinguishing human-written content from AI-generated content has become an important challenge.

VeriText explores this problem through natural language processing and deep learning techniques.

## Models Implemented

- Word2Vec – Word embedding and text representation.
- Artificial Neural Network (ANN) – Binary text classification.
- Long Short-Term Memory (LSTM) – Binary text classification.

## Model Performance

| Model | Accuracy |
|---|---:|
| ANN | 98.45% |
| LSTM | 98.47% |

*These are the reported test accuracies from the current notebook experiment.*

## Technologies Used

- Python
- Pandas
- NumPy
- NLTK
- Gensim
- TensorFlow / Keras
- Matplotlib
- Seaborn
- Word2Vec
- Google Colab

## Dataset

The project uses a dataset containing human-written and AI-generated text.

The dataset includes:
- `text`: Text content.
- `generated`: Classification label (0 = Human, 1 = AI).

## Project Structure

```text
VeriText/
│
├── models/
│   ├── ann_model.keras
│   ├── lstm_model.keras
│   └── word2vec.model
│
├── notebooks/
│
├── app.py
├── requirements.txt
├── Dockerfile
└── README.md
```

## Current Status

- [x] Dataset loading and exploration
- [x] Text preprocessing
- [x] Word2Vec embeddings
- [x] ANN model training
- [x] LSTM model training
- [x] Model saving
- [ ] Streamlit application
- [ ] Hugging Face deployment

## Future Improvements

- Develop an interactive web interface.
- Compare additional machine learning models.
- Evaluate precision, recall and F1-score.
- Test performance on external datasets.
- Improve model interpretability.

## Author

**Aditi Soumya**

GitHub: [AditiSoumya](https://github.com/AditiSoumya)

---

*VeriText is an educational machine learning project exploring AI-generated text detection.*
