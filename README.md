# VeriText – AI-Generated Text Detection System

**VeriText** is a machine learning and deep learning-based application designed to classify text as either human-written or AI-generated.

It uses Word2Vec embeddings and deep learning models, including Artificial Neural Networks (ANN) and Long Short-Term Memory (LSTM), to explore AI-generated text detection.

## 🚀 Live Demo

[Try VeriText](PASTE_YOUR_RENDER_URL_HERE)

## ✨ Features

- AI-generated vs. human-written text classification.
- Text preprocessing using NLTK.
- Word2Vec-based text representation.
- LSTM-based prediction.
- Interactive Streamlit web interface.
- Prediction confidence score.

## 🧠 Models Implemented

| Model | Accuracy |
|---|---:|
| ANN | 98.45% |
| LSTM | 98.47% |

*Reported test accuracies from the current notebook experiment. These results are dataset-dependent and do not guarantee real-world detection accuracy.*

## 🛠️ Technologies Used

- Python
- TensorFlow / Keras
- Gensim (Word2Vec)
- NLTK
- NumPy
- Pandas
- Scikit-learn
- Streamlit

## 📂 Project Structure

```text
VeriText/
│
├── models/
│   ├── ann_model.keras
│   ├── lstm_model.keras
│   └── word2vec.model
│
├── app.py
├── requirements.txt
├── Dockerfile
├── .python-version
└── README.md
```

## ⚙️ Run Locally

1. Clone the repository:

```bash
git clone https://github.com/AditiSoumya/VeriText.git
cd VeriText
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the application:

```bash
streamlit run app.py
```

4. Open the local URL displayed in your terminal.

## 📊 Dataset

The project uses a dataset containing human-written and AI-generated text.

- `text`: Text content.
- `generated`: Target label (0 = Human, 1 = AI).

## 🔮 Future Improvements

- Evaluate precision, recall and F1-score.
- Test on independent external datasets.
- Improve generalisation across different AI language models.
- Explore sequence-based text representations.
- Improve model interpretability.

## 👩‍💻 Author

**Aditi Soumya**

GitHub: [@AditiSoumya](https://github.com/AditiSoumya)

---

*VeriText is an educational machine learning project exploring AI-generated text detection.*
