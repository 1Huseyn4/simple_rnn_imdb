# IMDB Movie Review Sentiment Analysis (Simple RNN)

A sentiment classifier that labels movie reviews as **positive** or **negative**. It uses a Simple RNN built with TensorFlow/Keras, trained on the IMDB dataset, and comes with a Streamlit web app.

## Features
- Simple RNN model (Embedding → SimpleRNN → Dense) trained on 25,000 IMDB reviews
- Early stopping to reduce overfitting
- Streamlit UI: type a review, click **Classify**, get the sentiment and a score

## Model Architecture
| Layer | Output Shape | Params |
|---|---|---|
| Embedding (vocab 10,000, dim 128) | (None, 500, 128) | 1,280,000 |
| SimpleRNN (128 units, ReLU) | (None, 128) | 32,896 |
| Dense (1, sigmoid) | (None, 1) | 129 |

- Max review length: 500 tokens (padded or truncated)
- Loss: binary cross-entropy, optimizer: Adam
- Validation accuracy: about 83% (best epoch)

## Project Structure
```
├── main.py                # Streamlit app
├── simple_rnn_imdb.h5     # Trained model
├── simplernn.ipynb        # Data loading, training, saving the model
├── embedding.ipynb        # Word embedding demo (one-hot + Embedding layer)
├── prediction.ipynb       # Loading the model and predicting
└── requirements.txt
```

## Installation
```bash
git clone https://github.com/1Huseyn4/simple_rnn_imdb.git
cd <simple_rnn_imdb>
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```
> TensorFlow 2.15 requires Python 3.9–3.11.

## Usage
```bash
streamlit run main.py
```
Open the local URL shown in the terminal, enter a review, and click **Classify**.

**Example**
```
Review: This movie was fantastic! The acting was great and the plot was thrilling.
Sentiment: Positive
Prediction Score: 0.81
```
A score above 0.5 means Positive, otherwise Negative.

## How It Works
1. The review is lowercased and split into words.
2. Words are mapped to IMDB word-index integers (offset by 3; unknown words get index 2).
3. The sequence is padded to length 500.
4. The model outputs a probability between 0 and 1.

## Limitations
- Simple RNNs struggle with long-range dependencies; LSTM/GRU would likely do better.
- Punctuation is not stripped, so words like `fantastic!` may be treated as unknown.
- Only the 10,000 most frequent words are known to the model.

## Tech Stack
Python, TensorFlow/Keras, NumPy, Streamlit

## License
MIT