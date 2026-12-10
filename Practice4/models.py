from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, SimpleRNN, LSTM, GRU, Dense, Dropout


def build_model(rnn_type, max_words, max_len):
    model = Sequential()
    # Change 128 to 32, 64, or 256. (Bigger = more detailed word meaning, but slower).
    model.add(Embedding(max_words, 128, input_length=max_len))
    # Change 64 to 128 if you have a powerful GPU. Change dropout to 0.4 if the model overfits.
    if rnn_type == "SimpleRNN":
        model.add(SimpleRNN(64, dropout=0.2))
    elif rnn_type == "LSTM":
        model.add(LSTM(64, dropout=0.2))
    elif rnn_type == "GRU":
        model.add(GRU(64, dropout=0.2))

    model.add(Dense(32, activation="relu"))
    # Dropout right before the final answer prevents the network from memorizing.
    model.add(Dropout(0.5))
    model.add(Dense(1, activation="sigmoid"))
    return model
