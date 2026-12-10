import matplotlib.pyplot as plt
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence
from builder import train_architectures

# Data Loading Preprocessing
print("Loading IMDB dataset...")
max_words = 10000
max_len = 200

(x_train, y_train), (x_test, y_test) = imdb.load_data(num_words=max_words)
x_train = sequence.pad_sequences(x_train, maxlen=max_len)
x_test = sequence.pad_sequences(x_test, maxlen=max_len)

# Run the traing
rnn_architectures = ["SimpleRNN", "LSTM", "GRU"]
results = train_architectures(
    rnn_architectures, x_train, y_train, x_test, y_test, max_words, max_len
)

#  Results
print("SUMMARY OF VARIANT 3 ARCHITECTURES:")
for rnn_type, data in results.items():
    print(
        f"{rnn_type.ljust(10)} | Time: {data['time']:.1f}s | Test Acc: {data['test_acc']:.2f}%"
    )

# Graphs
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
for rnn_type in rnn_architectures:
    axes[0].plot(
        results[rnn_type]["history"]["val_accuracy"], label=f"{rnn_type} Val Acc"
    )
    axes[1].plot(results[rnn_type]["history"]["val_loss"], label=f"{rnn_type} Val Loss")

axes[0].set_title("Validation Accuracy Comparison")
axes[0].legend()
axes[1].set_title("Validation Loss Comparison")
axes[1].legend()
plt.tight_layout()
plt.show()
