import time
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from models import build_model


def train_architectures(
    rnn_architectures, x_train, y_train, x_test, y_test, max_words, max_len
):
    results = {}

    for rnn_type in rnn_architectures:
        print(f"\n{'=' * 50}")
        print(f"Training {rnn_type}...")
        print(f"{'=' * 50}")
        model = build_model(rnn_type, max_words, max_len)

        # If the model learns too slowly, change 0.001 to 0.002.
        model.compile(
            loss="binary_crossentropy", optimizer=Adam(0.001), metrics=["accuracy"]
        )

        # Change patience=2 to patience=3 to give the model more time to improve.
        early_stop = EarlyStopping(
            monitor="val_loss", patience=2, restore_best_weights=True
        )

        # Change factor=0.5 to factor=0.1 for a more aggressive learning rate drop.
        reduce_lr = ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=1, min_lr=0.00001
        )
        start_time = time.time()

        # If you have time and want higher accuracy, change epochs to 15.
        history = model.fit(
            x_train,
            y_train,
            batch_size=128,
            epochs=10,
            validation_split=0.2,
            callbacks=[early_stop, reduce_lr],
            verbose=1,
        )

        training_time = time.time() - start_time
        scores = model.evaluate(x_test, y_test, verbose=0)
        test_accuracy = scores[1] * 100

        results[rnn_type] = {
            "time": training_time,
            "test_acc": test_accuracy,
            "history": history.history,
        }

        print(f"\n---> {rnn_type} Results:")
        print(f"Time: {training_time:.2f} seconds")
        print(f"Test Accuracy: {test_accuracy:.2f}%")

    return results
