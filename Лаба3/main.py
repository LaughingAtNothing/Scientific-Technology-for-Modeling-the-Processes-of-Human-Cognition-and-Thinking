import tensorflow as tf
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from builder import build_cnn
from decay_sheduler import cosine_decay

# Loading CIFAR-10
# Change the database and resolution if you want to test your own one
print("Loading data...")
# Normalization
(x_train_full, y_train_full), (x_test, y_test) = cifar10.load_data()
x_train_full = x_train_full.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0
# One-Hot-Encoding
y_train_full_cat = to_categorical(y_train_full, 10)
y_test_cat = to_categorical(y_test, 10)

# 15,000-sample validation split
# you can play with values if you have free spare hours to watch
# your pc turning into a toaster
x_train, x_val, y_train, y_val = train_test_split(
    x_train_full, y_train_full_cat, test_size=15000, random_state=67, shuffle=True
)

model = build_cnn()
# compiler
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

# Learning rate decay_sheduler
lr_scheduler = tf.keras.callbacks.LearningRateScheduler(cosine_decay)

# Increasing the value of epochs will make it more  accurate.
# But i found out that 50 is the threshold
# of epochs having the most impact.
# To increase the accuracy just by pair of percentages
# you have basically double ammount of epoches to make any further impact
# Which means doubling the time...
# Not recomending changing batch_size too
# cause too low may make NN blind
# and too much think forever
print("Starting training...")
history = model.fit(
    x_train,
    y_train,
    epochs=50,
    batch_size=64,
    validation_data=(x_val, y_val),
    callbacks=[lr_scheduler],
    verbose=1,
)

# test set
# It shows 88% while on learning it was 93.25% >:(
test_loss, test_acc = model.evaluate(x_test, y_test_cat, verbose=0)
print(f"FINAL TEST ACCURACY: {test_acc * 100:.2f}%")
