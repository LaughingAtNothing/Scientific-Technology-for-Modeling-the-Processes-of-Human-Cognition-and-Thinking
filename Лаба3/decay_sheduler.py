import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.utils import to_categorical
import math


# Special learning algorithm
# Makes NN learn at faster rate from a start
# and then slowly loose its speed.
# Added it as compromise between accuracy and speed
# Pretty cool - althouth i cant say if it actually impoved anything
def cosine_decay(epoch, lr):
    initial_lr = 0.001
    min_lr = 0.00001
    max_epochs = 50
    return min_lr + 0.5 * (initial_lr - min_lr) * (
        1 + math.cos(math.pi * epoch / max_epochs)
    )
