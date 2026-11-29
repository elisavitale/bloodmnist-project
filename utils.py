from tensorflow import keras
from time import perf_counter

class StepTimer(keras.callbacks.Callback):
    def on_train_begin(self, logs=None):
        self.total_seconds = 0.0
        self.steps = 0

    def on_train_batch_begin(self, batch, logs=None):
        self.start = perf_counter()

    def on_train_batch_end(self, batch, logs=None):
        self.total_seconds += perf_counter() - self.start
        self.steps += 1

    @property
    def ms_per_step(self):
        return 1000 * self.total_seconds / self.steps