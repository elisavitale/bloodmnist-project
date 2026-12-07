from pathlib import Path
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

checkpoint_dir = Path("checkpoints")
checkpoint_dir.mkdir(exist_ok=True)

def best_checkpoint(model_name):
    return keras.callbacks.ModelCheckpoint(
        filepath=checkpoint_dir / f"{model_name}.weights.h5",
        monitor="val_accuracy",
        mode="max",
        save_best_only=True,
        save_weights_only=True,
    )