# Blood cell classification with TensorFlow

How much does the choice of architecture matter when the training images stay the same? In this project I compare four TensorFlow classifiers on BloodMNIST, a dataset of microscopic blood cell images labeled with eight cell types. 

[Open the experiment notebook](main.ipynb)

## The experiment

I use the 64 × 64 RGB version of BloodMNIST and its official split of 11,959 training images, 1,712 validation images, and 3,421 test images. I scale pixel values to the range [0, 1] and train each model from scratch with the Adam optimization algorithm, sparse categorical cross-entropy, a batch size of 32, and a budget of 50 epochs. For each architecture, I save the weights from the epoch with the highest validation accuracy. After training, I load those weights and evaluate each of the four models once on the held-out test set.

| Model | How it uses the image | Trainable parameters |
| --- | --- | ---: |
| Linear softmax classifier | Flattens the image and learns a separate weight for each pixel channel and output class. | 98,312 |
| Multilayer perceptron (MLP) | Passes the flattened pixels through five hidden layers of 32 units with LeakyReLU activations. | 397,736 |
| Simple CNN | Applies shared filters across the image, then averages each final feature map before classification. | 5,352 |
| Small ResNet | Adds two residual blocks to the CNN. Each block learns a correction and adds it to the incoming feature map. | 28,488 |

## Reading the results

You can view the plots and comparison tables in the [experiment notebook](main.ipynb) on GitHub without running any code. The **Model comparison** section shows each model’s best validation accuracy, its training accuracy at that epoch, its parameter count, and its average training time per step. The **Held-out test evaluation** section reports test accuracy and loss for the four validation-selected checkpoints.

## Run the notebook

Clone or download the full repository so that `main.ipynb` and `utils.py` are in the same directory. From the repository directory, install the dependencies in a Python environment that supports TensorFlow, then launch JupyterLab:

```bash
python -m pip install tensorflow medmnist numpy pandas matplotlib jupyterlab
python -m jupyterlab main.ipynb
```

Select the environment where you installed the packages and run the cells in order. The first data-loading cell downloads the BloodMNIST archive and caches it locally. The final comparison needs all four training histories from the same kernel session.

## Dataset

BloodMNIST is part of the MedMNIST collection. The notebook downloads the official 64 × 64 archive and reads the cell names from the MedMNIST metadata.

[MedMNIST project](https://medmnist.com/) · [Dataset release on Zenodo](https://zenodo.org/records/10519652)
