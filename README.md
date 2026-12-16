# PyTorch for Deep Learning: learning notes

My notebooks and notes while following the course [PyTorch for Deep Learning & Machine Learning - Full Course](https://www.youtube.com/watch?v=V_xro1bcAuA) by Daniel Bourke, published on the freeCodeCamp.org YouTube channel.

This is a personal learning repository. I code along with the course, add my own notes, and run small experiments. All credit for the course goes to Daniel Bourke.

- Course materials: [learnpytorch.io](https://www.learnpytorch.io)
- Author's original code: [mrdbourke/pytorch-deep-learning](https://github.com/mrdbourke/pytorch-deep-learning)

## Progress

- [x] Chapter 0: PyTorch fundamentals (tensors, operations, GPU)
- [x] Chapter 1: PyTorch workflow (datasets, model, training loop, saving)
- [x] Chapter 2: Neural network classification (binary and multiclass, non-linearity)
- [x] Chapter 3: Computer vision (CNNs, TorchVision)
- [x] Chapter 4: Custom datasets (data augmentation, overfitting)

## Structure

```
pytorch-learning/
├── notebooks/
│   ├── 00_Pytorch_Basics.ipynb
│   ├── 01_Pytorch_Workflow.ipynb
│   ├── 02_Pytorch_Neural_Network_Classification.ipynb
│   ├── 03_Pytorch_Computer_Vision.ipynb
│   ├── 04_Pytorch_Custom_Datasets.ipynb
│   └── ...
└── README.md
```

## Run it

```bash
pip install torch torchvision matplotlib torchinfo jupyter scikit-learn pandas requests torchmetrics mlxtend scipy
jupyter notebook
```

## What I learned and my own additions

**Chapter 00: fundamentals**

*What I learned*

- Tensors and their dimensions, `squeeze` / `unsqueeze`, matrix multiplication and indexing.

*My own additions*

- Experimented with different tensors and matrices beyond the course examples.
- Practiced `squeeze`, `unsqueeze` and `permute`, and learned how to keep track of dimensions and make shapes match in operations such as matrix multiplication.

**Chapter 01: workflow**

*What I learned*

- Building a linear model with `nn.Linear` and solving a simple linear regression problem.
- The basic training steps (forward pass, loss, `zero_grad`, `backward`, `step`), and I read about backpropagation and gradient descent to understand what happens under the hood.

*My own additions*

- Added a learning rate scheduler (`CosineAnnealingLR`) to the training loop, with a higher starting learning rate (0.05). The model reached the course's final result in about half the epochs (the course uses 200).
- Learned how to implement a scheduler in PyTorch: create it right after the optimizer, then call `scheduler.step()` after `optimizer.step()` at each epoch.

```python
optimizer = torch.optim.SGD(params=model_0.parameters(), lr=0.05)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

# inside the training loop
optimizer.step()
scheduler.step()
```

**Chapter 02: classification**

*What I learned*

Binary classification (circles and moons datasets)

- Used `BCEWithLogitsLoss` on the raw logits. To get predictions, I pass the logits through `torch.sigmoid` to get probabilities, then `torch.round` to get labels.
- The model outputs logits with shape `[N, 1]` while the labels have shape `[N]`, so they don't fit the loss function. I `squeeze()` the logits before computing the loss.

Multiclass classification (blobs and spiral datasets)

- Used `CrossEntropyLoss` on the raw logits. For predictions, `torch.softmax(..., dim=1)` gives probabilities and `torch.argmax(..., dim=1)` gives the class labels.
- Labels for multiclass must be `LongTensor` values, not floats like in the binary case.

Non-linearity

- Models with only linear layers stayed around 50% accuracy on the circles data, even with more layers, more hidden units and 1000 epochs.
- Adding `nn.ReLU` between the layers made the difference. Learned that ReLU is what gives the network non-linearity, so it can fit curved patterns.

Workflow and tooling

- Learned to write device agnostic code: set `device` to `"cuda"` if available, otherwise `"cpu"`, then send the model and the data to it with `.to(device)`.
- Converted my NumPy data to tensors with `torch.from_numpy(x).type(torch.float)`.
- Visualised the decision boundaries on train and test data using the helper functions (`plot_decision_boundary`).
- Checked my own accuracy against `torchmetrics.Accuracy` on the multiclass model.

*My own additions*

- Coded the activation functions from scratch and plotted them on a tensor made with `torch.arange(-10, 10, 1)`: ReLU, RReLU, LeakyReLU, sigmoid, softmax and tanh. My softmax subtracts the max value first so it stays numerically stable.
- Exercises: a binary classifier on the moons dataset, and a 3-class classifier on a spiral dataset trained with Adam (about 98% test accuracy).

**Chapter 03: computer vision**

*What I learned*

- Convolutional blocks (`Conv2d` + `ReLU` + `MaxPool2d`) and why they are used to find patterns in images, and how `MaxPool2d` shrinks the feature maps while keeping the strongest activations.
- The classification layer on top of the conv blocks (`Flatten` + `Linear`), and how to compute the flattened size from the image shape.
- Working with images: loading FashionMNIST with `torchvision.datasets`, preprocessing and manipulating them with `torchvision.transforms`, and batching them with `DataLoader`.

*My own additions*

- Exercises: rebuilt the TinyVGG model on MNIST, compared CPU and GPU training time, visualised predictions and plotted a confusion matrix.
- **Experiments on Flowers102** (see below).

### Experiments: fighting overfitting on Flowers102

Flowers102 is known to overfit: 102 classes with only 10 training images each (1,020 images). I did some research on ways to improve CNNs that overfit, then tested them one at a time, starting from a plain TinyVGG and keeping the same optimizer (AdamW + cosine schedule) and early stopping for comparison. Accuracies are on the test set.

1. **Baseline TinyVGG:** 99% train accuracy but a validation loss that kept climbing, so it memorized the images. **5.2%** test.
2. **Data augmentation** (flip, rotation, color jitter): the cheapest way to get "more" data from so few images. Train accuracy dropped from 99% to about 57% and test accuracy doubled to **10.2%**.
3. **Dropout and `AdaptiveAvgPool2d`:** the flattened layer had 32,768 inputs per class to memorize. Pooling each channel to one number cuts that to 32 and makes memorizing much harder. Dropout alone gave **12.7%**, with pooling **16.8%**. The model then started to underfit.
4. **More capacity and BatchNorm:** since it now underfit, I gave it back capacity with 3 conv blocks (32, 64, 128 channels) and added `BatchNorm2d` for more stable training, plus a longer schedule and more patience. Big jump to **36.6%**.
5. **Input normalization and random crops:** centering the inputs per channel helps networks learn faster, and `RandomResizedCrop` is a stronger augmentation than a plain resize. **41.1%**, the best result with 1,020 images.
6. **Larger images (160px):** I hoped for finer details, but it did worse (**38.4%**), so I went back to 128px.
7. **A 4th conv block (256 channels):** a bit more capacity for the same data. **46.9%**.
8. **Train + validation together:** with no validation set left for early stopping, I trained for a fixed 150 epochs, and evaluated once on the test set. Doubling the data gave the final **64.1%**.

What I took away: more data (+17 points) and more capacity (+6) mattered most, while the extra regularization tricks and larger images gave little. Each change should be tested alone and judged by the validation/test gap, not just by train accuracy.

**Chapter 04: custom datasets**

*What I learned*

- Loading my own images instead of a ready-made dataset: using a small subset of Food101 (3 classes, 10% of the images), exploring it with `pathlib` and PIL, and making a prediction on a custom image of my own.
- Using `ImageFolder` to load images from class folders, and writing my own `Dataset` subclass to replicate it.
- Resizing and transforming images with `torchvision.transforms` so they all have the same shape.
- Using `TrivialAugmentWide` for data augmentation.
- Evaluating different models at the same time: training TinyVGG with and without augmentation and comparing their loss curves and results side by side.
