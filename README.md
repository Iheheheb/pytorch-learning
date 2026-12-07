# PyTorch for Deep Learning: learning notes

My notebooks and notes while following the course [PyTorch for Deep Learning & Machine Learning - Full Course](https://www.youtube.com/watch?v=V_xro1bcAuA) by Daniel Bourke, published on the freeCodeCamp.org YouTube channel.

This is a personal learning repository. I code along with the course, add my own notes, and run small experiments. All credit for the course goes to Daniel Bourke.

- Course materials: [learnpytorch.io](https://www.learnpytorch.io)
- Author's original code: [mrdbourke/pytorch-deep-learning](https://github.com/mrdbourke/pytorch-deep-learning)

## Progress

- [x] Chapter 0: PyTorch fundamentals (tensors, operations, GPU)
- [x] Chapter 1: PyTorch workflow (datasets, model, training loop, saving)
- [x] Chapter 2: Neural network classification (binary and multiclass, non-linearity)
- [ ] Chapter 3: Computer vision (CNNs, TorchVision)
- [ ] Chapter 4: Custom datasets (data augmentation, overfitting)

## Structure

```
pytorch-learning/
├── notebooks/
│   ├── 00_pytorch_fundamentals.ipynb
│   ├── 01_pytorch_workflow.ipynb
│   ├── 02_Pytorch_Neural_Network_Classification.ipynb
│   └── ...
└── README.md
```

## Run it

```bash
pip install torch torchvision matplotlib torchinfo jupyter scikit-learn pandas requests torchmetrics
jupyter notebook
```

## My own additions

**Chapter 00: fundamentals**

- Experimented with different tensors and matrices beyond the course examples.
- Practiced `squeeze`, `unsqueeze` and `permute`, and learned how to keep track of dimensions and make shapes match in operations such as matrix multiplication.

**Chapter 01: workflow**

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

*Binary classification (circles and moons datasets)*

- Used `BCEWithLogitsLoss` on the raw logits. To get predictions, I pass the logits through `torch.sigmoid` to get probabilities, then `torch.round` to get labels.
- The model outputs logits with shape `[N, 1]` while the labels have shape `[N]`, so they don't fit the loss function. I `squeeze()` the logits before computing the loss.

*Multiclass classification (blobs and spiral datasets)*

- Used `CrossEntropyLoss` on the raw logits. For predictions, `torch.softmax(..., dim=1)` gives probabilities and `torch.argmax(..., dim=1)` gives the class labels.
- Labels for multiclass must be `LongTensor` values, not floats like in the binary case.

*Non-linearity*

- Models with only linear layers stayed around 50% accuracy on the circles data, even with more layers, more hidden units and 1000 epochs.
- Adding `nn.ReLU` between the layers made the difference. Learned that ReLU is what gives the network non-linearity, so it can fit curved patterns.

*Workflow and tooling*

- Learned to write device agnostic code: set `device` to `"cuda"` if available, otherwise `"cpu"`, then send the model and the data to it with `.to(device)`.
- Converted my NumPy data to tensors with `torch.from_numpy(x).type(torch.float)`.
- Visualised the decision boundaries on train and test data using the helper functions  (`plot_decision_boundary`).
- Checked my own accuracy against `torchmetrics.Accuracy` on the multiclass model.

*Extra code beyond the course*

- Coded the activation functions from scratch and plotted them on a tensor made with `torch.arange(-10, 10, 1)`: ReLU, RReLU, LeakyReLU, sigmoid, softmax and tanh. My softmax subtracts the max value first so it stays numerically stable.
- Exercises: a binary classifier on the moons dataset, and a 3-class classifier on a spiral dataset trained with Adam (about 98% test accuracy).
