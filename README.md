# PyTorch for Deep Learning: learning notes

My notebooks and notes while following the course [PyTorch for Deep Learning & Machine Learning - Full Course](https://www.youtube.com/watch?v=V_xro1bcAuA) by Daniel Bourke, published on the freeCodeCamp.org YouTube channel.

This is a personal learning repository. I code along with the course, add my own notes, and run small experiments. All credit for the course goes to Daniel Bourke.

- Course materials: [learnpytorch.io](https://www.learnpytorch.io)
- Author's original code: [mrdbourke/pytorch-deep-learning](https://github.com/mrdbourke/pytorch-deep-learning)

## Progress

- [x] Chapter 0: PyTorch fundamentals (tensors, operations, GPU)
- [x] Chapter 1: PyTorch workflow (datasets, model, training loop, saving)
- [ ] Chapter 2: Neural network classification
- [ ] Chapter 3: Computer vision (CNNs, TorchVision)
- [ ] Chapter 4: Custom datasets (data augmentation, overfitting)

## Structure

```
pytorch-learning/
├── notebooks/
│   ├── 00_pytorch_fundamentals.ipynb
│   ├── 01_pytorch_workflow.ipynb
│   └── ...
└── README.md
```

## Run it

```bash
pip install torch torchvision matplotlib torchinfo jupyter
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


