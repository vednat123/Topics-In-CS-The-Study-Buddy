# Neural Networks

## Introduction

Neural networks are computational models inspired by biological neurons. They consist of interconnected nodes (neurons) organized in layers that process information.

## Architecture

A typical neural network has:

1. **Input Layer**: Receives the raw features
2. **Hidden Layers**: Transform inputs through learned weights
3. **Output Layer**: Produces predictions

Each neuron computes: output = activation(weights · inputs + bias)

## Activation Functions

Activation functions introduce non-linearity, allowing networks to learn complex patterns.

**ReLU (Rectified Linear Unit)**: f(x) = max(0, x)
- Most popular for hidden layers
- Fast to compute
- Can suffer from "dying ReLU" problem

**Sigmoid**: f(x) = 1 / (1 + e^(-x))
- Outputs between 0 and 1
- Good for binary classification output
- Suffers from vanishing gradients

**Tanh**: f(x) = (e^x - e^(-x)) / (e^x + e^(-x))
- Outputs between -1 and 1
- Zero-centered
- Also has vanishing gradient issues

**Softmax**: Converts logits to probabilities
- Used for multi-class classification
- All outputs sum to 1

## Backpropagation

Backpropagation is the algorithm used to train neural networks. It computes gradients of the loss with respect to each weight by applying the chain rule backward through the network.

Steps:
1. Forward pass: Compute predictions
2. Calculate loss
3. Backward pass: Compute gradients layer by layer
4. Update weights using gradient descent

## Regularization

Regularization prevents overfitting by constraining the model.

**L1 Regularization (Lasso)**: Adds |w| to loss
- Encourages sparse weights
- Good for feature selection

**L2 Regularization (Ridge)**: Adds w² to loss
- Encourages small weights
- Most common choice

**Dropout**: Randomly zeros neurons during training
- Prevents co-adaptation
- Acts like ensemble of networks

**Batch Normalization**: Normalizes layer inputs
- Speeds up training
- Adds slight regularization

## Common Architectures

**Multilayer Perceptron (MLP)**: Fully connected layers, good for tabular data

**Convolutional Neural Network (CNN)**: Uses convolution operations, good for images

**Recurrent Neural Network (RNN)**: Has memory of previous inputs, good for sequences

**Transformer**: Uses attention mechanisms, state-of-the-art for language
