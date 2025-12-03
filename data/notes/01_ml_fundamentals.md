# Machine Learning Fundamentals

## What is Machine Learning?

Machine learning is a subset of artificial intelligence that enables computers to learn from data without being explicitly programmed. Instead of writing rules manually, we provide examples (data) and let algorithms discover patterns.

There are three main types of machine learning:

1. **Supervised Learning**: The algorithm learns from labeled data. Given input-output pairs, it learns to predict outputs for new inputs. Examples include classification and regression tasks.

2. **Unsupervised Learning**: The algorithm finds patterns in unlabeled data. It discovers hidden structure without guidance. Examples include clustering and dimensionality reduction.

3. **Reinforcement Learning**: The algorithm learns through trial and error, receiving rewards or penalties for actions. Used in game playing, robotics, and autonomous systems.

## Key Concepts

### Training and Testing

Data is typically split into:
- Training set (60-80%): Used to train the model
- Validation set (10-20%): Used to tune hyperparameters
- Test set (10-20%): Used for final evaluation

### Overfitting and Underfitting

**Overfitting** occurs when a model memorizes training data instead of learning general patterns. Signs include high training accuracy but low test accuracy. Solutions include regularization, more data, and simpler models.

**Underfitting** occurs when a model is too simple to capture underlying patterns. Signs include low accuracy on both training and test data. Solutions include more features, more complex models, and longer training.

### Loss Functions

A loss function measures how wrong predictions are. Common losses include:
- Mean Squared Error (MSE) for regression
- Cross-entropy for classification
- Hinge loss for SVMs

### Gradient Descent

Gradient descent is an optimization algorithm that minimizes the loss function by iteratively adjusting model parameters in the direction of steepest descent.

The update rule is: θ = θ - α * ∇L(θ)

Where:
- θ is the parameter vector
- α is the learning rate
- ∇L(θ) is the gradient of the loss

Variants include:
- Batch gradient descent: Uses all data per update
- Stochastic gradient descent (SGD): Uses one sample per update
- Mini-batch gradient descent: Uses small batches per update
