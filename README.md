# Restricted Boltzmann Machine (RBM) for Iris Classification

A pure Java implementation of a **Restricted Boltzmann Machine (RBM)** designed to classify flowers from the **Iris Dataset**.

This project implements a generative stochastic neural network that learns probability distributions over its set of inputs. It uses **Contrastive Divergence (CD)** for training and includes a unique data preprocessing step to convert continuous Iris attributes into binary vectors suitable for the RBM.

## 📌 Project Overview

This system performs unsupervised learning to model the relationship between the physical features of an Iris flower and its species.

### Key Features:
* **Pure Java:** No external machine learning libraries (Deeplearning4j, TensorFlow, etc.) were used. Everything is implemented from scratch.
* **Real-time Data Loading:** Fetches the Iris dataset directly from a raw GitHub URL.
* **Data Discretization:** Converts continuous float values (e.g., sepal length) into binary inputs using percentile-based binning.
* **Contrastive Divergence:** Implements the CD algorithm for weight updates.

## 🧠 Network Architecture

The RBM consists of a **Visible Layer** (Input) and a **Hidden Layer** (Feature detection), fully connected with no intra-layer connections.

### 1. Visible Layer (15 Neurons)
Since standard RBMs operate optimally with binary data, the 4 continuous features of the Iris dataset are discretized into categories:
* **Features (12 Neurons):** Each of the 4 features (Sepal/Petal Length/Width) is mapped to 3 binary neurons representing relative size:
    * *Small* (0-33 percentile)
    * *Medium* (33-67 percentile)
    * *Large* (67-100 percentile)
* **Classification (3 Neurons):** One-Hot Encoding for the species (Setosa, Versicolor, Virginica).

### 2. Hidden Layer (10 Neurons)
A layer of 10 neurons responsible for capturing dependencies and correlations between the flower features and their species.

## 🛠️ Prerequisites

* **Java Development Kit (JDK):** Version 8 or higher.
* **Internet Connection:** Required to download the dataset at runtime.

## 🚀 How to Run

1.  **Clone or Download** the repository.
2.  **Compile** the Java file:
    ```bash
    javac RBM.java
    ```
3.  **Run** the application:
    ```bash
    java RBM
    ```

## 📊 Expected Output

When you run the program, it follows this workflow:
1.  **Initialization:** Loads data and initializes weights randomly.
2.  **Pre-Training Test:** Picks a random sample and attempts to guess the species (usually incorrect/random at this stage).
3.  **Training:** Runs for 100 Epochs, printing the **Reconstruction Error** for each epoch (you should see this number decrease).
4.  **Post-Training Inference:** Re-evaluates the same sample using the trained weights to predict the correct species.

**Sample Console Output:**
```text
randomIndex = 49
Random Sample Data: [0.50, 0.33, 0.14, 0.02, 0.00]
RBM initialized.
...
Predicted Species (before training): virginica  <-- Likely Wrong
Random Sample True Species: setosa
...
Epoch 1/100, Reconstruction Error: 527.51
...
Epoch 100/100, Reconstruction Error: 62.39      <-- Error Decreased
RBM trained.
...
Predicted Species (after training): setosa      <-- Correct Prediction