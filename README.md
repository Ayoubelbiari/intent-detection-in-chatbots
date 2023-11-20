# Intent detection in a chatbot

**Author:** Ayoub EL BIARI

## Overview

This repository contains the implementation of the work of the author for a technical challenge. The objective of this challenge is to categorize user messages (verbatim) into one of nine distinct classes.


For more details about the challenge, please refer to [link](https://docs.google.com/document/d/1L-ozFLwIvtq-CMo22A-VtfKVIJXjfhgWWB7_czsmFgo/edit).

## Re-running our experiments

Our code is expected to run in **Python 3.9** with the dependencies installed :

```bash
pip install -r requirements.txt
```
In order to perform a prediction of a `.csv` file, using the best model, that you have its weights, you might use:

```bash
python main.py --evaluate PATH
```

You may want to run our experiments, which will use the augmented dataset in [`data`](./data) to perform a grid search using multiple language models and classifiers, then store the best models in [`weights`](./weights). You will find a log file in [`logs`](./logs) to understand the experiments, and the final prediction using the best model will be stored at the root, under [`test_pred.csv`](./test_pred.csv):
```bash
python main.py --grid_search True
```
The test set is composed of 20 sample drawn from the provided data set. For each class, we selected 2 samples to be in the test set, except for the `out_of_scope` where we have 6 samples. The augmented train set contains 10 samples per class, except for `out_of_scope` class, where we have 15.

The source code can be found in [`src`](./src). Here is its content :

* [`core`](./src/core) : Contains the train class that allows fine-tuning a LLM with a MLP head, the grid search method that retrieves the best model, and a custom dataset class that allows to tokenize and prepare the data for the training phase.
* [`models`](./src/models) : Contains the models we tested. Two of these models use a LLM backbone with a MLP or XGBoost classification head, the last one is based on tf-idf.
* [`utils`](./src/utils) : Contains some useful methods. Such as evaluation metrics, cross validation class.
