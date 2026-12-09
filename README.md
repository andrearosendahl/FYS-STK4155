# FYS-STK4155 Project 3 
#### Title: Estimating surface temperature changes in the Arctic with machine learning algorithms
#### Author: Andrea Rosendahl

## Overview
This repository contains the coursework project 3 for the FYS-STK4155 Data Analysis and Machine Learning course. The project uses three machine learning algorithms (two feed-forward neural networks and one Random Forest) on radiation flux data to predict the Arctic surface temperature through a surface energy budget decomposition. This is also compared with a linear approximation that is commonly used for this type of problem. Data from the Earth System Model NorESM2-MM is used for the analysis. 


## How to run

The conda environment uses python 3.12 and other packages that are used for the code. To run the code, first create and activate the environment:
```
conda env create -f environment_NN.yml
conda activate SEB_NN
```

Open the ```00_main.ipynb``` notebook (in code folder) and run its cells as described. 


## Content

```data/```: folder including the datasets used for analysis. <br />
```code/```: folder including all python scripts and the main notebook that are used for running.

#### Notebook and report
``` 00_main.ipynb``` - the main notebook, loads the data, runs the different machine learning models and compares the output with each other and with the linear approximation  <br />
``` FYS-STK_project3_report.pdf``` - the project report

#### Python functions
```activations.py``` - activation functions and derivatives (from project 2, added Tanh activation function for project 3) <br />
```costs.py``` - regression losses, derivatives, and evaluation metrics (from project 2). <br />
```feedforward.py``` - network initialisation, forward passes, backpropagation, prediction, and network setup for single inputs and batches (from project 2).  <br />
```ols_regression.py``` - closed-form OLS helpers (from project 2). <br />
```optimisers.py``` - parameter updates for Adam (from project 2). <br />
```plotting.py``` - plotting helpers for analysis figures, including annotated cross-validation heatmaps (from project 2). <br />
```task_d.py``` - penalised training with L1 and L2 network regularisation (from project 2). <br />
```training.py``` - regression-network training loop and cross-validation (CV) (from project 2, added cv_mse function for CV with penalised training specific for project 3). <br />
```functions_heatbudget.py``` - calculating the feedback contributions in the surface energy budget decomposition. <br />
```pytorch_NN.py``` - training using the pytorch module. <br />
```read_data.py``` - reading the datasets, getting the right time periods and preparing for input through train/test splitting and standardisation. <br />
```reading_noresm``` - reading the NorESM2 data in its original CMIP6 format. <br />

Note: Some of the functions are created in [project 2](https://github.com/lukasMK01/FYS-STK4155/tree/main) (with collaborators) and reused here. In the python modules where new functions are added, this is noted in the relevant file. Functions from project 2 that are not used, are kept in the files for continuity and simpler comparison with the previous project. 
