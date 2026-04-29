# Leveraging Low-cost Pathological Spatial Knowledge for Unbiased Interpretability: Diagnosis-Guided Hypergraph Learning for Tumor Prognosis
This repo is the PyTorch implementation for the DGP described in the paper "Leveraging Low-cost Pathological Spatial Knowledge for Unbiased Interpretability:
Diagnosis-Guided Hypergraph Learning for Tumor Prognosis".

## Folder structures

```
Diagnostic_model_weight

#This folder contains the weights of our trained diagnostic models (CLAM) for the binary claasification task (normal vs. tumor)
on three cancer types (i.e., BRCA, HCC, CRC) of datasets, which are used to obtain the low-cost pathological spatial knowledge for
subsequent prognosis task and model's interpretability validation.
  
DGP-master
  │  environment.yaml
  │  main.py  # training and evaluating DGP
  ├─HGAT #  the model's architecture
  |      H_GNN.py
  |      hypergraph_util.py
  |      layers.py
  |            
  ├─models  #  the compared model's architecture
  |      __init__.py
  │      cl.py
  │      rlmil.py
  │      
  ├─runs  # the training scripts 
  │      scratch.sh
  │      
  ├─utils
  │      __init__.py
  │      datasets.py  # WSI class and function for WSIs
  │      general.py   # help function
  │      losses.py    # loss function
```
## OS Requirements

The code was designed on Ubuntu 22.04 LTS
