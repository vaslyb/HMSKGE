# Hierarchically Metric Structured Knowledge Graph Embeddings (HMSKGE)

This repository provides the implementation of the **HMSKGE model** and baseline knowledge graph embedding (KGE) models. The framework supports training, evaluation, cross-validation, and link prediction tasks.

---

## Directory Structure

### **Graph Handling**
- **`graphbase/graphbase.py`**: Utilities for reading, modifying, and processing graphs.

### **Link Prediction**
- **`link_prediction/link_prediction.py`**: Prepares datasets for training/testing and performs model inference, including negative sampling and ROC-AUC evaluation.

### **Hierarchical Modeling**
- **`models/kmeans.py`**: K-means clustering for hierarchy construction in HMSKGE.  
- **`models/hierarchy.py`**: Utilities for constructing hierarchical structures over entities/relations.

### **Models**
- **`models/HMSKGE.py`**: Implementation of the HMSKGE model.  
- **`models/baselines.py`**: Baseline models for comparison:
  - Bernoulli
  - Poisson
  - LDM  
- **`models/rescal.py`**: Traditional **RESCAL** model with Alternating Least Squares (ALS) optimization.

### **Execution**
- **`run.py`**: Main entry point to train, evaluate, or cross-validate HMSKGE or baseline models. Supports argument parsing, GPU configuration, and hyperparameter tuning.

---

## Dataset Structure

The repository has the datasets used for training the HMSKGE model. Each dataset folder should include a `train.edgelist` and `test.edgelist`. Supported datasets:

- **`data/kinships/`**: Kinship dataset  
- **`data/yago/`**: YAGO dataset  
- **`data/freebase/`**: Ferebase dataset  
- **`data/wordnet/`**: WordNet dataset  

Folder structure:
```
data/<dataset_name>/
├── train.edgelist
└── test.edgelist
```
---

## Example Usage

### Training HMSKGE
```bash
python run.py --procedure train \
  --dataset ../data/kinships/ \
  --save_path ../results/kinships/ \
  --dim 16 \
  --epoch_num 500
```

### Evaluating a trained model
```bash
# Prepare the test set (negative sampling)
python run.py --procedure evaluate --action prepare \
  --dataset ../data/kinships/ \
  --save_path ../results/kinships/

# Predict using trained embeddings
python run.py --procedure evaluate --action predict \
  --dataset ../data/kinships/ \
  --save_path ../results/kinships/
```

### Train and test a model
```bash
python run.py --procedure train_test \
  --dataset ../data/kinships/ \
  --num_folds 5 \
  --epoch_num 500
```
