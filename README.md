# Hierarchically Metric Structured Knowledge Graph Embeddings (HMSKGE)

This repository contains the code implementation for the models presented in the HMSKGE paper.

### Directory Structure

- **`run.py`**: Serves as the main script to integrate and execute all modules.
- **`graphbase/graphbase.py`**: Handles reading and modifying graphs.
- **`link_prediction/link_prediction.py`**: Prepares datasets and performs model inference.
- **`models/`**: Contains implementations of all models for reproducing the experiments.
- **`kmeans.py`** and **`hierarchy.py`**: Used for the hierarchical clustering in the HMSKGE model.
- **`HMSKGE.py`**: Implements the HMSKGE model.
- **`baselines.py`**: Contains baseline models (Bernoulli, Poisson, LDM) referenced in the paper.

This organization ensures that you can easily navigate the codebase and reproduce the results discussed in the paper.
