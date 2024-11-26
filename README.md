# Hierarchically Metric Structured Knowledge Graph Embeddings (HMSKGE)

This repository contains the code implementation for the models presented in the HMSKGE paper.

### Directory Structure

- **`graphbase/graphbase.py`**: Handles reading and modifying graphs.
- **`link_prediction/link_prediction.py`**: Prepares datasets and performs model inference.
- **`models/kmeans.py`** and **`models/hierarchy.py`**: Used for the hierarchical clustering in the HMSKGE model.
- **`models/HMSKGE.py`**: Implements the HMSKGE model.
- **`models/baselines.py`**: Contains baseline models (Bernoulli, Poisson, LDM) referenced in the paper.
- **`run.py`**: Serves as the main script to integrate and execute all modules.

This organization ensures that you can easily navigate the codebase and reproduce the results discussed in the paper.
