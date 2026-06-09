# VisionVault Agent Glossary

## Agent

An Agent is a deterministic retrieval orchestrator that interprets user intent, selects built-in retrieval tools, returns the tool-call trace, and explains the selected image results. It is not an external large language model and does not depend on any remote API.

## Image Library

The Image Library is the user's uploaded collection of images that can be browsed, searched, clustered, and exported for experiment reporting.

## Evaluation Dataset

The Evaluation Dataset is a public image dataset with official annotations used for reproducible experiments. Evaluation ground truth comes from the dataset annotations rather than generated or manually invented labels.

## Model Weights

Model Weights are pretrained local files required by the complete model pipeline. The system loads them from project-local model directories and does not rely on remote model downloads during normal startup.

## Model Readiness Error

A Model Readiness Error is a clear runtime response that tells the user which local model weights are missing and where to place them. It allows non-model parts of the system to start while preventing retrieval or caption functions from silently using fake model output.

## Local Deployment

Local Deployment means running the full VisionVault Agent system on the user's machine, either through Docker Compose or separate frontend and backend development servers. It does not mean publishing the system to a remote hosting platform.

## Retrieval Result Explanation

A Retrieval Result Explanation is the user-facing reason why an image was selected, including similarity score, matched caption or tag signals, color signals, and the Agent tool path when applicable.

## Runtime Data

Runtime Data is the generated local state created while using the system, including uploaded images, thumbnails, feature vectors, vector indexes, SQLite rows, and exported experiment results.
