🧬 Translational Evidence in LUAD: From Biomarkers to Causal Inference
🔬 Overview

This repository presents an end-to-end translational statistics and real-world evidence (RWE) framework applied to lung adenocarcinoma (LUAD), integrating:

RNA-seq and DNA methylation
Biomarker discovery and validation
Survival modeling (Cox, splines, interactions)
Multi-omics integration
Machine learning for heterogeneity of treatment effect
Advanced causal inference:
IPW / MSM
Clone-Censor-Weight
Target trial emulation

🎯 Objective

To demonstrate how biomarker-driven insights can be translated into decision-relevant evidence, supporting:

Go/No-Go decisions
Patient enrichment strategies
Early clinical development hypotheses

📊 Key Results
🔥 Proliferation Program (RNA)
Strong prognostic signal
HR ~ 3.0 (highly significant)

🧬 Multi-omics Integration
Methylation inversely correlated with expression
Adds mechanistic support, limited incremental predictive value

🧠 Causal Inference
Naive models biased due to time-dependent confounding
MSM reveals stronger treatment effect under longitudinal dynamics

🤖 Causal ML
Heterogeneous treatment effect detected
Biomarker-driven stratification possible

🧪 Methods
Statistical modeling
Cox proportional hazards
Splines (non-linear effects)
Interaction models

Multi-omics
RNA + methylation integration
Gene-level correlation analysis

Causal inference
IPW
Marginal Structural Models (MSM)
Clone-Censor-Weight (CCW)
Target trial emulation

Machine learning
Logistic regression
Random forest / Gradient boosting
T-learner / X-learner (CATE estimation)

🧠 Synthetic Longitudinal LUAD Framework

A synthetic longitudinal dataset was constructed to emulate:

Time-varying tumor burden
Treatment decisions driven by disease severity
Feedback loops between treatment and tumor state

This enables demonstration of:
Time-varying confounding affected by prior treatment

and the need for:
Marginal Structural Models (MSM)

🎯 Policy Learning
Data-driven treatment allocation strategies
Comparison vs treat-all / treat-none baselines

🔄 Reinforcement Learning (Conceptual Sandbox)
Sequential treatment decision modeling
State-action-reward framework
Demonstration of sensitivity to reward design

📊 Bayesian Adaptive Trials
Posterior probability-based decision making
Interim analyses
Stop for efficacy / futility rules

🧬 Adaptive Trial Design
Biomarker-driven enrichment strategies
Response-adaptive randomization
Bayesian Go/No-Go framework

📁 Project Structure
src/
  biomarker/
  modeling/
  multiomics/
  ml/
  decision/
  rwe/                # causal inference pipelines

data/
  raw/
  processed/

notebooks/
environment/

🚀 Key Scripts
run_proliferation_survival.py
run_multiomics_cox.py
run_multiomics_ml_pipeline.py
luad_synthetic_longitudinal_msm.py
causal_ml_sandbox.py

🧭 Translational Insight

This project illustrates a full pipeline:
Biological signal → Causal inference → Treatment policy → Adaptive trial → Strategic decision

⚠️ Disclaimer
TCGA data is observational and not treatment-annotated
Longitudinal causal framework is synthetic
Results are for methodological demonstration only

⚠️ Important Note

Some components (longitudinal modeling, RL, adaptive trials) are based on synthetic simulations designed to demonstrate methodology and reasoning, not clinical conclusions.

📌 Author Perspective

This work reflects a Translational Statistics mindset:

Design-first thinking
Causal reasoning over predictive shortcuts
Integration of biological plausibility and statistical rigor