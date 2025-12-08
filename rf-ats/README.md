RF-ATS: Rectified Flow with Adaptive Timestep Sampling (ATS)

Files:
 - rf/feature_queue_fast.py   : fast queue + F-statistics
 - rf/policy.py               : Policy network (outputs Beta(a,b))
 - rf/rf_model.py             : RFWrapper with ATS integration
 - rf/schedules.py            : non-adaptive sampling helper
 - train.py                   : training script with Mode 1 and Mode 3
 - config.yaml                : configuration file

Modes:
 - nonadaptive: sample t from uniform/logit-normal/sinusoidal/quadratic.
 - ats        : Algorithm 1 + Algorithm 2 (paper). PolicyNN samples a,b for one x0 per step; Algorithm 2 approximates Δ^t_k via feature selection from queue.

Notes:
 - The queue stores only delta vectors for feature selection.
 - The policy update uses REINFORCE with reward = hat_Delta (approximate Δ).
 - Beta sampling is performed with a CPU sample and device-side log_prob to remain MPS-safe.