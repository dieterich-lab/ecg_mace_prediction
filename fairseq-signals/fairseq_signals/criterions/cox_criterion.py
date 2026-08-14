"""Cox proportional hazards criterion for survival analysis with ECG-FM.

Target format: N×2 array [time_to_event_days, event_indicator]
  - event_indicator = 1 if MACE occurred, 0 if censored
  - time_to_event_days = days from ECG to MACE (or to censoring)

Logits: single risk score per sample (higher = higher hazard).
Loss: negative Cox partial log-likelihood (Efron's method for ties).
Metrics: Harrell's c-index.
"""

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from fairseq_signals import metrics, meters
from fairseq_signals.criterions import BaseCriterion, register_criterion
from fairseq_signals.dataclass import Dataclass
from fairseq_signals.tasks import Task
from fairseq_signals.logging.meters import safe_round



@dataclass
class CoxCriterionConfig(Dataclass):
    report_cindex: bool = field(
        default=True,
        metadata={"help": "whether to report Harrell's c-index during validation"},
    )


@register_criterion("cox", dataclass=CoxCriterionConfig)
class CoxCriterion(BaseCriterion):
    def __init__(self, cfg: CoxCriterionConfig, task: Task):
        super().__init__(task)
        self.report_cindex = cfg.report_cindex

    # ------------------------------------------------------------------
    # Loss: negative Cox partial log-likelihood with Efron tie handling
    # ------------------------------------------------------------------
    def compute_loss(
        self, logits, target, sample=None, net_output=None, model=None, reduce=True
    ):
        """
        logits : (N, 1)   — raw risk scores θ from the model
        target : (N, 2)   — [time, event]  where event ∈ {0, 1}
        """
        times = target[:, 0]
        events = target[:, 1].bool()

        risk = logits.squeeze(-1)  # (N,)

        # Sort descending by time so logcumsumexp works as risk-set accumulator
        sort_idx = torch.argsort(times, descending=True)
        risk = risk[sort_idx]
        events = events[sort_idx]
        times = times[sort_idx]

        # Identify unique event times and their counts for Efron correction
        exp_risk = torch.exp(risk)
        log_cum_exp = torch.logcumsumexp(risk, dim=0)

        loss = torch.tensor(0.0, device=risk.device, dtype=risk.dtype)
        n_events_total = 0

        i = 0
        while i < len(times):
            if not events[i]:
                i += 1
                continue

            # Find all events at this time (ties)
            j = i
            while j < len(times) and times[j] == times[i]:
                j += 1
            tie_mask = events[i:j]
            n_ties = tie_mask.sum().item()

            if n_ties == 0:
                i = j
                continue

            # Denominator: sum of exp(risk) for all at risk at this time
            risk_set_exp = exp_risk[i:]  # everyone with time >= current
            denom_sum = risk_set_exp.sum()

            if n_ties == 1:
                # Standard Breslow: subtract log(Σ exp(risk))
                loss = loss - (risk[i] - torch.log(denom_sum))
            else:
                # Efron correction for ties
                tie_risk_sum = exp_risk[i:j][tie_mask].sum()
                for k in range(n_ties):
                    efron_denom = denom_sum - (k / n_ties) * tie_risk_sum
                    loss = loss - (risk[i + k] - torch.log(efron_denom))

            n_events_total += n_ties
            i = j

        loss = loss / max(n_events_total, 1)
        # If no events in batch, return a zero loss that preserves the grad graph
        if n_events_total == 0:
            loss = (risk * 0.0).sum()

        return loss, [loss.detach().item()]

    def get_sample_size(self, sample, target):
        if "sample_size" in sample:
            return sample["sample_size"]
        return target.shape[0]

    # ------------------------------------------------------------------
    # Logging: c-index, event rate
    # ------------------------------------------------------------------
    def get_logging_output(
        self, logging_output, logits, target, sample=None, net_output=None
    ):
        with torch.no_grad():
            risk = logits.squeeze(-1)
            times = target[:, 0]
            events = target[:, 1]

            n_total = target.shape[0]
            n_events = events.sum().item()

            logging_output["n_events"] = n_events
            logging_output["n_total"] = n_total
            logging_output["event_rate"] = n_events / max(n_total, 1)

            # Harrell's c-index (concordance index)
            if self.report_cindex and n_events > 1:
                c_index = _harrell_cindex(risk, times, events)
                logging_output["c_index"] = c_index
            else:
                logging_output["c_index"] = 0.5

        return logging_output

    @staticmethod
    def reduce_metrics(logging_outputs, prefix=None):
        key = "c_index"
        values = [l[key] for l in logging_outputs if key in l]
        if values:
            metrics.log_scalar(key, np.mean(values))

        for k in ["n_events", "n_total", "event_rate"]:
            vals = [l[k] for l in logging_outputs if k in l]
            if vals:
                metrics.log_scalar(k, sum(vals) if k != "event_rate" else np.mean(vals))

        # Loss
        ns = [lo["nsignals"] for lo in logging_outputs]
        if ns:
            ns = np.array(ns, dtype=np.float64)
            loss_sum = np.sum([
                lo["loss"] * n for lo, n in zip(logging_outputs, ns)
                if "loss" in lo
            ])
            metrics.log_scalar("loss", loss_sum / ns.sum() if ns.sum() > 0 else 0.0)
            metrics.log_scalar("nsignals", ns.sum())

    @staticmethod
    def logging_outputs_can_be_summed():
        return False


# ------------------------------------------------------------------
# Harrell's c-index (pure Python, no external deps)
# ------------------------------------------------------------------
def _harrell_cindex(risk: torch.Tensor, times: torch.Tensor, events: torch.Tensor) -> float:
    """Harrell's concordance index.

    For every comparable pair (i,j) where both have known ordering:
      - concordant if risk_i > risk_j AND time_i < time_j (higher risk → earlier event)
    """
    risk = risk.detach().cpu().numpy().astype(np.float64)
    times = times.detach().cpu().numpy().astype(np.float64)
    events = events.detach().cpu().numpy().astype(bool)

    n = len(times)
    concordant = 0
    comparable = 0

    for i in range(n):
        if not events[i]:
            continue
        for j in range(n):
            if i == j:
                continue
            if times[i] < times[j]:  # i had event before j's time → comparable
                comparable += 1
                if risk[i] > risk[j]:
                    concordant += 1
                elif abs(risk[i] - risk[j]) < 1e-12:
                    concordant += 0.5

    return concordant / max(comparable, 1)
