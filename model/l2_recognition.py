"""Layer 2: Attentional agent with recognition/decoder, thoughtseeds, and forward dynamics.

Perception-action loop:
- Perception: encode L1 networks -> thoughtseeds
- Dynamics: fixed-step VI updates z under F(z)
- Action: policy posterior via expected free energy
- Forward model: predicts next networks for forward surprisal
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, Optional

from utils.config import (
    STATES, NETWORKS, THOUGHTSEEDS, CLIP_MIN, CLIP_MAX, EPS,
    THOUGHTSEED_STATE_PRIORS,
    get_exit_transition_probs, get_policy_candidate_order,
    VI_STEPS, VI_LR, GRAD_CLIP,
    STATE_BELIEF_VAR,
    DEFAULT_DT, PRECISION_TAU,
    NOISE_LEVEL,
)
from .markov_blankets import MarkovBlanketL1L2, MarkovBlanketL2L3
from .phenotype import PhenotypeConfig, EXPERT_PHENOTYPE, NOVICE_PHENOTYPE
from utils.math_utils import (
    recon_error,
    prior_error,
    clamp_activation,
    clip_probability,
    to_float,
    networks_to_tensor,
    belief_entropy,
    normalize_belief,
    ou_step_scalar,
    normalize_scores,
    softmax,
    policy_entropy,
)

class ThoughtseedModel(nn.Module):
    """Recognition/decoder for network-thoughtseed mapping + forward dynamics."""
    
    def __init__(self, input_dim=4, latent_dim=5, hidden_dim=32):
        super().__init__()
        
        # Encoder: Networks -> Thoughtseed logits
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim)
        )
        self.encoder_norm = nn.LayerNorm(latent_dim)
        
        # Decoder: Thoughtseeds -> Networks
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
            nn.Sigmoid()
        )
        
        # Forward model: (networks, thoughtseeds) -> next networks
        self.forward_net = nn.Sequential(
            nn.Linear(input_dim + latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
            nn.Sigmoid()
        )
    
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode networks to thoughtseed activations q_phi(z|x)."""
        logits = self.encoder(x)
        logits = self.encoder_norm(logits)
        return torch.sigmoid(logits)  # Independent strengths (no softmax)
    
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode thoughtseeds to networks p_theta(x|z)."""
        return self.decoder(z)
    
    def predict_next(self, x_t: torch.Tensor, z_t: torch.Tensor) -> torch.Tensor:
        """Forward dynamics: predict next networks given (x_t, z_t)."""
        if x_t.dim() == 1:
            x_t = x_t.unsqueeze(0)
            z_t = z_t.unsqueeze(0)
            combined = torch.cat([x_t, z_t], dim=-1)
            return self.forward_net(combined).squeeze(0)
        else:
            combined = torch.cat([x_t, z_t], dim=-1)
            return self.forward_net(combined)


class Layer2Agent(nn.Module):
    """Attentional agent: thoughtseeds + recognition/decoder + EFE policy selection."""
    
    def __init__(
        self,
        phenotype: PhenotypeConfig = None,
        blanket_l1l2: Optional[MarkovBlanketL1L2] = None,
        blanket_l2l3: Optional[MarkovBlanketL2L3] = None,
        experience_level: Optional[str] = None,
    ):
        super().__init__()

        if phenotype is None and experience_level is not None:
            phenotype = (
                EXPERT_PHENOTYPE if experience_level == "expert" else NOVICE_PHENOTYPE
            )
        self.phenotype = phenotype if phenotype is not None else EXPERT_PHENOTYPE
        self.level = self.phenotype.level   # used for config table lookups
        
        # Markov blankets
        self.blanket_l1l2 = blanket_l1l2 or MarkovBlanketL1L2()
        self.blanket_l2l3 = blanket_l2l3 or MarkovBlanketL2L3()
        
        # Recognition/decoder
        self.thoughtseed_model = ThoughtseedModel(
            input_dim=len(NETWORKS),
            latent_dim=len(THOUGHTSEEDS),
            hidden_dim=32
        )
        
        # Thoughtseed priors mu_z(s) (state-dependent, frozen)
        self.mu_params = nn.ParameterDict()
        for state in STATES:
            priors = THOUGHTSEED_STATE_PRIORS[state].copy()
            mu_vec = [priors[ts] for ts in THOUGHTSEEDS]
            self.mu_params[state] = nn.Parameter(torch.tensor(mu_vec, dtype=torch.float32), requires_grad=False)
        self.register_buffer(
            "mu_stack",
            torch.stack([self.mu_params[s].detach() for s in STATES]),
        )

    @property
    def vae(self) -> "ThoughtseedModel":
        """Alias for :attr:`thoughtseed_model` (same module; backward compatibility)."""
        return self.thoughtseed_model

    def _precision_sensory(self, precision_sensory: Optional[float] = None) -> float:
        """Return single precision scalar (clipped) used for VI init blend and VFE reconstruction weight."""
        if precision_sensory is None:
            precision_sensory = to_float(self.blanket_l2l3.active_states.get('precision_sensory', 1.0))
        return float(np.clip(precision_sensory, CLIP_MIN, CLIP_MAX))

    def _encode_networks_to_z(self, x: torch.Tensor) -> torch.Tensor:
        """Encode network activations into clamped thoughtseed activations."""
        z = self.thoughtseed_model.encode(x.unsqueeze(0) if x.dim() == 1 else x)
        if z.dim() > 1:
            z = z.squeeze(0)
        return clamp_activation(z, CLIP_MIN, CLIP_MAX)

    def _ou_step_z(
        self,
        current_state: str,
        z_prev: torch.Tensor,
    ) -> torch.Tensor:
        """OU-like latent dynamics for thoughtseeds (slow latent causes)."""
        dt = float(DEFAULT_DT)
        tau = max(float(PRECISION_TAU), dt)
        mu = self.mu_params[current_state].detach()
        return ou_step_scalar(
            value=z_prev,
            target=mu,
            dt=dt,
            tau=tau,
            noise_level=float(NOISE_LEVEL),
            clip_min=CLIP_MIN,
            clip_max=CLIP_MAX,
        )

    def _init_vi_state(
        self,
        z_recognition: torch.Tensor,
        z_prior: torch.Tensor,
        precision: float,
    ) -> torch.Tensor:
        """Precision-weighted initialization for VI refinement."""
        z_init = precision * z_recognition + (1.0 - precision) * z_prior
        return clamp_activation(z_init, CLIP_MIN, CLIP_MAX)
    
    def decode_with_state(self, z: torch.Tensor) -> torch.Tensor:
        """Top-down: decode thoughtseeds -> networks."""
        if z.dim() == 1:
            z_in = z.unsqueeze(0)
            decoded = self.thoughtseed_model.decode(z_in).squeeze(0)
        else:
            decoded = self.thoughtseed_model.decode(z)
        
        return torch.clamp(decoded, 0.0, 1.0)

    def compute_vfe(
        self,
        state: str,
        z: torch.Tensor,
        observed_x: torch.Tensor,
        precision_sensory: Optional[float] = None,
        prior_target: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute VFE: precision-weighted reconstruction + state prior."""
        recon_x = self.decode_with_state(z)
        observed_x = observed_x.detach()

        precision = self._precision_sensory(precision_sensory)
        recon_loss = precision * recon_error(recon_x, observed_x)
        if prior_target is None:
            prior_target = self.mu_params[state].detach()
        prior_match = prior_error(z, prior_target)

        return recon_loss + prior_match
    
    def update_posterior_z(
        self,
        current_state: str,
        z_recognition: torch.Tensor,
        z_prior: torch.Tensor,
        observed_x: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Posterior update q(z): fixed-step VI over thoughtseeds.

        The OU-evolved z_prior is used only for dynamical initialisation; the
        VI objective itself uses the state-conditioned prior mu_z(s_t).
        """
        if observed_x is None:
            observed_x = networks_to_tensor(self.blanket_l1l2.sensory_states, NETWORKS)

        sensory_target = clamp_activation(z_recognition.detach(), CLIP_MIN, CLIP_MAX)
        
        # Sensory precision (used as observation weight + blending factor)
        precision = self._precision_sensory()

        # Initialization: blend dynamical prior and sensory target, bias toward sensory when precision is high.
        z_init = self._init_vi_state(sensory_target, z_prior, precision)
        z_var = z_init.requires_grad_(True)

        # State-conditioned prior for VI objective
        state_prior = clamp_activation(self.mu_params[current_state].detach(), CLIP_MIN, CLIP_MAX)

        # Variational optimization loop (precision-modulated VI)
        vi_steps = max(0, int(VI_STEPS))
        vi_lr = float(VI_LR)
        with torch.enable_grad():
            for _ in range(vi_steps):
                loss = self.compute_vfe(
                    state=current_state,
                    z=z_var,
                    observed_x=observed_x,
                    precision_sensory=precision,
                    prior_target=state_prior,
                )
                grad = torch.autograd.grad(loss, z_var, create_graph=False)[0]
                grad = torch.clamp(grad, -GRAD_CLIP, GRAD_CLIP)
                
                z_var = clamp_activation(z_var - vi_lr * grad, CLIP_MIN, CLIP_MAX)
                z_var = z_var.detach().requires_grad_(True)
        
        return z_var.detach()

    def infer_z_from_x(self) -> torch.Tensor:
        """Encode current L1→L2 sensory networks to thoughtseeds (recognition only)."""
        x = networks_to_tensor(self.blanket_l1l2.sensory_states, NETWORKS)
        return self._encode_networks_to_z(x)

    def infer_pi(self, z: torch.Tensor, state: str) -> Dict:
        """Compatibility wrapper: policy evaluation + action from a simple posterior over candidates."""
        state_belief = self.infer_state_belief(z)
        ev = self.evaluate_policies(state, state_belief=state_belief)
        g = np.array(ev["g_vals"], dtype=float)
        logits = -g
        q_pi = softmax(logits)
        act = self.action_from_policy(q_pi.tolist(), ev["candidates"], ev["mu_candidates"])
        prec = self._precision_sensory()
        act["precision_gain"] = float(prec)
        act["policy_confidence"] = float(
            np.clip(1.0 - policy_entropy(q_pi) / max(np.log(max(len(q_pi), 2)), EPS), 0.0, 1.0)
        )
        return act

    def infer_z_step(
        self,
        current_state: str,
        activations: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Infer recognition and VI-refined thoughtseeds for the current step."""
        z_prior = self._ou_step_z(
            current_state,
            activations,
        )

        # Bottom-up inference: encode networks (x) -> latent z (thoughtseeds)
        network_acts = self.blanket_l1l2.sensory_states
        x = networks_to_tensor(network_acts, NETWORKS)
        z_recognition = self._encode_networks_to_z(x)

        z_posterior = self.update_posterior_z(
            current_state=current_state,
            z_recognition=z_recognition,
            z_prior=z_prior,
            observed_x=x,
        )
        return z_posterior, z_recognition, z_prior

    def infer_state_belief(self, z: torch.Tensor) -> Dict[str, float]:
        """Infer state belief q(s|z) from thoughtseed activations."""
        with torch.no_grad():
            mu_all = self.mu_stack
            if mu_all.device != z.device or mu_all.dtype != z.dtype:
                mu_all = mu_all.to(device=z.device, dtype=z.dtype)
            dist_vec = torch.mean((mu_all - z) ** 2, dim=-1)
            var = max(float(STATE_BELIEF_VAR), EPS)
            probs = torch.softmax(-0.5 * dist_vec / var, dim=0).tolist()
            weights = normalize_belief(probs, eps=EPS)
            return {state: float(weights[i]) for i, state in enumerate(STATES)}
    
    # ------------------------------------------------------------------
    # Policy inference sub-steps
    # ------------------------------------------------------------------

    def _compute_dwell_prior(self, current_state: str, candidates: list,
                             hazard: float, exit_probs: dict) -> list:
        """Dwell-aware prior E(pi) over candidate policies (heuristic; no paper equation).

        Stay-prior = 1-h; exit-prior distributed over transition probabilities.
        h = dwell_progress^2 (quadratic hazard). Returns list of prior floats.
        """
        avg_exit = (sum(exit_probs.values()) / len(exit_probs)) if exit_probs else (
            1.0 / max(len(candidates), 1))
        priors = []
        for s in candidates:
            if s == current_state:
                priors.append(max(EPS, 1.0 - hazard))
            else:
                priors.append(max(EPS, hazard * exit_probs.get(s, avg_exit)))
        return priors

    def _evaluate_efe(
        self,
        x_current: torch.Tensor,
        candidates: list,
        state_belief_current: Dict[str, float],
    ):
        """EFE G(pi) with pragmatic + epistemic components.

        Pragmatic: MSE between predicted and preferred networks.
        Epistemic: predicted reduction in state-belief entropy.
        Returns (g_vals: list[float], mu_candidates: list[Tensor], stats: dict).
        """
        g_vals, i_epi_vals = [], []
        h_current = belief_entropy(state_belief_current, keys=STATES)
        with torch.no_grad():
            mu_candidates = [self.mu_params[s] for s in candidates]
            mu_c_stack = torch.stack(mu_candidates)
            x_pred = self.thoughtseed_model.predict_next(x_current.expand(len(candidates), -1), mu_c_stack)
            x_pref = self.decode_with_state(mu_c_stack)

            g_prag_vals = torch.mean((x_pred - x_pref) ** 2, dim=-1).tolist()
            z_pred = clamp_activation(self.thoughtseed_model.encode(x_pred), CLIP_MIN, CLIP_MAX)

            mu_all = self.mu_stack
            if mu_all.device != z_pred.device or mu_all.dtype != z_pred.dtype:
                mu_all = mu_all.to(device=z_pred.device, dtype=z_pred.dtype)
            diff = mu_all.unsqueeze(0) - z_pred.unsqueeze(1)
            dist_vec = torch.mean(diff ** 2, dim=-1)
            var = max(float(STATE_BELIEF_VAR), EPS)
            probs = torch.softmax(-0.5 * dist_vec / var, dim=1)
            probs_np = np.clip(probs.detach().cpu().numpy(), EPS, 1.0)
            h_pred_vals = -np.sum(probs_np * np.log(probs_np), axis=1)
            i_epi_vals = (h_current - h_pred_vals).tolist()

        # Normalize per policy set (z-score) to make terms comparable
        g_prag_norm = normalize_scores(np.array(g_prag_vals, dtype=float), EPS)
        i_epi_norm = normalize_scores(np.array(i_epi_vals, dtype=float), EPS)
        for g_p, i_e in zip(g_prag_norm, i_epi_norm):
            g_vals.append(float(g_p) - float(i_e))

        return g_vals, mu_candidates, {
            'g_prag_mean': float(np.mean(g_prag_vals)) if g_prag_vals else 0.0,
            'i_epi_mean': float(np.mean(i_epi_vals)) if i_epi_vals else 0.0,
        }

    def _select_attractor(self, q_pi, mu_candidates: list):
        """Posterior-weighted latent prediction.

        mu = sum_pi q(pi) mu_z(s_pi)
        Returns (selected_mu, mu_x).
        """
        weights = torch.tensor(q_pi, dtype=mu_candidates[0].dtype)
        mu = torch.sum(weights.unsqueeze(-1) * torch.stack(mu_candidates, 0), dim=0)
        return mu, self.decode_with_state(mu)

    # ------------------------------------------------------------------

    def evaluate_policies(
        self,
        current_state: str,
        state_belief: Optional[Dict[str, float]] = None,
        x_current: Optional[torch.Tensor] = None,
    ) -> Dict:
        """Evaluate policy evidence G(pi) and return candidates + priors."""
        if x_current is None:
            x_current = networks_to_tensor(self.blanket_l1l2.sensory_states, NETWORKS)
        candidates = get_policy_candidate_order(current_state)
        exit_probs = get_exit_transition_probs(self.level, current_state)
        hazard     = clip_probability(
            to_float(self.blanket_l1l2.sensory_states.get('dwell_progress', 0.0)) ** 2)

        priors                           = self._compute_dwell_prior(current_state, candidates, hazard, exit_probs)  # dwell prior (heuristic)
        if state_belief is None:
            with torch.no_grad():
                z_curr = self._encode_networks_to_z(x_current)
                state_belief = self.infer_state_belief(z_curr)
        g_vals, mu_candidates, efe_stats = self._evaluate_efe(
            x_current, candidates, state_belief_current=state_belief
        )
        return {
            'candidates':     candidates,
            'priors':         priors,
            'g_vals':         g_vals,
            'mu_candidates':  mu_candidates,
            'efe_prag_mean':  efe_stats.get('g_prag_mean', 0.0),
            'efe_epi_mean':   efe_stats.get('i_epi_mean', 0.0),
        }

    def action_from_policy(self, q_pi, candidates: list, mu_candidates: list) -> Dict:
        """Compute action outputs from an externally selected policy posterior."""
        selected_mu, mu_x = self._select_attractor(q_pi, mu_candidates)
        policy_state_probs = {
            state: float(q_pi[i]) for i, state in enumerate(candidates)
        }
        return {
            'selected_action_mu': selected_mu,
            'mu_x':               mu_x,
            'policy_state_probs': policy_state_probs,
        }


# Backward-compatible name used in docs and tests
MeditationVAE = ThoughtseedModel
