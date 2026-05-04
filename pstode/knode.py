"""
Kinematic single-track (bicycle) + Neural ODE (parameter-free) in PyTorch
-----------------------------------------------------------------------------
This version explicitly includes the **kinematic bicycle equations** in symbolic form,
and embeds them into a Neural ODE framework without explicit vehicle parameters.


State definition
----------------
We define the observable (physical) state as:
s = [x, y, vx, vy, ax, ay, psi]
where
- (x, y): vehicle position in global frame
- (vx, vy): velocity components in global frame
- (ax, ay): acceleration components in global frame
- psi: yaw angle (heading)


Hidden state h ∈ R^H is a learned latent dynamic variable.


Kinematic bicycle model (simplified)
------------------------------------
Classical continuous-time kinematic equations (for completeness) are:
dx/dt = vx * cos(psi) - vy * sin(psi)
dy/dt = vx * sin(psi) + vy * cos(psi)
dvx/dt = ax
dvy/dt = ay
dpsi/dt = (vx / L) * tan(delta)
where
- L: wheelbase length (not explicitly modeled here)
- delta: steering angle input (not explicitly modeled here)

Neural ODE integration
----------------------
The dynamics are integrated using a Neural ODE framework, where the time derivatives
are modeled as functions of the current state and hidden state.
-----------------------------------------------------------------------------

"""

import torch
from torch import nn
import torch.nn.functional as F


class BicycleNODEFunc(nn.Module):

    def __init__(self, hidden_dim, alpha_x=1.0, alpha_y=1.0, tau_steer=0.1):
        super().__init__()

        self.alpha_x = alpha_x  # Scaling factor for x dynamics
        self.alpha_y = alpha_y  # Scaling factor for y dynamics
        self.tau_steer = tau_steer  # Time constant for steering dynamics

        # Dual feature embedding
        self.x_embed = nn.Linear(3, hidden_dim)
        self.state_xnet = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 2),
        )

        self.y_embed = nn.Linear(3, hidden_dim)
        self.state_ynet = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 2),
        )

    def forward(
            self,
            t: torch.Tensor,  # Current time point
            y0: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        encoder_feats, current_state = y0

        x, y, vx, vy, ax, ay, psi = torch.split(current_state, 1, dim=-1)

        # Embed features
        x_input = torch.cat([vx, ax, psi], dim=-1)
        x_feat = self.x_embed(x_input) + encoder_feats
        x_deriv = self.state_xnet(x_feat)

        y_input = torch.cat([vy, ay, psi], dim=-1)
        y_feat = self.y_embed(y_input) + encoder_feats
        y_deriv = self.state_ynet(y_feat)

        # Kinematic bicycle equations
        dx = vx * torch.cos(psi) - vy * torch.sin(psi)
        dy = vx * torch.sin(psi) + vy * torch.cos(psi)
        dvx = ax + F.tanh(x_deriv[:, 0:1]) * self.alpha_x  # Learned correction term
        dvy = ay + F.tanh(y_deriv[:, 0:1]) * self.alpha_y  # Learned correction term
        dax = torch.zeros_like(ax)  # No jerk modeled
        day = torch.zeros_like(ay)  # No jerk modeled
        v = torch.sqrt(vx ** 2 + vy ** 2) + 1e-5  # Avoid division by zero
        dpsi = (
                v * (F.tanh(x_deriv[:, 1:2]) * F.tanh(y_deriv[:, 1:2])) * self.tau_steer
        )  # Learned steering effect

        state_deriv = torch.cat([dx, dy, dvx, dvy, dax, day, dpsi], dim=-1)

        return encoder_feats, state_deriv


class EnhancedODEFunc(nn.Module):
    """Enhanced ODE function, including physical constraints and state fusion"""

    def __init__(self, hidden_dim):
        super().__init__()

        # Dual feature embedding
        self.x_embed = nn.Linear(3, hidden_dim)
        self.state_xnet = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 3),
        )

        self.y_embed = nn.Linear(3, hidden_dim)
        self.state_ynet = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 3),
        )

        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")

    def forward(
            self,
            t: torch.Tensor,  # Current time point
            y0: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:

        encoder_feat, current_state = y0

        state_x = current_state[:, [0, 2, 4]]  # [x, ]
        state_y = current_state[:, [1, 3, 5]]  # [y, ]

        # State projection
        state_x = F.gelu(self.x_embed(state_x))
        state_y = F.gelu(self.y_embed(state_y))

        # next state prediction
        # --> [batch, 2]
        state_x_fusion = state_x + encoder_feat
        next_state_x = self.state_xnet(state_x_fusion)

        state_y_fusion = state_y + encoder_feat
        next_state_y = self.state_ynet(state_y_fusion)

        next_state = torch.stack(
            [
                next_state_x[:, 0],  # dx
                next_state_y[:, 0],  # dy
                next_state_x[:, 1],  # ddx
                next_state_y[:, 1],  # ddy
                next_state_x[:, 2],  # ddx
                next_state_y[:, 2],  # ddy
            ],
            dim=-1,
        )

        return encoder_feat, next_state
