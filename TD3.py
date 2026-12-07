import copy
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from demonstration import behavior_cloning_loss
from td3_actor import (
	Actor,
	FinalActor,
	TargetBearingResidualActor,
	project_boundary_safe_action,
)

def _default_device():
    if torch.cuda.is_available():
        torch.cuda.set_device(0)
        return torch.device("cuda")
    return torch.device("cpu")


class Q_Critic(nn.Module):
	def __init__(self, state_dim, action_dim, net_width):
		super(Q_Critic, self).__init__()
		#self.fc_t_sprend = nn.Linear(1, user_num) # 信息素
		#self.fc_loc_sprend = nn.Linear(2, user_num) # 位置
		self.l1 = nn.Linear(state_dim + action_dim, net_width) #set actor net width
		# Q1 architecture
		self.l2 = nn.Linear(net_width, net_width)
		self.l3 = nn.Linear(net_width, net_width)
		self.l4 = nn.Linear(net_width, 1)

		# Q2 architecture
		#self.fc_t_sprend2 = nn.Linear(1, user_num)
		#self.fc_loc_sprend2 = nn.Linear(2, user_num)
		self.l5 = nn.Linear(state_dim + action_dim, net_width)
		self.l6 = nn.Linear(net_width, net_width)
		self.l7 = nn.Linear(net_width, net_width)
		self.l8 = nn.Linear(net_width, 1)


	def forward(self, state, action):
		#t = self.fc_t_sprend(state[:, -1:])
		#loc = self.fc_loc_sprend(state[:, :])
		sa = torch.cat([state,action], 1)

		q1 = F.relu(self.l1(sa))
		q1 = F.relu(self.l2(q1))
		q1 = F.relu(self.l3(q1))
		q1 = self.l4(q1)

		#t2 = self.fc_t_sprend2(state[:, -1:])
		#loc2 = self.fc_loc_sprend2(state[:, :])
		sa2 = torch.cat([state,action], 1)

		q2 = F.relu(self.l5(sa2))
		q2 = F.relu(self.l6(q2))
		q2 = F.relu(self.l7(q2))
		q2 = self.l8(q2)
		return q1, q2


	def Q1(self, state, action):
		#t = self.fc_t_sprend(state[:, -1:])
		# loc = self.fc_loc_sprend(state[:, :])
		sa = torch.cat([state,action], 1)

		q1 = F.relu(self.l1(sa))
		q1 = F.relu(self.l2(q1))
		q1 = F.relu(self.l3(q1))
		q1 = self.l4(q1)
		return q1



class TD3(object):
	def __init__(
		self,
		env_with_Dead,
		state_dim,
		action_dim,
		max_action,
		train_path,
		gamma=0.99,
		net_width=128,
		a_lr=1e-4,
		c_lr=1e-4,
		Q_batchsize = 256,
		device=None,
		action_order="legacy",
		heading_representation="absolute",
		heading_residual_limit_rad=math.pi,
			navigation_speed_floor_mps=0.0,
			navigation_goal_radius_m=10.0,
			actor_update_frequency=1,
			boundary_heading_projection=False,
			boundary_guard_margin_m=0.0,
			zero_heading_residual_init=True,
			a2g_upload_slowdown_enabled=False,
			a2g_upload_slowdown_speed_mps=0.0,
			a2g_upload_safety_margin_s=0.0,
			a2g_snr_min_db=None,
			a2g_snr_max_db=None,
			bandwidth_mhz=None,
			max_payload_mb=None,
	):
		if action_order not in ("legacy", "final"):
			raise ValueError("action_order must be 'legacy' or 'final'")
		if heading_representation not in ("absolute", "target_bearing_residual"):
			raise ValueError(
				"heading_representation must be 'absolute' or 'target_bearing_residual'"
			)
		if action_order == "legacy" and heading_representation != "absolute":
			raise ValueError(
				"target_bearing_residual is only supported by the final action protocol"
			)
		heading_residual_limit_rad = float(heading_residual_limit_rad)
		if not 0.0 < heading_residual_limit_rad <= math.pi:
			raise ValueError("heading_residual_limit_rad must be in (0, pi]")
		self.action_order = action_order
		self.heading_representation = heading_representation
		self.heading_residual_limit_rad = heading_residual_limit_rad
		self.boundary_heading_projection = bool(
			boundary_heading_projection
		)
		self.boundary_guard_margin_m = float(boundary_guard_margin_m)
		self.device = torch.device(device) if device is not None else _default_device()
		self.writer = SummaryWriter(train_path)
		max_action = torch.tensor(max_action, dtype=torch.float32).to(self.device)
		if action_order == "final" and heading_representation == "target_bearing_residual":
			self.actor = TargetBearingResidualActor(
				state_dim,
				net_width,
				max_action,
				heading_residual_limit_rad=heading_residual_limit_rad,
					navigation_speed_floor_mps=navigation_speed_floor_mps,
					navigation_goal_radius_m=navigation_goal_radius_m,
					boundary_heading_projection=self.boundary_heading_projection,
					boundary_guard_margin_m=self.boundary_guard_margin_m,
					zero_heading_residual_init=zero_heading_residual_init,
						a2g_upload_slowdown_enabled=a2g_upload_slowdown_enabled,
						a2g_upload_slowdown_speed_mps=a2g_upload_slowdown_speed_mps,
						a2g_upload_safety_margin_s=a2g_upload_safety_margin_s,
						a2g_snr_min_db=a2g_snr_min_db,
						a2g_snr_max_db=a2g_snr_max_db,
						bandwidth_mhz=bandwidth_mhz,
						max_payload_mb=max_payload_mb,
			).to(self.device)
		else:
			actor_class = FinalActor if action_order == "final" else Actor
			if actor_class is FinalActor:
				self.actor = FinalActor(
					state_dim,
					action_dim,
					net_width,
					max_action,
					navigation_speed_floor_mps=navigation_speed_floor_mps,
					navigation_goal_radius_m=navigation_goal_radius_m,
				).to(self.device)
			else:
				self.actor = actor_class(
					state_dim, action_dim, net_width, max_action
				).to(self.device)
		self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=a_lr)
		self.actor_target = copy.deepcopy(self.actor)

		self.q_critic = Q_Critic(state_dim, action_dim, net_width).to(self.device)
		self.q_critic_optimizer = torch.optim.Adam(self.q_critic.parameters(), lr=c_lr)
		self.q_critic_target = copy.deepcopy(self.q_critic)

		self.env_with_Dead = env_with_Dead
		self.action_dim = action_dim
		self.max_action = max_action
		if action_order == "final":
			self.min_action = torch.stack((torch.zeros_like(max_action[0]), -max_action[1]))
		else:
			self.min_action = torch.stack((-max_action[0], torch.zeros_like(max_action[1])))
		self.gamma = gamma
		if action_order == "final":
			self.policy_noise = torch.tensor([2.0, 0.2], device=self.device)
			self.noise_clip = torch.tensor([4.0, 0.5], device=self.device)
		else:
			self.policy_noise = 0.2*max_action
			self.noise_clip = 0.5*max_action
		self.tau = 0.005
		self.Q_batchsize = Q_batchsize
		self.delay_counter = -1
		self.delay_freq = int(actor_update_frequency)
		if self.delay_freq <= 0:
			raise ValueError("actor_update_frequency must be positive")
		self.q_iteration = 0
		self.a_iteration = 0
		self.bc_weight = 0.0  # set by the training loop; 0 disables imitation
		self.navigation_anchor_weight = 0.0
		self.navigation_anchor_states = None
		self.navigation_anchor_actions = None
		self.navigation_anchor_loss = 0.0
		#torch.nn.init.kaiming_normal_(tensor, a=0, mode=‘fan_in’, nonlinearity =‘leaky_relu’)

	def project_action_feasibility(self, state, action):
		"""Project noisy training actions away from the map boundary."""
		if not self.boundary_heading_projection:
			return action
		state_tensor = torch.as_tensor(
			state, dtype=torch.float32, device=self.device
		).reshape(1, -1)
		action_tensor = torch.as_tensor(
			action, dtype=torch.float32, device=self.device
		).reshape(1, 2)
		with torch.no_grad():
			projected = project_boundary_safe_action(
				state_tensor,
				action_tensor,
				enabled=True,
				margin_m=self.boundary_guard_margin_m,
			)
		return projected[0].cpu().numpy()

	def set_navigation_anchor(self, states, actions, weight):
		self.navigation_anchor_weight = float(weight)
		if self.navigation_anchor_weight < 0.0:
			raise ValueError("navigation anchor weight must be non-negative")
		self.navigation_anchor_states = torch.as_tensor(
			states, dtype=torch.float32, device=self.device
		)
		self.navigation_anchor_actions = torch.as_tensor(
			actions, dtype=torch.float32, device=self.device
		)

	def snapshot_policy(self):
		return {
			"actor": copy.deepcopy(self.actor.state_dict()),
			"actor_target": copy.deepcopy(self.actor_target.state_dict()),
			"optimizer": copy.deepcopy(self.actor_optimizer.state_dict()),
		}

	def restore_policy(self, snapshot):
		self.actor.load_state_dict(snapshot["actor"])
		self.actor_target.load_state_dict(snapshot["actor_target"])
		self.actor_optimizer.load_state_dict(snapshot["optimizer"])

	def select_action(self, state):#only used when interact with the env
		with torch.no_grad():
			state = torch.FloatTensor(state.reshape(1, -1)).to(self.device)
			a = self.actor(state)
		return a.cpu().numpy().flatten()

	def train(self,replay_buffer):
		self.delay_counter += 1
		with torch.no_grad():
			s, a, r, s_prime, dead_mask, demo_mask = replay_buffer.sample(self.Q_batchsize, with_demo=True)
			s = s.to(self.device)
			a = a.to(self.device)
			r = r.to(self.device)
			s_prime = s_prime.to(self.device)
			dead_mask = dead_mask.to(self.device)
			demo_mask = demo_mask.to(self.device)
			noise = torch.max(-self.noise_clip, torch.min(torch.randn_like(a) * self.policy_noise, self.noise_clip))
			smoothed_target_a = torch.maximum(self.min_action, torch.minimum(
					self.actor_target(s_prime) + noise, self.max_action))

		# Bellman targets are constants in the current critic update.
		with torch.no_grad():
			target_Q1, target_Q2 = self.q_critic_target(s_prime, smoothed_target_a)
			target_Q = torch.min(target_Q1, target_Q2)
			if self.env_with_Dead:
				target_Q = r + (1 - dead_mask) * self.gamma * target_Q
			else:
				target_Q = r + self.gamma * target_Q


		# Get current Q estimates
		current_Q1, current_Q2 = self.q_critic(s, a)

		# Compute critic loss
		q_loss = F.mse_loss(current_Q1, target_Q) + F.mse_loss(current_Q2, target_Q)
		self.writer.add_scalar('q_loss', q_loss, self.q_iteration)
		# Optimize the q_critic
		self.q_critic_optimizer.zero_grad()
		q_loss.backward()
		self.q_critic_optimizer.step()
		self.q_iteration += 1
		if self.delay_counter == self.delay_freq:
			# Update Actor
			pred = self.actor(s)
			q_term = -self.q_critic.Q1(s, pred).mean()
			bc_term = behavior_cloning_loss(
				pred,
				a,
				demo_mask,
				float(self.max_action[-1 if self.action_order == "legacy" else 0]),
				speed_first=self.action_order == "final",
			)
			a_loss = q_term + self.bc_weight * bc_term
			self.navigation_anchor_loss = 0.0
			if (
				self.navigation_anchor_weight > 0.0
				and self.navigation_anchor_states is not None
			):
				anchor_count = min(
					self.Q_batchsize,
					len(self.navigation_anchor_states),
				)
				anchor_indices = torch.randint(
					0,
					len(self.navigation_anchor_states),
					(anchor_count,),
					device=self.device,
				)
				anchor_prediction = self.actor(
					self.navigation_anchor_states[anchor_indices]
				)
				anchor_mask = torch.ones(
					(anchor_count, 1),
					dtype=torch.float32,
					device=self.device,
				)
				anchor_loss = behavior_cloning_loss(
					anchor_prediction,
					self.navigation_anchor_actions[anchor_indices],
					anchor_mask,
					float(self.max_action[0]),
					speed_first=True,
				)
				self.navigation_anchor_loss = float(anchor_loss.detach())
				a_loss = (
					a_loss
					+ self.navigation_anchor_weight
					* anchor_loss
				)
			self.writer.add_scalar('a_loss', q_term, self.a_iteration)
			self.writer.add_scalar('bc_loss', bc_term, self.a_iteration)
			self.writer.add_scalar(
				'navigation_anchor_loss',
				self.navigation_anchor_loss,
				self.a_iteration,
			)
			self.actor_optimizer.zero_grad()
			a_loss.backward()
			self.actor_optimizer.step()
			self.a_iteration += 1
			# Update the frozen target models
			for param, target_param in zip(self.q_critic.parameters(), self.q_critic_target.parameters()):
				target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

			for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
				target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

			self.delay_counter = -1


	def save(self,episode,model_path):
		torch.save(self.actor.state_dict(), model_path+"td3_actor{}.pth".format(episode))
		torch.save(self.q_critic.state_dict(), model_path+"td3_q_critic{}.pth".format(episode))


	def load(self,episode):

		self.actor.load_state_dict(torch.load("td3_actor{}.pth".format(episode)))
		self.q_critic.load_state_dict(torch.load("td3_q_critic{}.pth".format(episode)))



