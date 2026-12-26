import torch
from TD3 import TD3
import ReplayBuffer
from World import World
from reward_logging import log_reward_terms
from training_actions import demonstration_action, training_world_step_distance
from training_config import ALGORITHMS, build_output_paths, load_fixed_payloads, resolve_algorithm
from sequence_runner import solve_ga_order
from sequence_optimizers import (
    distance_astar_order,
    distance_pso_order,
    distance_sa_order,
    distance_tsp_order,
    eega_order,
    ga_proxy_order,
    priga_order,
    sa_order,
    yang_order,
)
from training_transitions import replay_terminal_mask
from exploration import StagnationBoost, exploration_scales
from icc_exploration import (
    ICCAdaptiveExploration,
    sample_final_action_noise,
)
from map_guidance import MapGuide
from astar_teacher import AStarTeacher, load_or_plan_teacher_path
from demonstration import linear_decay
from reward_curriculum import build_curriculum
from training_reward import (
    ICC_STABILIZED_REWARD_PROFILE,
    apply_world_reward_profile,
    apply_training_reward_shaping,
    reward_config_from_args,
)
from navigation_pretraining import (
    make_g2a_safe_navigation_dataset,
    make_target_bearing_dataset,
    pretrain_target_bearing_actor,
)
from mission_preflight import run_preflight
from evaluate_policy import (
    A2G_BLIND_STATE_SCHEMA,
    DUAL_LOOKAHEAD_STATE_SCHEMA,
    PAPER_LOOKAHEAD_A2G_BLIND_STATE_SCHEMA,
    STATE_SCHEMA,
    _build_world,
    load_run_context,
    paper_lookahead_state_schema,
    rollout,
    selection_key,
)
from simulation_protocol import PROTOCOL
import json
import random
import numpy as np
import time
from tqdm import tqdm
import math
import matplotlib.pyplot as plt
import os
from torch.utils.tensorboard import SummaryWriter
import argparse

def create_parser():
    """
    Parses each of the arguments from the command line
    :return ArgumentParser representing the command line arguments that were supplied to the command line:
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--uav_h", help="set the UAV height", type=float,default=1.0)
    parser.add_argument("--gamma", help="set the gamma", type=float,default=0.995)
    parser.add_argument("--buffer", help="set the buffer", type=int,default=200000)
    parser.add_argument("--net_width", help="set the net width",type=int,default=256)
    parser.add_argument("--exploration_strategy", help="exploration strategy", type=str, default="guided")
    parser.add_argument("--min_exploration", help="minimum exploration noise", type=float, default=0.2)
    parser.add_argument("--max_exploration", help="maximum exploration noise", type=float, default=0.6)
    parser.add_argument(
        "--exploration_angle_start_rad",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--exploration_angle_end_rad",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--exploration_speed_start_mps",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--exploration_speed_end_mps",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--exploration_decay_fraction",
        type=float,
        default=0.6,
    )
    parser.add_argument(
        "--exploration_stagnation_window",
        type=int,
        default=50,
    )
    parser.add_argument(
        "--exploration_stagnation_patience",
        type=int,
        default=3,
    )
    parser.add_argument(
        "--exploration_stagnation_boost",
        type=float,
        default=1.5,
    )
    parser.add_argument(
        "--exploration_stagnation_max_boost",
        type=float,
        default=2.0,
    )
    parser.add_argument("--data_level", choices=["low", "medium", "high"], default="medium")
    parser.add_argument(
        "--episodes",
        help="training episode count",
        type=int,
        default=PROTOCOL.training_episodes,
    )
    parser.add_argument("--output_root", default="journal_results")
    parser.add_argument("--ga_iterations", type=int, default=500)
    parser.add_argument("--algorithm", choices=("td3", "td3_bc"), default="td3",
                        help="TD3 is the supported continuous agent; td3_bc adds "
                             "MapGuide demonstrations and imitation")
    parser.add_argument("--outage_max_s", type=float, default=100.0,
                        help="hard maximum-continuous G2A outage budget")
    parser.add_argument("--total_steps", type=int, default=1000,
                        help="mission horizon in slots; final protocol uses 10000 slots = 1000 s")
    parser.add_argument(
        "--qos_enforcement",
        choices=World.QOS_ENFORCEMENT_MODES,
        default="hard",
        help="hard keeps legacy termination; continue records violations but finishes the mission",
    )
    parser.add_argument(
        "--allow_qos_budget_override",
        action="store_true",
        help="explicitly allow a final-protocol run to vary the default 5 s QoS budget",
    )
    parser.add_argument("--outage_probability_threshold", type=float, default=0.5,
                        help="G2A outage event threshold kappa_out in (0, 1]")
    parser.add_argument("--train_memory_size", type=int, default=2000)
    parser.add_argument("--teacher", choices=("astar", "mapguide", "none"), default="astar",
                        help="demonstration source for *_bc agents (A* optimal plan, or MapGuide planner)")
    parser.add_argument("--guided_warmup_episodes", type=int, default=400,
                        help="episodes over which the whole-episode demonstration probability decays to guide_min_prob")
    parser.add_argument("--guide_prob", type=float, default=None,
                        help="initial whole-episode MapGuide probability (*_bc only; default 0.5)")
    parser.add_argument("--guide_min_prob", type=float, default=None,
                        help="MapGuide probability kept for the rest of training (*_bc only; default 0.2)")
    parser.add_argument("--bc_weight", type=float, default=None,
                        help="initial imitation weight on demonstrated samples (*_bc only; default 1.0)")
    parser.add_argument("--bc_min_weight", type=float, default=None,
                        help="persistent imitation floor (*_bc only; default 0.25)")
    parser.add_argument("--demo_fraction", type=float, default=None,
                        help="demonstration share of each replay batch (*_bc only; default 0.25)")
    parser.add_argument("--bc_decay_episodes", type=int, default=600,
                        help="episodes over which bc_weight decays to bc_min_weight")
    parser.add_argument("--preflight_only", action="store_true")
    parser.add_argument(
        "--allow_preflight_failure",
        action="store_true",
        help="continue training when the deterministic preflight is incomplete; "
             "the failure remains recorded and must be reported",
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--eval_interval", type=int, default=25)
    parser.add_argument("--objective_w1", type=float, default=0.5,
                        help="weight on mission time T in the objective (0.5/0.5 = legacy equal weights)")
    parser.add_argument("--objective_w2", type=float, default=0.5,
                        help="weight on transmission delay tau in the objective")
    parser.add_argument(
        "--reward_profile",
        choices=(
            "current",
            "progress4",
            "strong_progress",
            ICC_STABILIZED_REWARD_PROFILE,
        ),
        default="current",
        help="diagnostic reward profile; current is the frozen formal profile",
    )
    parser.add_argument("--progress_weight", type=float, default=4.0)
    parser.add_argument(
        "--progress_speed_weight",
        type=float,
        default=0.0,
        help="blend progress reward by current/max speed; 0 keeps the legacy "
             "path-progress objective and 1 makes low-speed progress proportionally smaller",
    )
    parser.add_argument("--outage_risk_weight", type=float, default=20.0)
    parser.add_argument("--contiguous_outage_weight", type=float, default=0.0)
    parser.add_argument(
        "--qos_violation_penalty",
        type=float,
        default=World.QOS_VIOLATION_PENALTY,
    )
    parser.add_argument(
        "--feasible_completion_reward",
        type=float,
        default=World.FEASIBLE_COMPLETION_REWARD,
    )
    parser.add_argument(
        "--infeasible_completion_penalty",
        type=float,
        default=World.INFEASIBLE_COMPLETION_PENALTY,
    )
    parser.add_argument("--a2g_potential_weight", type=float, default=0.0)
    parser.add_argument("--a2g_upload_margin_weight", type=float, default=0.0)
    parser.add_argument("--a2g_upload_safety_margin_s", type=float, default=2.0)
    parser.add_argument("--a2g_upload_slowdown_speed_mps", type=float, default=0.0)
    parser.add_argument("--upload_delay_weight", type=float, default=10.0)
    parser.add_argument("--upload_rate_weight", type=float, default=5.0)
    parser.add_argument(
        "--upload_rate_reference_mb_s",
        type=float,
        default=10.0,
    )
    parser.add_argument(
        "--curriculum",
        choices=("none", "feasibility_three_stage"),
        default="none",
        help="optional training-only reward curriculum; evaluation always uses "
             "the paper protocol and final reward",
    )
    parser.add_argument(
        "--curriculum_stage1_fraction",
        type=float,
        default=0.3,
        help="fraction of episodes spent learning navigation feasibility",
    )
    parser.add_argument(
        "--curriculum_stage2_fraction",
        type=float,
        default=0.3,
        help="fraction spent transitioning delay and QoS weights",
    )
    parser.add_argument(
        "--heading_representation",
        choices=("absolute", "target_bearing_residual"),
        default="absolute",
        help="Actor-internal heading parameterization; the emitted action remains "
             "absolute [speed, heading]",
    )
    parser.add_argument(
        "--heading_residual_limit_deg",
        type=float,
        default=180.0,
        help="maximum absolute target-relative heading residual for the residual actor",
    )
    parser.add_argument(
        "--random_heading_residual_init",
        action="store_true",
        help="use the layer's default random initialization instead of zeroing "
             "the target-relative heading residual output",
    )
    parser.add_argument(
        "--navigation_speed_floor_mps",
        type=float,
        default=0.0,
        help="minimum speed while the current target is outside the goal radius",
    )
    parser.add_argument(
        "--navigation_goal_radius_m",
        type=float,
        default=10.0,
        help="distance below which the navigation speed floor is disabled",
    )
    parser.add_argument(
        "--boundary_heading_projection",
        action="store_true",
        help="project a commanded heading toward the current target when the next "
             "step would enter the map boundary safety margin",
    )
    parser.add_argument(
        "--boundary_guard_margin_m",
        type=float,
        default=0.0,
        help="inward boundary margin used by the heading projection",
    )
    parser.add_argument("--actor_learning_rate", type=float, default=1e-4)
    parser.add_argument("--critic_learning_rate", type=float, default=1e-3)
    parser.add_argument("--actor_update_frequency", type=int, default=1)
    parser.add_argument(
        "--target_bearing_pretrain_updates",
        type=int,
        default=0,
        help="supervised target-bearing updates before TD3 training",
    )
    parser.add_argument(
        "--safe_navigation_pretraining",
        action="store_true",
        help="initialise from one complete G2A-aware, A2G-blind MapGuide route",
    )
    parser.add_argument(
        "--rollback_on_regression",
        action="store_true",
        help="restore the best evaluated actor after a worse evaluation",
    )
    parser.add_argument(
        "--target_bearing_pretrain_samples",
        type=int,
        default=40000,
        help="randomized target-bearing states used for pretraining",
    )
    parser.add_argument(
        "--target_bearing_anchor_weight",
        type=float,
        default=1.0,
        help="behavior-cloning weight that preserves target-bearing navigation "
             "during TD3 actor updates",
    )
    parser.add_argument(
        "--acceptance_radius_m",
        type=float,
        default=10.0,
        help="acceptance radius in metres for newly launched runs",
    )
    parser.add_argument(
        "--arrival_mode",
        choices=("segment", "endpoint"),
        default="endpoint",
        help="arrival predicate; endpoint uses distance(current_position, target) "
             "at each discrete decision step",
    )
    parser.add_argument("--a2g_blind", action="store_true",
                        help="deny the trajectory stack all A2G knowledge (sequence baselines): "
                             "state drops the A2G SNR feature and the MapGuide teacher is G2A-only")
    parser.add_argument("--sequence_method",
                        choices=(
                            "priga", "iga", "ga", "ga_proxy", "pso",
                            "sa", "sa_distance", "astar", "eega", "yang",
                            "distance_tsp",
                        ),
                        default="iga",
                        help="inspection order: data-aware IGA (proposed), exact distance TSP, "
                             "G2A-only simulated annealing, ordinary GA proxy, EEGA weighted GA, "
                             "or Yang-style weighted order (the last two use G2A-reciprocity throughput)")
    parser.add_argument(
        "--order",
        default=None,
        help="comma-separated precomputed 8-point order; overrides sequence_method",
    )
    parser.add_argument("--variant", choices=World.VARIANTS, default="baseline",
                        help="ablation: baseline (absolute heading), A (target-relative heading), "
                             "AB (A + map ring), paper_lookahead (12D dual-map path summary)")
    parser.add_argument(
        "--map_neighborhood_steps",
        type=int,
        default=1,
        help="legacy look-ahead horizon in 0.1 s control steps; for "
             "paper_lookahead it is the default L when --lookahead_samples "
             "is omitted",
    )
    lookahead_group = parser.add_mutually_exclusive_group()
    lookahead_group.add_argument(
        "--lookahead_enabled",
        action="store_true",
        help="explicitly enable paper_lookahead queries (the default for "
             "variant=paper_lookahead)",
    )
    lookahead_group.add_argument(
        "--disable_lookahead",
        action="store_true",
        help="keep a 12D paper_lookahead observation but zero the four "
             "direction features and skip all lookahead map queries",
    )
    parser.add_argument(
        "--lookahead_directions",
        type=int,
        default=None,
        help="number J of uniformly spaced paper_lookahead directions "
             "(default: 8)",
    )
    parser.add_argument(
        "--lookahead_samples",
        type=int,
        default=None,
        help="number L of 2 m samples per paper_lookahead direction "
             "(default: map_neighborhood_steps)",
    )
    parser.add_argument("--device", default=None,
                        help="training device override, e.g. cuda or mps")
    parser.add_argument(
        "--protocol_mode",
        choices=("legacy", "final"),
        default="legacy",
        help="legacy keeps archived six-node settings; final uses simulation_protocol.py",
    )
    return parser

class AdaptiveExploration:
    """自适应探索策略"""
    def __init__(self, initial_noise=0.3, min_noise=0.05, decay_rate=0.9995, 
                 stagnation_threshold=50, boost_factor=1.5):
        self.initial_noise = initial_noise
        self.min_noise = min_noise
        self.current_noise = initial_noise
        self.decay_rate = decay_rate
        self.stagnation_threshold = stagnation_threshold
        self.boost_factor = boost_factor
        
        # 用于检测性能停滞
        self.reward_history = []
        self.stagnation_count = 0
        self.last_avg_reward = -float('inf')
        
    def update(self, episode_reward):
        self.reward_history.append(episode_reward)
        
        # 每50个episode检查一次是否停滞
        if len(self.reward_history) >= self.stagnation_threshold:
            current_avg = np.mean(self.reward_history[-self.stagnation_threshold:])
            
            # 如果性能提升不明显，增加探索
            if current_avg <= self.last_avg_reward + 1e-3:  # 阈值可调
                self.stagnation_count += 1
                if self.stagnation_count >= 3:  # 连续3次检测到停滞
                    self.current_noise = min(self.initial_noise, 
                                           self.current_noise * self.boost_factor)
                    self.stagnation_count = 0
                    print(f"检测到性能停滞，增加探索噪声至: {self.current_noise:.4f}")
            else:
                self.stagnation_count = 0
                
            self.last_avg_reward = current_avg
        
        # 正常衰减
        self.current_noise = max(self.min_noise, self.current_noise * self.decay_rate)
        
    def get_noise(self):
        return self.current_noise

class OrnsteinUhlenbeckNoise:
    """OU噪声，提供更平滑的探索"""
    def __init__(self, size, mu=0., theta=0.15, sigma=0.2, dt=1e-2):
        self.size = size
        self.mu = mu * np.ones(size)
        self.theta = theta
        self.sigma = sigma
        self.dt = dt
        self.state = np.ones(size) * self.mu
        
    def sample(self):
        dx = self.theta * (self.mu - self.state) * self.dt + \
             self.sigma * np.sqrt(self.dt) * np.random.randn(self.size)
        self.state += dx
        return self.state
    
    def reset(self):
        self.state = np.ones(self.size) * self.mu

def epsilon_greedy_exploration(model, s, epsilon, max_action, final_order=False):
    """ε-贪婪探索策略"""
    if np.random.random() < epsilon:
        # 随机动作
        if final_order:
            action = np.array([
                np.random.uniform(0.0, max_action[0]),
                np.random.uniform(-np.pi, np.pi),
            ])
        else:
            action = np.random.uniform(-max_action, max_action)
            action[0] = np.random.uniform(-np.pi, np.pi)
            action[1] = np.random.uniform(0, max_action[1])
        return action
    else:
        return model.select_action(s)

def distance_based_exploration(current_pos, target_pos, base_noise, distance_factor=0.1):
    """基于距离的探索噪声调整"""
    distance = np.linalg.norm(np.array(current_pos) - np.array(target_pos))
    # 距离目标越远，探索越大
    distance_multiplier = 1.0 + distance * distance_factor
    return min(base_noise * distance_multiplier, base_noise * 3.0)

def mkdir(path):
    folder = os.path.exists(path)
    if not folder:
        os.makedirs(path)

def draw_location(x_uav, y_uav, t, savepath):
    x_uav = np.transpose(x_uav)
    y_uav = np.transpose(y_uav)
    plt.figure(facecolor='w', figsize=(20, 20))
    
    for i in range(uav_num):
        plt.plot(x_uav[i][0:t+1], y_uav[i][0:t+1], c='blue', marker='.', linewidth=3.5, markersize=7.5)
        plt.plot(x_uav[i][t], y_uav[i][t], c='green', marker='.', markersize=12.5)
    
    for index in range(world.urban_world.Build_num):
        x1 = world.HeightMapMatrix[index][0]
        x2 = world.HeightMapMatrix[index][1]
        y1 = world.HeightMapMatrix[index][2]
        y2 = world.HeightMapMatrix[index][3]
        XList = [x1, x2, x2, x1, x1]
        YList = [y1, y1, y2, y2, y1]
        plt.plot(XList, YList, 'r-')
    
    plt.title('location', fontsize=30)
    plt.xlim((0, Length))
    plt.ylim((0, Width))
    plt.grid()
    plt.savefig(savepath)
    plt.close()

# 参数解析
parser = create_parser()
args = parser.parse_args()
FINAL_PROTOCOL = args.protocol_mode == "final"
random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(args.seed)
gamma = args.gamma
net_width = args.net_width
buffer = args.buffer
uav_h = args.uav_h
exploration_strategy = args.exploration_strategy
min_exploration = args.min_exploration
max_exploration = args.max_exploration
data_level = args.data_level
algorithm = args.algorithm
profile = resolve_algorithm(algorithm, args.guide_prob, args.bc_weight,
                            args.bc_min_weight, args.demo_fraction, args.guide_min_prob)
args.guide_prob, args.bc_weight = profile["guide_prob"], profile["bc_weight"]
args.guide_min_prob = profile["guide_min_prob"]
args.bc_min_weight, args.demo_fraction = profile["bc_min_weight"], profile["demo_fraction"]
outage_max_s = args.outage_max_s
if not 0.0 < args.outage_probability_threshold <= 1.0:
    parser.error("--outage_probability_threshold must be in (0, 1]")
train_memory_size_arg = args.train_memory_size
guided_warmup_episodes = args.guided_warmup_episodes
payloads = PROTOCOL.payloads(data_level) if FINAL_PROTOCOL else load_fixed_payloads(data_level)
output_paths = build_output_paths(args.output_root, data_level, algorithm, variant=args.variant)
if args.curriculum != "none":
    if not FINAL_PROTOCOL:
        parser.error("--curriculum currently requires --protocol_mode final")
    if args.reward_profile != "current":
        parser.error("--curriculum cannot be combined with another reward_profile")
if args.target_bearing_pretrain_updates > 0:
    if not FINAL_PROTOCOL:
        parser.error("target-bearing pretraining requires --protocol_mode final")
    if args.heading_representation != "target_bearing_residual":
        parser.error(
            "target-bearing pretraining requires "
            "--heading_representation target_bearing_residual"
        )
    if args.target_bearing_anchor_weight < 0.0:
        parser.error("--target_bearing_anchor_weight must be non-negative")
    if args.safe_navigation_pretraining:
        if not FINAL_PROTOCOL:
            parser.error("safe navigation pretraining requires final protocol")
        if args.heading_representation != "target_bearing_residual":
            parser.error(
                "safe navigation pretraining requires target-bearing residual"
            )
        if args.target_bearing_pretrain_updates <= 0:
            parser.error(
                "safe navigation pretraining requires target-bearing updates"
            )
if not 0.0 < args.heading_residual_limit_deg <= 180.0:
    parser.error("--heading_residual_limit_deg must be in (0, 180]")
if args.map_neighborhood_steps <= 0:
    parser.error("--map_neighborhood_steps must be positive")
if args.lookahead_directions is not None and args.lookahead_directions <= 0:
    parser.error("--lookahead_directions must be positive")
if args.lookahead_samples is not None and args.lookahead_samples <= 0:
    parser.error("--lookahead_samples must be positive")
if args.variant == "paper_lookahead":
    if args.disable_lookahead and (
        args.lookahead_directions is not None
        or args.lookahead_samples is not None
    ):
        parser.error(
            "--lookahead_directions/--lookahead_samples cannot be combined "
            "with --disable_lookahead"
        )
    lookahead_enabled = not bool(args.disable_lookahead)
    lookahead_directions = (
        World.NEIGHBOR_DIRECTIONS
        if args.lookahead_directions is None
        else int(args.lookahead_directions)
    )
    lookahead_samples = (
        int(args.map_neighborhood_steps)
        if args.lookahead_samples is None
        else int(args.lookahead_samples)
    )
else:
    if (
        args.lookahead_enabled
        or args.disable_lookahead
        or args.lookahead_directions is not None
        or args.lookahead_samples is not None
    ):
        parser.error(
            "lookahead options require --variant paper_lookahead"
        )
    lookahead_enabled = False
    lookahead_directions = None
    lookahead_samples = None
if not 0.0 <= args.navigation_speed_floor_mps <= PROTOCOL.speed_max_mps:
    parser.error("--navigation_speed_floor_mps is outside the legal speed range")
if args.navigation_goal_radius_m <= 0.0:
    parser.error("--navigation_goal_radius_m must be positive")
if args.a2g_upload_margin_weight < 0.0:
    parser.error("--a2g_upload_margin_weight must be non-negative")
if not 0.0 < args.exploration_decay_fraction <= 1.0:
    parser.error("--exploration_decay_fraction must be in (0, 1]")
if args.exploration_stagnation_window <= 0 or args.exploration_stagnation_patience <= 0:
    parser.error("exploration stagnation window and patience must be positive")
if (
    args.exploration_stagnation_boost <= 1.0
    or args.exploration_stagnation_max_boost < args.exploration_stagnation_boost
):
    parser.error(
        "exploration stagnation boost must exceed 1 and not exceed max boost"
    )
if args.exploration_angle_start_rad is not None or args.exploration_angle_end_rad is not None:
    angle_start = (
        0.3
        if args.exploration_angle_start_rad is None
        else float(args.exploration_angle_start_rad)
    )
    angle_end = (
        0.05
        if args.exploration_angle_end_rad is None
        else float(args.exploration_angle_end_rad)
    )
    if not 0.0 < angle_end <= angle_start <= math.pi:
        parser.error(
            "exploration angle values must satisfy 0 < end <= start <= pi"
        )
if args.exploration_speed_start_mps is not None or args.exploration_speed_end_mps is not None:
    speed_start = (
        PROTOCOL.speed_max_mps * 0.05
        if args.exploration_speed_start_mps is None
        else float(args.exploration_speed_start_mps)
    )
    speed_end = (
        PROTOCOL.speed_max_mps * 0.01
        if args.exploration_speed_end_mps is None
        else float(args.exploration_speed_end_mps)
    )
    if not 0.0 < speed_end <= speed_start <= PROTOCOL.speed_max_mps:
        parser.error(
            "exploration speed values must be positive and within the action bound"
        )
if args.a2g_upload_safety_margin_s < 0.0:
    parser.error("--a2g_upload_safety_margin_s must be non-negative")
if not 0.0 <= args.a2g_upload_slowdown_speed_mps <= PROTOCOL.speed_max_mps:
    parser.error("--a2g_upload_slowdown_speed_mps is outside the legal speed range")
if args.a2g_upload_margin_weight > 0.0:
    if args.a2g_blind:
        parser.error("A2G upload-margin guidance requires A2G observability")
    if (
        args.a2g_upload_slowdown_speed_mps > 0.0
        and args.a2g_upload_slowdown_speed_mps
        >= args.navigation_speed_floor_mps
    ):
        parser.error(
            "A2G upload slowdown speed must be below the normal navigation floor"
        )
if args.boundary_guard_margin_m < 0.0:
    parser.error("--boundary_guard_margin_m must be non-negative")
if args.boundary_heading_projection and not FINAL_PROTOCOL:
    parser.error("--boundary_heading_projection requires final protocol")
if (
    args.boundary_heading_projection
    and args.heading_representation != "target_bearing_residual"
):
    parser.error(
        "--boundary_heading_projection requires "
        "--heading_representation target_bearing_residual"
    )
if args.actor_learning_rate <= 0.0 or args.critic_learning_rate <= 0.0:
    parser.error("actor and critic learning rates must be positive")
if args.actor_update_frequency <= 0:
    parser.error("--actor_update_frequency must be positive")
if not 0.0 <= args.progress_speed_weight <= 1.0:
    parser.error("--progress_speed_weight must be in [0, 1]")
curriculum = build_curriculum(
    args.curriculum,
    args.episodes,
    stage1_fraction=args.curriculum_stage1_fraction,
    stage2_fraction=args.curriculum_stage2_fraction,
)

train_path = str(output_paths["logs"])
mkdir(train_path)
writer = SummaryWriter(train_path)

# 环境参数
uav_num = 1
user_num = 8 if FINAL_PROTOCOL else 6
T = int(args.total_steps)
Length = 20
Width = 20
a_dim = uav_num*2

V_max = PROTOCOL.world_speed_max if FINAL_PROTOCOL else 0.50
delta_t = PROTOCOL.delta_t_s if FINAL_PROTOCOL else 0.5
dist_max = training_world_step_distance(
    final_protocol=FINAL_PROTOCOL,
    delta_t_s=delta_t,
    legacy_speed_max=V_max,
    protocol_world_speed_max=PROTOCOL.world_speed_max,
)
distance_noise_cap = min(0.05, dist_max)

if FINAL_PROTOCOL:
    max_action = np.array([PROTOCOL.speed_max_mps, math.pi])
    min_action = np.array([0.0, -math.pi])
else:
    max_action = np.array([math.pi, dist_max])
    min_action = np.array([-math.pi, 0])


def policy_noise(angle_noise, second_noise):
    return (
        np.asarray([second_noise, angle_noise], dtype=float)
        if FINAL_PROTOCOL
        else np.asarray([angle_noise, second_noise], dtype=float)
    )
total_episode = args.episodes
sample_episode = 1000

# 改进的训练参数
train_memory_size = min(train_memory_size_arg, buffer // 10)
train_freq = 2  # Train once every two environment steps.
data_size = 300

ini_loc = PROTOCOL.start_world if FINAL_PROTOCOL else [2.62, 2.65]
end_loc = PROTOCOL.end_world if FINAL_PROTOCOL else [18.95, 11.12]
BS_loc = (
    PROTOCOL.gbs_world
    if FINAL_PROTOCOL
    else np.array([[4.77,4.56,0.25],[14.89,4.89,0.25],[4.63,13.78,0.25],[13.48,14.89,0.25]])
)
if args.order:
    trave_order = [int(value) for value in args.order.split(",") if value.strip()]
    sequence_meta = {
        "method": "precomputed final order",
        "order_source": "command line --order",
        "uses_g2a": None,
        "uses_a2g": None,
        "uses_payloads": None,
    }
elif args.sequence_method == "distance_tsp":
    trave_order, sequence_meta = distance_tsp_order()
elif args.sequence_method in ("priga", "iga"):
    trave_order, sequence_meta = priga_order(
        payloads,
        seed=args.seed,
        generations=args.ga_iterations,
        outage_probability_threshold=args.outage_probability_threshold,
    )
elif args.sequence_method in ("ga", "ga_proxy"):
    trave_order, sequence_meta = ga_proxy_order(seed=args.seed)
elif args.sequence_method == "pso":
    trave_order, sequence_meta = distance_pso_order(seed=args.seed)
elif args.sequence_method == "astar":
    trave_order, sequence_meta = distance_astar_order()
elif args.sequence_method == "sa_distance":
    trave_order, sequence_meta = distance_sa_order(seed=args.seed)
elif args.sequence_method == "sa":
    trave_order, sequence_meta = sa_order(
        seed=args.seed,
        outage_probability_threshold=args.outage_probability_threshold,
    )
elif args.sequence_method == "eega":
    trave_order, sequence_meta = eega_order(payloads, seed=args.seed)
elif args.sequence_method == "yang":
    trave_order, sequence_meta = yang_order(payloads)
else:
    raise ValueError(f"unsupported sequence method: {args.sequence_method}")
if sorted(int(node) for node in trave_order) != list(range(1, len(payloads) + 1)):
    raise ValueError("inspection order must contain each payload node exactly once")
sequence_meta["outage_probability_threshold"] = float(
    args.outage_probability_threshold
)
print("Sequence:", args.sequence_method, trave_order, sequence_meta, flush=True)
teacher_positions = teacher_meta = None
if args.teacher == "astar" and profile["guide_prob"] > 0.0:
    teacher_positions, teacher_meta = load_or_plan_teacher_path(
        data_level,
        trave_order,
        outage_probability_threshold=args.outage_probability_threshold,
        outage_max_s=outage_max_s,
    )
    print("A* demonstration teacher:", {k: teacher_meta.get(k) for k in ("objective_s", "from_cache", "expansions")}, flush=True)

world_kwargs = dict(
    length=Length, width=Width, uav_num=uav_num, dist_max=dist_max,
    delta_t=delta_t, t=T, uav_h=uav_h, data_size=data_size,
    ini_loc=ini_loc, end_loc=end_loc,
    users_name='results/datas/Users_'+str(user_num)+'.txt',
    BS_loc=BS_loc, traverse_sequence=trave_order, data_sizes=payloads,
    outage_max_s=outage_max_s, variant=args.variant,
    map_neighborhood_steps=args.map_neighborhood_steps,
    a2g_blind=args.a2g_blind, objective_w1=args.objective_w1,
    objective_w2=args.objective_w2,
    outage_probability_threshold=args.outage_probability_threshold,
    qos_enforcement=args.qos_enforcement,
    acceptance_radius_override_m=args.acceptance_radius_m,
    arrival_mode=args.arrival_mode,
    bandwidth_mhz=PROTOCOL.bandwidth_mhz if FINAL_PROTOCOL else 20.0,
    qos_violation_penalty=args.qos_violation_penalty,
    feasible_completion_reward=args.feasible_completion_reward,
    infeasible_completion_penalty=args.infeasible_completion_penalty,
)
if args.reward_profile == "progress4":
    world_kwargs.update(progress_weight=4.0)
elif args.reward_profile == "strong_progress":
    world_kwargs.update(
        progress_weight=6.0,
        arrival_reward=100.0,
        completion_reward=400.0,
        infeasible_penalty=200.0,
        qos_violation_penalty=200.0,
    )
if FINAL_PROTOCOL:
    world_kwargs["protocol_mode"] = "final"
    world_kwargs["allow_budget_override"] = bool(
        args.allow_qos_budget_override
    )
if args.variant == "paper_lookahead":
    world_kwargs.update(
        lookahead_enabled=lookahead_enabled,
        lookahead_directions=lookahead_directions,
        lookahead_samples=lookahead_samples,
    )
world = World(**world_kwargs)
sparse_reward_parameters = apply_world_reward_profile(
    world,
    args.reward_profile,
)
training_reward_config = reward_config_from_args(args)
world.PROGRESS_WEIGHT = float(training_reward_config.progress_weight)
world.PROGRESS_SPEED_WEIGHT = float(
    training_reward_config.progress_speed_weight
)
s_dim = world.state_dim

preflight = run_preflight(data_level, output_paths["root"] / "preflight", order=trave_order,
                          outage_max_s=outage_max_s, total_steps=T,
                          a2g_blind=args.a2g_blind,
                          outage_probability_threshold=args.outage_probability_threshold,
                          qos_enforcement=args.qos_enforcement,
                          protocol_mode=args.protocol_mode,
                          allow_budget_override=bool(
                              args.allow_qos_budget_override
                          ),
                          acceptance_radius_override_m=args.acceptance_radius_m,
                          arrival_mode=args.arrival_mode)
print("Mission preflight:", {k: preflight[k] for k in (
    "success", "time_s", "outage_s", "total_outage_s", "uploaded_mb", "visited_points"
)}, flush=True)
writer.flush()
if not preflight["success"]:
    if not args.allow_preflight_failure:
        writer.close()
        raise RuntimeError(
            "Full mission preflight failed; training was not started. "
            "See preflight.json or pass --allow_preflight_failure to run an "
            "explicit incomplete-mission experiment."
        )
    print(
        "Mission preflight is incomplete; continuing because "
        "--allow_preflight_failure was set.",
        flush=True,
    )
if args.preflight_only:
    writer.close()
    raise SystemExit(0)

(output_paths["root"] / "run_config.json").write_text(json.dumps({
    **vars(args), "state_dim": s_dim, "order": trave_order, "payloads_mb": payloads.tolist(),
    "map_neighborhood_steps": int(world.map_neighborhood_steps),
    "lookahead_enabled": bool(world.lookahead_enabled),
    "lookahead_directions": (
        int(world.lookahead_directions)
        if world.lookahead_enabled
        else None
    ),
    "lookahead_samples": (
        int(world.lookahead_samples)
        if world.lookahead_enabled
        else None
    ),
    "map_hashes": preflight["map_hashes"], "sequence_method": sequence_meta["method"],
    "sequence_meta": sequence_meta,
    "preflight_success": bool(preflight["success"]),
    "preflight_allowed_failure": bool(
        args.allow_preflight_failure and not preflight["success"]
    ),
    "state_schema": (
        PAPER_LOOKAHEAD_A2G_BLIND_STATE_SCHEMA
        if args.a2g_blind and args.variant == "paper_lookahead"
        else A2G_BLIND_STATE_SCHEMA
        if args.a2g_blind
        else paper_lookahead_state_schema(
            enabled=world.lookahead_enabled,
            directions=(
                World.NEIGHBOR_DIRECTIONS
                if world.lookahead_directions is None
                else world.lookahead_directions
            ),
            samples=(
                World.PAPER_LOOKAHEAD_SAMPLES
                if world.lookahead_samples is None
                else world.lookahead_samples
            ),
        )
        if args.variant == "paper_lookahead"
        else DUAL_LOOKAHEAD_STATE_SCHEMA
        if args.variant == "AB"
        else STATE_SCHEMA
    ),
    "qos_constraint": "max_contiguous_outage",
    "total_steps": int(T),
    "model_selection": "eval_best: deterministic guide-free evaluation, feasible first, then minimum T + tau",
    "reward_schema": (
        (
            "v15 ICC-stabilized reward: capped continuous-outage risk "
            "and amplified sparse terminal outcomes; G2A-only shared terms; "
            "scaled x0.01"
            if args.reward_profile == ICC_STABILIZED_REWARD_PROFILE
            else
            "v15 hybrid unified reward: G2A-only original v15 "
        "completion/communication rewards with ICC positive net progress "
        "max(0, progress_m); A2G-specific reward terms disabled; scaled x0.01"
        )
        if world.icc_positive_progress
        else "v7-conditional-completion: v6 dense shaping + feasible-completion bonus vs complete-but-QoS-infeasible penalty; x0.01"
    ),
    "progress_schema": world.progress_schema,
    "heading_representation": args.heading_representation,
    "heading_residual_limit_deg": (
        args.heading_residual_limit_deg
        if args.heading_representation == "target_bearing_residual"
        else None
    ),
    "navigation_speed_floor_mps": args.navigation_speed_floor_mps,
    "navigation_goal_radius_m": args.navigation_goal_radius_m,
    "a2g_upload_slowdown_enabled": bool(
        training_reward_config.a2g_upload_margin_weight > 0.0
        and args.a2g_upload_slowdown_speed_mps > 0.0
        and not args.a2g_blind
    ),
    "a2g_upload_slowdown_speed_mps": args.a2g_upload_slowdown_speed_mps,
    "a2g_upload_safety_margin_s": (
        training_reward_config.a2g_upload_safety_margin_s
    ),
    "a2g_snr_min_db": float(world.a2g_snr_min),
    "a2g_snr_max_db": float(world.a2g_snr_max),
    "max_payload_mb": float(world.max_payload),
    "actor_learning_rate": args.actor_learning_rate,
    "critic_learning_rate": args.critic_learning_rate,
    "actor_update_frequency": args.actor_update_frequency,
    "reward_profile": args.reward_profile,
    "curriculum": (
        curriculum.schedule() if curriculum is not None
        else {"kind": "none"}
    ),
    "acceptance_radius_m": (
        float(args.acceptance_radius_m)
        if args.acceptance_radius_m is not None
        else float(PROTOCOL.acceptance_radius_m)
    ),
    "arrival_mode": args.arrival_mode,
    "reward_parameters": {
        "progress_weight": float(world.PROGRESS_WEIGHT),
        "progress_speed_weight": float(world.PROGRESS_SPEED_WEIGHT),
        "boundary_scale": float(world.BOUNDARY_SCALE),
        **sparse_reward_parameters,
        "reward_scale": float(world.REWARD_SCALE),
        "outage_risk_weight": float(training_reward_config.outage_risk_weight),
        "contiguous_outage_weight": float(
            training_reward_config.contiguous_outage_weight
        ),
        "contiguous_outage_penalty_cap": (
            None
            if training_reward_config.contiguous_outage_penalty_cap is None
            else float(training_reward_config.contiguous_outage_penalty_cap)
        ),
        "a2g_potential_weight": float(
            training_reward_config.a2g_potential_weight
        ),
        "a2g_upload_margin_weight": float(
            training_reward_config.a2g_upload_margin_weight
        ),
        "a2g_upload_safety_margin_s": float(
            training_reward_config.a2g_upload_safety_margin_s
        ),
        "upload_delay_weight": float(training_reward_config.upload_delay_weight),
        "upload_rate_weight": float(training_reward_config.upload_rate_weight),
        "upload_rate_reference_mb_s": float(
            training_reward_config.upload_rate_reference_mb_s
        ),
        "boundary_event_penalty_s": float(
            world.BOUNDARY_EVENT_PENALTY_S
        ),
        "boundary_soft_margin_m": float(world.BOUNDARY_SOFT_MARGIN_M),
        "boundary_soft_penalty_s": float(world.BOUNDARY_SOFT_PENALTY_S),
    },
    "base_agent": profile["base"],
    "demonstration": ("none" if profile["guide_prob"] == 0.0 else
                      f"whole-episode {args.teacher.upper()} demonstration with probability decaying to a persistent floor; "
                      "persistent demo replay; behavior cloning weight decays to a nonzero floor"),
    "teacher": args.teacher,
    "teacher_objective_s": teacher_meta["objective_s"] if teacher_meta else None,
    "teacher_from_cache": teacher_meta["from_cache"] if teacher_meta else None,
    "guide_schedule": f"{profile['guide_prob']} -> {profile['guide_min_prob']} over {guided_warmup_episodes} episodes, then constant",
    "demo_buffer_capacity": int(buffer),
    "demo_sampling_fraction": profile["demo_fraction"],
    "boundary_handling": (
        "target-bearing heading projection inside the configured boundary "
        "margin, 50 m soft margin, out-of-bounds penalty, "
        "per-coordinate clip fallback"
        if args.boundary_heading_projection
        else "50 m soft margin, strong out-of-bounds penalty, "
        "per-coordinate clip fallback"
    ),
    "protocol_mode": args.protocol_mode,
    "protocol_version": PROTOCOL.version if FINAL_PROTOCOL else None,
    "protocol": PROTOCOL.as_dict() if FINAL_PROTOCOL else None,
    "delta_t_s": float(delta_t),
    "dist_max": float(dist_max),
    "bandwidth_mhz": float(PROTOCOL.bandwidth_mhz if FINAL_PROTOCOL else 20.0),
    "uav_h": float(uav_h),
}, indent=2), encoding="utf-8")
# Build a fresh fixed-seed evaluation world for each checkpoint comparison.
eval_context = load_run_context(output_paths["root"])
eval_best_report = None
best_policy_snapshot = None
rollback_events = []
eval_history = []

# Legacy terrain constructors seed NumPy internally; restore the run seed.
np.random.seed(args.seed)
random.seed(args.seed)

# 初始化探索策略
if exploration_strategy == "icc_adaptive":
    explorer = ICCAdaptiveExploration(
        initial_noise=max_exploration,
        min_noise=min_exploration,
        stagnation_threshold=args.exploration_stagnation_window,
        boost_factor=args.exploration_stagnation_boost,
    )
    stagnation_boost = None
elif exploration_strategy == "adaptive":
    explorer = AdaptiveExploration(initial_noise=max_exploration, min_noise=min_exploration)
    stagnation_boost = None
elif exploration_strategy == "scheduled_adaptive":
    explorer = None
    stagnation_boost = StagnationBoost(
        window=args.exploration_stagnation_window,
        patience=args.exploration_stagnation_patience,
        boost_factor=args.exploration_stagnation_boost,
        max_boost=args.exploration_stagnation_max_boost,
    )
elif exploration_strategy == "ou_noise":
    explorer = None
    stagnation_boost = None
    ou_noise = OrnsteinUhlenbeckNoise(a_dim, sigma=0.2)
    expl_noise = max_exploration
else:  # 线性衰减
    explorer = None
    stagnation_boost = None
    expl_noise = max_exploration

# TD3模型初始化
env_with_Dead = True
kwargs = {
    "env_with_Dead": env_with_Dead,
    "state_dim": s_dim,
    "action_dim": a_dim,
    "max_action": max_action,
    "train_path": train_path,
    "gamma": gamma,
    "net_width": net_width,
        "a_lr": args.actor_learning_rate,
        "c_lr": args.critic_learning_rate,
    "Q_batchsize": 256,
    "device": args.device,
    "action_order": "final" if FINAL_PROTOCOL else "legacy",
    "heading_representation": args.heading_representation,
    "heading_residual_limit_rad": math.radians(
        args.heading_residual_limit_deg
    ),
        "navigation_speed_floor_mps": args.navigation_speed_floor_mps,
        "navigation_goal_radius_m": args.navigation_goal_radius_m,
        "actor_update_frequency": args.actor_update_frequency,
        "boundary_heading_projection": args.boundary_heading_projection,
        "boundary_guard_margin_m": args.boundary_guard_margin_m,
        "zero_heading_residual_init": not args.random_heading_residual_init,
        "a2g_upload_slowdown_enabled": bool(
            training_reward_config.a2g_upload_margin_weight > 0.0
            and args.a2g_upload_slowdown_speed_mps > 0.0
            and not args.a2g_blind
        ),
        "a2g_upload_slowdown_speed_mps": args.a2g_upload_slowdown_speed_mps,
        "a2g_upload_safety_margin_s": (
            training_reward_config.a2g_upload_safety_margin_s
        ),
        "a2g_snr_min_db": float(world.a2g_snr_min),
        "a2g_snr_max_db": float(world.a2g_snr_max),
        "bandwidth_mhz": float(world.BandWidth),
        "max_payload_mb": float(world.max_payload),
}
model = TD3(**kwargs)
model_path = str(output_paths["model_prefix"])
mkdir(str(output_paths["model_prefix"].parent))

pretrain_result = None
if args.target_bearing_pretrain_updates > 0:
    safe_teacher = None
    if args.safe_navigation_pretraining:
        pretrain_states, pretrain_actions, safe_teacher = (
            make_g2a_safe_navigation_dataset(world)
        )
    else:
        pretrain_states, pretrain_actions = make_target_bearing_dataset(
            world,
            samples=args.target_bearing_pretrain_samples,
            seed=args.seed,
        )
    pretrain_result = pretrain_target_bearing_actor(
        model.actor,
        pretrain_states,
        pretrain_actions,
        updates=args.target_bearing_pretrain_updates,
        seed=args.seed,
    )
    pretrain_result["safe_navigation_teacher"] = safe_teacher
    model.set_navigation_anchor(
        pretrain_states,
        pretrain_actions,
        args.target_bearing_anchor_weight,
    )
    model.actor_target.load_state_dict(model.actor.state_dict())
    model.actor_target.eval()
    model.save("pretrained_navigation", model_path)
    pretrain_eval_world = _build_world(eval_context)
    apply_world_reward_profile(
        pretrain_eval_world,
        args.reward_profile,
    )
    pretrain_report, _ = rollout(
        eval_context,
        pretrain_eval_world,
        model.select_action,
    )
    pretrain_public = {
        key: value
        for key, value in pretrain_report.items()
        if key not in ("visits", "reward_terms", "map_hashes")
    }
    # Pretraining is initialization/reference only. Formal eval_best selection
    # starts at the first online evaluation (episode > 0).
    (output_paths["root"] / "pretrained_navigation_eval.json").write_text(
        json.dumps(
            {
                "training": pretrain_result,
                "evaluation": pretrain_public,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    eval_history.append(
        {
            "episode": 0,
            **{
                key: pretrain_report[key]
                for key in (
                    "success",
                    "termination_reason",
                    "visited_inspection_points",
                    "uploaded_mb",
                    "task_time_s",
                    "transmission_delay_s",
                    "outage_time_s",
                    "total_outage_time_s",
                    "total_return",
                    "boundary_violations",
                    "stall_steps",
                    "max_stall_run",
                )
            },
            "heading_representation": args.heading_representation,
            "pretrained_navigation": True,
        }
    )
    run_config = json.loads(
        (output_paths["root"] / "run_config.json").read_text(encoding="utf-8")
    )
    run_config["target_bearing_pretraining"] = pretrain_result
    run_config["target_bearing_anchor_weight"] = (
        args.target_bearing_anchor_weight
    )
    (output_paths["root"] / "run_config.json").write_text(
        json.dumps(run_config, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        "Target-bearing pretraining:",
        {
            **pretrain_result,
            "evaluation": pretrain_public,
        },
        flush=True,
    )

replay_buffer = ReplayBuffer.ReplayBuffer(
    s_dim, a_dim, max_size=int(buffer), demo_max_size=int(buffer),
    demo_fraction=profile["demo_fraction"], device=model.device)

def make_replay_buffer():
    return ReplayBuffer.ReplayBuffer(
        s_dim,
        a_dim,
        max_size=int(buffer),
        demo_max_size=int(buffer),
        demo_fraction=profile["demo_fraction"],
        device=model.device,
    )

# 早停和最佳模型保存
best_reward = -float('inf')
patience = 200
no_improve_count = 0

# 记录变量
ep_rewards = []
ep_guided = []  # reward curves can separate MapGuide episodes from actor episodes
ep_exploration_noise = []
episode_stages = []
episode_delay_weights = []
episode_qos_weights = []
episode_stall_penalties = []
episode_boundary_penalties = []
current_curriculum_stage = None
location = np.zeros([3, world.uav_num])

print(f"开始训练，探索策略: {exploration_strategy}")
print(f"初始探索噪声: {max_exploration}, 最小探索噪声: {min_exploration}")

# 主训练循环
for episode in tqdm(range(1, total_episode+1), ascii=True, unit='episodes'):
    t3 = time.time()
    curriculum_state = (
        curriculum.state_for_episode(episode) if curriculum is not None else None
    )
    if curriculum_state is None:
        curriculum_state = {
            "stage": 3,
            "stage_episode": episode,
            "stage_length": total_episode,
            "stage_progress": episode / float(total_episode),
            "delay_weight": 1.0,
            "qos_weight": 1.0,
            "stall_penalty_s": 0.0,
            "boundary_event_penalty_s": 0.0,
        }
    else:
        curriculum_state = curriculum_state.as_dict()
    stage_number = int(curriculum_state["stage"])
    if curriculum is not None and stage_number != current_curriculum_stage:
        if current_curriculum_stage is not None:
            model.save(f"stage{current_curriculum_stage}_final", model_path)
            print(
                f"Curriculum stage {current_curriculum_stage} complete; "
                f"starting stage {stage_number} at episode {episode}",
                flush=True,
            )
            replay_buffer = make_replay_buffer()
            best_reward = -float("inf")
            no_improve_count = 0
        current_curriculum_stage = stage_number
    world.configure_reward_curriculum(
        delay_weight=curriculum_state["delay_weight"],
        qos_weight=curriculum_state["qos_weight"],
        stall_penalty_s=curriculum_state["stall_penalty_s"],
        boundary_event_penalty_s=curriculum_state["boundary_event_penalty_s"],
    )
    episode_stages.append(stage_number)
    episode_delay_weights.append(float(curriculum_state["delay_weight"]))
    episode_qos_weights.append(float(curriculum_state["qos_weight"]))
    episode_stall_penalties.append(float(curriculum_state["stall_penalty_s"]))
    episode_boundary_penalties.append(
        float(curriculum_state["boundary_event_penalty_s"])
    )
    s, t = world.reset()
    demo_actor = (AStarTeacher(world, teacher_positions) if args.teacher == "astar" and teacher_positions is not None
                  else MapGuide(world, use_a2g=not args.a2g_blind))
    # Whole demonstration episodes avoid a guide silently repairing actor mistakes.
    guide_probability = (linear_decay(args.guide_prob, episode - 1, guided_warmup_episodes, floor=args.guide_min_prob)
                         if exploration_strategy == "guided" else 0.0)
    guided_episode = np.random.random() < guide_probability
    model.bc_weight = linear_decay(
        args.bc_weight, episode - 1, args.bc_decay_episodes,
        floor=args.bc_min_weight)
    fly_dis = 0.0
    data_total = 0.0
    
    
    # 重置OU噪声
    if exploration_strategy == "ou_noise":
        ou_noise.reset()
    
    # 记录初始位置
    for i, uav in enumerate(world.UAVs):
        location[0][i] = uav.x
        location[1][i] = uav.y
        location[2][i] = uav.h
    sum_reward = 0
    sum_fly_v = 0
    done = False
    step_count = 0
    angle_noise_sum = distance_noise_sum = 0.0
    guidance_steps = 0
    
    while not done:
        step_count += 1
        
        # 选择动作和探索策略
        target_distance = np.linalg.norm(np.array([world.UAVs[0].x, world.UAVs[0].y]) - world.target_loc)
        angle_start = (
            0.3
            if args.exploration_angle_start_rad is None
            else float(args.exploration_angle_start_rad)
        )
        angle_end = (
            0.05
            if args.exploration_angle_end_rad is None
            else float(args.exploration_angle_end_rad)
        )
        speed_start = (
            None
            if args.exploration_speed_start_mps is None
            else float(args.exploration_speed_start_mps)
            / float(PROTOCOL.speed_max_mps)
        )
        speed_end = (
            None
            if args.exploration_speed_end_mps is None
            else float(args.exploration_speed_end_mps)
            / float(PROTOCOL.speed_max_mps)
        )
        angle_noise, distance_noise = exploration_scales(
            episode,
            total_episode,
            target_distance,
            angle_start=angle_start,
            angle_end=angle_end,
            distance_start=0.05 if speed_start is None else speed_start,
            distance_end=0.01 if speed_end is None else speed_end,
            decay_fraction=float(args.exploration_decay_fraction),
            boost=(
                1.0
                if stagnation_boost is None
                else float(stagnation_boost.multiplier)
            ),
        )
        if FINAL_PROTOCOL:
            distance_noise *= PROTOCOL.speed_max_mps

        if exploration_strategy == "icc_adaptive":
            if not FINAL_PROTOCOL:
                raise RuntimeError(
                    "icc_adaptive exploration requires the final action protocol"
                )
            base_noise = explorer.get_noise()
            current_noise = distance_based_exploration(
                [world.UAVs[0].x, world.UAVs[0].y],
                world.target_loc,
                base_noise,
            )
            a = model.select_action(s) + sample_final_action_noise(
                current_noise,
                max_speed_mps=float(PROTOCOL.speed_max_mps),
            )
            angle_noise = current_noise
            distance_noise = current_noise * float(
                PROTOCOL.speed_max_mps
            )
        elif exploration_strategy == "guided":
            if guided_episode:
                guidance_steps += 1
                # Demonstrations must be clean teacher trajectories. Exploration
                # noise belongs only to actor-controlled episodes.
                a = demonstration_action(world, demo_actor, args.teacher)
            else:
                a = model.select_action(s) + np.random.normal(
                    0, policy_noise(angle_noise, distance_noise), size=a_dim
                )
            current_noise = angle_noise
        elif exploration_strategy == "adaptive":
            current_noise = explorer.get_noise()
            current_noise = min(current_noise, angle_noise)
            a = model.select_action(s) + np.random.normal(0, [current_noise, distance_noise], size=a_dim)

        elif exploration_strategy == "scheduled_adaptive":
            current_noise = angle_noise
            a = model.select_action(s) + np.random.normal(
                0, policy_noise(angle_noise, distance_noise), size=a_dim
            )
            
        elif exploration_strategy == "ou_noise":
            noise = ou_noise.sample() * policy_noise(angle_noise, distance_noise)
            a = model.select_action(s) + noise
            current_noise = expl_noise
            
        elif exploration_strategy == "epsilon_greedy":
            epsilon = max(min_exploration, max_exploration * (1 - episode / total_episode))
            a = epsilon_greedy_exploration(
                model, s, epsilon, max_action, final_order=FINAL_PROTOCOL
            )
            current_noise = epsilon
            
        else:  # 线性衰减
            current_noise = max(min_exploration, max_exploration * (1 - episode / total_episode))
            a = model.select_action(s) + np.random.normal(
                0, policy_noise(angle_noise, distance_noise), size=a_dim
            )
        
        # 动作裁剪
        a = np.clip(a, min_action, max_action)
        a = model.project_action_feasibility(s, a)
        angle_noise_sum += angle_noise
        distance_noise_sum += distance_noise
        
        selected_speed = a[0] if FINAL_PROTOCOL else a[1]
        fly_dis += selected_speed * delta_t if FINAL_PROTOCOL else selected_speed
        sum_fly_v += (
            selected_speed if FINAL_PROTOCOL
            else selected_speed * 100 / delta_t
        )
        
        previous_a2g_snr_db = float(world.current_a2g_snr)
        s_, r, done, t, terminal = world.step_inside(a, s, t)
        r += apply_training_reward_shaping(
            world,
            training_reward_config,
            previous_a2g_snr_db=previous_a2g_snr_db,
        )
        sum_reward += r
        data_total += world.last_uploaded_data
        replay_buffer.add(s, a, r, s_, replay_terminal_mask(done), demo=guided_episode)
        
        # 训练模型
        if replay_buffer.total_size > train_memory_size and step_count % train_freq == 0:
            model.train(replay_buffer)
        
        s = s_
        
        # 记录位置
    print("Reward_per_Episode:",sum_reward,"Data_Volume:",data_total)
    
    
    # 更新探索策略
    if exploration_strategy in ("adaptive", "icc_adaptive"):
        explorer.update(sum_reward)
        current_noise = explorer.get_noise()
    elif exploration_strategy == "scheduled_adaptive":
        stagnation_boost.update(sum_reward)
        current_noise = float(angle_noise)
    elif exploration_strategy == "ou_noise":
        expl_noise = max(min_exploration, expl_noise * 0.9995)
        current_noise = expl_noise
    
    # 记录和保存
    ep_rewards.append(sum_reward)
    ep_guided.append(bool(guided_episode))
    ep_exploration_noise.append(current_noise)
    if episode %50 == 0 and episode >0:
        model.save(episode,model_path)
    
    # 早停检查
    if sum_reward > best_reward:
        best_reward = sum_reward
        model.save("best", model_path)
        no_improve_count = 0
    else:
        no_improve_count += 1
    
    # 记录到tensorboard
    writer.add_scalar('total_reward', sum_reward, episode)
    writer.add_scalar('total_reward_by_source/' + ('mapguide' if guided_episode else 'actor'), sum_reward, episode)
    writer.add_scalar('exploration_noise', current_noise, episode)
    writer.add_scalar('average_speed', sum_fly_v/max(t, 1), episode)
    writer.add_scalar('path_efficiency', 
                     np.linalg.norm(np.array(end_loc) - np.array(ini_loc)) / max(fly_dis, 1e-6), 
                     episode)
    log_reward_terms(writer, world.reward_summary(), episode)
    if episode % args.eval_interval == 0 or episode == total_episode:
        eval_world = _build_world(eval_context)
        apply_world_reward_profile(eval_world, args.reward_profile)
        report, _ = rollout(eval_context, eval_world, model.select_action)
        eval_history.append({"episode": episode, **{k: report[k] for k in (
            "success", "termination_reason", "visited_inspection_points", "uploaded_mb",
            "task_time_s", "transmission_delay_s", "outage_time_s",
            "total_outage_time_s", "total_return",
            "boundary_violations", "stall_steps", "max_stall_run",
            "mean_g2a_outage_probability", "high_outage_time_fraction",
            "outage_region_distance_m", "upload_active_time_s",
            "mean_upload_rate_mb_s", "median_upload_rate_mb_s",
            "p10_upload_rate_mb_s", "p90_upload_rate_mb_s",
            "high_rate_upload_time_fraction",
            "mean_upload_a2g_snr_db",
            "mean_upload_g2a_outage_probability")},
            "curriculum_stage": stage_number,
            "curriculum": curriculum_state})
        writer.add_scalar('eval/success', float(report["success"]), episode)
        writer.add_scalar('eval/visited_inspection_points', report["visited_inspection_points"], episode)
        writer.add_scalar('eval/objective_s', report["task_time_s"] + report["transmission_delay_s"], episode)
        writer.add_scalar('eval/outage_time', report["outage_time_s"], episode)
        writer.add_scalar('eval/boundary_collisions', report["boundary_violations"], episode)
        writer.add_scalar('eval/max_stall_run', report["max_stall_run"], episode)
        current_selection_key = selection_key(
            report,
            args.objective_w1,
            args.objective_w2,
        )
        new_best = stage_number == 3 and (
            eval_best_report is None
            or current_selection_key
            < selection_key(
                eval_best_report,
                args.objective_w1,
                args.objective_w2,
            )
        )
        if new_best:
            eval_best_report = {**report, "episode": episode}
            model.save("eval_best", model_path)
            best_policy_snapshot = model.snapshot_policy()
        elif (
            args.rollback_on_regression
            and best_policy_snapshot is not None
            and current_selection_key
            > selection_key(
                eval_best_report,
                args.objective_w1,
                args.objective_w2,
            )
        ):
            model.restore_policy(best_policy_snapshot)
            rollback_events.append(
                {
                    "episode": episode,
                    "restored_best_episode": eval_best_report["episode"],
                }
            )
        (output_paths["root"] / "eval_history.json").write_text(json.dumps(
            {
                "eval_best": (
                    {
                        k: v
                        for k, v in eval_best_report.items()
                        if k not in ("visits", "reward_terms", "map_hashes")
                    }
                    if eval_best_report is not None else None
                ),
                "history": eval_history,
            },
            indent=2,
            ensure_ascii=False,
        ), encoding="utf-8")
    writer.add_scalar('episode/min_target_distance', world.min_target_distance, episode)
    writer.add_scalar('episode/outage_time', world.max_contiguous_outage_s, episode)
    writer.add_scalar('episode/total_outage_time', world.out_time, episode)
    writer.add_scalar('episode/visited_inspection_points', world.Traverse_order, episode)
    writer.add_scalar('episode/boundary_collisions', world.fa, episode)
    writer.add_scalar('episode/stall_steps', world.stall_steps, episode)
    writer.add_scalar('episode/max_stall_run', world.max_stall_run, episode)
    writer.add_scalar('exploration/angle_std_mean', angle_noise_sum / step_count, episode)
    writer.add_scalar('exploration/distance_std_mean', distance_noise_sum / step_count, episode)
    writer.add_scalar('exploration/guidance_fraction', guidance_steps / step_count, episode)
    writer.add_scalar('exploration/guide_probability', guide_probability, episode)
    writer.add_scalar('training/bc_weight', model.bc_weight, episode)
    writer.add_scalar('training/online_buffer_size', replay_buffer.size, episode)
    writer.add_scalar('training/demo_buffer_size', replay_buffer.demo_size, episode)
    writer.add_scalar('training/demo_fraction', replay_buffer.demo_fraction, episode)
    writer.add_scalar('training/critic_updates', model.q_iteration, episode)
    writer.add_scalar('training/actor_updates', model.a_iteration, episode)
    writer.add_scalar(
        'training/navigation_anchor_loss',
        getattr(model, 'navigation_anchor_loss', 0.0),
        episode,
    )
    writer.add_scalar(
        'training/navigation_anchor_weight',
        getattr(model, 'navigation_anchor_weight', 0.0),
        episode,
    )
    writer.add_scalar('curriculum/stage', stage_number, episode)
    writer.add_scalar('curriculum/delay_weight', curriculum_state["delay_weight"], episode)
    writer.add_scalar('curriculum/qos_weight', curriculum_state["qos_weight"], episode)
    writer.add_scalar('curriculum/stall_penalty_s', curriculum_state["stall_penalty_s"], episode)
    writer.add_scalar(
        'curriculum/boundary_event_penalty_s',
        curriculum_state["boundary_event_penalty_s"],
        episode,
    )
    
    if episode % 50 == 0:
        model.save(episode, model_path)
        print(f'Episode: {episode}, Epoch: {t}, Reward: {sum_reward:.4f}, '
              f'Noise: {current_noise:.4f}, Best: {best_reward:.4f}')
    
    # 早停
    # if no_improve_count > patience:
    #     print(f"早停于episode {episode}, 最佳奖励: {best_reward:.4f}")
    #     break

# 绘制结果
def get_moving_average(mylist, N):
    if len(mylist) < N:
        return mylist
    cumsum, moving_aves = [0], []
    for i, x in enumerate(mylist, 1):
        cumsum.append(cumsum[i - 1] + x)
        if i >= N:
            moving_ave = (cumsum[i] - cumsum[i - N]) / N
            moving_aves.append(moving_ave)
    return moving_aves

# 奖励曲线
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))

ax1.plot(range(len(ep_rewards)), ep_rewards, alpha=0.6, label='Episode Reward')
N = min(200, len(ep_rewards) // 4)
if N > 0:
    return_mov_avg = get_moving_average(ep_rewards, N)
    ax1.plot(np.arange(len(return_mov_avg)) + N, return_mov_avg, 'r-', 
             linewidth=3, label=f'Moving Average ({N})')
ax1.set_xlabel('Episode')
ax1.set_ylabel('Reward')
ax1.set_title('Training Reward Curve')
ax1.legend()
ax1.grid()

# 探索噪声曲线
ax2.plot(range(len(ep_exploration_noise)), ep_exploration_noise, 'g-', linewidth=2)
ax2.set_xlabel('Episode')
ax2.set_ylabel('Exploration Noise')
ax2.set_title('Exploration Noise Decay')
ax2.grid()

plt.tight_layout()
plt.savefig(output_paths["root"] / 'training_results.jpg', dpi=300, bbox_inches='tight')
plt.close()

# 保存数据
if len(ep_rewards) > 200:
    return_mov_avg = get_moving_average(ep_rewards, 200)
    np.savez(output_paths["root"] / 'UAV_TD3_improved', return_mov_avg=return_mov_avg, 
             ep_rewards=ep_rewards, ep_guided=ep_guided, exploration_noise=ep_exploration_noise)
    np.savez(
        output_paths["root"] / "training_history.npz",
        episode_rewards=np.asarray(ep_rewards),
        episode_guided=np.asarray(ep_guided, dtype=bool),
        exploration_noise=np.asarray(ep_exploration_noise),
        return_moving_average=np.asarray(return_mov_avg),
        curriculum_stage=np.asarray(episode_stages),
        curriculum_delay_weight=np.asarray(episode_delay_weights),
        curriculum_qos_weight=np.asarray(episode_qos_weights),
        curriculum_stall_penalty_s=np.asarray(episode_stall_penalties),
        curriculum_boundary_event_penalty_s=np.asarray(
            episode_boundary_penalties
        ),
        rollback_event_episode=np.asarray(
            [item["episode"] for item in rollback_events],
            dtype=int,
        ),
        rollback_restored_episode=np.asarray(
            [item["restored_best_episode"] for item in rollback_events],
            dtype=int,
        ),
    )
else:
    np.savez(output_paths["root"] / 'UAV_TD3_improved', ep_rewards=ep_rewards, ep_guided=ep_guided, 
             exploration_noise=ep_exploration_noise)
    np.savez(
        output_paths["root"] / "training_history.npz",
        episode_rewards=np.asarray(ep_rewards),
        episode_guided=np.asarray(ep_guided, dtype=bool),
        exploration_noise=np.asarray(ep_exploration_noise),
        curriculum_stage=np.asarray(episode_stages),
        curriculum_delay_weight=np.asarray(episode_delay_weights),
        curriculum_qos_weight=np.asarray(episode_qos_weights),
        curriculum_stall_penalty_s=np.asarray(episode_stall_penalties),
        curriculum_boundary_event_penalty_s=np.asarray(
            episode_boundary_penalties
        ),
        rollback_event_episode=np.asarray(
            [item["episode"] for item in rollback_events],
            dtype=int,
        ),
        rollback_restored_episode=np.asarray(
            [item["restored_best_episode"] for item in rollback_events],
            dtype=int,
        ),
    )

writer.close()
print("训练数据已保存到 UAV_TD3_improved.npz")
print(f"最佳模型奖励: {best_reward:.4f}")
