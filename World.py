from entity import UAV, User
import numpy as np
import os
import sys
import math
import copy
import time
from fixed_radio_maps import FixedRadioMaps
from numpy import linalg as LA
from rural_world import Rural_world
from evaluation_protocol import (
    CONTIGUOUS_OUTAGE_MODE,
    DEFAULT_BANDWIDTH_MHZ,
    data_rate_mb_s,
    update_probability_weighted_contiguous_outage,
)
from simulation_protocol import runtime_protocol
from simulation_protocol_v16_config import (
    PROTOCOL_VERSION as ICC_POSITIVE_PROGRESS_PROTOCOL_VERSION,
)


class World(object):
    PROGRESS_SCHEMA = "signed_endpoint_distance_v1"
    ICC_PROGRESS_SCHEMA = "icc_positive_net_progress_m_v1"
    # Reward terms are designed in seconds of the objective T + tau, then
    # scaled once by REWARD_SCALE so returns stay in a critic-friendly range.
    REWARD_SCALE = 0.01
    UPLOAD_LEG_REWARD = 10.0   # earned in full when one leg's payload is cleared
    ARRIVAL_REWARD = 50.0      # reaching a waypoint with its upload complete
    COMPLETION_REWARD = 200.0
    INFEASIBLE_PENALTY = 1000.0  # QoS violation, timeout, or early arrival
    QOS_VIOLATION_PENALTY = 1000.0
    FEASIBLE_COMPLETION_REWARD = 2000.0
    INFEASIBLE_COMPLETION_PENALTY = 2000.0
    BOUNDARY_SCALE = 100.0
    BOUNDARY_EVENT_PENALTY_S = 2.0
    BOUNDARY_SOFT_MARGIN_M = 50.0
    BOUNDARY_SOFT_PENALTY_S = 2.0
    PROGRESS_WEIGHT = 2.0  # full-speed approach nets +dt per slot, hovering -dt
    PROGRESS_SPEED_WEIGHT = 0.0
    # Variants: baseline = absolute heading; A = target-relative heading;
    # AB = legacy target-frame ring extrema (14D);
    # paper_lookahead = configurable dual-map path-summary directions (12D).
    # The historical default remains J=8 and L=5.
    VARIANTS = ("baseline", "A", "AB", "paper_lookahead")
    BASE_STATE_DIM = 8
    NEIGHBOR_DIRECTIONS = 8
    MAP_GUIDANCE_FEATURE_DIM = 6
    PAPER_LOOKAHEAD_FEATURE_DIM = 4
    PAPER_LOOKAHEAD_SAMPLES = 5
    G2A_BS_STATE_DIM = 4
    G2A_SECTOR_STATE_DIM = 12
    STALL_DISTANCE = 1e-3  # slots moving less than this count as motionless
    QOS_ENFORCEMENT_MODES = ("hard", "continue")
    ARRIVAL_MODES = ("segment", "endpoint")

    def __init__(self, length=10, width=10, uav_num=1, user_num=10,dist_max=0.10,
                 delta_t=0.5,t=200, uav_h=1,
                 data_size = 250, data_sizes=None, outage_max_s=100.0,
                 ini_loc=[10.93,4.4],end_loc=[15.5,18.8],
                 users_name='Users.txt'
                 ,BS_loc=[],
                 traverse_sequence=[], variant="baseline", a2g_blind=False,
                 map_neighborhood_steps=1,
                 objective_w1=0.5, objective_w2=0.5, state_outage_max_s=None,
                 outage_probability_threshold=0.5, qos_enforcement="hard",
                 bandwidth_mhz=DEFAULT_BANDWIDTH_MHZ,
                 data_rate_in_mb=True, protocol_mode="legacy",
                 map_directory=None, fading_seed=None,
                 allow_budget_override=False,
                 g2a_sector_override=None,
                 g2a_bs_control=False,
                 progress_weight=None,
                 progress_speed_weight=None,
                 boundary_scale=None,
                 arrival_reward=None,
                 completion_reward=None,
                 infeasible_penalty=None,
                 qos_violation_penalty=None,
                 feasible_completion_reward=None,
                 infeasible_completion_penalty=None,
                 acceptance_radius_override_m=None,
                 arrival_mode="segment",
                 allow_incomplete_inspection_progress=False,
                 lookahead_enabled=None,
                 lookahead_directions=None,
                 lookahead_samples=None):
        if variant not in self.VARIANTS:
            raise ValueError(f"unknown variant {variant!r}; expected one of {self.VARIANTS}")
        if qos_enforcement not in self.QOS_ENFORCEMENT_MODES:
            raise ValueError(
                f"unknown qos_enforcement {qos_enforcement!r}; "
                f"expected one of {self.QOS_ENFORCEMENT_MODES}"
            )
        if protocol_mode not in ("legacy", "final"):
            raise ValueError("protocol_mode must be 'legacy' or 'final'")
        self.protocol_mode = protocol_mode
        self.allow_incomplete_inspection_progress = bool(
            allow_incomplete_inspection_progress
        )
        self.final_protocol = (
            runtime_protocol(map_directory)
            if protocol_mode == "final"
            else None
        )
        self.icc_positive_progress = bool(
            self.final_protocol is not None
            and self.final_protocol.version
            == ICC_POSITIVE_PROGRESS_PROTOCOL_VERSION
        )
        self.progress_schema = (
            self.ICC_PROGRESS_SCHEMA
            if self.icc_positive_progress
            else self.PROGRESS_SCHEMA
        )
        self._initial_g2a_sector_override = g2a_sector_override
        self.g2a_sector_override = g2a_sector_override
        self.g2a_bs_control = bool(g2a_bs_control)
        if self.g2a_bs_control and protocol_mode != "final":
            raise ValueError(
                "explicit G2A BS control requires the final protocol"
            )
        if (
            self.g2a_bs_control
            and self._initial_g2a_sector_override is not None
        ):
            raise ValueError(
                "g2a_sector_override is incompatible with learned G2A "
                "BS control"
            )
        if protocol_mode == "final" and qos_enforcement != "continue":
            raise ValueError("the frozen final protocol requires qos_enforcement='continue'")
        self.variant = variant
        self.qos_enforcement = qos_enforcement
        self.contiguous_outage_mode = (
            CONTIGUOUS_OUTAGE_MODE
            if protocol_mode == "final"
            else "binary_threshold_slots"
        )
        self.paper_lookahead = variant == "paper_lookahead"
        self.relative_heading = variant in ("A", "AB", "paper_lookahead")
        self.map_neighborhood = variant in ("AB", "paper_lookahead")
        self.map_neighborhood_steps = int(map_neighborhood_steps)
        if self.map_neighborhood_steps <= 0:
            raise ValueError("map_neighborhood_steps must be positive")
        lookahead_options_supplied = any(
            value is not None
            for value in (
                lookahead_enabled,
                lookahead_directions,
                lookahead_samples,
            )
        )
        if self.paper_lookahead:
            self.lookahead_enabled = (
                True
                if lookahead_enabled is None
                else bool(lookahead_enabled)
            )
            self.lookahead_directions = int(
                self.NEIGHBOR_DIRECTIONS
                if lookahead_directions is None
                else lookahead_directions
            )
            self.lookahead_samples = int(
                self.map_neighborhood_steps
                if lookahead_samples is None
                else lookahead_samples
            )
            if self.lookahead_directions <= 0:
                raise ValueError(
                    "lookahead_directions must be positive"
                )
            if self.lookahead_samples <= 0:
                raise ValueError("lookahead_samples must be positive")
            # Keep the legacy attribute aligned with the effective paper
            # lookahead sample count.
            self.map_neighborhood_steps = self.lookahead_samples
        else:
            if lookahead_options_supplied:
                raise ValueError(
                    "lookahead options require variant='paper_lookahead'"
                )
            self.lookahead_enabled = False
            self.lookahead_directions = None
            self.lookahead_samples = None
        if self.paper_lookahead and protocol_mode != "final":
            raise ValueError("paper_lookahead requires the final protocol")
        # Weighted objective w1*T + w2*tau; (0.5, 0.5) reproduces the legacy
        # equal-weight reward exactly because both per-slot terms scale by 2*w.
        self.objective_w1 = float(objective_w1)
        self.objective_w2 = float(objective_w2)
        if self.objective_w1 < 0 or self.objective_w2 < 0:
            raise ValueError("objective weights must be non-negative")
        self.outage_probability_threshold = float(outage_probability_threshold)
        if not 0.0 < self.outage_probability_threshold <= 1.0:
            raise ValueError("outage_probability_threshold must be in (0, 1]")
        self.a2g_blind = bool(a2g_blind)
        # Baselines whose published input does not include an A2G uplink map
        # receive no A2G-rate-shaped positive reward.
        # The isolated ICC-progress branch unifies rewards across all four
        # learners.  DRM-HO keeps its A2G-aware state, but its A2G-specific
        # reward and upload-leg bonus are disabled in that protocol.
        self.reward_a2g_aware = bool(
            not self.a2g_blind and not self.icc_positive_progress
        )
        if (
            self.a2g_blind
            and self.map_neighborhood
            and not self.paper_lookahead
        ):
            raise ValueError(
                "a2g_blind is not supported with a map-lookahead variant"
            )
        self.state_dim = (
            self.BASE_STATE_DIM
            - (
                1
                if self.a2g_blind and not self.paper_lookahead
                else 0
            )
            + (
                self.MAP_GUIDANCE_FEATURE_DIM
                if self.variant == "AB"
                else self.PAPER_LOOKAHEAD_FEATURE_DIM
                if self.paper_lookahead
                else 0
            )
            + (
                self.G2A_BS_STATE_DIM
                if self.g2a_bs_control
                else 0
            )
        )
        self.length = length # 区域大小
        self.width = width
        if progress_weight is not None:
            self.PROGRESS_WEIGHT = float(progress_weight)
        if progress_speed_weight is not None:
            self.PROGRESS_SPEED_WEIGHT = float(progress_speed_weight)
        if not 0.0 <= self.PROGRESS_SPEED_WEIGHT <= 1.0:
            raise ValueError("progress_speed_weight must be in [0, 1]")
        if boundary_scale is not None:
            self.BOUNDARY_SCALE = float(boundary_scale)
        if arrival_reward is not None:
            self.ARRIVAL_REWARD = float(arrival_reward)
        if completion_reward is not None:
            self.COMPLETION_REWARD = float(completion_reward)
        if infeasible_penalty is not None:
            self.INFEASIBLE_PENALTY = float(infeasible_penalty)
        if qos_violation_penalty is not None:
            self.QOS_VIOLATION_PENALTY = float(qos_violation_penalty)
        if feasible_completion_reward is not None:
            self.FEASIBLE_COMPLETION_REWARD = float(
                feasible_completion_reward
            )
        if infeasible_completion_penalty is not None:
            self.INFEASIBLE_COMPLETION_PENALTY = float(
                infeasible_completion_penalty
            )
        self.uav_num = uav_num  # 总的无人机数目
        if arrival_mode not in self.ARRIVAL_MODES:
            raise ValueError(
                f"unknown arrival_mode {arrival_mode!r}; "
                f"expected one of {self.ARRIVAL_MODES}"
            )
        self.arrival_mode = arrival_mode
        self.users_path = users_name # 用户位置存储路径
        self.user_num = user_num  # 用户数目
        self.Users = []
        self.UAVs = []
        self.T = t # 时间步
        self.t = 0
        self.max_x = length # 区域边界
        self.min_x = 0
        self.max_y = width
        self.min_y = 0
        self.uav_h = uav_h  # 无人机飞行高度
        self.dist_max = dist_max # max flying distance m
        self.delta_T = delta_t # 时隙长度
        self.fa = 0.0  # 出界
        self.r = 0.0  # 奖励
        self.reward_term_totals = self._empty_reward_terms()
        self.delay_reward_weight = 1.0
        self.qos_reward_weight = 1.0
        self.stall_penalty_s = 0.0
        self.boundary_event_penalty_s = 0.0
        self.terminal = False
        self.total_engy = 0.0
        # ``out_time`` is retained as whole-mission expected outage exposure.
        # The hard QoS ledger is the probability-weighted duration since the
        # most recent stable slot.
        self.out_time = 0.0
        self.current_contiguous_outage_s = 0.0
        self.max_contiguous_outage_s = 0.0
        self.qos_violated = False
        self.outage_max_s = outage_max_s
        # Training and deployment normally share one budget.  A separate state
        # scale can keep the current probability-weighted continuous-outage
        # observation fixed during post-hoc evaluation under another cutoff.
        self.state_outage_max_s = (
            outage_max_s if state_outage_max_s is None else float(state_outage_max_s)
        )
        self.NON_COMM_PENALTY = -5 # 不满足通信阈值的惩罚
        self.NON_COVER_PENALTY = -10 # 不满足覆盖阈值的惩罚
        
        self.Engy_w = 0.05

        self.initial_loc = ini_loc # 起点
        self.end_loc = end_loc # 终点
        self.distance = 0.5 # m
        self.SIR_THRESHOLD_COMM = 3 # dB 通信阈值
        self.SIR_THRESHOLD_COVER = 2 # dB 通信阈值
        self.data_size_ini = data_size # 每个巡检点的数据量
        self.data_size = self.data_size_ini  # 每个巡检点的数据量
        self.data_sizes = data_sizes
        self.current_payload = 0.0
        self.data_rate = 0
        self.last_uploaded_data = 0.0
        self.BandWidth = float(bandwidth_mhz)
        if self.BandWidth <= 0.0:
            raise ValueError("bandwidth_mhz must be positive")
        self.data_rate_in_mb = bool(data_rate_in_mb)
        self.data_rate_divisor = 8.0 if self.data_rate_in_mb else 1.0
        if self.protocol_mode == "final":
            from journal.final_radio_maps import FinalRadioMaps

            protocol = self.final_protocol
            if not np.isclose(self.length, protocol.world_length):
                raise ValueError("final World length disagrees with the frozen protocol")
            if not np.isclose(self.width, protocol.world_length):
                raise ValueError("final World width disagrees with the frozen protocol")
            if not np.isclose(self.delta_T, protocol.delta_t_s):
                raise ValueError("final World delta_t disagrees with the frozen protocol")
            if not 0.0 < self.dist_max <= protocol.world_speed_max + 1e-12:
                raise ValueError("final World dist_max exceeds one legal 0.1 s move")
            if not np.isclose(self.uav_h, protocol.uav_altitude_m / 100.0):
                raise ValueError("final World UAV height disagrees with the frozen protocol")
            if not np.isclose(self.BandWidth, protocol.bandwidth_mhz):
                raise ValueError("final World bandwidth disagrees with the frozen protocol")
            self.radio_maps = FinalRadioMaps(protocol.map_directory)
            self.a2g_snr_min = float(np.min(self.radio_maps.a2g_mean_snr_db_grid))
            self.a2g_snr_max = float(np.max(self.radio_maps.a2g_mean_snr_db_grid))
            self.fading_rng = np.random.default_rng(
                protocol.training_seed if fading_seed is None else int(fading_seed)
            )
            self.SIR_THRESHOLD_COMM = float(protocol.g2a_sinr_threshold_db)
            acceptance_radius_m = float(protocol.acceptance_radius_m)
            if acceptance_radius_override_m is not None:
                acceptance_radius_m = float(acceptance_radius_override_m)
            if acceptance_radius_m <= 0.0:
                raise ValueError("acceptance radius must be positive")
            self.acceptance_radius_m = acceptance_radius_m
            self.distance = acceptance_radius_m / 100.0
            if not np.isclose(
                self.outage_probability_threshold,
                protocol.outage_probability_threshold,
            ):
                raise ValueError(
                    "final World outage probability threshold disagrees with the frozen protocol"
                )
            self.outage_max_s = float(outage_max_s)
            if (
                not allow_budget_override
                and not np.isclose(self.outage_max_s, protocol.outage_budget_s)
            ):
                raise ValueError("final World outage budget disagrees with the frozen protocol")
            self.boundary_clip_count = 0
        else:
            self.fading_rng = None
            self.radio_maps = FixedRadioMaps('results/datas')
            self.a2g_snr_min = float(self.radio_maps.a2g_snr.min())
            self.a2g_snr_max = float(self.radio_maps.a2g_snr.max())
        self.current_a2g_snr = 0.0
        self.current_g2a_sinr = 0.0
        self.current_g2a_outage_probability = 0.0
        self.current_g2a_sector = (
            None
            if self._initial_g2a_sector_override is None
            else int(self._initial_g2a_sector_override)
        )
        self.current_g2a_bs = None
        self.g2a_bs_override = None
        self.g2a_handover_count = 0
        self.lookahead_query_count = 0
        self.last_lookahead_stats = self._disabled_lookahead_stats()
        self.g2a_selected_bs_counts = np.zeros(
            self.G2A_BS_STATE_DIM,
            dtype=int,
        )
        self.g2a_selected_sector_counts = np.zeros(
            self.G2A_SECTOR_STATE_DIM,
            dtype=int,
        )
        self.last_executed_speed_mps = 0.0
        self.last_upload_margin_s = None
        self._boundary_soft_penalty_s = 0.0
        self.transmit = False # 是否完成数据传输
        self.trans_delay_start = 0
        self.trans_delay_end = self.T
        self.trans_delay = 0
        
        self.Traverse = traverse_sequence # 巡检点序列
        self.Traverse_order = 0 # 巡检点序列索引
        
        # =============Define the GT Distribution=======================
        
        self.GT_loc = BS_loc # 用户位置
        self.set_users()
        if self.data_sizes is None:
            self.data_sizes = np.full(len(self.Users), float(self.data_size_ini))
        else:
            self.data_sizes = np.asarray(self.data_sizes, dtype=float)
            if len(self.data_sizes) != len(self.Users):
                raise ValueError("data_sizes must provide one payload for each inspection user")
        self.max_payload = max(float(np.max(self.data_sizes)), 1.0)
        self.target = self.Users[self.Traverse[self.Traverse_order]-1]
        self.target_loc = np.array([self.target.x, self.target.y])  # 目标位置
        self.target_dis = LA.norm(self.initial_loc - self.target_loc) # 距离目标的距离
        self.min_target_distance = self.target_dis
        self.target_pre_loc = np.array([self.initial_loc[0],self.initial_loc[1]]) #上一个目标的位置，初始为起点
        
        
        if self.protocol_mode == "final":
            self.urban_world = None
            self.HeightMapMatrix = None
        else:
            self.urban_world = Rural_world(self.GT_loc)
            self.HeightMapMatrix = self.urban_world.Buliding_construct()
        

    def set_users(self):
        self.Users =[]
        if os.path.exists(self.users_path): # 读写文件 # 读入用户位置
            f = open(self.users_path, 'r')
            if f:
                user_loc = f.readline()
                user_loc = user_loc.split(' ')
                self.Users.append(User(float(user_loc[0]), float(user_loc[1]),float(user_loc[2])))
                # self.GT_loc[len(self.Users) - 1] = np.array(
                #     [float(user_loc[0]), float(user_loc[1]), float(user_loc[2])])
                while user_loc:
                    user_loc = f.readline()
                    if user_loc:
                        user_loc = user_loc.split(' ')
                        self.Users.append(User(float(user_loc[0]), float(user_loc[1]),float(user_loc[2])))
                        # self.GT_loc[len(self.Users) - 1] = np.array([float(user_loc[0]), float(user_loc[1]), float(user_loc[2])])
                f.close()
        else:
           assert False, "Users file not found: " + self.users_path

    def payload_for_user(self, user_index):
        return float(self.data_sizes[user_index - 1])

    def reset_target(self):
        self.Traverse_order = 0
        self.target = self.Users[self.Traverse[self.Traverse_order]-1]
        self.target_loc = np.array([self.target.x, self.target.y])  # 目标位置
        self.target_dis = LA.norm(self.initial_loc - self.target_loc) # 距离目标的距离
        self.min_target_distance = self.target_dis
        self.target_pre_loc = np.array([self.initial_loc[0],self.initial_loc[1]]) #上一个目标的位置，初始为起点
        
    # 重置位置，各种时间清0
    def reset(self):
        if self.protocol_mode == "final":
            return self._reset_final()
        self.reset_target()
        self.set_uavs_loc()
        self.terminal = False
        self.stall_steps = 0
        self.max_stall_run = 0
        self._stall_run = 0
        self.trans_delay_start = 0
        self.trans_delay_end = self.T
        self.trans_delay = 0
        self.data_size = 0
        self.last_uploaded_data = 0.0
        self.transmit = True  
        self.t = 0
        self.fa = 0
        self.out_time = 0
        self.current_contiguous_outage_s = 0.0
        self.max_contiguous_outage_s = 0.0
        self.qos_violated = False
        self.total_engy = 0.0
        self.reward_term_totals = self._empty_reward_terms()
        initial_location = np.array([[self.UAVs[0].x, self.UAVs[0].y]])
        self.current_a2g_snr = self.get_date_rate_A2G(initial_location)
        self.current_g2a_outage_probability = self.get_g2a_outage_probability(initial_location)
        self._boundary_soft_penalty_s = 0.0
        state = self.reset_state()
        return state,self.t

    # def reset_loc(self):
    #     self.set_uavs_loc()
    #     state = self.reset_state()
    #     self.t = 0
    #     self.fa = 0
    #     self.out_time = 0
    #     self.total_engy = 0.0
    #     return state,self.t

    def set_uavs_loc(self):
        self.UAVs = []
        for i in range(self.uav_num):
            x = self.initial_loc[0]
            y = self.initial_loc[1]
            h = self.uav_h
            self.UAVs.append(UAV(x, y, h))
    
    def reset_state(self):
        return self.observe(self.target_loc)

    def update_state(self, engy, tar_loc, tar_dis):
        return self.observe(tar_loc)

    def target_bearing(self, target_loc=None):
        target = self.target_loc if target_loc is None else target_loc
        return math.atan2(target[1] - self.UAVs[0].y, target[0] - self.UAVs[0].x)

    def _write_g2a_bs_state(self, state):
        if not self.g2a_bs_control:
            return
        if self.current_g2a_bs is None:
            raise RuntimeError(
                "current G2A BS must be initialized before observation"
            )
        offset = self.state_dim - self.G2A_BS_STATE_DIM
        state[offset:] = 0.0
        state[offset + int(self.current_g2a_bs)] = 1.0

    def observe(self, target_loc):
        uav = self.UAVs[0]
        snr_span = self.a2g_snr_max - self.a2g_snr_min
        s = np.zeros(self.state_dim)
        s[0] = uav.x / self.length
        s[1] = uav.y / self.width
        # Target relative to the UAV, so one heading rule generalizes across legs.
        s[2] = (target_loc[0] - uav.x) / self.length
        s[3] = (target_loc[1] - uav.y) / self.width
        s[4] = self.data_size / self.max_payload
        s[5] = self.current_contiguous_outage_s / self.state_outage_max_s
        if self.a2g_blind and not self.paper_lookahead:
            # Sequence baselines are denied uplink knowledge: no A2G SNR feature.
            s[6] = np.clip(self.current_g2a_outage_probability, 0.0, 1.0)
            self._write_g2a_bs_state(s)
            return s
        if self.a2g_blind:
            # Keep the v15 12D architecture identical to A2G-visible DRM-HO,
            # but replace the A2G SNR feature by a fixed zero placeholder.
            s[6] = 0.0
        else:
            s[6] = np.clip(
                (self.current_a2g_snr - self.a2g_snr_min) / snr_span,
                0.0,
                1.0,
            )
        s[7] = np.clip(self.current_g2a_outage_probability, 0.0, 1.0)
        if self.variant == "AB":
            # Sample a fixed-horizon ring and expose only its two actionable
            # extrema: best A2G direction/quality and safest G2A direction/
            # quality. Unit vectors avoid angle-wrap discontinuities.
            bearing = self.target_bearing(target_loc)
            lookahead_world = (
                (
                    self.final_protocol.speed_max_mps
                    * self.final_protocol.delta_t_s
                    / 100.0
                )
                if self.protocol_mode == "final"
                else self.dist_max
            ) * self.map_neighborhood_steps
            a2g_values = []
            g2a_values = []
            directions = []
            for k in range(self.NEIGHBOR_DIRECTIONS):
                angle = bearing + 2 * math.pi * k / self.NEIGHBOR_DIRECTIONS
                point = np.array([[
                    uav.x + lookahead_world * math.cos(angle),
                    uav.y + lookahead_world * math.sin(angle),
                ]])
                point = np.clip(point, [self.min_x, self.min_y], [self.max_x, self.max_y])
                a2g_values.append(
                    np.clip(
                        (
                            self.get_date_rate_A2G(point)
                            - self.a2g_snr_min
                        )
                        / snr_span,
                        0.0,
                        1.0,
                    )
                )
                g2a_values.append(
                    np.clip(
                        self.get_g2a_outage_probability(point),
                        0.0,
                        1.0,
                    )
                )
                directions.append((math.cos(angle), math.sin(angle)))
            best_a2g = int(np.argmax(a2g_values))
            safest_g2a = int(np.argmin(g2a_values))
            s[8:10] = directions[best_a2g]
            s[10] = a2g_values[best_a2g]
            s[11:13] = directions[safest_g2a]
            s[13] = g2a_values[safest_g2a]
        elif self.paper_lookahead:
            if self.lookahead_enabled:
                g2a_direction, a2g_direction = (
                    self._paper_lookahead_directions()
                )
                s[8:10] = g2a_direction
                if not self.a2g_blind and self.data_size > 1e-12:
                    s[10:12] = a2g_direction
            else:
                # Preserve the 12D observation contract while skipping all
                # lookahead sampling and radio-map queries.
                self.last_lookahead_stats = self._disabled_lookahead_stats()
        self._write_g2a_bs_state(s)
        return s

    def _disabled_lookahead_stats(self):
        return {
            "enabled": False,
            "configured_directions": (
                None
                if self.lookahead_directions is None
                else int(self.lookahead_directions)
            ),
            "configured_samples": (
                None
                if self.lookahead_samples is None
                else int(self.lookahead_samples)
            ),
            "valid_directions": 0,
            "valid_samples": 0,
            "map_queries": 0,
                "a2g_map_queried": False,
            "elapsed_s": 0.0,
        }

    def _paper_lookahead_directions(
        self,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return configured dual-map direction summaries and runtime stats."""
        if not self.paper_lookahead:
            raise RuntimeError("paper lookahead queried on another variant")
        if not self.lookahead_enabled:
            raise RuntimeError("paper lookahead is disabled")
        started = time.perf_counter()
        directions_count = self.lookahead_directions
        sample_count = self.lookahead_samples
        angles = (
            np.arange(directions_count, dtype=float)
            * (2.0 * math.pi / directions_count)
        )
        directions = np.column_stack((np.cos(angles), np.sin(angles)))
        world_step = (
            self.final_protocol.speed_max_mps
            * self.final_protocol.delta_t_s
            / 100.0
        )
        offsets = (
            np.arange(1, sample_count + 1, dtype=float)
            * world_step
        )
        position = np.asarray(
            [self.UAVs[0].x, self.UAVs[0].y],
            dtype=float,
        )
        samples = (
            position[None, None, :]
            + offsets[None, :, None]
            * directions[:, None, :]
        )
        valid = (
            (samples[..., 0] >= self.min_x)
            & (samples[..., 0] <= self.max_x)
            & (samples[..., 1] >= self.min_y)
            & (samples[..., 1] <= self.max_y)
        ).all(axis=1)
        if not np.any(valid):
            self.last_lookahead_stats = {
                "enabled": True,
                "configured_directions": directions_count,
                "configured_samples": sample_count,
                "valid_directions": 0,
                "valid_samples": 0,
                "map_queries": 0,
                "a2g_map_queried": False,
                "elapsed_s": time.perf_counter() - started,
            }
            zero = np.zeros(2, dtype=float)
            return zero, zero.copy()
        valid_directions = np.flatnonzero(valid)
        points_m = samples[valid].reshape(-1, 2) * 100.0
        outage_probabilities = (
            self.radio_maps.g2a_probability_batch(points_m)
        )
        upload_rates = None
        if not self.a2g_blind:
            upload_rates = (
                self.radio_maps.a2g_nominal_rate_mb_s_batch(points_m)
            )
        self.lookahead_query_count += 1
        outage_scores = np.full(
            directions_count,
            np.inf,
            dtype=float,
        )
        outage_scores[valid_directions] = (
            outage_probabilities.reshape(-1, sample_count)
            .sum(axis=1)
        )
        safest_g2a = int(np.argmin(outage_scores))
        g2a_direction = directions[safest_g2a].copy()
        if self.a2g_blind:
            a2g_direction = np.zeros(2, dtype=float)
        else:
            rate_scores = np.full(
                directions_count,
                -np.inf,
                dtype=float,
            )
            rate_scores[valid_directions] = (
                upload_rates.reshape(-1, sample_count)
                .mean(axis=1)
            )
            best_a2g = int(np.argmax(rate_scores))
            a2g_direction = directions[best_a2g].copy()
        self.last_lookahead_stats = {
            "enabled": True,
            "configured_directions": directions_count,
            "configured_samples": sample_count,
            "valid_directions": int(np.count_nonzero(valid)),
            "valid_samples": int(np.count_nonzero(valid) * sample_count),
            "map_queries": 1,
            "a2g_map_queried": not self.a2g_blind,
            "elapsed_s": time.perf_counter() - started,
        }
        return g2a_direction, a2g_direction

    def action_to_absolute(self, action):
        """Convert a policy action to the absolute [heading, distance] World executes."""
        if self.protocol_mode == "final":
            action = np.asarray(action, dtype=float).reshape(2).copy()
            speed = float(np.clip(action[0], 0.0, self.final_protocol.speed_max_mps))
            heading = math.atan2(math.sin(action[1]), math.cos(action[1]))
            return np.asarray([speed, heading])
        heading, distance = float(action[0]), float(action[1])
        if self.relative_heading:
            heading = self.target_bearing() + heading
        return np.array([math.atan2(math.sin(heading), math.cos(heading)), distance])

    def absolute_to_action(self, absolute):
        """Inverse of action_to_absolute; used to label demonstrations in policy coordinates."""
        if self.protocol_mode == "final":
            return self.action_to_absolute(absolute)
        heading, distance = float(absolute[0]), float(absolute[1])
        if self.relative_heading:
            heading -= self.target_bearing()
        return np.array([math.atan2(math.sin(heading), math.cos(heading)), distance])

    def get_reward(self, fa, dis_forward, pending_upload, speed_mps=None):
        """Per-slot shaping in seconds: -T and -tau, plus progress and boundary terms.

        T_out is a hard constraint enforced by termination, not a per-slot cost.
        """
        speed = (
            self.dist_max * 100.0 / self.delta_T
            if self.protocol_mode == "final"
            else self.dist_max / self.delta_T
        )
        boundary_penalty = (
            -fa * self.BOUNDARY_SCALE
            + float(getattr(self, "_boundary_soft_penalty_s", 0.0))
        )
        if fa > 0.0:
            boundary_penalty -= max(
                self.BOUNDARY_EVENT_PENALTY_S,
                self.boundary_event_penalty_s,
            )
        if self.icc_positive_progress:
            progress = max(0.0, float(dis_forward))
        else:
            progress = self.PROGRESS_WEIGHT * dis_forward / speed
        if (
            not self.icc_positive_progress
            and self.protocol_mode == "final"
            and speed_mps is not None
            and self.PROGRESS_SPEED_WEIGHT > 0.0
            and dis_forward > 0.0
        ):
            speed_ratio = float(np.clip(speed_mps / speed, 0.0, 1.0))
            speed_scale = (
                1.0
                - self.PROGRESS_SPEED_WEIGHT
                + self.PROGRESS_SPEED_WEIGHT * speed_ratio
            )
            progress *= speed_scale
        terms = {
            "time": -self.delta_T * 2.0 * self.objective_w1,
            "delay": (
                -self.delta_T
                * 2.0
                * self.objective_w2
                * self.delay_reward_weight
            ) if pending_upload else 0.0,
            "progress": progress,
            "boundary": boundary_penalty,
            "idle": (
                -self.stall_penalty_s
                if getattr(self, "_stall_run", 0) > 0
                else 0.0
            ),
        }
        return sum(self.add_scaled_term(name, value) for name, value in terms.items())

    def configure_reward_curriculum(
        self,
        *,
        delay_weight=1.0,
        qos_weight=1.0,
        stall_penalty_s=0.0,
        boundary_event_penalty_s=0.0,
    ):
        values = {
            "delay_weight": float(delay_weight),
            "qos_weight": float(qos_weight),
            "stall_penalty_s": float(stall_penalty_s),
            "boundary_event_penalty_s": float(boundary_event_penalty_s),
        }
        if any(value < 0.0 for value in values.values()):
            raise ValueError("curriculum reward weights must be non-negative")
        self.delay_reward_weight = values["delay_weight"]
        self.qos_reward_weight = values["qos_weight"]
        self.stall_penalty_s = values["stall_penalty_s"]
        self.boundary_event_penalty_s = values["boundary_event_penalty_s"]

    def add_scaled_term(self, name, seconds):
        value = seconds * self.REWARD_SCALE
        self.add_reward_term(name, value)
        return value

    def reward_summary(self):
        return self.reward_term_totals.copy()

    @staticmethod
    def _empty_reward_terms():
        return {name: 0.0 for name in ("time", "delay", "progress", "boundary", "idle", "upload",
                                       "arrival", "completion", "feasible_completion",
                                       "infeasible_completion", "incomplete_upload",
                                       "timeout", "qos", "a2g_upload_margin")}

    def add_reward_term(self, name, value):
        self.reward_term_totals[name] = self.reward_term_totals.get(name, 0.0) + value


    def get_date_rate_A2G(self, location): #空对地
        if self.protocol_mode == "final":
            point_m = np.asarray(location, dtype=float).reshape(-1)[:2] * 100.0
            return self.radio_maps.a2g_mean_snr_db(point_m)
        point_km = np.asarray(location, dtype=float).reshape(-1)[:2] / 10
        return self.radio_maps.a2g_snr_db(point_km)
    
    def get_date_rate_G2A(self, location): #地对空
        if self.protocol_mode == "final":
            # The final G2A map is outage-probability based.  Retain a finite
            # diagnostic SINR derived from the map's lower-bound field.
            point_m = np.asarray(location, dtype=float).reshape(-1)[:2] * 100.0
            if self.g2a_sector_override is not None:
                linear = self.radio_maps.g2a_sector_mean_sinr_linear(
                    point_m, int(self.g2a_sector_override)
                )
                return float(10.0 * math.log10(max(float(linear), 1e-15)))
            if hasattr(self.radio_maps, "g2a_sinr_db"):
                return float(self.radio_maps.g2a_sinr_db(point_m))
            linear = self.radio_maps.g2a_expected_sinr_linear(point_m)
            return float(10.0 * math.log10(max(float(linear), 1e-15)))
        point_km = np.asarray(location, dtype=float).reshape(-1)[:2] / 10
        return self.radio_maps.g2a_snr_db(point_km)

    def get_g2a_outage(self, location):
        return self.get_g2a_outage_probability(location) >= self.outage_probability_threshold

    def get_g2a_outage_probability(self, location):
        if self.protocol_mode == "final":
            point_m = np.asarray(location, dtype=float).reshape(-1)[:2] * 100.0
            if self.g2a_sector_override is not None:
                return self.radio_maps.g2a_sector_probability(
                    point_m, int(self.g2a_sector_override)
                )
            return self.radio_maps.g2a_probability(point_m)
        point_km = np.asarray(location, dtype=float).reshape(-1)[:2] / 10
        return self.radio_maps.g2a_outage_probability(point_km)

    def set_g2a_sector_override(self, sector_index):
        if self.protocol_mode != "final":
            raise RuntimeError("G2A sector override is only defined in final mode")
        if sector_index is None:
            self.g2a_sector_override = None
            if not self.g2a_bs_control:
                self.current_g2a_sector = None
            return
        sector_index = int(sector_index)
        if not 0 <= sector_index < 12:
            raise ValueError("G2A sector index must be in [0, 12)")
        self.g2a_sector_override = sector_index
        self.current_g2a_sector = sector_index

    def select_g2a_bs(self, bs_index):
        """Apply a learned G2A BS association and report BS handover."""
        if not self.g2a_bs_control:
            raise RuntimeError(
                "learned G2A BS selection is not enabled"
            )
        previous = (
            None
            if self.current_g2a_bs is None
            else int(self.current_g2a_bs)
        )
        selected = int(bs_index)
        if not 0 <= selected < self.G2A_BS_STATE_DIM:
            raise ValueError(
                f"G2A BS index must be in [0, {self.G2A_BS_STATE_DIM})"
            )
        self.g2a_bs_override = selected
        self.current_g2a_bs = selected
        handover = previous is not None and previous != selected
        if handover:
            self.g2a_handover_count += 1
        self.g2a_selected_bs_counts[selected] += 1
        return bool(handover)

    def step_inside(self, actions,s,t): # 输入动作，状态值，时间步,输出下一状态和其他标志
        if self.protocol_mode == "final":
            return self._step_final(actions, s, t)
        fa = 0.0
        reward = 0.0
        fly_energy = 0.0
        done = False
        self.t = t+1 # 时间步+1
        actions = self.action_to_absolute(actions)
        uav_location_pre = np.zeros([self.uav_num, 2])  # make a copy of the uav's location
        uav_location = np.zeros([self.uav_num, 2]) # uav current location
        for i, uav in enumerate(self.UAVs):
            uav_location_pre[i][0] = uav.x
            uav_location_pre[i][1] = uav.y
        if len(actions) == self.uav_num * 2:
            for i, uav in enumerate(self.UAVs):
                uav.move_inside(actions[0],actions[1],self.dist_max)  # execute the action执行飞行动作
            for i, uav in enumerate(self.UAVs):
                penalty, bound = self.boundary_margin(uav) # 输出出界奖励,出界bound 为 false
                fa += penalty # 累计出界奖励Pob
                if not bound: # 如果出界
                    self.fa += 1
                    # Clip each coordinate so the UAV slides along the wall instead of
                    # repeating a cancelled move; the penalty above is still charged.
                    uav.x = float(np.clip(uav.x, self.min_x, self.max_x))
                    uav.y = float(np.clip(uav.y, self.min_y, self.max_y))
        for i, uav in enumerate(self.UAVs):
            uav_location[i][0] = uav.x
            uav_location[i][1] = uav.y
        if LA.norm(uav_location - uav_location_pre) < self.STALL_DISTANCE:
            self.stall_steps += 1
            self._stall_run += 1
            self.max_stall_run = max(self.max_stall_run, self._stall_run)
        else:
            self._stall_run = 0

        step_cur = LA.norm(uav_location - self.target_loc)  # 此位置与目标点距离
        self.target_dis = step_cur #更新目标距离
        self.min_target_distance = min(self.min_target_distance, step_cur)
                
        step_pre = LA.norm(uav_location_pre - self.target_loc)  # 前一位置与目标点距离
        step_cur_pre = LA.norm(uav_location - self.target_pre_loc) # 此位置与前一目标点距离         
        reduce_dis = step_pre - step_cur #推进距离
        
        MaxSINR_A2G = self.get_date_rate_A2G(uav_location)  # 空对地的最大dB
        MaxSINR_G2A = self.get_date_rate_G2A(uav_location)  # 地对空的最大dB
        self.current_a2g_snr = MaxSINR_A2G
        self.current_g2a_sinr = self.get_date_rate_G2A(uav_location)
        self.current_g2a_outage_probability = self.get_g2a_outage_probability(uav_location)
        g2a_outage = (
            self.current_g2a_outage_probability >= self.outage_probability_threshold
        )
        if g2a_outage:
            self.out_time += self.delta_T
            self.current_contiguous_outage_s += self.delta_T
            self.max_contiguous_outage_s = max(
                self.max_contiguous_outage_s, self.current_contiguous_outage_s
            )
        else:
            self.current_contiguous_outage_s = 0.0
        self.data_rate = (
            data_rate_mb_s(MaxSINR_A2G, self.BandWidth)
            if self.data_rate_in_mb
            else self.BandWidth * np.log2(1 + 10 ** (MaxSINR_A2G / 10.0))
        )
        self.last_uploaded_data = 0.0
        
        # Upload during this slot; tau counts every slot that starts with pending data.
        pending_upload = not self.transmit
        if pending_upload:
            self.last_uploaded_data = min(self.data_size, self.data_rate * self.delta_T)
            self.data_size -= self.last_uploaded_data
            if self.data_size <=0:
                self.data_size = 0
                self.transmit = True
                self.trans_delay_end = self.t
                self.trans_delay += self.trans_delay_end-self.trans_delay_start

        reward += self.get_reward(fa, reduce_dis, pending_upload)
        if (
            self.reward_a2g_aware
            and self.last_uploaded_data > 0
            and self.current_payload > 0
        ):
            reward += self.add_scaled_term("upload", self.UPLOAD_LEG_REWARD * self.last_uploaded_data / self.current_payload)

        # The hard QoS constraint limits one continuous outage segment.  In
        # "continue" mode the violation is retained as an evaluation flag while
        # the mission keeps running so a complete but infeasible rollout can
        # still report T and tau.
        if (
            self.max_contiguous_outage_s > self.outage_max_s
            and not self.qos_violated
        ):
            self.qos_violated = True
            reward += self.add_scaled_term(
                "qos",
                -self.QOS_VIOLATION_PENALTY * self.qos_reward_weight,
            )
            if self.qos_enforcement == "hard":
                self.terminal = False
                self.r = reward
                return self.update_state(
                    fly_energy, self.target_loc, self.target_dis
                ), reward, True, self.t, False
                
        if step_cur<=self.distance : # 达到检查点
            #只要到目标点了，就换下一个目标点，根据传输完成情况进行奖惩
            if self.transmit:  
                print("arrive and transmit complete")
                reward += self.add_scaled_term("arrival", self.ARRIVAL_REWARD)
            else:
                print("arrive but not transmit complete, data size:",self.data_size)
                reward += self.add_scaled_term("incomplete_upload", -self.INFEASIBLE_PENALTY)
                self.terminal = False
                done = True
                state_ = self.update_state(fly_energy,self.target_loc,self.target_dis)
                self.r = reward
                return state_, self.r, done, self.t, self.terminal
                     
                
            if self.Traverse_order == len(self.Traverse): #到达终点且最终数据已上传
                self.terminal = True
                done = True
                print("=================================complete task!!========================")
            else:
                self.target_pre_loc = self.target_loc #更新上一个目标点的位置
                self.data_size = self.payload_for_user(self.Traverse[self.Traverse_order])
                self.current_payload = self.data_size
                # A point with no data needs no upload, so the next leg starts clear.
                self.transmit = self.data_size <= 0
                self.trans_delay_start = self.t
                self.terminal = False
                done = False
                if self.Traverse_order < len(self.Traverse) - 1:  # 如果还有下一个目标点
                    print("=================================arrive point:",self.Traverse[self.Traverse_order])
                    self.Traverse_order += 1 #更新目标点
                    self.target = self.Users[self.Traverse[self.Traverse_order]-1]  # 更新目标点
                    self.target_loc = np.array([self.target.x, self.target.y])
                else:
                    print("=================================arrive point:",self.Traverse[self.Traverse_order])
                    self.Traverse_order += 1 #更新目标点
                    self.target_loc = self.end_loc
        else:
            self.terminal = False
            done = False

        if self.terminal:
            print("完成任务所用时间为：",self.t*self.delta_T)
            reward += self.add_scaled_term("completion", self.COMPLETION_REWARD)
        elif self.t >= self.T:
            done = True
            reward += self.add_scaled_term("timeout", -self.INFEASIBLE_PENALTY)
            
        state_ = self.update_state(fly_energy,self.target_loc,self.target_dis)  # 进入下一状态
        self.r = reward
        
 
        return state_, self.r,done,self.t,self.terminal

    @staticmethod
    def _segment_disk_distance(start_xy, end_xy, center_xy):
        """Minimum Euclidean distance from a finite segment to a point."""
        start = np.asarray(start_xy, dtype=float)
        end = np.asarray(end_xy, dtype=float)
        center = np.asarray(center_xy, dtype=float)
        delta = end - start
        length_squared = float(delta @ delta)
        if length_squared == 0.0:
            return float(np.linalg.norm(center - start))
        fraction = float(np.clip((center - start) @ delta / length_squared, 0.0, 1.0))
        return float(np.linalg.norm(center - (start + fraction * delta)))

    def _reset_final(self):
        self.reset_target()
        self.set_uavs_loc()
        self.terminal = False
        self.stall_steps = 0
        self.max_stall_run = 0
        self._stall_run = 0
        self.trans_delay_start = 0
        self.trans_delay_end = self.T
        self.trans_delay = 0
        self.data_size = 0.0
        self.current_payload = 0.0
        self.last_uploaded_data = 0.0
        self.transmit = True
        self.t = 0
        self.fa = 0
        self.out_time = 0.0
        self.current_contiguous_outage_s = 0.0
        self.max_contiguous_outage_s = 0.0
        self.qos_violated = False
        self.total_engy = 0.0
        self.reward_term_totals = self._empty_reward_terms()
        self.uploaded_data_mb = 0.0
        self.last_upload_selected_sector = None
        self.last_instantaneous_snr_linear = None
        self.boundary_clip_count = 0
        self._boundary_soft_penalty_s = 0.0
        self.g2a_handover_count = 0
        self.g2a_selected_bs_counts = np.zeros(
            self.G2A_BS_STATE_DIM,
            dtype=int,
        )
        self.g2a_selected_sector_counts = np.zeros(
            self.G2A_SECTOR_STATE_DIM,
            dtype=int,
        )
        if self.g2a_bs_control:
            initial_position_m = (
                np.asarray([self.UAVs[0].x, self.UAVs[0].y], dtype=float)
                * 100.0
            )
            initial_map_sector = self.radio_maps.g2a_selected_sector_at(
                initial_position_m
            )
            initial_bs = int(initial_map_sector) // int(
                self.radio_maps.g2a_sectors_per_bs
            )
            initial_sector = (
                self.radio_maps.g2a_boresight_sector_for_bs(
                    initial_position_m,
                    initial_bs,
                )
            )
            self.g2a_bs_override = initial_bs
            self.current_g2a_bs = initial_bs
            self.g2a_sector_override = int(initial_sector)
            self.current_g2a_sector = int(initial_sector)
            self.g2a_selected_bs_counts[self.current_g2a_bs] += 1
            self.g2a_selected_sector_counts[self.current_g2a_sector] += 1
        else:
            self.g2a_bs_override = None
            self.current_g2a_bs = None
            self.g2a_sector_override = self._initial_g2a_sector_override
            self.current_g2a_sector = (
                None
                if self.g2a_sector_override is None
                else int(self.g2a_sector_override)
            )
        initial_location = np.array([[self.UAVs[0].x, self.UAVs[0].y]])
        self.current_a2g_snr = self.get_date_rate_A2G(initial_location)
        self.current_g2a_sinr = self.get_date_rate_G2A(initial_location)
        self.current_g2a_outage_probability = self.get_g2a_outage_probability(initial_location)
        self._final_previous_position = initial_location[0].copy()
        return self.observe(self.target_loc), self.t

    def _final_upload(self):
        position_m = (
            np.asarray([self.UAVs[0].x, self.UAVs[0].y], dtype=float) * 100.0
        )
        if hasattr(self.radio_maps, "instantaneous_a2g_upload"):
            report = self.radio_maps.instantaneous_a2g_upload(
                position_m,
                self.data_size if not self.transmit else 0.0,
                self.delta_T,
                self.fading_rng,
            )
            return (
                float(report["rate_mb_s"]),
                float(report["uploaded_mb"]),
                int(report["selected_sector"]),
                float(report["instantaneous_snr_linear"]),
            )

        sector_mean = np.asarray(
            self.radio_maps.a2g_sector_vector(position_m), dtype=float
        ).reshape(-1)
        sector_los = np.asarray(
            self.radio_maps.a2g_sector_los_at(position_m), dtype=bool
        ).reshape(-1)
        k_linear = 10.0 ** (self.final_protocol.rician_k_db / 10.0)
        rayleigh = (
            self.fading_rng.standard_normal(sector_mean.size)
            + 1j * self.fading_rng.standard_normal(sector_mean.size)
        ) / math.sqrt(2.0)
        alpha = rayleigh.copy()
        if np.any(sector_los):
            alpha[sector_los] = (
                math.sqrt(k_linear / (k_linear + 1.0))
                + math.sqrt(1.0 / (k_linear + 1.0)) * rayleigh[sector_los]
            )
        instantaneous = sector_mean * np.abs(alpha) ** 2
        selected = int(np.argmax(instantaneous))
        rate_mb_s = (
            self.final_protocol.bandwidth_mhz
            * math.log2(1.0 + float(instantaneous[selected]))
            / 8.0
        )
        uploaded = (
            0.0
            if self.transmit
            else min(float(self.data_size), rate_mb_s * self.delta_T)
        )
        return rate_mb_s, uploaded, selected, float(instantaneous[selected])

    def _step_final(self, action, state, t):
        if self.terminal:
            raise RuntimeError("cannot step a completed final-protocol mission")
        action = self.action_to_absolute(action)
        speed_mps, heading = float(action[0]), float(action[1])
        displacement_m = speed_mps * self.delta_T
        displacement_world = displacement_m / 100.0
        start_position = np.asarray(
            [self.UAVs[0].x, self.UAVs[0].y], dtype=float
        )
        end_position = start_position + displacement_world * np.array(
            [math.cos(heading), math.sin(heading)]
        )

        fa = 0.0
        out_of_bounds = (
            end_position[0] < self.min_x
            or end_position[0] > self.max_x
            or end_position[1] < self.min_y
            or end_position[1] > self.max_y
        )
        if out_of_bounds:
            fa = self.boundary_margin_value(end_position)
            self.fa += 1
            self.boundary_clip_count += 1
            end_position = np.clip(
                end_position,
                [self.min_x, self.min_y],
                [self.max_x, self.max_y],
            )
        boundary_distance_m = (
            min(
                end_position[0] - self.min_x,
                self.max_x - end_position[0],
                end_position[1] - self.min_y,
                self.max_y - end_position[1],
            )
            * 100.0
        )
        if boundary_distance_m < self.BOUNDARY_SOFT_MARGIN_M:
            normalized = (
                self.BOUNDARY_SOFT_MARGIN_M - boundary_distance_m
            ) / self.BOUNDARY_SOFT_MARGIN_M
            self._boundary_soft_penalty_s = (
                -self.BOUNDARY_SOFT_PENALTY_S * normalized * normalized
            )
        else:
            self._boundary_soft_penalty_s = 0.0
        self.UAVs[0].x, self.UAVs[0].y = map(float, end_position)
        self._final_previous_position = end_position.copy()
        self.t = int(t) + 1

        actual_move_m = float(np.linalg.norm(end_position - start_position) * 100.0)
        if actual_move_m < self.STALL_DISTANCE * 100.0:
            self.stall_steps += 1
            self._stall_run += 1
            self.max_stall_run = max(self.max_stall_run, self._stall_run)
        else:
            self._stall_run = 0

        old_target = np.asarray(self.target_loc, dtype=float).copy()
        endpoint_distance_before = float(
            np.linalg.norm(start_position - old_target)
        )
        endpoint_distance_after = float(
            np.linalg.norm(end_position - old_target)
        )
        if self.arrival_mode == "endpoint":
            arrival_distance = endpoint_distance_after
        else:
            arrival_distance = self._segment_disk_distance(
                start_position, end_position, old_target
            )
        self.target_dis = endpoint_distance_after
        self.min_target_distance = min(
            self.min_target_distance, endpoint_distance_after
        )
        # Signed endpoint progress prevents a forward/backward cycle from
        # accumulating fictitious positive shaping. Arrival remains a separate
        # protocol check and may still use segment-to-disk distance.
        progress_m = (
            endpoint_distance_before - endpoint_distance_after
        ) * 100.0

        if self.g2a_bs_control:
            if self.g2a_bs_override is None:
                raise RuntimeError(
                    "G2A BS must be selected before stepping"
                )
            sector = self.radio_maps.g2a_boresight_sector_for_bs(
                end_position * 100.0,
                int(self.g2a_bs_override),
            )
            self.g2a_sector_override = int(sector)
            self.current_g2a_sector = int(sector)
            self.g2a_selected_sector_counts[int(sector)] += 1

        location = end_position.reshape(1, 2)
        self.current_a2g_snr = self.get_date_rate_A2G(location)
        self.current_g2a_sinr = self.get_date_rate_G2A(location)
        self.current_g2a_outage_probability = self.get_g2a_outage_probability(location)
        outage_probability = float(self.current_g2a_outage_probability)
        # ``out_time`` is the non-resetting expected outage exposure over the
        # whole mission.  The continuous-QoS ledger instead integrates
        # P_out from the most recent stable slot and therefore contributes
        # P_out * delta_t to an unstable episode.
        self.out_time += outage_probability * self.delta_T
        self.current_contiguous_outage_s = (
            update_probability_weighted_contiguous_outage(
                self.current_contiguous_outage_s,
                outage_probability,
                self.delta_T,
                self.outage_probability_threshold,
            )
        )
        self.max_contiguous_outage_s = max(
            self.max_contiguous_outage_s,
            self.current_contiguous_outage_s,
        )

        rate_mb_s, uploaded, selected_sector, instantaneous_snr = self._final_upload()
        self.data_rate = rate_mb_s
        self.last_uploaded_data = uploaded
        self.last_upload_selected_sector = selected_sector
        self.last_instantaneous_snr_linear = instantaneous_snr
        self.last_executed_speed_mps = float(speed_mps)
        pending_upload = not self.transmit
        if pending_upload:
            self.data_size = max(0.0, float(self.data_size) - uploaded)
            self.uploaded_data_mb += uploaded
            self.trans_delay += 1
            if self.data_size <= 1e-12:
                self.data_size = 0.0
                self.transmit = True
                self.trans_delay_end = self.t

        reward = self.get_reward(
            fa,
            progress_m,
            pending_upload,
            speed_mps=speed_mps,
        )
        if (
            self.reward_a2g_aware
            and uploaded > 0.0
            and self.current_payload > 0.0
        ):
            reward += self.add_scaled_term(
                "upload",
                self.UPLOAD_LEG_REWARD * uploaded / self.current_payload,
            )

        if (
            self.max_contiguous_outage_s > self.outage_max_s
            and not self.qos_violated
        ):
            self.qos_violated = True
            reward += self.add_scaled_term(
                "qos",
                -self.QOS_VIOLATION_PENALTY * self.qos_reward_weight,
            )

        done = False
        arrival_radius_world = self.distance
        if arrival_distance <= arrival_radius_world:
            if not self.transmit and not self.allow_incomplete_inspection_progress:
                reward += self.add_scaled_term(
                    "incomplete_upload", -self.INFEASIBLE_PENALTY
                )
                done = True
                self.terminal = False
            elif self.Traverse_order >= len(self.Traverse):
                self.terminal = True
                done = True
                reward += self.add_scaled_term("completion", self.COMPLETION_REWARD)
                if self.max_contiguous_outage_s <= self.outage_max_s:
                    reward += self.add_scaled_term(
                        "feasible_completion",
                        self.FEASIBLE_COMPLETION_REWARD,
                    )
                else:
                    reward += self.add_scaled_term(
                        "infeasible_completion",
                        -self.INFEASIBLE_COMPLETION_PENALTY,
                    )
            else:
                reward += self.add_scaled_term("arrival", self.ARRIVAL_REWARD)
                self.target_pre_loc = self.target_loc
                next_payload = self.payload_for_user(
                    self.Traverse[self.Traverse_order]
                )
                if self.allow_incomplete_inspection_progress:
                    # MCO-A* does not search over payload state. Preserve any
                    # residual upload as debt and append the newly visited
                    # point's payload rather than discarding it.
                    self.data_size = max(0.0, float(self.data_size)) + float(
                        next_payload
                    )
                else:
                    self.data_size = float(next_payload)
                self.current_payload = self.data_size
                self.transmit = self.data_size <= 0.0
                self.trans_delay_start = self.t
                self.Traverse_order += 1
                if self.Traverse_order < len(self.Traverse):
                    self.target = self.Users[
                        self.Traverse[self.Traverse_order] - 1
                    ]
                    self.target_loc = np.array([self.target.x, self.target.y])
                else:
                    self.target_loc = np.asarray(self.end_loc, dtype=float)
                self.target_dis = float(np.linalg.norm(end_position - self.target_loc))
                self.min_target_distance = self.target_dis

        if not done and self.t >= self.T:
            done = True
            self.terminal = False
            reward += self.add_scaled_term("timeout", -self.INFEASIBLE_PENALTY)

        self.r = reward
        return self.observe(self.target_loc), reward, done, self.t, self.terminal

    def boundary_margin_value(self, position):
        center = np.array([
            (self.max_x + self.min_x) / 2.0,
            (self.max_y + self.min_y) / 2.0,
        ])
        exceed = np.maximum(
            np.abs(position - center) - np.array([self.max_x, self.max_y]) / 2.0,
            0.0,
        )
        return float(100.0 / self.uav_num * np.sum(exceed ** 2))

    #计算出界惩罚fa=1
    def boundary_margin(self, uav):
        """检查无人机是否出界并计算惩罚"""
        margin = 1.0  # 边界容忍度
        penalty_factor = 100 / self.uav_num
        
        # 计算到边界中心的距离
        center_x = (self.max_x + self.min_x) / 2
        center_y = (self.max_y + self.min_y) / 2
        
        # 计算超出边界的距离
        x_exceed = max(abs(uav.x - center_x) - margin * (self.max_x - self.min_x) / 2, 0.0)
        y_exceed = max(abs(uav.y - center_y) - margin * (self.max_y - self.min_y) / 2, 0.0)
        
        if x_exceed == 0.0 and y_exceed == 0.0:
            return 0.0, True  # 无惩罚，在边界内
        else:
            penalty = penalty_factor * (x_exceed**2 + y_exceed**2)
            return penalty, False  # 有惩罚，出界

    # 推进能量
    # def power(self,v):
    #     P0 = 79.8563
    #     Pi = 88.6279
    #     U_tip = 120
    #     v0 = 4.03
    #     d1 = 0.6
    #     s = 0.05
    #     rho = 1.225
    #     A = 0.503
    #     P_h = P0 * (1 + 3 * v ** 2 / U_tip ** 2) + Pi * math.sqrt(
    #         math.sqrt(1 + v ** 4 / (4 * v0 ** 4)) - v ** 2 / (2 * v0 ** 2)) + 0.5 * d1 * rho * s * A * v ** 3
    #     return P_h
