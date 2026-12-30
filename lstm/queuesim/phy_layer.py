"""
PHY-Layer helper functions for RAT capacity and transmission modeling.

Provides OFDM-based capacity calculations for 5G NR, C-V2X PC5, and DSRC (802.11p),
including subframe capacity, TX budget, queue sizing, and transmission time estimation.

All calculations are based on 3GPP/IEEE PHY-layer parameters defined in config.RAT_PHY_CONFIG.
"""

from dataclasses import dataclass
from functools import lru_cache
import random
from typing import Dict, List, Optional, Tuple

import numpy as np

from api_types import RATType
from config import RAT_PHY_CONFIG, get_tx_interval_ms


def get_phy_config(rat: RATType) -> Dict:
    """
    Get PHY-layer configuration for a RAT.

    Args:
        rat: The RAT type

    Returns:
        PHY configuration dictionary, or defaults if RAT not found
    """
    if rat == RATType.UNAVAILABLE:
        return RAT_PHY_CONFIG.get("5g", {})  # Default to 5G
    return RAT_PHY_CONFIG.get(rat.value, RAT_PHY_CONFIG.get("5g", {}))


def calculate_subframe_capacity_bits(rat: RATType) -> int:
    """
    Calculate data bits per subframe/slot using unified OFDM formula.

    All RATs use: capacity = total_data_subcarriers x Nsym x Rmod x CR

    For 5G/PC5 (RB-based):  total_data_subcarriers = NSC x NRB
        NSC   = Subcarriers per RB (12)
        NRB   = Resource blocks (direct count or subchannel x n_subchannels)
    For DSRC (802.11p):      total_data_subcarriers = n_data_subcarriers (48)

    Common parameters:
        Nsym  = Symbols per subframe/slot/ms
        Rmod  = Bits per symbol (QPSK=2, 16QAM=4, 64QAM=6)
        CR    = Coding rate

    Args:
        rat: The RAT type

    Returns:
        Data bits per subframe/slot/ms
    """
    config = get_phy_config(rat)

    r_mod = config.get("modulation_order", 2)
    cr = config.get("coding_rate", 0.5)
    n_sym = config.get("n_symbols", 14)

    if rat.value == "dsrc":
        # DSRC 802.11p: OFDM-level formula (no RB grouping; 48 data subcarriers)
        # capacity = n_data_subcarriers x n_symbols x Rmod x CR
        n_data_sc = config.get("n_data_subcarriers", 48)
        return int(n_data_sc * n_sym * r_mod * cr)

    # 5G / PC5: RB-based formula
    # capacity = (NSC x NRB) x Nsym x Rmod x CR
    n_sc = config.get("n_subcarriers", 12)

    if rat.value == "pc5":
        # PC5: subchannel-based allocation
        n_rbs_per_subchannel = config.get("n_rbs_per_subchannel", 10)
        n_subchannels = config.get("n_subchannels", 1)
        n_rb = n_rbs_per_subchannel * n_subchannels
    else:
        # 5G NR: direct RB count
        n_rb = config.get("n_rbs", 106)

    return int(n_sc * n_sym * n_rb * r_mod * cr)


def calculate_tx_capacity_bytes(rat: RATType, tx_interval_ms: int) -> int:
    """
    Calculate maximum bytes transmittable in one TX interval.

    Args:
        rat: The RAT type
        tx_interval_ms: TX interval in milliseconds

    Returns:
        Maximum bytes per TX interval
    """
    bits_per_ms = calculate_subframe_capacity_bits(rat)
    total_bits = bits_per_ms * tx_interval_ms
    return total_bits // 8


def calculate_queue_capacity_bytes(rat: RATType, tx_interval_ms: int) -> int:
    """
    Calculate queue capacity in bytes based on TX capacity and multiplier.

    Args:
        rat: The RAT type
        tx_interval_ms: TX interval in milliseconds

    Returns:
        Queue capacity in bytes
    """
    config = get_phy_config(rat)
    queue_multiplier = config.get("queue_multiplier", 2)
    tx_capacity = calculate_tx_capacity_bytes(rat, tx_interval_ms)
    return tx_capacity * queue_multiplier


def can_transmit(packet_size: int, rat: RATType) -> bool:
    """
    Check if packet fits within one TX interval capacity.

    Args:
        packet_size: Packet size in bytes
        rat: Selected RAT type

    Returns:
        True if packet can be transmitted in one TX interval
    """
    max_bytes = calculate_tx_capacity_bytes(rat, get_tx_interval_ms(rat))
    return packet_size <= max_bytes


def get_queue_capacity_packets(rat: RATType, packet_size: int) -> int:
    """
    Calculate queue capacity in packets based on byte budget.

    Args:
        rat: Selected RAT type
        packet_size: Current packet size in bytes

    Returns:
        Maximum number of packets the queue can hold
    """
    if packet_size <= 0:
        return 100  # Default capacity
    capacity_bytes = calculate_queue_capacity_bytes(rat, get_tx_interval_ms(rat))
    return max(1, capacity_bytes // packet_size)


def get_max_packet_size(rat: RATType) -> int:
    """
    Get maximum allowed packet size for a RAT based on TX capacity.

    Args:
        rat: Selected RAT type

    Returns:
        Maximum packet size in bytes
    """
    return calculate_tx_capacity_bytes(rat, get_tx_interval_ms(rat))


def calculate_tx_time_ms(packet_size: int, rat: RATType) -> float:
    """
    Calculate single-packet transmission airtime based on PHY/MAC characteristics.

    For scheduled access (5G/PC5): TX time based on bits/ms capacity.
    For DSRC (802.11p): includes PLCP preamble/header, MAC header+FCS, and AIFS
    (multi-vehicle contention backoff is handled separately in
    ``compute_contention_latency`` to avoid double-counting).

    Args:
        packet_size: Packet size in bytes
        rat: Selected RAT type

    Returns:
        Transmission time in milliseconds
    """
    config = get_phy_config(rat)
    bits_per_ms = calculate_subframe_capacity_bits(rat)

    if bits_per_ms <= 0:
        return 1.0  # Default fallback

    if rat.value == "dsrc":
        phy_hdr_ms = config.get("phy_header_us", 40) / 1000.0
        aifs_ms = config.get("aifs_us", 58) / 1000.0
        mac_hdr_bytes = config.get("mac_header_bytes", 28)
        frame_bits = (packet_size + mac_hdr_bytes) * 8
        return phy_hdr_ms + frame_bits / bits_per_ms + aifs_ms

    # Calculate base TX time from capacity
    packet_bits = packet_size * 8
    return packet_bits / bits_per_ms


def get_base_latency_ms(rat: RATType) -> float:
    """
    Get base end-to-end latency for a RAT.

    Args:
        rat: Selected RAT type

    Returns:
        Base latency in milliseconds
    """
    config = get_phy_config(rat)
    return config.get("base_latency_ms", 10.0)


def compute_link_latency_ms(
    rat: RATType,
    packet_size: int,
    base_packet_size: int,
    rng=None,
) -> Tuple[float, float]:
    """Compute single-packet link latency and airtime with RAT-specific jitter.

    Args:
        rat: Selected RAT type
        packet_size: Packet size in bytes
        base_packet_size: Reference packet size for size scaling
        rng: Optional random generator exposing ``random()`` (defaults to ``random`` module)

    Returns:
        Tuple of ``(link_latency_ms, tx_time_ms)``
    """
    rand_fn = rng.random if rng is not None else random.random
    tx_time_ms = calculate_tx_time_ms(packet_size, rat)
    base_latency = get_base_latency_ms(rat)
    jitter = (0.5 + rand_fn()) if rat == RATType.DSRC else (0.8 + 0.4 * rand_fn())
    size_factor = packet_size / base_packet_size
    link_latency = (base_latency + tx_time_ms) * jitter * (0.95 + 0.1 * size_factor)
    return link_latency, tx_time_ms


# =========================================================================
# Multi-vehicle contention models (802.11p CSMA/CA, C-V2X SB-SPS, 5G OFDMA)
# =========================================================================


def _bianchi_tau_saturated(p: float, w0: int, m: int) -> float:
    """Singularity-free Bianchi (2000) Eq. (7) saturated TX probability tau(p).

    Rewrites Bianchi's closed form using the finite geometric series:
        tau(p) = 2 / (1 + W0 * ((1 - p) * sum_{i=0}^{m-1} (2p)^i + (2p)^m))
    which is smooth everywhere on p in [0, 1] and avoids the 0/0 removable
    singularity at p = 0.5.

    Args:
        p: Conditional collision probability in [0, 1]
        w0: Initial contention window size (CW_min + 1)
        m: Maximum backoff stage (0 for broadcast, log2((CW_max+1)/(CW_min+1)) for unicast)

    Returns:
        Station transmission probability per virtual slot
    """
    if m <= 0:
        return 2.0 / (w0 + 1.0)
    two_p = 2.0 * p
    geo_sum = sum(two_p**i for i in range(m))
    return 2.0 / (1.0 + w0 * ((1.0 - p) * geo_sum + two_p**m))


@lru_cache(maxsize=2048)
def _bianchi_collision_probability(
    n: int,
    cw_min: int = 15,
    cw_max: int = 1023,
    broadcast: bool = False,
) -> float:
    """Bianchi (2000) saturated collision probability for IEEE 802.11 CSMA/CA.

    Solves the coupled fixed-point system
        p = 1 - (1 - tau(p))^(n - 1)
    using bisection on the strictly decreasing function
        f(p) = 1 - (1 - tau(p))^(n - 1) - p
    over [0, 1], guaranteeing monotonic convergence to < 1e-15 for all n >= 2
    without the 2-cycle oscillation of naive Picard iteration.

    Args:
        n: Number of contending stations
        cw_min: Minimum contention window (W0 = cw_min + 1)
        cw_max: Maximum contention window
        broadcast: If True, use fixed CW (m = 0, no ACKs/exponential backoff)

    Returns:
        Saturated conditional collision probability (0.0 for n <= 1)
    """
    if n <= 1:
        return 0.0
    w0 = cw_min + 1
    if broadcast or cw_max <= cw_min:
        tau = 2.0 / (w0 + 1.0)
        return 1.0 - (1.0 - tau) ** (n - 1)

    m = max(1, int(round(np.log2((cw_max + 1) / (cw_min + 1)))))
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        tau = _bianchi_tau_saturated(mid, w0, m)
        f_val = 1.0 - (1.0 - tau) ** (n - 1) - mid
        if f_val > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _solve_dsrc_csma(
    n: int,
    utilization: float,
    tx_interval_ms: int,
    config: Dict,
    packet_size_bytes: Optional[int] = None,
) -> tuple:
    """Non-saturated IEEE 802.11p CSMA/CA solver (Malone 2007 / Yao 2013).

    Supports both V2X broadcast (m = 0, no ACKs, default) and unicast
    (exponential backoff m = 6 with SIFS + ACK overhead). Uses guaranteed-
    convergent bisection on the coupled virtual-slot fixed point:
        tau = min(tau_sat(p), lambda_eff * E[slot])
    and accounts for busy-slot backoff freezing, busy-period deferral
    synchronization, and M/G/1 queueing delay.

    Args:
        n: Number of contending vehicles on DSRC
        utilization: Channel utilization ratio (total demand / channel capacity)
        tx_interval_ms: Transmission interval in ms
        config: DSRC PHY/MAC config dictionary
        packet_size_bytes: Optional packet size in bytes (inferred from
            utilization if None)

    Returns:
        Tuple of (p_collision, contention_delay_ms, tau) where
        contention_delay_ms is the MAC/queue delay *above* single-frame airtime.
    """
    if n <= 1 or utilization <= 0.0 or tx_interval_ms <= 0:
        return 0.0, 0.0, 0.0

    cw_min = config.get("contention_window_min", 15)
    cw_max = config.get("contention_window_max", 1023)
    broadcast = config.get("broadcast", True)
    sigma_ms = config.get("slot_time_us", 13) / 1000.0
    sifs_ms = config.get("sifs_us", 32) / 1000.0
    aifs_ms = config.get("aifs_us", 58) / 1000.0
    phy_hdr_ms = config.get("phy_header_us", 40) / 1000.0
    mac_hdr_bytes = config.get("mac_header_bytes", 28)

    bits_per_ms = max(1, calculate_subframe_capacity_bits(RATType.DSRC))
    w0 = cw_min + 1
    m = (
        0
        if (broadcast or cw_max <= cw_min)
        else max(1, int(round(np.log2((cw_max + 1) / (cw_min + 1)))))
    )

    # Channel-average payload airtime per packet (exact for uniform & mixed sizes)
    avg_payload_ms = (utilization * tx_interval_ms) / n
    t_data_ms = phy_hdr_ms + avg_payload_ms + (mac_hdr_bytes * 8.0) / bits_per_ms

    if broadcast:
        t_s_ms = t_data_ms + aifs_ms
        t_c_ms = t_s_ms
    else:
        t_ack_ms = phy_hdr_ms + (14 * 8.0) / bits_per_ms
        t_s_ms = t_data_ms + sifs_ms + t_ack_ms + aifs_ms
        t_c_ms = t_s_ms

    lam_per_ms = 1.0 / float(tx_interval_ms)

    # Saturated upper bound on tau
    p_sat = _bianchi_collision_probability(n, cw_min, cw_max, broadcast=broadcast)
    tau_sat_bound = _bianchi_tau_saturated(p_sat, w0, m)

    def _eval_state(tau: float):
        p = 1.0 - (1.0 - tau) ** (n - 1)
        p_tr = 1.0 - (1.0 - tau) ** n
        p_s = (n * tau * (1.0 - tau) ** (n - 1)) / p_tr if p_tr > 1e-15 else 0.0
        e_slot = (
            (1.0 - p_tr) * sigma_ms + p_tr * p_s * t_s_ms + p_tr * (1.0 - p_s) * t_c_ms
        )

        p_tr_o = p
        p_s_o = (
            ((n - 1) * tau * (1.0 - tau) ** (n - 2)) / p_tr_o
            if (n > 1 and p_tr_o > 1e-15)
            else 0.0
        )
        t_busy_o = p_s_o * t_s_ms + (1.0 - p_s_o) * t_c_ms if p_tr_o > 1e-15 else t_s_ms
        e_slot_o = (1.0 - p_tr_o) * sigma_ms + p_tr_o * t_busy_o
        p_busy_time = (p_tr_o * t_busy_o) / e_slot_o if e_slot_o > 1e-15 else 0.0

        tau_sat_p = _bianchi_tau_saturated(p, w0, m)
        if broadcast:
            bo_ms = ((w0 - 1.0) / 2.0) * e_slot_o
            denom_rho = 1.0 - lam_per_ms * (1.0 - p_busy_time) * bo_ms
            if denom_rho <= 1e-9:
                rho = 1.0
            else:
                rho = min(1.0, lam_per_ms * (t_s_ms + p_busy_time * bo_ms) / denom_rho)
            e_svc = t_s_ms + (rho + (1.0 - rho) * p_busy_time) * bo_ms
            tau_target = min(tau_sat_p, lam_per_ms * e_slot)
        else:
            e_slots_att = 1.0 / tau_sat_p - 1.0
            e_svc = (e_slots_att * e_slot_o + p * t_c_ms) / max(1e-6, 1.0 - p) + t_s_ms
            rho = min(1.0, lam_per_ms * e_svc)
            tau_target = min(tau_sat_p, (lam_per_ms / max(1e-6, 1.0 - p)) * e_slot)

        return tau_target, p, e_svc, rho, p_busy_time

    # Unique zero-crossing of (tau_target(tau) - tau) on (0, tau_sat_bound]
    lo, hi = 1e-12, min(0.999, tau_sat_bound * 1.001)
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if _eval_state(mid)[0] > mid:
            lo = mid
        else:
            hi = mid

    tau = 0.5 * (lo + hi)
    _, p_slot, e_svc, rho, p_busy_time = _eval_state(tau)

    # Unsaturated busy-period deferral synchronization:
    # Stations arriving during the same busy frame enter backoff simultaneously
    # at the end of T_s and collide if they draw the same counter in [0, W0-1].
    q_busy = 1.0 - np.exp(-lam_per_ms * t_s_ms)
    p_sync_given_busy = 1.0 - (1.0 - q_busy / w0) ** (n - 1)
    p_total = 1.0 - (1.0 - p_slot) * (
        1.0 - (1.0 - rho) * p_busy_time * p_sync_given_busy
    )
    p_total = float(np.clip(p_total, 0.0, 1.0))

    # Contention + queueing delay above single-packet airtime T_s
    # M/G/1 Pollaczek-Khinchine wait (Cv^2 ~ 0.5 for uniform backoff -> factor 0.75)
    queue_mult = config.get("queue_multiplier", 2)
    max_q_wait = float(queue_mult * tx_interval_ms)
    if rho < 0.98:
        q_wait = min(max_q_wait, (rho / (2.0 * (1.0 - rho))) * e_svc * 0.75)
    else:
        q_wait = max_q_wait

    contention_delay_ms = max(0.0, (e_svc - t_s_ms) + q_wait)
    return p_total, contention_delay_ms, tau


# =========================================================================
# C-V2X PC5 Mode 4 SB-SPS (3GPP TS 36.213 / Gonzalez-Martin et al. 2019)
# =========================================================================


def _pc5_rc_bounds(config: Dict, rri_ms: int) -> tuple:
    """Return 3GPP TS 36.321 SB-SPS reselection counter bounds (rc_min, rc_max)."""
    scale = max(1, int(round(100.0 / max(1, rri_ms))))
    rc_min = int(config.get("sps_rc_min_100ms", 5)) * scale
    rc_max = int(config.get("sps_rc_max_100ms", 15)) * scale
    return rc_min, rc_max


def _pc5_bytes_per_slot(config: Dict) -> float:
    """Data bytes in a single PC5 (1 subchannel x 1 subframe) slot."""
    n_sc = config.get("n_subcarriers", 12)
    n_sym = config.get("n_symbols", 14)
    n_rbs_per_subch = config.get("n_rbs_per_subchannel", 10)
    r_mod = config.get("modulation_order", 2)
    cr = config.get("coding_rate", 0.5)
    return (n_sc * n_sym * n_rbs_per_subch * r_mod * cr) / 8.0


def _pc5_slot_geometry(
    config: Dict,
    tx_interval_ms: int,
    packet_size_bytes: Optional[int] = None,
    utilization: Optional[float] = None,
    n_vehicles: int = 1,
) -> tuple:
    """Compute PC5 SB-SPS CSR pool geometry for the given RRI and packet demand.

    Returns:
        (n_csr, slots_per_pkt, subframes_per_pkt, n_subframes, total_slots)
    """
    n_subch_total = max(1, int(config.get("n_subchannels_total", 5)))
    subframe_ms = float(config.get("subframe_duration_ms", 1.0))
    n_subframes = max(1, int(tx_interval_ms / subframe_ms))
    total_slots = n_subch_total * n_subframes
    bytes_per_slot = max(1.0, _pc5_bytes_per_slot(config))

    if packet_size_bytes is not None:
        slots_per_pkt = max(1, int(np.ceil(packet_size_bytes / bytes_per_slot)))
    elif utilization is not None and utilization > 0.0 and n_vehicles > 0:
        slots_per_pkt = max(1, int(np.ceil((utilization * total_slots) / n_vehicles)))
    else:
        slots_per_pkt = 1

    slots_per_pkt = min(slots_per_pkt, total_slots)
    n_csr = max(1, total_slots // slots_per_pkt)
    subframes_per_pkt = max(1, int(np.ceil(slots_per_pkt / n_subch_total)))
    return n_csr, slots_per_pkt, subframes_per_pkt, n_subframes, total_slots


@lru_cache(maxsize=4096)
def _sbsps_collision_probability(
    n_vehicles: int,
    n_csr: int,
    rri_ms: int,
    p_keep: float = 0.0,
    top_k_frac: float = 0.2,
    rc_min: Optional[int] = None,
    rc_max: Optional[int] = None,
) -> float:
    """Analytical steady-state collision probability for 3GPP Mode 4 SB-SPS.

    Solves the mean-field birth-death occupancy distribution u[k] (expected
    number of CSRs holding k vehicles) under sensing-based exclusion and the
    Top-X% (default 20%) candidate list threshold step-up, then combines it
    with persistent simultaneous-reselection collisions.

    Args:
        n_vehicles: Active vehicles sharing the PC5 resource pool
        n_csr: Number of non-overlapping CSRs per RRI
        rri_ms: Resource Reservation Interval (ms)
        p_keep: Probability of keeping the same CSR when RC reaches 0
        top_k_frac: Minimum candidate list fraction (0.2 = 20% per TS 36.213)
        rc_min: Optional override for min reselection counter
        rc_max: Optional override for max reselection counter

    Returns:
        Steady-state probability that a vehicle's transmission collides in [0, 1]
    """
    if n_vehicles <= 1:
        return 0.0
    if n_csr <= 0:
        return 1.0

    if rc_min is None or rc_max is None:
        scale = max(1, int(round(100.0 / max(1, rri_ms))))
        rc_min = 5 * scale
        rc_max = 15 * scale

    e_rc = 0.5 * (rc_min + rc_max)
    p_res = max(0.0, min(1.0, (1.0 - p_keep) / max(1.0, e_rc)))
    min_cand = max(1.0, float(int(np.ceil(top_k_frac * n_csr))))
    c_total = float(n_csr)
    k_max = max(10, int(np.ceil(n_vehicles / n_csr)) + 8)

    # Initialize occupancy distribution u[k] with exact sum(u)=C and sum(k*u)=N
    u = np.zeros(k_max + 1, dtype=float)
    avg = n_vehicles / c_total
    k0 = min(int(avg), k_max)
    u[k0] = c_total * (1.0 - (avg - int(avg)))
    if k0 + 1 <= k_max:
        u[k0 + 1] = c_total * (avg - int(avg))

    k_idx = np.arange(k_max + 1, dtype=float)
    target_mean = n_vehicles / c_total

    for _ in range(80):
        # When a UE vacates its CSR to reselect, free slots seen ≈ u[0] + u[1]/N
        u0_seen = min(c_total, u[0] + u[1] / n_vehicles)
        w = np.zeros(k_max + 1, dtype=float)
        w[0] = 1.0
        rem = max(0.0, min_cand - u0_seen)
        for k in range(1, k_max + 1):
            if rem <= 1e-12:
                break
            if u[k] <= rem:
                w[k] = 1.0
                rem -= u[k]
            else:
                w[k] = rem / u[k]
                rem = 0.0

        def _mean_occ(alpha: float):
            probs = np.zeros(k_max + 1, dtype=float)
            probs[0] = 1.0
            for k in range(1, k_max + 1):
                probs[k] = probs[k - 1] * (alpha * w[k - 1]) / k
                if probs[k] < 1e-15:
                    break
            s = probs.sum()
            return float(np.dot(k_idx, probs) / s), probs * (c_total / s)

        lo, hi = 0.0, 1.0
        while _mean_occ(hi)[0] < target_mean and hi < 1e6:
            hi *= 2.0
        for _ in range(45):
            mid = 0.5 * (lo + hi)
            if _mean_occ(mid)[0] < target_mean:
                lo = mid
            else:
                hi = mid
        _, u_new = _mean_occ(0.5 * (lo + hi))
        if np.max(np.abs(u_new - u)) < 1e-9:
            u = u_new
            break
        u = 0.5 * u + 0.5 * u_new

    # Occupancy collision: a UE is collision-free iff alone on a k=1 CSR
    p_coll_occ = float(np.clip(1.0 - u[1] / n_vehicles, 0.0, 1.0))

    # Simultaneous reselection collision (persists for E[min(RC1, RC2)] steps)
    n_cand = max(min_cand, min(c_total, u[0] + u[1] / n_vehicles))
    persistence_ratio = (rc_min + (rc_max - rc_min) / 3.0) / max(1.0, e_rc)
    p_sim = persistence_ratio * (1.0 - (1.0 - p_res / n_cand) ** (n_vehicles - 1))

    return float(np.clip(1.0 - (1.0 - p_coll_occ) * (1.0 - p_sim), 0.0, 1.0))


@dataclass
class ChannelAllocation:
    """Result of channel allocation for a single vehicle."""

    vehicle_idx: int
    transmitted: bool
    collision: bool
    deferred: bool
    reselected: bool = False


@dataclass
class SPSReservation:
    """Semi-persistent resource reservation held by a single PC5 vehicle."""

    csr_idx: int
    slots_needed: int
    rc: int
    reselected: bool = False


class SBSPSResourcePool:
    """Stateful 3GPP TS 36.213 Mode 4 SB-SPS resource pool tracker.

    Maintains per-vehicle CSR reservations, reselection counters (RC),
    sensing-based exclusion, Top-20% candidate list selection with 3 dB
    threshold step-up under overload, and simultaneous reselection collisions.

    Note: ``half_duplex`` defaults to False (V2I OBU->RSU mode where the RSU
    only receives, matching the Toulouse testbed). Set ``half_duplex=True`` in
    the PC5 config for V2V broadcast scenarios.
    """

    def __init__(self, config: Optional[Dict] = None):
        self._config = (
            dict(config) if config is not None else dict(get_phy_config(RATType.PC5))
        )
        self._reservations: Dict[int, SPSReservation] = {}

    @property
    def reservations(self) -> Dict[int, SPSReservation]:
        """Current active reservations keyed by vehicle ID."""
        return self._reservations

    def reset(self) -> None:
        """Clear all active reservations."""
        self._reservations.clear()

    def step(
        self,
        vehicle_demands: Dict[int, int],
        rng: np.random.RandomState,
        tx_interval_ms: Optional[int] = None,
    ) -> Dict[int, ChannelAllocation]:
        """Advance one RRI step for the active PC5 vehicles.

        Args:
            vehicle_demands: Mapping {vehicle_id: packet_size_bytes} for
                vehicles transmitting on PC5 in this step
            rng: NumPy RandomState for deterministic simulation
            tx_interval_ms: Optional RRI override in ms (defaults to PC5 config)

        Returns:
            Mapping {vehicle_id: ChannelAllocation}
        """
        # 1. Release reservations for vehicles that left PC5
        departed = [vid for vid in self._reservations if vid not in vehicle_demands]
        for vid in departed:
            del self._reservations[vid]

        if not vehicle_demands:
            return {}

        cfg = self._config
        rri_ms = (
            tx_interval_ms
            if tx_interval_ms is not None
            else get_tx_interval_ms(RATType.PC5)
        )
        n_subch_total = max(1, int(cfg.get("n_subchannels_total", 5)))
        subframe_ms = float(cfg.get("subframe_duration_ms", 1.0))
        n_subframes = max(1, int(rri_ms / subframe_ms))
        total_slots = n_subch_total * n_subframes
        bytes_per_slot = max(1.0, _pc5_bytes_per_slot(cfg))
        rc_min, rc_max = _pc5_rc_bounds(cfg, rri_ms)
        p_keep = float(cfg.get("sps_p_keep", 0.0))
        top_k_frac = float(cfg.get("sps_candidate_ratio", 0.2))
        half_duplex = bool(cfg.get("half_duplex", False))

        # 2. Identify vehicles needing resource (re)selection this step
        reselecting: Dict[int, tuple] = {}  # vid -> (slots_needed, new_rc)
        for vid in sorted(vehicle_demands.keys()):
            pkt_bytes = vehicle_demands[vid]
            slots_needed = max(
                1, min(total_slots, int(np.ceil(pkt_bytes / bytes_per_slot)))
            )
            res = self._reservations.get(vid)

            if res is None:
                # New vehicle entering PC5: stagger initial RC and select CSR
                new_rc = int(rng.randint(rc_min, rc_max + 1))
                reselecting[vid] = (slots_needed, new_rc)
            elif (
                slots_needed > res.slots_needed
                or (res.csr_idx + slots_needed) > total_slots
            ):
                # Packet grew beyond reserved CSR footprint -> forced reselection
                new_rc = int(rng.randint(rc_min, rc_max + 1))
                reselecting[vid] = (slots_needed, new_rc)
            else:
                res.rc -= 1
                res.reselected = False
                if res.rc <= 0:
                    new_rc = int(rng.randint(rc_min, rc_max + 1))
                    if rng.random() >= p_keep:
                        reselecting[vid] = (slots_needed, new_rc)
                    else:
                        res.rc = new_rc
                        res.slots_needed = slots_needed
                else:
                    res.slots_needed = slots_needed

        # 3. Sensing window map: occupancy of all NON-reselecting vehicles
        sensed_occ = np.zeros(total_slots, dtype=int)
        for vid, res in self._reservations.items():
            if vid not in reselecting:
                end = min(total_slots, res.csr_idx + res.slots_needed)
                sensed_occ[res.csr_idx : end] += 1

        # 4. Simultaneous candidate selection for all reselecting vehicles
        for vid in sorted(reselecting.keys()):
            slots_needed, new_rc = reselecting[vid]
            n_csr = max(1, total_slots // slots_needed)
            starts = [c * slots_needed for c in range(n_csr)]
            min_cand = max(1, int(np.ceil(top_k_frac * n_csr)))

            scores = np.array(
                [int(sensed_occ[s : s + slots_needed].sum()) for s in starts],
                dtype=float,
            )
            free_indices = np.where(scores == 0)[0]
            if len(free_indices) >= min_cand:
                chosen_csr = int(rng.choice(free_indices))
            else:
                # 3 dB RSRP threshold step-up: lowest interference first, random tie-break
                noisy_scores = scores + rng.random(n_csr) * 0.5
                cand_indices = np.argsort(noisy_scores)[:min_cand]
                chosen_csr = int(rng.choice(cand_indices))

            self._reservations[vid] = SPSReservation(
                csr_idx=starts[chosen_csr],
                slots_needed=slots_needed,
                rc=new_rc,
                reselected=True,
            )

        # 5. Evaluate exact slot-overlap collisions across all active vehicles
        slot_owners: Dict[int, List[int]] = {}
        for vid, res in self._reservations.items():
            end = min(total_slots, res.csr_idx + res.slots_needed)
            for slot in range(res.csr_idx, end):
                slot_owners.setdefault(slot, []).append(vid)

        n_active = len(self._reservations)
        results: Dict[int, ChannelAllocation] = {}
        for vid in sorted(self._reservations.keys()):
            res = self._reservations[vid]
            end = min(total_slots, res.csr_idx + res.slots_needed)
            collided = any(
                len(slot_owners[slot]) > 1 for slot in range(res.csr_idx, end)
            )

            # Optional V2V half-duplex reception loss
            if half_duplex and n_active > 1 and not collided:
                subframes_needed = max(
                    1, int(np.ceil(res.slots_needed / n_subch_total))
                )
                delta_hd = min(1.0, subframes_needed / n_subframes)
                if rng.random() < delta_hd:
                    collided = True

            results[vid] = ChannelAllocation(
                vehicle_idx=vid,
                transmitted=not collided,
                collision=collided,
                deferred=False,
                reselected=res.reselected,
            )
        return results


def compute_channel_utilization(
    n_vehicles: int,
    packet_sizes: List[int],
    rat: RATType,
    tx_interval_ms: Optional[int] = None,
) -> float:
    """
    Compute channel utilization as total demand / capacity per TX interval.

    Args:
        n_vehicles: Number of vehicles transmitting on this RAT
        packet_sizes: Packet size in bytes for each vehicle
        rat: The RAT type
        tx_interval_ms: Override TX interval (uses per-RAT default if None)

    Returns:
        Utilization ratio (0.0+, can exceed 1.0 when overloaded)
    """
    if n_vehicles <= 0 or not packet_sizes:
        return 0.0
    tx_interval = (
        tx_interval_ms if tx_interval_ms is not None else get_tx_interval_ms(rat)
    )
    capacity_bytes = calculate_tx_capacity_bytes(rat, tx_interval)
    # PC5 per-UE capacity uses n_subchannels; scale to full channel (n_subchannels_total)
    if rat.value == "pc5":
        config = get_phy_config(rat)
        n_subch = max(1, config.get("n_subchannels", 1))
        n_subch_total = config.get("n_subchannels_total", 5)
        capacity_bytes = int(capacity_bytes * (n_subch_total / n_subch))
    if capacity_bytes <= 0:
        return float("inf")
    total_demand = sum(packet_sizes[:n_vehicles])
    return total_demand / capacity_bytes


def allocate_channel(
    vehicle_demands: List[int],
    rat: RATType,
    rng: np.random.RandomState,
    sps_pool: Optional[SBSPSResourcePool] = None,
    tx_interval_ms: Optional[int] = None,
) -> List[ChannelAllocation]:
    """
    Allocate channel resources to vehicles using RAT-specific access mechanisms.

    - 5G (scheduled OFDMA): gNB fills RBs in random order; excess vehicles deferred.
    - PC5 (Mode 4 SB-SPS): Uses stateful ``sps_pool`` if supplied, or a fresh
      single-shot ``SBSPSResourcePool`` with packet-size-aware CSR allocation.
    - DSRC (802.11p CSMA/CA): Non-saturated Malone/Yao collision probability.

    Args:
        vehicle_demands: Packet size in bytes per vehicle
        rat: The RAT type
        rng: NumPy RandomState for reproducibility
        sps_pool: Optional stateful SBSPSResourcePool for PC5 multi-step runs
        tx_interval_ms: Optional TX interval override in ms

    Returns:
        List of ChannelAllocation, one per vehicle
    """
    n = len(vehicle_demands)
    if n == 0:
        return []

    config = get_phy_config(rat)
    tx_interval = (
        tx_interval_ms if tx_interval_ms is not None else get_tx_interval_ms(rat)
    )
    capacity_bytes = calculate_tx_capacity_bytes(rat, tx_interval)

    if rat.value == "5g":
        # Scheduled access: gNB serves vehicles in random order until capacity exhausted
        order = rng.permutation(n)
        used = 0
        results: List[Optional[ChannelAllocation]] = [None] * n
        for idx in order:
            if used + vehicle_demands[idx] <= capacity_bytes:
                used += vehicle_demands[idx]
                results[idx] = ChannelAllocation(
                    idx, transmitted=True, collision=False, deferred=False
                )
            else:
                results[idx] = ChannelAllocation(
                    idx, transmitted=False, collision=False, deferred=True
                )
        return results

    if rat.value == "pc5":
        pool = sps_pool if sps_pool is not None else SBSPSResourcePool(config)
        demands_dict = {i: vehicle_demands[i] for i in range(n)}
        alloc_map = pool.step(demands_dict, rng, tx_interval_ms=tx_interval)
        return [alloc_map[i] for i in range(n)]

    # DSRC (802.11p CSMA/CA): non-saturated Malone/Yao collision model
    utilization = compute_channel_utilization(
        n, vehicle_demands, rat, tx_interval_ms=tx_interval
    )
    p_coll, _, _ = _solve_dsrc_csma(n, utilization, tx_interval, config)

    results = []
    for i in range(n):
        collided = bool(rng.random() < p_coll)
        results.append(
            ChannelAllocation(
                i, transmitted=not collided, collision=collided, deferred=False
            )
        )
    return results


def compute_pc5_sps_latency_ms(
    base_latency: float,
    packet_size: int,
    utilization: float,
    n_vehicles: int,
    sps_allocation: ChannelAllocation,
    tx_interval_ms: Optional[int] = None,
) -> float:
    """Compute PC5 Mode 4 latency using stateful SB-SPS allocation outcomes."""
    if n_vehicles <= 1:
        return base_latency

    pc5_cfg = get_phy_config(RATType.PC5)
    rri_ms = (
        tx_interval_ms
        if tx_interval_ms is not None
        else get_tx_interval_ms(RATType.PC5)
    )
    t1_ms = float(pc5_cfg.get("sps_t1_ms", 4.0))
    subframe_ms = float(pc5_cfg.get("subframe_duration_ms", 1.0))
    _, _, subframes_per_pkt, _, _ = _pc5_slot_geometry(
        pc5_cfg,
        rri_ms,
        packet_size_bytes=packet_size,
        utilization=utilization,
        n_vehicles=n_vehicles,
    )
    reselect_delay = (0.5 * (t1_ms + rri_ms)) if sps_allocation.reselected else 0.0
    multi_sf_delay = (subframes_per_pkt - 1) * subframe_ms
    collision_delay = (0.25 * (t1_ms + rri_ms)) if sps_allocation.collision else 0.0
    overload_delay = max(0.0, utilization - 1.0) * rri_ms * 0.5
    return (
        base_latency
        + reselect_delay
        + multi_sf_delay
        + collision_delay
        + overload_delay
    )


def compute_contention_qos(
    base_pdr: float,
    base_latency: float,
    utilization: float,
    rat: RATType,
    n_vehicles: int,
    tx_interval_ms: Optional[int] = None,
    packet_size_bytes: Optional[int] = None,
) -> Tuple[float, float]:
    """Compute contention-adjusted ``(pdr, latency_ms)`` in a single MAC/PHY solve.

    Equivalent to calling ``(compute_contention_pdr(...), compute_contention_latency(...))``
    while avoiding solving DSRC CSMA or PC5 SB-SPS twice per candidate RAT.
    """
    if n_vehicles <= 1:
        return base_pdr, base_latency

    config = get_phy_config(rat)
    tx_interval = (
        tx_interval_ms if tx_interval_ms is not None else get_tx_interval_ms(rat)
    )

    if rat.value == "5g":
        pdr = (
            base_pdr
            if (base_pdr <= 0.0 or utilization <= 1.0)
            else base_pdr / utilization
        )
        slot_ms = float(config.get("slot_duration_ms", 1.0))
        max_ues_per_slot = max(1, int(config.get("max_ues_per_slot", 8)))
        queue_mult = float(config.get("queue_multiplier", 2))
        multiplex_delay = slot_ms * (n_vehicles - 1) / (2.0 * max_ues_per_slot)
        max_queue_delay = queue_mult * tx_interval

        if utilization <= 0.0:
            queue_delay = 0.0
        elif utilization < 1.0:
            avg_svc_ms = max(slot_ms, (utilization * tx_interval) / n_vehicles)
            queue_delay = min(
                max_queue_delay,
                (utilization / (2.0 * max(1e-3, 1.0 - utilization))) * avg_svc_ms,
            )
        else:
            queue_delay = max_queue_delay
        return pdr, base_latency + multiplex_delay + queue_delay

    if rat.value == "pc5":
        n_csr, _, subframes_per_pkt, n_subframes, _ = _pc5_slot_geometry(
            config,
            tx_interval,
            packet_size_bytes=packet_size_bytes,
            utilization=utilization,
            n_vehicles=n_vehicles,
        )
        rc_min, rc_max = _pc5_rc_bounds(config, tx_interval)
        e_rc = 0.5 * (rc_min + rc_max)
        p_keep = float(config.get("sps_p_keep", 0.0))
        p_res = max(0.0, min(1.0, (1.0 - p_keep) / max(1.0, e_rc)))
        t1_ms = float(config.get("sps_t1_ms", 4.0))
        subframe_ms = float(config.get("subframe_duration_ms", 1.0))

        p_coll = _sbsps_collision_probability(
            n_vehicles=n_vehicles,
            n_csr=n_csr,
            rri_ms=tx_interval,
            p_keep=p_keep,
            top_k_frac=float(config.get("sps_candidate_ratio", 0.2)),
            rc_min=rc_min,
            rc_max=rc_max,
        )
        if base_pdr <= 0.0:
            pdr = base_pdr
        else:
            p_success = 1.0 - p_coll
            if config.get("half_duplex", False):
                delta_hd = min(1.0, subframes_per_pkt / max(1, n_subframes))
                p_success *= 1.0 - delta_hd
            pdr = base_pdr * max(0.0, p_success)

        reselect_delay = p_res * 0.5 * (t1_ms + tx_interval)
        multi_sf_delay = (subframes_per_pkt - 1) * subframe_ms
        collision_delay = p_coll * 0.25 * (t1_ms + tx_interval)
        overload_delay = max(0.0, utilization - 1.0) * tx_interval * 0.5
        latency = (
            base_latency
            + reselect_delay
            + multi_sf_delay
            + collision_delay
            + overload_delay
        )
        return pdr, latency

    # DSRC (802.11p CSMA/CA): single non-saturated Malone/Yao solve for both PDR and delay
    p_coll, contention_delay_ms, _ = _solve_dsrc_csma(
        n_vehicles,
        utilization,
        tx_interval,
        config,
        packet_size_bytes=packet_size_bytes,
    )
    pdr = base_pdr if base_pdr <= 0.0 else base_pdr * max(0.0, 1.0 - p_coll)
    return pdr, base_latency + contention_delay_ms


def compute_contention_pdr(
    base_pdr: float,
    utilization: float,
    rat: RATType,
    n_vehicles: int,
    tx_interval_ms: Optional[int] = None,
    packet_size_bytes: Optional[int] = None,
) -> float:
    """
    Adjust PDR for multi-vehicle contention based on RAT access mechanism.

    - 5G (scheduled OFDMA): No MAC collisions for u <= 1.0; proportional
      scheduling drop (1 / u) when overloaded (u > 1.0).
    - PC5 (Mode 4 SB-SPS): Mean-field steady-state sensing/reselection model
      with packet-size-aware CSR pool and optional V2V half-duplex loss
      (disabled by default for V2I OBU->RSU mode).
    - DSRC (802.11p CSMA/CA): Non-saturated Malone/Yao solver (broadcast m=0
      by default, optional unicast m=6).

    Args:
        base_pdr: PDR after packet-size correction (before contention)
        utilization: Channel utilization ratio from compute_channel_utilization
        rat: The RAT type
        n_vehicles: Number of vehicles on this RAT
        tx_interval_ms: Optional TX interval override in ms
        packet_size_bytes: Optional packet size in bytes

    Returns:
        Contention-adjusted PDR
    """
    pdr, _ = compute_contention_qos(
        base_pdr=base_pdr,
        base_latency=0.0,
        utilization=utilization,
        rat=rat,
        n_vehicles=n_vehicles,
        tx_interval_ms=tx_interval_ms,
        packet_size_bytes=packet_size_bytes,
    )
    return pdr


def compute_contention_latency(
    base_latency: float,
    utilization: float,
    n_vehicles: int,
    rat: RATType,
    tx_interval_ms: Optional[int] = None,
    packet_size_bytes: Optional[int] = None,
) -> float:
    """
    Add contention-induced latency based on RAT access mechanism.

    - 5G (scheduled OFDMA): PDCCH/slot multiplexing delay + M/D/1 queueing delay.
    - PC5 (Mode 4 SB-SPS): Reselection window alignment + multi-subframe span +
      collision/congestion deferral delay.
    - DSRC (802.11p CSMA/CA): Backoff with busy-slot freezing + M/G/1 queue wait.

    Args:
        base_latency: Latency before contention effects (ms)
        utilization: Channel utilization ratio
        n_vehicles: Number of vehicles on this RAT
        rat: The RAT type
        tx_interval_ms: Optional TX interval override in ms
        packet_size_bytes: Optional packet size in bytes

    Returns:
        Latency with contention delay added (ms)
    """
    _, latency = compute_contention_qos(
        base_pdr=1.0,
        base_latency=base_latency,
        utilization=utilization,
        rat=rat,
        n_vehicles=n_vehicles,
        tx_interval_ms=tx_interval_ms,
        packet_size_bytes=packet_size_bytes,
    )
    return latency
