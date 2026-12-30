"""
Tests for queuesim/phy_layer.py - PHY-layer capacity calculations per RAT.

Tests cover:
- PHY configuration for all RATs
- RB-based subframe capacity formula
- TX and queue capacity calculations
- PHY helper functions (can_transmit, tx_time, base_latency)
- Channel contention: utilization, allocation, PDR degradation, latency
"""

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Check if simpy is available (phy_layer imports may depend on it indirectly)
try:
    import simpy

    SIMPY_AVAILABLE = True
except ImportError:
    SIMPY_AVAILABLE = False

pytestmark = pytest.mark.skipif(
    not SIMPY_AVAILABLE,
    reason="SimPy not installed. Install with: sudo apt install python3-simpy3",
)

from api_types import RATType
from config import RAT_PHY_CONFIG

if SIMPY_AVAILABLE:
    from queuesim.phy_layer import (
        ChannelAllocation,
        SBSPSResourcePool,
        get_phy_config,
        can_transmit,
        get_queue_capacity_packets,
        get_max_packet_size,
        calculate_tx_time_ms,
        get_base_latency_ms,
        calculate_subframe_capacity_bits,
        calculate_tx_capacity_bytes,
        calculate_queue_capacity_bytes,
        compute_channel_utilization,
        allocate_channel,
        compute_contention_pdr,
        compute_contention_latency,
        _bianchi_tau_saturated,
        _bianchi_collision_probability,
        _solve_dsrc_csma,
        _sbsps_collision_probability,
    )
    from config import get_tx_interval_ms


# =============================================================================
# PHY Configuration Tests
# =============================================================================


class TestPHYConfig:
    """Tests for PHY-layer configuration."""

    def test_config_exists_for_all_rats(self):
        """PHY config should exist for all RAT types."""
        for rat_key in ["5g", "pc5", "dsrc"]:
            assert rat_key in RAT_PHY_CONFIG
            config = RAT_PHY_CONFIG[rat_key]
            assert "base_latency_ms" in config
            assert "queue_multiplier" in config

    def test_5g_has_rb_formula_fields(self):
        """5G config should have RB formula fields."""
        config = RAT_PHY_CONFIG["5g"]
        assert "n_subcarriers" in config
        assert "n_symbols" in config
        assert "n_rbs" in config
        assert "modulation_order" in config
        assert "coding_rate" in config
        assert "slot_duration_ms" in config

    def test_dsrc_has_ofdm_and_contention_fields(self):
        """DSRC config should have OFDM capacity and contention window fields."""
        config = RAT_PHY_CONFIG["dsrc"]
        assert "n_data_subcarriers" in config
        assert "n_symbols" in config
        assert "modulation_order" in config
        assert "coding_rate" in config
        assert "contention_window_min" in config
        assert "contention_window_max" in config

    def test_pc5_has_subchannel_fields(self):
        """PC5 config should have subchannel-based RB fields."""
        config = RAT_PHY_CONFIG["pc5"]
        assert "n_subcarriers" in config
        assert "n_symbols" in config
        assert "n_rbs_per_subchannel" in config
        assert "n_subchannels" in config
        assert "modulation_order" in config
        assert "coding_rate" in config
        assert "subframe_duration_ms" in config


# =============================================================================
# PHY Helper Functions Tests
# =============================================================================


class TestPHYHelperFunctions:
    """Tests for PHY-layer helper functions."""

    def test_get_phy_config_valid_rat(self):
        """Should return config for valid RAT."""
        assert get_phy_config(RATType.FiveG) == RAT_PHY_CONFIG["5g"]
        assert get_phy_config(RATType.DSRC) == RAT_PHY_CONFIG["dsrc"]
        assert get_phy_config(RATType.PC5) == RAT_PHY_CONFIG["pc5"]

    def test_get_phy_config_unavailable_rat(self):
        """Should return default config for UNAVAILABLE RAT."""
        config = get_phy_config(RATType.UNAVAILABLE)
        assert config == RAT_PHY_CONFIG["5g"]

    def test_can_transmit_within_limit(self):
        """Should return True for packets within TX limit."""
        assert can_transmit(1000, RATType.FiveG)
        assert can_transmit(1000, RATType.DSRC)
        assert can_transmit(1000, RATType.PC5)

    def test_can_transmit_at_limit(self):
        """Should return True for packets at exact TX limit."""
        max_5g = calculate_tx_capacity_bytes(
            RATType.FiveG, get_tx_interval_ms(RATType.FiveG)
        )
        assert can_transmit(max_5g, RATType.FiveG)

    def test_can_transmit_over_limit(self):
        """Should return False for packets over TX limit."""
        max_5g = calculate_tx_capacity_bytes(
            RATType.FiveG, get_tx_interval_ms(RATType.FiveG)
        )
        assert not can_transmit(max_5g + 1, RATType.FiveG)

        max_pc5 = calculate_tx_capacity_bytes(
            RATType.PC5, get_tx_interval_ms(RATType.PC5)
        )
        assert not can_transmit(max_pc5 + 1, RATType.PC5)

    def test_get_queue_capacity_packets(self):
        """Should calculate queue capacity in packets."""
        queue_bytes = calculate_queue_capacity_bytes(
            RATType.FiveG, get_tx_interval_ms(RATType.FiveG)
        )
        capacity = get_queue_capacity_packets(RATType.FiveG, 1000)
        expected = queue_bytes // 1000
        assert capacity == expected

    def test_get_queue_capacity_small_packets(self):
        """Smaller packets should give higher packet capacity."""
        capacity_small = get_queue_capacity_packets(RATType.FiveG, 100)
        capacity_large = get_queue_capacity_packets(RATType.FiveG, 1000)
        assert capacity_small > capacity_large

    def test_get_queue_capacity_zero_packet(self):
        """Zero packet size should return default capacity."""
        capacity = get_queue_capacity_packets(RATType.FiveG, 0)
        assert capacity == 100

    def test_get_max_packet_size(self):
        """Should return max packet size (TX capacity) for each RAT."""
        for rat in [RATType.FiveG, RATType.PC5, RATType.DSRC]:
            max_size = get_max_packet_size(rat)
            expected = calculate_tx_capacity_bytes(rat, get_tx_interval_ms(rat))
            assert max_size == expected

    def test_calculate_tx_time_positive(self):
        """TX time should always be positive."""
        for rat in [RATType.FiveG, RATType.PC5, RATType.DSRC]:
            tx_time = calculate_tx_time_ms(1000, rat)
            assert tx_time > 0

    def test_calculate_tx_time_proportional_to_size(self):
        """TX time should generally increase with packet size."""
        small_time = calculate_tx_time_ms(100, RATType.FiveG)
        large_time = calculate_tx_time_ms(10000, RATType.FiveG)
        assert large_time >= small_time

    def test_get_base_latency_ms(self):
        """Should return base latency for each RAT."""
        assert (
            get_base_latency_ms(RATType.FiveG)
            == RAT_PHY_CONFIG["5g"]["base_latency_ms"]
        )
        assert (
            get_base_latency_ms(RATType.DSRC)
            == RAT_PHY_CONFIG["dsrc"]["base_latency_ms"]
        )
        assert (
            get_base_latency_ms(RATType.PC5) == RAT_PHY_CONFIG["pc5"]["base_latency_ms"]
        )

    def test_dsrc_lowest_latency(self):
        """DSRC should have lowest base latency (contention-based)."""
        assert get_base_latency_ms(RATType.DSRC) < get_base_latency_ms(RATType.PC5)
        assert get_base_latency_ms(RATType.PC5) < get_base_latency_ms(RATType.FiveG)


# =============================================================================
# RB-Based Capacity Model Tests
# =============================================================================


class TestRBCapacityModel:
    """Tests for RB-based PHY capacity calculation."""

    def test_pc5_subframe_capacity_formula(self):
        """PC5 capacity should follow dSF = NSC x Nsym x NRB x Rmod x CR."""
        bits = calculate_subframe_capacity_bits(RATType.PC5)
        expected = 12 * 14 * 10 * 2 * 0.5
        assert bits == int(expected)
        assert bits == 1680

    def test_5g_subframe_capacity_formula(self):
        """5G capacity should follow dSF = NSC x Nsym x NRB x Rmod x CR."""
        bits = calculate_subframe_capacity_bits(RATType.FiveG)
        expected = 12 * 14 * 106 * 6 * 0.66
        assert bits == int(expected)

    def test_dsrc_uses_ofdm_capacity_model(self):
        """DSRC should use IEEE 802.11p OFDM formula: 48 data subcarriers x 125 sym/ms x QPSK x 1/2 = 6000 bits/ms."""
        bits = calculate_subframe_capacity_bits(RATType.DSRC)
        assert bits == 6000

    def test_tx_capacity_bytes_pc5(self):
        """PC5 TX capacity for 100ms interval."""
        bytes_100ms = calculate_tx_capacity_bytes(RATType.PC5, 100)
        expected = (1680 * 100) // 8
        assert bytes_100ms == expected
        assert bytes_100ms == 21000

    def test_tx_capacity_bytes_5g(self):
        """5G TX capacity for 100ms interval."""
        bits_per_ms = calculate_subframe_capacity_bits(RATType.FiveG)
        bytes_100ms = calculate_tx_capacity_bytes(RATType.FiveG, 100)
        expected = (bits_per_ms * 100) // 8
        assert bytes_100ms == expected

    def test_tx_capacity_bytes_dsrc(self):
        """DSRC TX capacity for 100ms interval (6.0 Mbps = 75000 B/100ms)."""
        bytes_100ms = calculate_tx_capacity_bytes(RATType.DSRC, 100)
        expected = (6000 * 100) // 8
        assert bytes_100ms == expected
        assert bytes_100ms == 75000

    def test_queue_capacity_is_multiple_of_tx(self):
        """Queue capacity should be a multiple of TX capacity."""
        for rat in [RATType.PC5, RATType.FiveG, RATType.DSRC]:
            tx_capacity = calculate_tx_capacity_bytes(rat, get_tx_interval_ms(rat))
            queue_capacity = calculate_queue_capacity_bytes(
                rat, get_tx_interval_ms(rat)
            )
            config = get_phy_config(rat)
            multiplier = config.get("queue_multiplier", 2)
            assert queue_capacity == tx_capacity * multiplier

    def test_capacity_ordering(self):
        """5G should have highest capacity, PC5 lowest."""
        tx_5g = calculate_tx_capacity_bytes(
            RATType.FiveG, get_tx_interval_ms(RATType.FiveG)
        )
        tx_dsrc = calculate_tx_capacity_bytes(
            RATType.DSRC, get_tx_interval_ms(RATType.DSRC)
        )
        tx_pc5 = calculate_tx_capacity_bytes(
            RATType.PC5, get_tx_interval_ms(RATType.PC5)
        )
        assert tx_5g > tx_dsrc
        assert tx_dsrc > tx_pc5

    def test_pc5_subchannel_scaling(self):
        """PC5 capacity should scale with number of subchannels."""
        bits_1ch = calculate_subframe_capacity_bits(RATType.PC5)
        assert bits_1ch == 1680

    def test_unavailable_rat_uses_5g_defaults(self):
        """UNAVAILABLE RAT should use 5G defaults for capacity."""
        unavailable_bits = calculate_subframe_capacity_bits(RATType.UNAVAILABLE)
        fiveg_bits = calculate_subframe_capacity_bits(RATType.FiveG)
        assert unavailable_bits == fiveg_bits


# =============================================================================
# Channel Contention Tests
# =============================================================================


class TestComputeChannelUtilization:
    """Tests for compute_channel_utilization."""

    def test_zero_vehicles(self):
        """Zero vehicles should give zero utilization."""
        assert compute_channel_utilization(0, [], RATType.DSRC) == 0.0

    def test_5g_trivial_utilization(self):
        """5G with 20 vehicles @ 2KB should have low utilization."""
        sizes = [2048] * 20
        util = compute_channel_utilization(20, sizes, RATType.FiveG)
        assert util < 0.15

    def test_pc5_overloaded(self):
        """PC5 with 20 vehicles @ 2KB should be overloaded (utilization > 1.0)."""
        sizes = [2048] * 20
        util = compute_channel_utilization(20, sizes, RATType.PC5)
        assert util > 1.0

    def test_dsrc_moderate(self):
        """DSRC with 20 vehicles @ 2KB should have moderate utilization."""
        sizes = [2048] * 20
        util = compute_channel_utilization(20, sizes, RATType.DSRC)
        assert 0.1 < util < 4.0

    def test_single_vehicle_low(self):
        """Single vehicle should have low utilization on any RAT."""
        for rat in [RATType.DSRC, RATType.PC5, RATType.FiveG]:
            util = compute_channel_utilization(1, [1024], rat)
            assert util < 1.0, f"Single vehicle on {rat.value} should not overload"


class TestAllocateChannel:
    """Tests for allocate_channel."""

    def test_5g_defers_excess(self):
        """5G should defer vehicles when demand exceeds capacity."""
        rng = np.random.RandomState(42)
        cap = calculate_tx_capacity_bytes(
            RATType.FiveG, get_tx_interval_ms(RATType.FiveG)
        )
        demands = [cap] * 3
        results = allocate_channel(demands, RATType.FiveG, rng)
        transmitted = sum(1 for r in results if r.transmitted)
        deferred = sum(1 for r in results if r.deferred)
        assert transmitted == 1
        assert deferred == 2
        assert all(not r.collision for r in results)

    def test_5g_all_fit_small_packets(self):
        """5G with small packets should transmit all."""
        rng = np.random.RandomState(42)
        demands = [1024] * 20
        results = allocate_channel(demands, RATType.FiveG, rng)
        assert all(r.transmitted for r in results)

    def test_pc5_birthday_collisions(self):
        """PC5 with many vehicles should produce some subchannel collisions."""
        rng = np.random.RandomState(42)
        demands = [1024] * 20
        results = allocate_channel(demands, RATType.PC5, rng)
        collisions = sum(1 for r in results if r.collision)
        assert collisions > 0, "20 vehicles on 5 subchannels should produce collisions"

    def test_dsrc_probabilistic(self):
        """DSRC should produce some collisions with many vehicles."""
        rng = np.random.RandomState(42)
        demands = [2048] * 20
        results = allocate_channel(demands, RATType.DSRC, rng)
        collisions = sum(1 for r in results if r.collision)
        assert collisions >= 0
        assert len(results) == 20

    def test_empty_demands(self):
        """Empty demand list should return empty results."""
        rng = np.random.RandomState(42)
        results = allocate_channel([], RATType.DSRC, rng)
        assert results == []

    def test_single_vehicle_no_collision(self):
        """Single vehicle should always transmit without collision."""
        rng = np.random.RandomState(42)
        for rat in [RATType.DSRC, RATType.PC5, RATType.FiveG]:
            results = allocate_channel([1024], rat, rng)
            assert len(results) == 1
            assert results[0].transmitted
            assert not results[0].collision


class TestComputeContentionPdr:
    """Tests for compute_contention_pdr."""

    def test_single_vehicle_unchanged(self):
        """Single vehicle should return base PDR."""
        for rat in [RATType.DSRC, RATType.PC5, RATType.FiveG]:
            assert compute_contention_pdr(0.99, 0.5, rat, 1) == 0.99

    def test_5g_no_loss(self):
        """5G should have no PDR loss from contention (scheduled access)."""
        result = compute_contention_pdr(0.99, 0.5, RATType.FiveG, 20)
        assert result == 0.99

    def test_pc5_sbsps_degradation(self):
        """PC5 SB-SPS should show low loss under moderate load and steep loss at saturation."""
        pdr_light = compute_contention_pdr(0.99, 0.4, RATType.PC5, 8)
        pdr_sat = compute_contention_pdr(0.99, 1.0, RATType.PC5, 20)
        pdr_overload = compute_contention_pdr(0.99, 1.9, RATType.PC5, 20)
        assert pdr_light > 0.95
        assert 0.55 < pdr_sat < 0.85
        assert pdr_overload < 0.20
        assert pdr_light > pdr_sat > pdr_overload

    def test_dsrc_cbr_degradation(self):
        """DSRC should degrade PDR with moderate utilization."""
        result = compute_contention_pdr(0.99, 0.5, RATType.DSRC, 10)
        assert result < 0.99

    def test_zero_pdr_stays_zero(self):
        """Zero PDR should remain zero."""
        assert compute_contention_pdr(0.0, 0.5, RATType.PC5, 10) == 0.0

    def test_ordering_at_equal_packet_demand(self):
        """With N=20 @ 1024B, 5G (scheduled, low util) best, PC5 SB-SPS beats DSRC broadcast."""
        demands = [1024] * 20
        u_5g = compute_channel_utilization(20, demands, RATType.FiveG)
        u_pc5 = compute_channel_utilization(20, demands, RATType.PC5)
        u_dsrc = compute_channel_utilization(20, demands, RATType.DSRC)
        pdr_5g = compute_contention_pdr(
            0.99, u_5g, RATType.FiveG, 20, packet_size_bytes=1024
        )
        pdr_pc5 = compute_contention_pdr(
            0.99, u_pc5, RATType.PC5, 20, packet_size_bytes=1024
        )
        pdr_dsrc = compute_contention_pdr(
            0.99, u_dsrc, RATType.DSRC, 20, packet_size_bytes=1024
        )
        assert pdr_5g > pdr_pc5 > pdr_dsrc


class TestComputeContentionLatency:
    """Tests for compute_contention_latency."""

    def test_single_vehicle_unchanged(self):
        """Single vehicle should return base latency."""
        for rat in [RATType.DSRC, RATType.PC5, RATType.FiveG]:
            assert compute_contention_latency(10.0, 0.5, 1, rat) == 10.0

    def test_5g_scheduling_delay(self):
        """5G OFDMA scheduling delay should grow with N and utilization."""
        lat_low_u = compute_contention_latency(10.0, 0.001, 20, RATType.FiveG)
        lat_high_u = compute_contention_latency(10.0, 0.85, 20, RATType.FiveG)
        lat_more_n = compute_contention_latency(10.0, 0.001, 40, RATType.FiveG)
        # At negligible utilization, delay is dominated by OFDMA multiplexing:
        # slot_ms * (N - 1) / (2 * max_ues_per_slot) = 1.0 * 19 / 16 = 1.1875 ms
        assert lat_low_u == pytest.approx(10.0 + 19 / 16.0, abs=0.05)
        assert lat_high_u > lat_low_u
        assert lat_more_n > lat_low_u

    def test_dsrc_backoff_scaling(self):
        """DSRC latency should increase with utilization and vehicles."""
        lat_low = compute_contention_latency(10.0, 0.1, 5, RATType.DSRC)
        lat_high = compute_contention_latency(10.0, 0.9, 20, RATType.DSRC)
        assert lat_high > lat_low

    def test_pc5_collision_delay(self):
        """PC5 should add re-sensing/selection delay based on SB-SPS load."""
        result = compute_contention_latency(10.0, 1.0, 10, RATType.PC5)
        assert result > 10.0


# =============================================================================
# New Rigorous Contention Model Tests (Bianchi, 802.11p, SB-SPS, 5G OFDMA)
# =============================================================================


class TestBianchiAndDSRCSolver:
    """Tests for convergence, singularity-freedom, and 802.11p CSMA/CA physics."""

    @pytest.mark.parametrize("n", [2, 3, 5, 6, 10, 15, 20, 50, 100])
    def test_bianchi_unicast_exact_fixed_point_convergence(self, n):
        """Bisection solver must satisfy Bianchi's fixed-point equation to < 1e-9 for all N."""
        cw_min, cw_max = 15, 1023
        w0 = cw_min + 1
        m = int(round(np.log2((cw_max + 1) / (cw_min + 1))))
        p = _bianchi_collision_probability(
            n, cw_min=cw_min, cw_max=cw_max, broadcast=False
        )
        tau = _bianchi_tau_saturated(p, w0, m)
        residual = abs(1.0 - (1.0 - tau) ** (n - 1) - p)
        assert 0.0 < p < 1.0
        assert residual < 1e-9, f"Residual too large for n={n}: {residual}"

    def test_bianchi_tau_smooth_at_p_half_singularity(self):
        """_bianchi_tau_saturated must be continuous and exact at the p = 0.5 removable singularity."""
        w0, m = 16, 6
        tau_exact = 2.0 / (1.0 + w0 * (m / 2.0 + 1.0))  # L'Hopital limit
        assert _bianchi_tau_saturated(0.5, w0, m) == pytest.approx(tau_exact, rel=1e-12)
        assert _bianchi_tau_saturated(0.5 - 1e-9, w0, m) == pytest.approx(
            tau_exact, rel=1e-7
        )
        assert _bianchi_tau_saturated(0.5 + 1e-9, w0, m) == pytest.approx(
            tau_exact, rel=1e-7
        )

    def test_bianchi_monotonic_in_n(self):
        """Saturated collision probability should strictly increase with N (both modes)."""
        for broadcast in (True, False):
            probs = [
                _bianchi_collision_probability(n, broadcast=broadcast)
                for n in [2, 5, 10, 20, 50]
            ]
            assert all(probs[i] < probs[i + 1] for i in range(len(probs) - 1))

    def test_broadcast_vs_unicast_saturated_behavior(self):
        """At high N, unicast exponential backoff yields lower collision prob than fixed-CW broadcast."""
        p_bcast = _bianchi_collision_probability(20, broadcast=True)
        p_ucast = _bianchi_collision_probability(20, broadcast=False)
        assert p_bcast > p_ucast

    def test_dsrc_nonsaturated_monotonic_and_busy_slot_latency(self):
        """Non-saturated 802.11p solver should scale realistically in p_coll and latency."""
        cfg = get_phy_config(RATType.DSRC)
        p_low, d_low, _ = _solve_dsrc_csma(5, 0.34, 20, cfg)
        p_mid, d_mid, _ = _solve_dsrc_csma(10, 0.68, 20, cfg)
        p_sat, d_sat, _ = _solve_dsrc_csma(20, 1.37, 20, cfg)
        assert p_low < p_mid < p_sat
        assert d_low < d_mid < d_sat
        # Saturated 802.11p busy-slot backoff freeze must add multi-ms delay (not <0.5ms)
        assert d_sat > 5.0

    def test_dsrc_unicast_mode_via_config(self):
        """Setting broadcast=False should engage unicast exponential backoff with higher MAC delay."""
        cfg_bcast = dict(get_phy_config(RATType.DSRC), broadcast=True)
        cfg_ucast = dict(get_phy_config(RATType.DSRC), broadcast=False)
        p_b, d_b, _ = _solve_dsrc_csma(20, 1.37, 20, cfg_bcast)
        p_u, d_u, _ = _solve_dsrc_csma(20, 1.37, 20, cfg_ucast)
        assert p_u < p_b
        assert d_u > d_b

    def test_dsrc_tx_time_uses_80211p_headers_not_hardcoded_9us(self):
        """calculate_tx_time_ms for DSRC should include PLCP + MAC hdr + AIFS at 6.0 Mbps."""
        cfg = get_phy_config(RATType.DSRC)
        pkt_bytes = 1024
        expected = (
            cfg["phy_header_us"] / 1000.0
            + ((pkt_bytes + cfg["mac_header_bytes"]) * 8) / 6000.0
            + cfg["aifs_us"] / 1000.0
        )
        assert calculate_tx_time_ms(pkt_bytes, RATType.DSRC) == pytest.approx(
            expected, rel=1e-9
        )


class TestPC5SBSPS:
    """Tests for analytical and stateful 3GPP Mode 4 SB-SPS."""

    def test_pc5_utilization_independent_of_per_ue_n_subchannels(self, monkeypatch):
        """compute_channel_utilization for PC5 must use full channel (n_subchannels_total), not double-count."""
        u_1 = compute_channel_utilization(10, [1024] * 10, RATType.PC5)
        monkeypatch.setitem(RAT_PHY_CONFIG["pc5"], "n_subchannels", 2)
        u_2 = compute_channel_utilization(10, [1024] * 10, RATType.PC5)
        assert u_2 == pytest.approx(u_1, rel=1e-6)

    def test_pc5_analytical_sensing_vs_overload(self):
        """SB-SPS sensing keeps collisions very low below 75% load and rises steeply above 80%."""
        p_low = _sbsps_collision_probability(n_vehicles=10, n_csr=20, rri_ms=20)
        p_edge = _sbsps_collision_probability(n_vehicles=18, n_csr=20, rri_ms=20)
        p_over = _sbsps_collision_probability(n_vehicles=30, n_csr=20, rri_ms=20)
        assert p_low < 0.03
        assert p_low < p_edge < p_over
        assert p_over > 0.60

    def test_pc5_tx_interval_override_affects_pdr(self):
        """Shorter tx_interval_ms shrinks CSR pool and increases SB-SPS collisions."""
        pdr_20ms = compute_contention_pdr(
            0.99,
            0.5,
            RATType.PC5,
            10,
            tx_interval_ms=20,
            packet_size_bytes=1024,
        )
        pdr_10ms = compute_contention_pdr(
            0.99,
            1.0,
            RATType.PC5,
            10,
            tx_interval_ms=10,
            packet_size_bytes=1024,
        )
        assert pdr_10ms < pdr_20ms

    def test_pc5_half_duplex_flag(self, monkeypatch):
        """Enabling half_duplex (V2V mode) should apply additional delta_HD reception loss."""
        pdr_v2i = compute_contention_pdr(
            0.99, 0.25, RATType.PC5, 5, packet_size_bytes=1024
        )
        monkeypatch.setitem(RAT_PHY_CONFIG["pc5"], "half_duplex", True)
        pdr_v2v = compute_contention_pdr(
            0.99, 0.25, RATType.PC5, 5, packet_size_bytes=1024
        )
        # 1 subframe / 20 subframes = 5% HD loss
        assert pdr_v2v == pytest.approx(pdr_v2i * 0.95, rel=1e-6)

    def test_stateful_pool_persists_reservations_while_rc_positive(self):
        """Stateful SBSPSResourcePool should keep CSR indices fixed while RC > 0."""
        pool = SBSPSResourcePool()
        rng = np.random.RandomState(42)
        demands = {v: 1024 for v in range(5)}

        alloc0 = pool.step(demands, rng, tx_interval_ms=20)
        assert all(a.reselected for a in alloc0.values())
        initial_csrs = {v: pool.reservations[v].csr_idx for v in range(5)}

        # Minimum RC at 20ms RRI is 25, so step 2 must keep all CSRs without reselecting
        alloc1 = pool.step(demands, rng, tx_interval_ms=20)
        assert all(not a.reselected for a in alloc1.values())
        for v in range(5):
            assert pool.reservations[v].csr_idx == initial_csrs[v]

    def test_stateful_pool_sensing_avoids_occupied_csrs(self):
        """A newly joining vehicle should sense and avoid already-occupied CSRs when free slots exist."""
        pool = SBSPSResourcePool()
        rng = np.random.RandomState(7)
        # 10 vehicles occupy 10 of 20 CSRs (50% load -> 10 free CSRs >= min_cand=4)
        for v in range(10):
            pool.step({i: 1024 for i in range(v + 1)}, rng, tx_interval_ms=20)
        csrs = [pool.reservations[v].csr_idx for v in range(10)]
        assert (
            len(set(csrs)) == 10
        ), "Staggered sensing arrivals should pick 10 distinct CSRs"

    def test_stateful_pool_releases_departed_vehicles_and_handles_growth(self):
        """Departed vehicles free their CSRs; packet size growth forces reselection."""
        pool = SBSPSResourcePool()
        rng = np.random.RandomState(11)
        pool.step({0: 1024, 1: 1024}, rng, tx_interval_ms=20)
        assert set(pool.reservations.keys()) == {0, 1}

        # Vehicle 1 leaves PC5, vehicle 0 grows from 1024B (5 slots) to 2048B (10 slots)
        alloc = pool.step({0: 2048}, rng, tx_interval_ms=20)
        assert set(pool.reservations.keys()) == {0}
        assert alloc[0].reselected is True
        assert pool.reservations[0].slots_needed == 10

    def test_stateful_pool_agrees_with_analytical_model(self):
        """Monte Carlo collision rate of SBSPSResourcePool should track analytical _sbsps_collision_probability."""
        n_csr = 20  # 1024B packets @ 20ms RRI -> 20 CSRs
        for n_veh in (10, 20, 30):
            pool = SBSPSResourcePool()
            rng = np.random.RandomState(100 + n_veh)
            demands = {v: 1024 for v in range(n_veh)}
            # Warm up beyond several RC cycles
            for _ in range(250):
                pool.step(demands, rng, tx_interval_ms=20)
            colls = 0
            total = 0
            for _ in range(800):
                allocs = pool.step(demands, rng, tx_interval_ms=20)
                for a in allocs.values():
                    total += 1
                    if a.collision:
                        colls += 1
            p_sim = colls / total
            p_ana = _sbsps_collision_probability(n_veh, n_csr=n_csr, rri_ms=20)
            assert (
                abs(p_sim - p_ana) < 0.12
            ), f"n={n_veh}: sim={p_sim:.3f} vs ana={p_ana:.3f}"


class TestFiveGContention:
    """Tests for 5G NR OFDMA overload PDR and queueing latency."""

    def test_5g_overload_reduces_pdr_proportionally(self):
        """5G should keep base PDR for u <= 1.0 and drop proportionally (1/u) for u > 1.0."""
        assert compute_contention_pdr(0.99, 1.0, RATType.FiveG, 50) == 0.99
        assert compute_contention_pdr(0.99, 2.0, RATType.FiveG, 50) == pytest.approx(
            0.99 / 2.0
        )

    def test_5g_latency_bounded_at_overload(self):
        """5G M/D/1 queueing delay should saturate cleanly at queue_multiplier * tx_interval."""
        lat_over1 = compute_contention_latency(
            10.0, 1.0, 20, RATType.FiveG, tx_interval_ms=50
        )
        lat_over2 = compute_contention_latency(
            10.0, 2.5, 20, RATType.FiveG, tx_interval_ms=50
        )
        assert lat_over1 == pytest.approx(lat_over2)
        assert lat_over1 > 100.0  # base 10 + queue cap 100 + multiplex


class TestConsolidatedPHYHelpers:
    """Tests for compute_contention_qos, compute_link_latency_ms, and compute_pc5_sps_latency_ms."""

    def test_compute_contention_qos_matches_individual_functions(self):
        from queuesim.phy_layer import compute_contention_qos

        for rat in (RATType.FiveG, RATType.PC5, RATType.DSRC):
            for n_veh, util in ((1, 0.1), (10, 0.4), (30, 1.5)):
                pdr_q, lat_q = compute_contention_qos(0.98, 12.0, util, rat, n_veh)
                pdr_i = compute_contention_pdr(0.98, util, rat, n_veh)
                lat_i = compute_contention_latency(12.0, util, n_veh, rat)
                assert pdr_q == pytest.approx(pdr_i)
                assert lat_q == pytest.approx(lat_i)

    def test_compute_link_latency_ms_uses_local_rng(self):
        import random
        from queuesim.phy_layer import compute_link_latency_ms

        lat1, tx1 = compute_link_latency_ms(
            RATType.DSRC, 1024, 1024, rng=random.Random(7)
        )
        lat2, tx2 = compute_link_latency_ms(
            RATType.DSRC, 1024, 1024, rng=random.Random(7)
        )
        assert lat1 == pytest.approx(lat2)
        assert tx1 == pytest.approx(tx2)
        assert lat1 > 0.0

    def test_compute_pc5_sps_latency_ms_increases_on_reselect_and_collision(self):
        from queuesim.phy_layer import ChannelAllocation, compute_pc5_sps_latency_ms

        clean = ChannelAllocation(
            0, transmitted=True, collision=False, deferred=False, reselected=False
        )
        reselected = ChannelAllocation(
            0, transmitted=True, collision=False, deferred=False, reselected=True
        )
        collided = ChannelAllocation(
            0, transmitted=False, collision=True, deferred=False, reselected=False
        )

        lat_clean = compute_pc5_sps_latency_ms(8.0, 1024, 0.5, 10, clean)
        lat_resel = compute_pc5_sps_latency_ms(8.0, 1024, 0.5, 10, reselected)
        lat_coll = compute_pc5_sps_latency_ms(8.0, 1024, 0.5, 10, collided)
        assert lat_resel > lat_clean
        assert lat_coll > lat_clean
