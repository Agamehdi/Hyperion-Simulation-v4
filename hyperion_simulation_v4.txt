import streamlit as st
import json
import os
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import matplotlib.dates as mdates
import pandas as pd
import io
import re
import hashlib
from matplotlib.patches import Ellipse


# ----------------------------
# Distribution sampling helpers (SciPy-free)
# ----------------------------
DIST_OPTIONS = ["Uniform", "Triangular", "Normal"]

def sample_range(rng, dist="Uniform", size=None):
    """Sample values between [low, high] using chosen distribution.
    - Uniform: U(low, high)
    - Triangular: triangular(low, mode, high) where mode=(low+high)/2
    - Normal: N(mu, sigma) clipped to [low, high] with mu=(low+high)/2 and sigma=(high-low)/6
    """
    low, high = float(rng[0]), float(rng[1])
    if high < low:
        low, high = high, low
    if dist == "Triangular":
        mode = (low + high) / 2.0
        return np.random.triangular(low, mode, high, size=size)
    if dist == "Normal":
        mu = (low + high) / 2.0
        sigma = max((high - low) / 6.0, 1e-9)
        x = np.random.normal(mu, sigma, size=size)
        return np.clip(x, low, high)
    # default Uniform
    return np.random.uniform(low, high, size=size)

def get_dist(key: str, default: str = "Uniform") -> str:
    """Read distribution selection from session_state (default Uniform)."""
    return st.session_state.get(key, default)


def _dist_select(label, key, default="Uniform", container=None):
    if container is None:
        container = st
    return container.selectbox(label, DIST_OPTIONS, index=DIST_OPTIONS.index(default), key=key)

# ----------------------------
# Input mode helpers (Slicers vs Manual entry)
# ----------------------------
def _sidebar_value(label, min_value, max_value, default, step=None, key=None, help=None, fmt=None):
    """Single value input: slider (Slicers) or number_input (Manual entry)."""
    mode = st.session_state.get("input_mode", "Slicers")
    if mode == "Manual entry":
        # number_input expects step not None; infer a reasonable one
        if step is None:
            step = 1 if isinstance(default, int) and isinstance(min_value, int) and isinstance(max_value, int) else 0.01
        return st.sidebar.number_input(label, min_value=min_value, max_value=max_value, value=default, step=step, key=key, help=help, format=fmt)
    else:
        kwargs = {}
        if step is not None:
            kwargs["step"] = step
        if fmt is not None:
            kwargs["format"] = fmt
        return st.sidebar.slider(label, min_value, max_value, default, key=key, help=help, **kwargs)

def _sidebar_range(label, min_value, max_value, default, step=None, key=None, help=None, fmt=None):
    """Range input: range slider (Slicers) or two number_inputs (Manual entry)."""
    mode = st.session_state.get("input_mode", "Slicers")
    if mode == "Manual entry":
        if key is None:
            key = re.sub(r'\W+', '_', label.lower()).strip('_')
        # infer steps
        if step is None:
            step = 1 if all(isinstance(x, int) for x in [default[0], default[1], min_value, max_value]) else 0.01
        c1, c2 = st.sidebar.columns(2)
        with c1:
            vmin = st.number_input(f"{label} (min)", min_value=min_value, max_value=max_value, value=default[0], step=step, key=f"{key}_min", help=help, format=fmt)
        with c2:
            vmax = st.number_input(f"{label} (max)", min_value=min_value, max_value=max_value, value=default[1], step=step, key=f"{key}_max", help=help, format=fmt)
        if vmin > vmax:
            st.sidebar.error(f"{label}: min cannot be greater than max.")
        return (vmin, vmax)
    else:
        kwargs = {}
        if step is not None:
            kwargs["step"] = step
        if fmt is not None:
            kwargs["format"] = fmt
        return st.sidebar.slider(label, min_value, max_value, default, key=key, help=help, **kwargs)
# Initialize session state for project management / run gating
if "project_created" not in st.session_state:
    st.session_state.project_created = False
if "project_name" not in st.session_state:
    st.session_state.project_name = ""
if "parameters" not in st.session_state:
    st.session_state.parameters = {}
if "last_run_hash" not in st.session_state:
    st.session_state.last_run_hash = None


# ----------------------------
# JSON-safe serialization and run gating helpers
# ----------------------------
def _json_safe(obj):
    """Convert numpy / pandas / tuples into JSON-serializable plain python types."""
    if obj is None:
        return None
    # numpy scalars
    if isinstance(obj, (np.integer, np.floating, np.bool_)):
        return obj.item()
    # numpy arrays
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    # pandas
    if hasattr(obj, "to_pydatetime"):
        try:
            return obj.to_pydatetime().isoformat()
        except Exception:
            pass
    if isinstance(obj, (datetime,)):
        return obj.isoformat(sep=" ")
    # containers
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_json_safe(v) for v in obj]
    # fallback
    return obj

def _param_hash(params: dict) -> str:
    """Stable hash of parameters dict for detecting changes."""
    safe = _json_safe(params)
    blob = json.dumps(safe, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()



# =============================================================================
# WATERFLOOD ENGINE (v4)
# -----------------------------------------------------------------------------
# Physics-informed, still fast enough for Monte Carlo:
#   * Injection scheme presets (peripheral, down-dip, line drives, 5/7/9-spot,
#     dispersed, custom) with areal sweep, response lag, aquifer losses, etc.
#   * Areal sweep at breakthrough from mobility ratio (Willhite fit of Craig's
#     5-spot curve) scaled by a pattern factor (Craig, M = 1 values).
#   * Post-breakthrough sweep growth: E_A = E_Abt + 0.633*log10(Wi/Wibt).
#   * Piston-like displacement before breakthrough, water production after.
#   * Pattern completeness: too few injectors for the chosen pattern => only
#     part of the STOIIP is actually under flood.
#   * Optional voidage-replacement (VRR) injection control.
# =============================================================================
WI_SCHEMES = {
    "Peripheral (edge) flood": dict(
        pi_ratio=3.0, ea_factor=1.25, lag=1.0, tau=1.5, aquifer_loss=0.35,
        aquifer_overlap=0.60, coverage=0.75,
        note="Injectors on/below the OWC around the field edge. Few injectors, "
             "excellent sweep near the edge, slow response; interior of wide fields "
             "is reached late or not at all; some water is lost into the aquifer.",
    ),
    "Down-dip / bottom-water (gravity-stable)": dict(
        pi_ratio=3.0, ea_factor=1.30, lag=0.8, tau=1.2, aquifer_loss=0.30,
        aquifer_overlap=0.60, coverage=0.85,
        note="Injection down-dip in a dipping reservoir; gravity stabilises the front. "
             "Best sweep for steep dips with good vertical permeability.",
    ),
    "Direct line drive": dict(
        pi_ratio=1.0, ea_factor=0.79, lag=0.4, tau=0.6, aquifer_loss=0.05,
        aquifer_overlap=0.35, coverage=0.90,
        note="Rows of injectors facing rows of producers. Simple to implement, "
             "lower breakthrough sweep (~57% at M=1, d/a=1).",
    ),
    "Staggered line drive": dict(
        pi_ratio=1.0, ea_factor=1.11, lag=0.4, tau=0.6, aquifer_loss=0.05,
        aquifer_overlap=0.35, coverage=0.90,
        note="Line drive with offset rows; better sweep (~80% at M=1, d/a=1).",
    ),
    "5-spot pattern": dict(
        pi_ratio=1.0, ea_factor=1.00, lag=0.3, tau=0.5, aquifer_loss=0.03,
        aquifer_overlap=0.25, coverage=0.95,
        note="Classic 1:1 pattern. Fast response, high injection capacity, "
             "needs many injectors (~72% sweep at breakthrough, M=1).",
    ),
    "Inverted 7-spot pattern": dict(
        pi_ratio=2.0, ea_factor=1.03, lag=0.35, tau=0.5, aquifer_loss=0.03,
        aquifer_overlap=0.25, coverage=0.95,
        note="One injector per 2 producers. Good when injectivity is high relative to productivity.",
    ),
    "Inverted 9-spot pattern": dict(
        pi_ratio=3.0, ea_factor=0.73, lag=0.4, tau=0.6, aquifer_loss=0.03,
        aquifer_overlap=0.25, coverage=0.95,
        note="One injector per 3 producers. Flexible, easy to convert to line drive later; "
             "corner producers break through late.",
    ),
    "Dispersed / irregular (infill)": dict(
        pi_ratio=2.0, ea_factor=0.85, lag=0.5, tau=0.8, aquifer_loss=0.08,
        aquifer_overlap=0.30, coverage=0.80,
        note="Injectors placed where the geology allows (faulted / irregular fields, "
             "conversion of existing producers).",
    ),
    "Custom": dict(
        pi_ratio=2.0, ea_factor=1.00, lag=0.5, tau=0.7, aquifer_loss=0.05,
        aquifer_overlap=0.30, coverage=0.90,
        note="Define every parameter yourself.",
    ),
}
WI_SCHEME_NAMES = list(WI_SCHEMES.keys())
WI_SCHEME_SHORT = {
    "Peripheral (edge) flood": "Peripheral",
    "Down-dip / bottom-water (gravity-stable)": "Down-dip",
    "Direct line drive": "Direct line",
    "Staggered line drive": "Staggered line",
    "5-spot pattern": "5-spot",
    "Inverted 7-spot pattern": "Inv. 7-spot",
    "Inverted 9-spot pattern": "Inv. 9-spot",
    "Dispersed / irregular (infill)": "Dispersed",
    "Custom": "Custom",
}


def mobility_ratio(mu_o, mu_w, krw_end, kro_end):
    """End-point mobility ratio M = (krw/mu_w) / (kro/mu_o)."""
    return float((krw_end / max(mu_w, 1e-6)) / max(kro_end / max(mu_o, 1e-6), 1e-9))


def areal_sweep_bt_5spot(M):
    """Willhite (1986) fit of Craig's 5-spot areal sweep at breakthrough."""
    M = float(np.clip(M, 0.05, 20.0))
    ea = 0.54602036 + 0.03170817 / M + 0.30222997 / np.exp(M) - 0.00509693 * M
    return float(np.clip(ea, 0.30, 1.0))


def areal_sweep_bt(ea_factor, M):
    return float(np.clip(areal_sweep_bt_5spot(M) * ea_factor, 0.20, 0.98))


def injector_response(t_now, start, lag, tau):
    """Pressure/fill-up response of the producers to an injector (0..1)."""
    dt = t_now - start - lag
    if dt <= 0:
        return 0.0
    if tau <= 1e-6:
        return 1.0
    return float(1.0 - np.exp(-dt / tau))


class WaterfloodEngine:
    """Tracks the swept volume and incremental (injection-driven) oil of one scenario.

    Units: Mrb, Mstb, days. STOIIP in MMSTB.
    """

    def __init__(self, stoiip_mmstb, bo, bw, swi, sor, ev, ea_bt, coverage, wf_factor):
        self.bo = float(bo)
        self.bw = float(bw)
        self.vp = max(float(stoiip_mmstb) * 1000.0 * self.bo / max(1.0 - swi, 1e-6) * float(coverage), 1e-9)
        self.mov_frac = max(1.0 - swi - sor, 0.0)
        self.ev = float(ev)
        self.ea_bt = float(ea_bt)
        self.wf = float(np.clip(wf_factor, 0.0, 1.0))
        self.pvi_bt = max(self.ea_bt * self.ev * self.mov_frac, 1e-9)
        self.wi = 0.0          # cumulative effective injected water (Mrb)
        self.np_rb = 0.0       # cumulative incremental oil produced (Mrb)
        self.bt_time = None    # breakthrough time (years)

    def _ea(self, pvi):
        if pvi <= self.pvi_bt:
            return self.ea_bt
        return min(1.0, self.ea_bt + 0.633 * np.log10(pvi / self.pvi_bt))

    def _raw_displaced(self, wi):
        pvi = wi / self.vp
        if pvi <= self.pvi_bt:
            return wi
        return self.vp * self.mov_frac * self.ev * self._ea(pvi)

    def potential_oil(self, inj_rb_d, dt_days):
        """Max incremental oil rate (Mstb/d) that this step's injection can deliver."""
        wi_new = self.wi + inj_rb_d * dt_days
        target = self._raw_displaced(wi_new) * self.wf
        return max(0.0, target - self.np_rb) / dt_days / self.bo

    def commit(self, inj_rb_d, dt_days, oil_mstb_d, t_now):
        """Book the step. Returns injection-driven water production (Mstb/d)."""
        wi_old = self.wi
        wi_new = wi_old + inj_rb_d * dt_days
        d_raw = self._raw_displaced(wi_new) - self._raw_displaced(wi_old)
        water = 0.0
        if wi_new / self.vp > self.pvi_bt:
            if self.bt_time is None:
                self.bt_time = float(t_now)
            water = max(0.0, inj_rb_d * dt_days - d_raw) / dt_days / self.bw
        self.wi = wi_new
        self.np_rb += max(oil_mstb_d, 0.0) * self.bo * dt_days
        return water


def resolve_wf_config(base_cfg, scheme_name=None, n_producers=None, n_injectors=None):
    """Merge scheme preset (or the user's fine-tuned values) with fluid/reservoir inputs."""
    cfg = dict(base_cfg)
    scheme = scheme_name or base_cfg.get("scheme", "5-spot pattern")
    cfg["scheme"] = scheme
    preset = WI_SCHEMES.get(scheme, WI_SCHEMES["5-spot pattern"])
    overrides = base_cfg.get("overrides", {}) or {}
    use_ov = bool(base_cfg.get("custom")) and scheme == base_cfg.get("scheme")
    for k in ("pi_ratio", "ea_factor", "lag", "tau", "aquifer_loss", "aquifer_overlap", "coverage"):
        cfg[k] = float(overrides[k]) if (use_ov and k in overrides) else float(preset[k])
    if n_producers and n_injectors is not None:
        cfg["completeness"] = float(min(1.0, n_injectors * cfg["pi_ratio"] / max(n_producers, 1)))
    else:
        cfg["completeness"] = 1.0
    return cfg


class WaterfloodController:
    """Per-scenario water-injection logic shared by the WI and WI & GI engines."""

    def __init__(self, cfg, scenario, aquifer_support, injection_efficiency, max_wi_rate):
        self.cfg = cfg
        self.aq = float(aquifer_support)
        self.eff = float(injection_efficiency)
        self.max_wi = float(max_wi_rate)
        M = mobility_ratio(scenario["wf_muo"], cfg["muw"], cfg["krw"], cfg["kro"])
        self.M = M
        self.ea_bt = areal_sweep_bt(cfg["ea_factor"], M)
        wf_factor = 1.0 - self.aq * cfg["aquifer_overlap"]
        self.engine = WaterfloodEngine(
            stoiip_mmstb=scenario["stoiip"], bo=cfg["bo"], bw=cfg["bw"], swi=cfg["swi"],
            sor=cfg["sorw"], ev=scenario["wf_ev"], ea_bt=self.ea_bt,
            coverage=cfg["coverage"] * cfg.get("completeness", 1.0), wf_factor=wf_factor,
        )
        self.loss = float(np.clip(cfg["aquifer_loss"] * self.aq, 0.0, 0.95))
        self.prev_voidage_rb = 0.0

    def injection_step(self, i, t_now, inj_arrays, inj_starts, dt_days):
        """Applies VRR control + facility limit in place. Returns (surface Mstb/d, effective Mrb/d)."""
        total = float(sum(a[i] for a in inj_arrays))
        if self.cfg.get("control", "").startswith("VRR") and total > 0:
            demand = max(0.0, self.cfg["vrr_target"] - self.aq) * self.prev_voidage_rb / self.cfg["bw"]
            if total > demand:
                s = demand / total
                for a in inj_arrays:
                    a[i] *= s
                total = demand
        if total > self.max_wi and total > 0:
            s = self.max_wi / total
            for a in inj_arrays:
                a[i] *= s
            total = self.max_wi
        eff_rb = 0.0
        for a, st0 in zip(inj_arrays, inj_starts):
            if a[i] > 0:
                eff_rb += a[i] * injector_response(t_now, st0, self.cfg["lag"], self.cfg["tau"])
        eff_rb *= self.eff * (1.0 - self.loss) * self.cfg["bw"]
        return total, eff_rb


def apply_economic_limit(production, start, q_limit, t_arr):
    """Shut the well in permanently once its rate drops below q_limit. Returns end time or None."""
    if q_limit is None or q_limit <= 0:
        return None
    after = (t_arr > start) & (production < q_limit)
    if not np.any(after):
        return None
    idx = int(np.argmax(after))
    production[idx:] = 0.0
    return float(t_arr[idx])


def draw_pattern_schematic(scheme_name, ax=None):
    """Plan-view sketch of the injection scheme (injectors = blue triangles, producers = green circles)."""
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(4.2, 4.2))
    else:
        fig = ax.figure
    P, I = [], []
    s = scheme_name
    if s.startswith("Peripheral"):
        th = np.linspace(0, 2 * np.pi, 13)[:-1]
        I = [(1.6 * np.cos(a), 1.1 * np.sin(a)) for a in th]
        P = [(x, y) for x in np.linspace(-1.0, 1.0, 4) for y in np.linspace(-0.55, 0.55, 3)]
        ax.add_patch(Ellipse((0, 0), 3.2, 2.2, fill=False, ls="--", color="steelblue"))
        ax.text(0, -1.45, "OWC / field edge", ha="center", fontsize=8, color="steelblue")
    elif s.startswith("Down-dip"):
        xs = np.linspace(-1.5, 1.5, 7)
        I = [(x, -1.2) for x in xs]
        P = [(x, y) for x in np.linspace(-1.3, 1.3, 5) for y in (0.0, 0.7)]
        ax.text(-1.5, 1.15, "up-dip \u2191", fontsize=8, color="gray")
        ax.axhline(-1.45, color="steelblue", ls="--", lw=1)
        ax.text(0, -1.7, "OWC / aquifer", ha="center", fontsize=8, color="steelblue")
    elif s.startswith("Direct line"):
        for r in range(4):
            y = r * 0.8 - 1.2
            for c in range(5):
                (I if r % 2 == 0 else P).append((c * 0.8 - 1.6, y))
    elif s.startswith("Staggered"):
        for r in range(4):
            y = r * 0.8 - 1.2
            off = 0.4 if r % 2 else 0.0
            for c in range(5):
                (I if r % 2 == 0 else P).append((c * 0.8 - 1.6 + off, y))
    elif s.startswith("5-spot"):
        for r in range(5):
            for c in range(5):
                ((I if (r + c) % 2 == 0 else P)).append((c * 0.7 - 1.4, r * 0.7 - 1.4))
    elif s.startswith("Inverted 7"):
        for r in range(5):
            for c in range(6):
                x = c * 0.6 - 1.5 + (0.3 if r % 2 else 0.0)
                y = r * 0.52 - 1.04
                ((I if (c + (r % 2)) % 3 == 0 else P)).append((x, y))
    elif s.startswith("Inverted 9"):
        for r in range(5):
            for c in range(5):
                ((I if (r % 2 == 1 and c % 2 == 1) else P)).append((c * 0.7 - 1.4, r * 0.7 - 1.4))
    elif s.startswith("Dispersed"):
        rng = np.random.RandomState(7)
        pts = rng.uniform(-1.5, 1.5, size=(18, 2))
        P = [tuple(p) for p in pts[:12]]
        I = [tuple(p) for p in pts[12:]]
    else:
        ax.text(0.5, 0.5, "Custom scheme", ha="center", va="center", transform=ax.transAxes)
    if P:
        ax.scatter(*zip(*P), marker="o", s=70, color="seagreen", edgecolor="k", label="Producer", zorder=3)
    if I:
        ax.scatter(*zip(*I), marker="^", s=80, color="royalblue", edgecolor="k", label="Water injector", zorder=3)
    ax.margins(0.12)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(WI_SCHEME_SHORT.get(scheme_name, scheme_name), fontsize=10)
    if own:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=8, frameon=False)
    return fig


def waterflood_sidebar(field_label="WI"):
    """Sidebar block for the water-injection strategy. Returns a config dict."""
    p = st.session_state.parameters
    st.sidebar.markdown("---")
    st.sidebar.subheader("Water Injection Strategy")
    model_opts = ["Pattern-based (physics-informed)", "Legacy (simple uplift)"]
    wi_model = st.sidebar.radio(
        "Injection model", model_opts,
        index=model_opts.index(p.get("wi_model", model_opts[0])) if p.get("wi_model") in model_opts else 0,
        help="Pattern-based: sweep efficiency, breakthrough, water production, VRR and STOIIP limits. "
             "Legacy: the original uplift = aquifer x injection x efficiency x value-of-water.",
        key="wi_model",
    )
    cfg = {"model": wi_model}
    if not wi_model.startswith("Pattern"):
        return cfg

    scheme = st.sidebar.selectbox(
        "Injection scheme", WI_SCHEME_NAMES,
        index=WI_SCHEME_NAMES.index(p.get("wi_scheme", "Peripheral (edge) flood"))
        if p.get("wi_scheme") in WI_SCHEME_NAMES else 0,
        key="wi_scheme",
    )
    preset = WI_SCHEMES[scheme]
    st.sidebar.caption(preset["note"] + f"  Nominal producer : injector = {preset['pi_ratio']:.0f} : 1.")
    with st.sidebar.expander("Scheme sketch", expanded=False):
        fig_s = draw_pattern_schematic(scheme)
        st.pyplot(fig_s)
        plt.close(fig_s)

    custom = scheme == "Custom" or st.sidebar.checkbox(
        "Fine-tune scheme parameters", value=bool(p.get("wi_custom", False)), key="wi_custom")
    overrides = {}
    if custom:
        ov = p.get("wi_overrides", {}) if p.get("wi_scheme") == scheme else {}
        g = lambda k: float(ov.get(k, preset[k]))
        overrides["pi_ratio"] = _sidebar_value("Nominal producers per injector", 0.5, 6.0, g("pi_ratio"), step=0.1, key=f"ov_pi_{scheme}")
        overrides["ea_factor"] = _sidebar_value("Areal sweep factor (vs 5-spot)", 0.5, 1.4, g("ea_factor"), step=0.01, key=f"ov_ea_{scheme}")
        overrides["lag"] = _sidebar_value("Response lag (years)", 0.0, 5.0, g("lag"), step=0.05, key=f"ov_lag_{scheme}")
        overrides["tau"] = _sidebar_value("Response build-up time (years)", 0.0, 5.0, g("tau"), step=0.05, key=f"ov_tau_{scheme}")
        overrides["aquifer_loss"] = _sidebar_value("Injection lost to aquifer (x aquifer strength)", 0.0, 0.9, g("aquifer_loss"), step=0.01, key=f"ov_loss_{scheme}")
        overrides["aquifer_overlap"] = _sidebar_value("Overlap with natural aquifer drive", 0.0, 1.0, g("aquifer_overlap"), step=0.01, key=f"ov_ovl_{scheme}")
        overrides["coverage"] = _sidebar_value("Fraction of STOIIP reachable by flood", 0.1, 1.0, g("coverage"), step=0.01, key=f"ov_cov_{scheme}")

    ctrl_opts = ["Fixed rate per injector", "VRR target (voidage replacement)"]
    control = st.sidebar.radio(
        "Injection control", ctrl_opts,
        index=ctrl_opts.index(p.get("wi_control", ctrl_opts[0])) if p.get("wi_control") in ctrl_opts else 0,
        help="VRR: injectors only inject what is needed to replace (VRR target - aquifer strength) x voidage. "
             "Injector rates become the per-well capacity.",
        key="wi_control",
    )
    vrr_target = 1.0
    if control.startswith("VRR"):
        vrr_target = _sidebar_value("VRR target", 0.5, 1.5, float(p.get("vrr_target", 1.0)), step=0.01, key="vrr_target")

    st.sidebar.markdown("**Reservoir & fluid (waterflood)**")
    bo = _sidebar_value("Bo (rb/stb)", 1.0, 3.0, float(p.get("wf_bo", 1.25)), step=0.01, key="wf_bo")
    bw = _sidebar_value("Bw (rb/stb)", 0.95, 1.10, float(p.get("wf_bw", 1.01)), step=0.01, key="wf_bw")
    swi = _sidebar_value("Initial water saturation Swi", 0.05, 0.6, float(p.get("wf_swi", 0.20)), step=0.01, key="wf_swi")
    sorw = _sidebar_value("Residual oil to water Sorw", 0.05, 0.5, float(p.get("wf_sorw", 0.25)), step=0.01, key="wf_sorw")
    muo_range = _sidebar_range("Oil viscosity (cp)", 0.1, 200.0, tuple(p.get("wf_muo_range", (1.0, 3.0))), step=0.1, key="wf_muo_range")
    muw = _sidebar_value("Water viscosity (cp)", 0.2, 1.5, float(p.get("wf_muw", 0.5)), step=0.01, key="wf_muw")
    krw = _sidebar_value("krw end-point", 0.05, 1.0, float(p.get("wf_krw", 0.30)), step=0.01, key="wf_krw")
    kro = _sidebar_value("kro end-point", 0.1, 1.0, float(p.get("wf_kro", 0.80)), step=0.01, key="wf_kro")
    ev_range = _sidebar_range("Vertical sweep efficiency Ev", 0.1, 1.0, tuple(p.get("wf_ev_range", (0.55, 0.80))), step=0.01, key="wf_ev_range",
                              help="Heterogeneity (Dykstra-Parsons), layering, crossflow. Homogeneous ~0.8-0.9, very layered ~0.4.")
    if 1.0 - swi - sorw <= 0:
        st.sidebar.error("Swi + Sorw must be < 1.")
        st.stop()
    M_mid = mobility_ratio(np.mean(muo_range), muw, krw, kro)
    st.sidebar.caption(
        f"Mobility ratio M ~ {M_mid:.2f} ({'favourable' if M_mid <= 1 else 'unfavourable'}); "
        f"5-spot E_A at breakthrough ~ {areal_sweep_bt_5spot(M_mid):.2f}; "
        f"displacement efficiency E_D = {(1 - swi - sorw) / (1 - swi):.2f}."
    )

    st.sidebar.markdown("**Scheme comparison**")
    compare = st.sidebar.checkbox("Compare injection schemes", value=bool(p.get("wi_compare", False)), key="wi_compare",
                                  help="Runs the same Monte Carlo (same random numbers) for every selected scheme.")
    compare_list, compare_sims, compare_scale = [], 200, True
    if compare:
        default_cmp = [s for s in (p.get("wi_compare_list") or WI_SCHEME_NAMES[:-1]) if s in WI_SCHEME_NAMES]
        compare_list = st.sidebar.multiselect("Schemes to compare", WI_SCHEME_NAMES, default=default_cmp, key="wi_compare_list")
        compare_sims = _sidebar_value("Simulations per scheme", 50, 2000, int(p.get("wi_compare_sims", 200)), step=50, key="wi_compare_sims")
        compare_scale = st.sidebar.checkbox(
            "Size injector count to each scheme's P:I ratio", value=bool(p.get("wi_compare_scale", True)), key="wi_compare_scale",
            help="On: each scheme gets the injectors it needs (n_prod / ratio). Off: same injectors for every scheme.")

    cfg.update(dict(
        scheme=scheme, custom=custom, overrides=overrides, control=control, vrr_target=vrr_target,
        bo=bo, bw=bw, swi=swi, sorw=sorw, muo_range=tuple(muo_range), muw=muw, krw=krw, kro=kro,
        ev_range=tuple(ev_range), compare=compare, compare_list=list(compare_list),
        compare_sims=int(compare_sims), compare_scale=compare_scale,
    ))
    return cfg


def waterflood_params_for_save(cfg):
    if not cfg:
        return {}
    out = {"wi_model": cfg.get("model")}
    if cfg.get("model", "").startswith("Pattern"):
        out.update({
            "wi_scheme": cfg["scheme"], "wi_custom": cfg["custom"], "wi_overrides": cfg["overrides"],
            "wi_control": cfg["control"], "vrr_target": cfg["vrr_target"],
            "wf_bo": cfg["bo"], "wf_bw": cfg["bw"], "wf_swi": cfg["swi"], "wf_sorw": cfg["sorw"],
            "wf_muo_range": cfg["muo_range"], "wf_muw": cfg["muw"], "wf_krw": cfg["krw"], "wf_kro": cfg["kro"],
            "wf_ev_range": cfg["ev_range"], "wi_compare": cfg["compare"], "wi_compare_list": cfg["compare_list"] or None,
            "wi_compare_sims": cfg["compare_sims"], "wi_compare_scale": cfg["compare_scale"],
        })
    return out


parameters = {}

# Sidebar Project Management
st.sidebar.title("Project Management")
project_option = st.sidebar.radio("Project Option", ["Create New Project", "Load Existing Project"])

# Create New Project
if project_option == "Create New Project":
    project_name = st.sidebar.text_input("Enter Project Name")
    if st.sidebar.button("Create Project"):
        if project_name:
            st.session_state.project_created = True
            st.session_state.project_name = project_name
            st.session_state.parameters = {}
            st.success(f"Project '{project_name}' created successfully!")
        else:
            st.error("Please enter a valid project name.")

# Load Existing Project
elif project_option == "Load Existing Project":
    uploaded_file = st.sidebar.file_uploader("Upload Project File (JSON)", type=["json"])
    if uploaded_file is not None:
        project_data = json.load(uploaded_file)
        st.session_state.project_created = True
        st.session_state.project_name = project_data.get("project_name", "Loaded Project")
        st.session_state.parameters = project_data.get("parameters", {})
        # Restore saved UI choices before the related widgets are instantiated.
        for k, v in st.session_state.parameters.items():
            if k.startswith("dist_") or k == "input_mode":
                st.session_state[k] = v

        st.success(f"Project '{st.session_state.project_name}' loaded successfully!")

if st.session_state.project_created:
    st.sidebar.title(f"Project: {st.session_state.project_name}")
    st.title("Hyperion Simulation Model")

    # Field Type Selection
    field_type_options = [
        "Oil Field",
        "Gas Field",
        "Oil Field with WI",
        "Oil Field with WI & GI",
    ]
    saved_field_type = st.session_state.parameters.get("field_type", "Oil Field")
    if saved_field_type not in field_type_options:
        saved_field_type = "Oil Field"

    field_type = st.sidebar.radio(
        "Select Field Type:",
        field_type_options,
        index=field_type_options.index(saved_field_type),
    )
    is_oil_field = field_type != "Gas Field"



    # Input mode (keep sliders vs manual entry)
    st.sidebar.subheader("Input Mode")
    input_mode = st.sidebar.radio(
        "How do you want to enter parameters?",
        ["Slicers", "Manual entry"],
        index=0 if st.session_state.get("input_mode", "Slicers") == "Slicers" else 1,
        help="Slicers = sliders/range sliders. Manual entry = replace sliders with numeric entry boxes."
    )
    st.session_state.input_mode = input_mode

# ----------------------------
# ----------------------------
# Right-side panel: Parameter Distribution (default Uniform)
# ----------------------------
# Distribution Option toggle (no tabs)
# ----------------------------
if st.session_state.project_created:
    # Choose which panel to show in the LEFT sidebar
    st.sidebar.markdown("---")
    _panel = st.sidebar.radio(
        "Panel",
        ["Main", "Distribution Option"],
        index=0,
        key="panel_mode"
    )

    # Defaults BEFORE widgets are instantiated (so they exist even if user never opens Distribution Option)
    for _k in [
        "dist_initial_pressure","dist_stoiip","dist_ogiip","dist_aquifer",
        "dist_initial_rate","dist_incremental","dist_decline","dist_arpsb",
        "dist_wi_rate","dist_vow","dist_gi_rate","dist_vog","dist_ev","dist_muo"
    ]:
        st.session_state.setdefault(_k, "Uniform")

    if _panel == "Distribution Option":
        st.sidebar.markdown("### Parameter Distribution")
        st.sidebar.caption("Default is **Uniform**. Change only if you need.")
        _show_wi = field_type in ["Oil Field with WI", "Oil Field with WI & GI"]
        _show_gi = field_type in ["Oil Field with WI & GI"]

        # Core ranged parameters
        _dist_select("Initial Pressure", "dist_initial_pressure", container=st.sidebar)
        if field_type == "Gas Field":
            _dist_select("OGIIP", "dist_ogiip", container=st.sidebar)
        else:
            _dist_select("STOIIP", "dist_stoiip", container=st.sidebar)

        _dist_select("Initial Rate", "dist_initial_rate", container=st.sidebar)
        _dist_select("Incremental", "dist_incremental", container=st.sidebar)
        _dist_select("Decline", "dist_decline", container=st.sidebar)
        _dist_select("Arps b", "dist_arpsb", container=st.sidebar)

        if _show_wi:
            st.sidebar.markdown("---")
            st.sidebar.markdown("**Water Injection**")
            _dist_select("Aquifer Strength", "dist_aquifer", container=st.sidebar)
            _dist_select("WI Rate", "dist_wi_rate", container=st.sidebar)
            _dist_select("Value of Water", "dist_vow", container=st.sidebar)
            _dist_select("Vertical Sweep Ev (pattern model)", "dist_ev", container=st.sidebar)
            _dist_select("Oil Viscosity (pattern model)", "dist_muo", container=st.sidebar)

        if _show_gi:
            st.sidebar.markdown("---")
            st.sidebar.markdown("**Gas Injection**")
            _dist_select("GI Rate", "dist_gi_rate", container=st.sidebar)
            _dist_select("Value of Gas", "dist_vog", container=st.sidebar)

    _col_main = st.container()
    with _col_main:
        # Main UI continues below as-is
        pass

    # Convenience locals used later (e.g., project save)
    dist_initial_pressure = st.session_state.get("dist_initial_pressure", "Uniform")
    dist_stoiip = st.session_state.get("dist_stoiip", "Uniform")
    dist_ogiip = st.session_state.get("dist_ogiip", "Uniform")
    dist_aquifer = st.session_state.get("dist_aquifer", "Uniform")
    dist_initial_rate = st.session_state.get("dist_initial_rate", "Uniform")
    dist_incremental = st.session_state.get("dist_incremental", "Uniform")
    dist_decline = st.session_state.get("dist_decline", "Uniform")
    dist_arpsb = st.session_state.get("dist_arpsb", "Uniform")
    dist_wi_rate = st.session_state.get("dist_wi_rate", "Uniform")
    dist_vow = st.session_state.get("dist_vow", "Uniform")
    dist_gi_rate = st.session_state.get("dist_gi_rate", "Uniform")
    dist_vog = st.session_state.get("dist_vog", "Uniform")
# General Parameters
    project_start_date = st.sidebar.date_input("Project Start Date", datetime.strptime(st.session_state.parameters.get("project_start_date", "2027-01-01"), "%Y-%m-%d"))
    project_end_date = st.sidebar.date_input("Project End Date", datetime.strptime(st.session_state.parameters.get("project_end_date", "2035-01-01"), "%Y-%m-%d"))
    max_slots = _sidebar_value("Max Well Slots", 10, 1000, st.session_state.parameters.get("max_slots", 500), step=1, key="max_slots")
    # max_slots = _sidebar_value("Max Well Slots", 10, 1000, st.session_state.parameters.get("max_slots", 500), step=1, key="max_slots")

    # Well slot strategy: Option A (kill oldest) vs Option B (keep highest-rate wells)
    if project_end_date <= project_start_date:
        st.error("Project End Date must be later than Project Start Date.")
        st.stop()

    slot_options = ["Option A – kill oldest wells", "Option B – keep top-rate wells"]
    saved_slot_strategy = st.session_state.parameters.get("slot_strategy", slot_options[0])
    if saved_slot_strategy not in slot_options:
        saved_slot_strategy = slot_options[0]
    slot_strategy = st.sidebar.radio(
        "When max slots are full:",
        slot_options,
        index=slot_options.index(saved_slot_strategy),
        help="Option A: drop the oldest well first. Option B: always keep the highest-rate wells alive.",
    )

    # ---- v4: commonly forgotten global controls ----
    st.sidebar.markdown("**Model controls**")
    random_seed = int(st.sidebar.number_input(
        "Random seed (0 = random every run)", min_value=0, max_value=2**31 - 1,
        value=int(st.session_state.parameters.get("random_seed", 42)), step=1, key="random_seed",
        help="Fix the seed to make results reproducible and to compare cases on identical random draws.",
    ))
    production_uptime = _sidebar_value(
        "Production uptime / efficiency", 0.5, 1.0, float(st.session_state.parameters.get("production_uptime", 1.0)),
        step=0.01, key="production_uptime",
        help="Facility & well availability. Typical 0.90-0.97. Multiplies every producer's rate.",
    )
    economic_limit = _sidebar_value(
        "Economic limit per well (rate units, 0 = off)", 0.0, 5.0, float(st.session_state.parameters.get("economic_limit", 0.0)),
        step=0.01, key="economic_limit",
        help="A producer is shut in permanently once its base rate falls below this value (frees its slot).",
    )
    enforce_volume_cap = st.sidebar.checkbox(
        "Limit cumulative to recoverable in-place volume", value=bool(st.session_state.parameters.get("enforce_volume_cap", True)),
        key="enforce_volume_cap",
        help="Oil: STOIIP x (1 - residual oil fraction). Gas: OGIIP x gas recovery factor. STOIIP/OGIIP is sampled per scenario.",
    )


    
    wf_cfg = {}
    initial_pressure_range = _sidebar_range("Initial Reservoir Pressure (psia)", 1000, 10000, tuple(st.session_state.parameters.get("initial_pressure_range", (3200, 4200))), step=1, key="initial_pressure_range")

    # manual_schedule = []
    # drilling_duration = []
    # oil_color = "lightgreen"
    # gas_color="salmon"
    # water_color="lightblue"
    
    # Oil/Gas Field Parameters
    if field_type == "Oil Field":
        st.write("**Oil Field Selected**")
        profile_color = "springgreen"  # Light blue for oil field
        rate_label = "Oil Rate (Mstb/d)"
        cum_label = "Cumulative Oil (MMSTB)"
        incr_label = "Incremental Oil (MMSTB)"
        title_suffix = "Oil"
        maximum_rate = _sidebar_value("Maximum Oil Rate Limit (Mstb/d)", 10.0, 200.0, st.session_state.parameters.get("maximum_rate", 100.0), step=0.1, key="maximum_rate")
        stoiip_range = _sidebar_range("STOIIP (MMSTB)", 100, 10000, tuple(st.session_state.parameters.get("stoiip_range", (500, 1000))), step=1, key="stoiip_range")
        residual_oil_fraction = _sidebar_value("Residual Oil Fraction", 0.0, 0.5, st.session_state.parameters.get("residual_oil_fraction", 0.2), step=0.01, key="residual_oil_fraction")
        degradation_factor = _sidebar_value("Well Degradation Factor", 0.1, 1.0, st.session_state.parameters.get("degradation_factor", 0.98), step=0.001, key="degradation_factor")
        adjust_schedule = st.sidebar.checkbox("Adjust Drilling Schedule", value=st.session_state.parameters.get("adjust_schedule", False))
        manual_schedule = st.session_state.parameters.get("manual_schedule", []) or []
        drilling_duration = st.session_state.parameters.get("drilling_duration", (85, 120)) or (85, 120)

        if adjust_schedule and manual_schedule:
            updated_manual_schedule = []
            for year, wells in manual_schedule:
                edited_wells = st.sidebar.number_input(
                    f"Year {year} - Number of Wells",
                    min_value=0,
                    value=int(wells),
                    step=1,
                    key=f"year_{year}_wells",
                )
                updated_manual_schedule.append((int(year), int(edited_wells)))
            manual_schedule = updated_manual_schedule
        elif adjust_schedule:
            num_years = st.sidebar.number_input("Number of Years for Drilling Schedule", min_value=1, value=5, step=1)
            manual_schedule = []
            for year in range(1, num_years + 1):
                num_wells = st.sidebar.number_input(f"Year {year} - Number of Wells", min_value=0, value=5, step=1, key=f"year_{year}_wells")
                manual_schedule.append((year, num_wells))
        else:
            num_producers = _sidebar_range("Number of Producers", 1, 100, tuple(st.session_state.parameters.get("num_producers", (10, 20)) or (14, 15)), step=1, key="num_producers")
            drilling_duration = _sidebar_range("Drilling Duration (days)", 0, 200, tuple(st.session_state.parameters.get("drilling_duration", (60, 90)) or (85, 120)), step=1, key="drilling_duration")
    
        # Validation for `num_producers`
        if not adjust_schedule and num_producers[0] >= num_producers[1]:
            st.error("Please select at least 2 wells.")
            st.stop()
        
    elif field_type == "Gas Field":
        st.write("**Gas Field Selected**")
        profile_color = "#ffcccb"  # Light red for gas field
        rate_label = "Gas Rate (MMscf/d)"
        cum_label = "Cumulative Gas (Bcf)"
        incr_label = "Incremental Gas (Bcf)"
        title_suffix = "Gas"
        maximum_rate = _sidebar_value("Maximum Gas Rate Limit (MMscf/d)", 10.0, 200.0, st.session_state.parameters.get("maximum_rate", 100.0), step=0.1, key="maximum_rate")
        ogiip_range = _sidebar_range("OGIIP (Bcf)", 100, 10000, tuple(st.session_state.parameters.get("ogiip_range", (500, 1000))), step=1, key="ogiip_range")
        gas_recovery_factor = _sidebar_value("Gas Recovery Factor", 0.1, 0.9, st.session_state.parameters.get("gas_recovery_factor", 0.7), step=0.01, key="gas_recovery_factor")
        degradation_factor = _sidebar_value("Well Degradation Factor", 0.1, 1.0, st.session_state.parameters.get("degradation_factor", 0.98), step=0.001, key="degradation_factor")
        adjust_schedule = st.sidebar.checkbox("Adjust Drilling Schedule", value=st.session_state.parameters.get("adjust_schedule", False))
        manual_schedule = st.session_state.parameters.get("manual_schedule", [])
        drilling_duration = st.session_state.parameters.get("drilling_duration", (85, 120))  # Default to saved value or a sensible range

        if adjust_schedule and manual_schedule:
            # Populate and update manual schedule from a loaded project
            updated_manual_schedule = []
            for year, wells in manual_schedule:
                edited_wells = st.sidebar.number_input(
                    f"Year {year} - Number of Wells",
                    min_value=0,
                    value=int(wells),
                    step=1,
                    key=f"year_{year}_wells",
                )
                updated_manual_schedule.append((int(year), int(edited_wells)))
            manual_schedule = updated_manual_schedule
        elif adjust_schedule:
            # Initialize manual schedule if not already defined
            num_years = st.sidebar.number_input("Number of Years for Drilling Schedule", min_value=1, value=5, step=1)
            manual_schedule = []
            for year in range(1, num_years + 1):
                num_wells = st.sidebar.number_input(f"Year {year} - Number of Wells", min_value=0, value=5, step=1, key=f"year_{year}_wells")
                manual_schedule.append((year, num_wells))
        else:
            num_producers = _sidebar_range("Number of Producers", 1, 100, tuple(st.session_state.parameters.get("num_producers", (21, 48)) or (21, 48)), step=1, key="num_producers")
            drilling_duration = _sidebar_range("Drilling Duration (days)", 0, 200, tuple(st.session_state.parameters.get("drilling_duration", (85, 120)) or (85, 120)), step=1, key="drilling_duration")

        
    elif field_type == "Oil Field with WI":
        st.write("**Oil Field with Water Injection Selected**")
        profile_color = "springgreen"
        rate_label = "Oil Rate (Mstb/d)"
        cum_label = "Cumulative Oil (MMSTB)"
        incr_label = "Incremental Oil (MMSTB)"
        title_suffix = "Oil"
        maximum_rate = _sidebar_value("Maximum Oil Rate Limit (Mstb/d)", 10.0, 200.0, st.session_state.parameters.get("maximum_rate", 100.0), step=0.1, key="maximum_rate")
        max_water_injection_rate = _sidebar_value("Maximum WI Rate Limit (Mstb/d)", 10.0, 200.0, st.session_state.parameters.get("maximum_win_rate", 100.0), step=0.1, key="maximum_win_rate")
        stoiip_range = _sidebar_range("STOIIP (MMSTB)", 100, 10000, tuple(st.session_state.parameters.get("stoiip_range", (500, 1000))), step=1, key="stoiip_range")
        residual_oil_fraction = _sidebar_value("Residual Oil Fraction", 0.0, 0.5, st.session_state.parameters.get("residual_oil_fraction", 0.2), step=0.01, key="residual_oil_fraction")
        degradation_factor = _sidebar_value("Well Degradation Factor", 0.1, 1.0, st.session_state.parameters.get("degradation_factor", 0.98), step=0.001, key="degradation_factor")

        # WI mode currently requires explicit producer and injector schedules.
        adjust_schedule = False
        drilling_duration = None
        num_producers = None
        manual_schedule = []

        manual_producer_schedule = st.session_state.parameters.get("manual_producer_schedule", []) or []
        manual_injector_schedule = st.session_state.parameters.get("manual_injector_schedule", []) or []

        adjust_producer_schedule = st.sidebar.checkbox(
            "Adjust Drilling Schedule for Producers",
            value=st.session_state.parameters.get("adjust_producer_schedule", True),
        )
        adjust_injector_schedule = st.sidebar.checkbox(
            "Adjust Drilling Schedule for Water Injectors",
            value=st.session_state.parameters.get("adjust_injector_schedule", True),
        )

        if not (adjust_producer_schedule and adjust_injector_schedule):
            st.sidebar.warning("Please select drilling schedule for both Producers and Water Injectors to proceed.")
            st.stop()

        if manual_producer_schedule:
            updated_schedule = []
            for year, wells in manual_producer_schedule:
                edited_wells = st.sidebar.number_input(
                    f"Year {year} - Number of Producers",
                    min_value=0,
                    value=int(wells),
                    step=1,
                    key=f"producer_year_{year}_wells",
                )
                updated_schedule.append((int(year), int(edited_wells)))
            manual_producer_schedule = updated_schedule
        else:
            num_years_producers = st.sidebar.number_input("Number of Years for Producers", min_value=1, value=5, step=1)
            manual_producer_schedule = []
            for year in range(1, num_years_producers + 1):
                num_wells = st.sidebar.number_input(
                    f"Year {year} - Number of Producers",
                    min_value=0,
                    value=5,
                    step=1,
                    key=f"producer_year_{year}_wells",
                )
                manual_producer_schedule.append((year, int(num_wells)))

        if manual_injector_schedule:
            updated_schedule = []
            for year, wells in manual_injector_schedule:
                edited_wells = st.sidebar.number_input(
                    f"Year {year} - Number of Water Injectors",
                    min_value=0,
                    value=int(wells),
                    step=1,
                    key=f"injector_year_{year}_wells",
                )
                updated_schedule.append((int(year), int(edited_wells)))
            manual_injector_schedule = updated_schedule
        else:
            num_years_injectors = st.sidebar.number_input("Number of Years for Water Injectors", min_value=1, value=3, step=1)
            manual_injector_schedule = []
            for year in range(1, num_years_injectors + 1):
                num_injectors = st.sidebar.number_input(
                    f"Year {year} - Number of Water Injectors",
                    min_value=0,
                    value=3,
                    step=1,
                    key=f"injector_year_{year}_wells",
                )
                manual_injector_schedule.append((year, int(num_injectors)))

        if sum(wells for _, wells in manual_producer_schedule) <= 0:
            st.error("Producer drilling schedule must contain at least one well.")
            st.stop()
        if sum(wells for _, wells in manual_injector_schedule) <= 0:
            st.error("Water-injector drilling schedule must contain at least one well.")
            st.stop()

        water_injection_rate = _sidebar_range("Water Injection Rate (Mstb/d)", 0.1, 20.0, tuple(st.session_state.parameters.get("water_injection_rate", (1.0, 10.0))), step=0.1, key="water_injection_rate")
        value_of_water = _sidebar_range("Value of Water", 0.0, 1.0, tuple(st.session_state.parameters.get("value_of_water", (0.3, 0.5))), step=0.01, key="value_of_water")
        aquifer_strength_range = _sidebar_range("Aquifer Strength Range", 0.0, 1.0, tuple(st.session_state.parameters.get("aquifer_strength_range", (0.3, 0.5))), step=0.01, key="aquifer_strength_range")
        water_injection_well_life = _sidebar_range("Water Injection Well Life (years)", 1, 50, tuple(st.session_state.parameters.get("water_injection_well_life", (20, 25))), step=1, key="water_injection_well_life")
        water_injection_efficiency = _sidebar_value("Water Injection Efficiency", 0.0, 1.0, st.session_state.parameters.get("water_injection_efficiency", 0.5), step=0.01, key="water_injection_efficiency")
        wf_cfg = waterflood_sidebar()

    elif field_type == "Oil Field with WI & GI":
        st.write("**Oil Field with Water and Gas Injection Selected**")
        profile_color = "springgreen"
        rate_label = "Oil Rate (Mstb/d)"
        cum_label = "Cumulative Oil (MMSTB)"
        incr_label = "Incremental Oil (MMSTB)"
        title_suffix = "Oil"
        maximum_rate = _sidebar_value("Maximum Oil Rate Limit (Mstb/d)", 10.0, 200.0, st.session_state.parameters.get("maximum_rate", 100.0), step=0.1, key="maximum_rate")
        max_water_injection_rate = _sidebar_value("Maximum WI Rate Limit (Mstb/d)", 10.0, 200.0, st.session_state.parameters.get("maximum_win_rate", 100.0), step=0.1, key="maximum_win_rate")
        max_gas_injection_rate = _sidebar_value("Maximum GI Rate Limit (MMscf/d)", 10.0, 250.0, st.session_state.parameters.get("maximum_gin_rate", 100.0), step=0.1, key="maximum_gin_rate")
        stoiip_range = _sidebar_range("STOIIP (MMSTB)", 100, 10000, tuple(st.session_state.parameters.get("stoiip_range", (500, 1000))), step=1, key="stoiip_range")
        residual_oil_fraction = _sidebar_value("Residual Oil Fraction", 0.0, 0.5, st.session_state.parameters.get("residual_oil_fraction", 0.2), step=0.01, key="residual_oil_fraction")
        degradation_factor = _sidebar_value("Well Degradation Factor", 0.1, 1.0, st.session_state.parameters.get("degradation_factor", 0.98), step=0.001, key="degradation_factor")

        # WI & GI mode currently requires explicit schedules for all well types.
        adjust_schedule = False
        drilling_duration = None
        num_producers = None
        manual_schedule = []

        manual_producer_schedule = st.session_state.parameters.get("manual_producer_schedule", []) or []
        manual_injector_schedule = st.session_state.parameters.get("manual_injector_schedule", []) or []
        manual_gas_injector_schedule = st.session_state.parameters.get("manual_gas_injector_schedule", []) or []

        adjust_producer_schedule = st.sidebar.checkbox(
            "Adjust Drilling Schedule for Producers",
            value=st.session_state.parameters.get("adjust_producer_schedule", True),
        )
        adjust_water_injector_schedule = st.sidebar.checkbox(
            "Adjust Drilling Schedule for Water Injectors",
            value=st.session_state.parameters.get("adjust_water_injector_schedule", True),
        )
        adjust_gas_injector_schedule = st.sidebar.checkbox(
            "Adjust Drilling Schedule for Gas Injectors",
            value=st.session_state.parameters.get("adjust_gas_injector_schedule", True),
        )

        if not (adjust_producer_schedule and adjust_water_injector_schedule and adjust_gas_injector_schedule):
            st.sidebar.warning("Please select drilling schedule for Producers, Water Injectors, and Gas Injectors to proceed.")
            st.stop()

        if manual_producer_schedule:
            updated_schedule = []
            for year, wells in manual_producer_schedule:
                edited_wells = st.sidebar.number_input(
                    f"Year {year} - Number of Producers",
                    min_value=0,
                    value=int(wells),
                    step=1,
                    key=f"producer_year_{year}_wells",
                )
                updated_schedule.append((int(year), int(edited_wells)))
            manual_producer_schedule = updated_schedule
        else:
            num_years_producers = st.sidebar.number_input("Number of Years for Producers", min_value=1, value=5, step=1)
            manual_producer_schedule = []
            for year in range(1, num_years_producers + 1):
                num_wells = st.sidebar.number_input(
                    f"Year {year} - Number of Producers",
                    min_value=0,
                    value=5,
                    step=1,
                    key=f"producer_year_{year}_wells",
                )
                manual_producer_schedule.append((year, int(num_wells)))

        if manual_injector_schedule:
            updated_schedule = []
            for year, wells in manual_injector_schedule:
                edited_wells = st.sidebar.number_input(
                    f"Year {year} - Number of Water Injectors",
                    min_value=0,
                    value=int(wells),
                    step=1,
                    key=f"injector_year_{year}_wells",
                )
                updated_schedule.append((int(year), int(edited_wells)))
            manual_injector_schedule = updated_schedule
        else:
            num_years_water_injectors = st.sidebar.number_input("Number of Years for Water Injectors", min_value=1, value=3, step=1)
            manual_injector_schedule = []
            for year in range(1, num_years_water_injectors + 1):
                num_injectors = st.sidebar.number_input(
                    f"Year {year} - Number of Water Injectors",
                    min_value=0,
                    value=3,
                    step=1,
                    key=f"injector_year_{year}_wells",
                )
                manual_injector_schedule.append((year, int(num_injectors)))

        if manual_gas_injector_schedule:
            updated_schedule = []
            for year, wells in manual_gas_injector_schedule:
                edited_wells = st.sidebar.number_input(
                    f"Year {year} - Number of Gas Injectors",
                    min_value=0,
                    value=int(wells),
                    step=1,
                    key=f"gas_injector_year_{year}_wells",
                )
                updated_schedule.append((int(year), int(edited_wells)))
            manual_gas_injector_schedule = updated_schedule
        else:
            num_years_gas_injectors = st.sidebar.number_input("Number of Years for Gas Injectors", min_value=1, value=3, step=1)
            manual_gas_injector_schedule = []
            for year in range(1, num_years_gas_injectors + 1):
                num_injectors = st.sidebar.number_input(
                    f"Year {year} - Number of Gas Injectors",
                    min_value=0,
                    value=3,
                    step=1,
                    key=f"gas_injector_year_{year}_wells",
                )
                manual_gas_injector_schedule.append((year, int(num_injectors)))

        if sum(wells for _, wells in manual_producer_schedule) <= 0:
            st.error("Producer drilling schedule must contain at least one well.")
            st.stop()
        if sum(wells for _, wells in manual_injector_schedule) <= 0:
            st.error("Water-injector drilling schedule must contain at least one well.")
            st.stop()
        if sum(wells for _, wells in manual_gas_injector_schedule) <= 0:
            st.error("Gas-injector drilling schedule must contain at least one well.")
            st.stop()

        water_injection_rate = _sidebar_range("Water Injection Rate (Mstb/d)", 0.1, 20.0, tuple(st.session_state.parameters.get("water_injection_rate", (1.0, 10.0))), step=0.1, key="water_injection_rate")
        value_of_water = _sidebar_range("Value of Water", 0.0, 1.0, tuple(st.session_state.parameters.get("value_of_water", (0.3, 0.5))), step=0.01, key="value_of_water")
        aquifer_strength_range = _sidebar_range("Aquifer Strength Range", 0.0, 1.0, tuple(st.session_state.parameters.get("aquifer_strength_range", (0.3, 0.5))), step=0.01, key="aquifer_strength_range")
        water_injection_well_life = _sidebar_range("Water Injection Well Life (years)", 1, 50, tuple(st.session_state.parameters.get("water_injection_well_life", (5, 15))), step=1, key="water_injection_well_life")
        water_injection_efficiency = _sidebar_value("Water Injection Efficiency", 0.0, 1.0, st.session_state.parameters.get("water_injection_efficiency", 0.5), step=0.01, key="water_injection_efficiency")
        wf_cfg = waterflood_sidebar()

        gas_injection_rate = _sidebar_range("Gas Injection Rate (MMscf/d)", 0.1, 200.0, tuple(st.session_state.parameters.get("gas_injection_rate", (10.0, 50.0))), step=0.1, key="gas_injection_rate")
        value_of_gas = _sidebar_range("Value of Gas", 0.0, 1.0, tuple(st.session_state.parameters.get("value_of_gas", (0.3, 0.5))), step=0.01, key="value_of_gas")
        gas_injection_well_life = _sidebar_range("Gas Injection Well Life (years)", 1, 50, tuple(st.session_state.parameters.get("gas_injection_well_life", (5, 15))), step=1, key="gas_injection_well_life")
        gas_injection_efficiency = _sidebar_value("Gas Injection Efficiency", 0.0, 1.0, st.session_state.parameters.get("gas_injection_efficiency", 0.5), step=0.01, key="gas_injection_efficiency")

    # st.write("Additional parameters and configurations loaded based on the selected field type.")



    # Decline Parameters
    if field_type == "Gas Field":
        initial_rate_label = "Initial Gas Rate (MMscf/d)"
        initial_rate_default = tuple(st.session_state.parameters.get("initial_rate", (10.0, 50.0)))
        initial_rate = _sidebar_range(
            initial_rate_label, 0.1, 200.0, initial_rate_default,
            step=0.1, key="initial_rate"
        )
    else:
        initial_rate_label = "Initial Oil Rate (Mstb/d)"
        initial_rate_default = tuple(st.session_state.parameters.get("initial_rate", (0.8, 3.2)))
        initial_rate = _sidebar_range(
            initial_rate_label, 0.01, 20.0, initial_rate_default,
            step=0.01, key="initial_rate"
        )
    incremental_factor = _sidebar_range("Incremental Factor", 0.0, 1.0, tuple(st.session_state.parameters.get("incremental_factor", (0.3, 0.9))), step=0.01, key="incremental_factor")
    yearly_decline = _sidebar_range("Yearly Decline (%)", 0, 200, tuple(st.session_state.parameters.get("yearly_decline", (10, 45))), step=1, key="yearly_decline")
    arps_b = _sidebar_range("Arps Decline Parameter b", 0.0, 1.0, tuple(st.session_state.parameters.get("arps_b", (0.0, 0.5))), step=0.01, key="arps_b")
    simulation_number = _sidebar_value("Number of Simulations", 100, 10000, st.session_state.parameters.get("simulation_number", 1000), step=100, key="simulation_number")





    # Economics Checkbox (always visible)
    st.sidebar.subheader("Additional Options")
    calculate_tornado = st.sidebar.checkbox("Calculate OAT (Tornado)", value=st.session_state.parameters.get("calculate_tornado", False))
    diversify_assumptions = st.sidebar.checkbox("Diversify All Wells", value=st.session_state.parameters.get("diversify_assumptions", False))
    calculate_water_cut = st.sidebar.checkbox("Calculate Water Cut", value=st.session_state.parameters.get("calculate_water_cut", False)) if is_oil_field else False
    calculate_gor = st.sidebar.checkbox("Calculate GOR", value=st.session_state.parameters.get("calculate_gor", False)) if is_oil_field else False
    calculate_cgr = st.sidebar.checkbox("Calculate CGR", value=st.session_state.parameters.get("calculate_cgr", False)) if field_type == "Gas Field" else False
    calculate_wgr = st.sidebar.checkbox("Calculate WGR", value=st.session_state.parameters.get("calculate_wgr", False)) if field_type == "Gas Field" else False
    calculate_economics = st.sidebar.checkbox("Calculate Economics", value=st.session_state.parameters.get("calculate_economics", False))
    export_csvs = st.sidebar.checkbox("Export Results to CSV", value=st.session_state.parameters.get("export_csvs", False))

    uploaded_csv = None
    uploaded_gas_type_curve = None

    if is_oil_field and (calculate_water_cut or calculate_gor):
        uploaded_csv = st.sidebar.file_uploader(
            "Upload Oil Type Curve CSV",
            type=["csv"],
            help="Required columns depend on the selected calculations: Normalized Cum Oil, MMstb; Water Cut, fr; GOR, scf/stb.",
        )

    if field_type == "Gas Field" and (calculate_cgr or calculate_wgr):
        uploaded_gas_type_curve = st.sidebar.file_uploader(
            "Upload Gas Type Curve CSV",
            type=["csv"],
            help="Ensure the CSV contains columns: 'Normalized Cumulative Gas (Bcf)', 'CGR (bbl/MMscf)', 'WGR (bbl/MMscf)'.",
        )

    # Save Parameters
    params_update = {
        "field_type": field_type,
        "project_start_date": project_start_date.isoformat(),
        "project_end_date": project_end_date.isoformat(),
        "input_mode": st.session_state.get("input_mode", "Slicers"),
        "max_slots": max_slots,
        "slot_strategy": slot_strategy,
        "initial_pressure_range": initial_pressure_range,
        "maximum_rate": maximum_rate,
        "degradation_factor": degradation_factor,
        "initial_rate": initial_rate,
        "incremental_factor": incremental_factor,
        "yearly_decline": yearly_decline,
        "arps_b": arps_b,
        "simulation_number": simulation_number,
        "dist_initial_pressure": dist_initial_pressure,
        "dist_stoiip": dist_stoiip,
        "dist_ogiip": dist_ogiip,
        "dist_aquifer": dist_aquifer,
        "dist_initial_rate": dist_initial_rate,
        "dist_incremental": dist_incremental,
        "dist_decline": dist_decline,
        "dist_arpsb": dist_arpsb,
        "dist_wi_rate": dist_wi_rate,
        "dist_vow": dist_vow,
        "dist_gi_rate": dist_gi_rate,
        "dist_vog": dist_vog,
        "dist_ev": st.session_state.get("dist_ev", "Uniform"),
        "dist_muo": st.session_state.get("dist_muo", "Uniform"),
        "calculate_tornado": calculate_tornado,
        "diversify_assumptions": diversify_assumptions,
        "calculate_water_cut": calculate_water_cut,
        "calculate_gor": calculate_gor,
        "calculate_cgr": calculate_cgr,
        "calculate_wgr": calculate_wgr,
        "calculate_economics": calculate_economics,
        "export_csvs": export_csvs,
        "random_seed": random_seed,
        "production_uptime": production_uptime,
        "economic_limit": economic_limit,
        "enforce_volume_cap": enforce_volume_cap,
    }
    params_update.update(waterflood_params_for_save(wf_cfg))

    if field_type in ("Oil Field", "Gas Field"):
        params_update.update({
            "adjust_schedule": adjust_schedule,
            "manual_schedule": manual_schedule if adjust_schedule else None,
            "num_producers": num_producers if not adjust_schedule else None,
            "drilling_duration": drilling_duration if not adjust_schedule else None,
        })

    if field_type == "Oil Field":
        params_update.update({
            "stoiip_range": stoiip_range,
            "residual_oil_fraction": residual_oil_fraction,
        })
    elif field_type == "Gas Field":
        params_update.update({
            "ogiip_range": ogiip_range,
            "gas_recovery_factor": gas_recovery_factor,
        })
    elif field_type == "Oil Field with WI":
        params_update.update({
            "stoiip_range": stoiip_range,
            "residual_oil_fraction": residual_oil_fraction,
            "maximum_win_rate": max_water_injection_rate,
            "adjust_producer_schedule": adjust_producer_schedule,
            "adjust_injector_schedule": adjust_injector_schedule,
            "manual_producer_schedule": manual_producer_schedule,
            "manual_injector_schedule": manual_injector_schedule,
            "water_injection_rate": water_injection_rate,
            "value_of_water": value_of_water,
            "aquifer_strength_range": aquifer_strength_range,
            "water_injection_well_life": water_injection_well_life,
            "water_injection_efficiency": water_injection_efficiency,
        })
    elif field_type == "Oil Field with WI & GI":
        params_update.update({
            "stoiip_range": stoiip_range,
            "residual_oil_fraction": residual_oil_fraction,
            "maximum_win_rate": max_water_injection_rate,
            "maximum_gin_rate": max_gas_injection_rate,
            "adjust_producer_schedule": adjust_producer_schedule,
            "adjust_water_injector_schedule": adjust_water_injector_schedule,
            "adjust_gas_injector_schedule": adjust_gas_injector_schedule,
            "manual_producer_schedule": manual_producer_schedule,
            "manual_injector_schedule": manual_injector_schedule,
            "manual_gas_injector_schedule": manual_gas_injector_schedule,
            "water_injection_rate": water_injection_rate,
            "value_of_water": value_of_water,
            "aquifer_strength_range": aquifer_strength_range,
            "water_injection_well_life": water_injection_well_life,
            "water_injection_efficiency": water_injection_efficiency,
            "gas_injection_rate": gas_injection_rate,
            "value_of_gas": value_of_gas,
            "gas_injection_well_life": gas_injection_well_life,
            "gas_injection_efficiency": gas_injection_efficiency,
        })

    st.session_state.parameters.update(params_update)

    # # Simulation Placeholder
    # if st.sidebar.button("Run Simulation"):
    #     st.write("Running Simulation for **{}**".format(field_type))

    # ----------------------------
    # Simulation control (Run + Save)
    # ----------------------------
    st.sidebar.subheader("Simulation Control")

    run_clicked = st.sidebar.button(
        "Run Simulation",
        type="primary",
        help="The model will only run when you press this button. If you change any inputs, press it again to re-run.",
    )

    save_clicked = st.sidebar.button(
        "Save Project",
        help="Save all current selected inputs (including parameter ranges and distribution choices) to a JSON project file.",
    )

    if save_clicked:
        payload = {
            "project_name": st.session_state.get("project_name", "Hyperion_Project"),
            "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "parameters": _json_safe(st.session_state.get("parameters", {})),
        }
        st.session_state["__project_payload__"] = payload
        st.sidebar.success("Project prepared. Choose where to save below.")

    if "__project_payload__" in st.session_state:
        with st.sidebar.expander("Save options", expanded=True):
            save_method = st.radio(
                "Save to:",
                ["Download to my computer", "Save to server path"],
                index=0,
                key="save_method",
            )
            default_name = re.sub(
                r"[^A-Za-z0-9_\-]+",
                "_",
                st.session_state.get("project_name", "Hyperion_Project"),
            ).strip("_") or "Hyperion_Project"
            filename = st.text_input(
                "File name",
                value=f"{default_name}.json",
                key="save_filename",
            )
            data_bytes = json.dumps(
                st.session_state["__project_payload__"],
                indent=2,
                ensure_ascii=False,
            ).encode("utf-8")

            if save_method == "Download to my computer":
                st.download_button(
                    "Download Project JSON",
                    data=data_bytes,
                    file_name=filename,
                    mime="application/json",
                )
            else:
                server_path = st.text_input(
                    "Server folder path (where this app is running)",
                    value=os.getcwd(),
                    key="save_server_path",
                )
                if st.button("Save to server", key="save_to_server_btn"):
                    try:
                        os.makedirs(server_path, exist_ok=True)
                        full_path = os.path.join(server_path, filename)
                        with open(full_path, "wb") as f:
                            f.write(data_bytes)
                        st.success(f"Saved to: {full_path}")
                    except Exception as e:
                        st.error(f"Could not save to server path: {e}")

    # ----------------------------
    # Run gating (independent from Save)
    # ----------------------------
    current_hash = _param_hash(st.session_state.get("parameters", {}))

    if run_clicked:
        st.session_state["__last_run_hash__"] = current_hash
        st.session_state["__has_run__"] = True

    # Require a fresh Run click if inputs changed since last run
    if (not st.session_state.get("__has_run__", False)) or (st.session_state.get("__last_run_hash__") != current_hash):
        st.info("Adjust parameters on the left, then press **Run Simulation**.")
        st.stop()

    # Simulation time
    simulation_years = (project_end_date - project_start_date).days / 365.25
    num_time_steps = max(2, int(np.ceil(simulation_years * 12)) + 1)
    t = np.linspace(0, simulation_years, num_time_steps)
    DT_DAYS = float((t[1] - t[0]) * 365.25)  # true time-step length (days)
    if random_seed > 0:
        np.random.seed(random_seed)
    is_wf_pattern = bool(wf_cfg) and str(wf_cfg.get("model", "")).startswith("Pattern")
    # st.write(f"Simulation duration: {simulation_years:.2f} years with {len(t)} intervals.")


    #----------------------------------------------------------------------------------------------------------
    # Function to calculate drilling schedule based on manual schedule
    def calculate_drilling_schedule(manual_schedule):
        """
        Create a drilling schedule that distributes wells evenly within each year.
        Handles years with 0 wells by skipping them.
        """
        schedule = []  # List to store start times for all wells
        cumulative_year_offset = 0  # Track the cumulative year offset

        for year, wells in manual_schedule:
            if wells == 0:
                cumulative_year_offset += 1  # Skip this year
                continue  # Go to the next year

            duration_per_well = 1.0 / wells  # Fraction of the year for each well
            start_time_base = cumulative_year_offset  # Start of the current year

            for well in range(wells):
                # Spread wells evenly throughout the year
                start_time = start_time_base + well * duration_per_well
                schedule.append(start_time)

            cumulative_year_offset += 1  # Move to the next year

        return schedule
    #----------------------------------------------------------------------------------------------------------

    # Function for Arps decline
    def arps_decline(t, qi, di, b):
        denominator = 1 + b * di * t
        denominator = np.maximum(denominator, 1e-6)  # Prevent division by zero
        if np.isclose(b, 0):
            return qi * np.exp(-di * t)
        else:
            return qi / denominator ** (1 / b)
    #----------------------------------------------------------------------------------------------------------
        
    # Generate well start times based on field type
    if field_type == "Oil Field" or field_type == "Gas Field":
        # Existing logic for Oil Field and Gas Field
        if adjust_schedule:
            well_start_times = calculate_drilling_schedule(manual_schedule)
        else:
            well_start_times = np.random.uniform(0, simulation_years, size=num_producers[1])
    
    elif field_type == "Oil Field with WI":
        # Separate schedules for producers and water injectors
        producer_start_times = []
        injector_start_times = []
        
        if adjust_producer_schedule:
            # Generate start times for producers
            producer_start_times = calculate_drilling_schedule(manual_producer_schedule)
        else:
            # Randomly distribute producer wells
            producer_start_times = np.random.uniform(0, simulation_years, size=len(manual_producer_schedule))
    
        if adjust_injector_schedule:
            # Generate start times for injectors
            injector_start_times = calculate_drilling_schedule(manual_injector_schedule)
        else:
            # Randomly distribute injector wells
            injector_start_times = np.random.uniform(0, simulation_years, size=len(manual_injector_schedule))
    
    elif field_type == "Oil Field with WI & GI":
        # Separate schedules for producers, water injectors, and gas injectors
        producer_start_times = []
        water_injector_start_times = []
        gas_injector_start_times = []
        
        if adjust_producer_schedule:
            # Generate start times for producers
            producer_start_times = calculate_drilling_schedule(manual_producer_schedule)
        else:
            # Randomly distribute producer wells
            producer_start_times = np.random.uniform(0, simulation_years, size=len(manual_producer_schedule))
    
        if adjust_water_injector_schedule:
            # Generate start times for water injectors
            water_injector_start_times = calculate_drilling_schedule(manual_injector_schedule)
        else:
            # Randomly distribute water injector wells
            water_injector_start_times = np.random.uniform(0, simulation_years, size=len(manual_injector_schedule))
    
        if adjust_gas_injector_schedule:
            # Generate start times for gas injectors
            gas_injector_start_times = calculate_drilling_schedule(manual_gas_injector_schedule)
        else:
            # Randomly distribute gas injector wells
            gas_injector_start_times = np.random.uniform(0, simulation_years, size=len(manual_gas_injector_schedule))
        
        
    #----------------------------------------------------------------------------------------------------------

    #----------------------------------------------------------------------------------------------------------

    def calculate_production_profiles(t, scenario, max_slots, diversify_assumptions, degradation_factor, max_oil_rate):
        num_wells = scenario["num_wells"]
        drilling_duration_range = scenario["drilling_duration"]
        di_range = scenario["decline_rate"]
        b_range = scenario["b"]
        initial_rate_range = scenario["initial_rate"]
        manual_start_times = scenario.get("well_start_times") or []

        well_productions = []  # Store individual well production for each well
        total_production = np.zeros_like(t)  # Initialize total production array
        active_wells = []  # List of currently active wells (indexes)
        well_schedule = []  # Well schedules for Gantt chart
        killed_wells = set()  # Track wells that have been permanently killed

        # Track the current time offset for drilling
        current_time_offset = 0
        recoverable_k = scenario.get("recoverable_k")  # Mstb or MMscf
        cum_k = 0.0

        # Generate random assumptions if not diversifying
        if not diversify_assumptions:
            rate = sample_range(initial_rate_range, get_dist("dist_initial_rate"))  # Same initial rate for all wells
            di = sample_range(di_range, get_dist("dist_decline")) / 100  # Same decline rate for all wells
            b = sample_range(b_range, get_dist("dist_arpsb"))  # Same Arps b parameter for all wells

        for j in range(num_wells):
            if diversify_assumptions:
                # Generate random assumptions for each well
                rate = sample_range(initial_rate_range, get_dist("dist_initial_rate"))
                di = sample_range(di_range, get_dist("dist_decline")) / 100
                b = sample_range(b_range, get_dist("dist_arpsb"))
            else:
                # Apply degradation factor for wells beyond P1
                if j > 0:
                    rate *= degradation_factor

            # Determine start time for the well
            if adjust_schedule:
                # Use manual schedule well start times
                time_offset = manual_start_times[j] if j < len(manual_start_times) else t[-1]
            else:
                # Default random drilling schedule
                if j == 0:
                    time_offset = 0  # First well starts at the beginning
                else:
                    drilling_duration = np.random.uniform(*drilling_duration_range) / 365.25  # Convert days to years
                    current_time_offset += drilling_duration
                    time_offset = current_time_offset

            # Generate production profile for the well
            production = arps_decline(t - time_offset, rate, di, b) * production_uptime

            # Ensure production starts only after the first well's actual start time
            production[t < time_offset] = 0  # Zero out production before the well starts
            econ_end = apply_economic_limit(production, time_offset, economic_limit, t)

            well_productions.append(production)

            # Record well schedule
            well_schedule.append({
                "well": f"P{j+1}",
                "start": time_offset,
                "end": econ_end if econ_end is not None else t[-1],  # econ limit / end of simulation / killed
                "rate": rate,
                "di": di,
                "b": b,
            })

        # Dynamically manage active and inactive wells.
        # A well is only removed for slot capacity when a new scheduled well is ready to enter.
        for i in range(len(t)):
            # Remove wells that have naturally reached their scheduled end.
            active_wells = [w for w in active_wells if well_schedule[w]["end"] >= t[i]]

            ready_wells = [
                j for j in range(num_wells)
                if j not in killed_wells
                and j not in active_wells
                and t[i] >= well_schedule[j]["start"]
                and well_schedule[j]["end"] >= t[i]
            ]

            for j in ready_wells:
                if len(active_wells) >= max_slots:
                    if slot_strategy.startswith("Option A"):
                        kill_pos = 0
                    else:
                        current_rates = [well_productions[w][i] for w in active_wells]
                        kill_pos = int(np.argmin(current_rates))

                    kill_index = active_wells.pop(kill_pos)
                    killed_wells.add(kill_index)
                    well_productions[kill_index][i:] = 0.0
                    well_schedule[kill_index]["end"] = t[i]

                active_wells.append(j)

            production_rate = sum(well_productions[w][i] for w in active_wells)

            if production_rate > max_oil_rate and production_rate > 0:
                scaling_factor = max_oil_rate / production_rate
                for well_index in active_wells:
                    well_productions[well_index][i] *= scaling_factor
                production_rate = max_oil_rate

            # Recoverable-volume cap (STOIIP x (1-Sor fraction) or OGIIP x RF), per scenario
            if recoverable_k is not None and production_rate > 0:
                remaining = max(recoverable_k - cum_k, 0.0)
                if production_rate * DT_DAYS > remaining:
                    s_cap = remaining / (production_rate * DT_DAYS)
                    for well_index in active_wells:
                        well_productions[well_index][i] *= s_cap
                    production_rate *= s_cap
                cum_k += production_rate * DT_DAYS

        total_production = np.sum(well_productions, axis=0) if well_productions else np.zeros_like(t)

        # Ensure killed wells have accurate schedules
        for j in killed_wells:
            if np.any(well_productions[j] > 0):
                last_production_index = np.max(np.where(well_productions[j] > 0))
                well_schedule[j]["end"] = t[last_production_index]
            else:
                well_schedule[j]["end"] = well_schedule[j]["start"]  # No production at all
                
        # Debugging output for scenario if needed (I checked several times)
        # print("\nDebugging Scenario:")
        # for well in well_schedule:
        #     start_date = datetime(2029, 4, 1) + timedelta(days=well["start"] * 365.25)
        #     end_date = datetime(2029, 4, 1) + timedelta(days=well["end"] * 365.25)
        #     life_years = well["end"] - well["start"]
        #     print(f"Well {well['well']}: Starts at {start_date.date()}, ends at {end_date.date()}, life = {life_years:.2f} years.")

        return total_production, len(active_wells), well_schedule, well_productions
#--------------------------------------------------------------------------------------------------------------




# OIL FIELD with WI OPTION
#---------------------------------------------------------------------------------------------------------------
    def calculate_production_profiles_with_WI(t, scenario, max_slots, diversify_assumptions, degradation_factor, max_oil_rate, max_water_injection_rate):
        num_producers = scenario["num_producers"]
        num_water_injectors = scenario["num_injectors"]
        di_range = scenario["decline_rate"]
        b_range = scenario["b"]
        initial_rate_range = scenario["initial_rate"]
        water_injection_rate_range = scenario["water_injection_rate"]
        water_injection_efficiency = scenario["water_injection_efficiency"]
        aquifer_strength_range = scenario["aquifer_strength"]
        water_injection_life_range = scenario["water_injection_well_life"]
        value_of_water_range = scenario["value_of_water"]
        wf = scenario.get("wf_cfg")  # None => legacy uplift model

        producer_productions = []
        water_injections = []
        total_oil_production = np.zeros_like(t)
        total_water_injection = np.zeros_like(t)
        total_water_production = np.zeros_like(t)
        effective_injection_rb = np.zeros_like(t)
        incremental_wf_oil = np.zeros_like(t)
        active_producers = []
        active_water_injectors = []
        well_schedule = []
        killed_producers = set()
        killed_water_injectors = set()
        water_injection_rate = sample_range(water_injection_rate_range, get_dist("dist_wi_rate"))
        aquifer_support = sample_range(aquifer_strength_range, get_dist("dist_aquifer"))
        water_injection_life = np.random.uniform(*water_injection_life_range)
        value_of_water = sample_range(value_of_water_range, get_dist("dist_vow"))

        # Generate random assumptions if not diversifying
        if not diversify_assumptions:
            rate = sample_range(initial_rate_range, get_dist("dist_initial_rate"))
            di = sample_range(di_range, get_dist("dist_decline")) / 100
            b = sample_range(b_range, get_dist("dist_arpsb"))

        producer_start_times = scenario.get("producer_start_times", [0] * num_producers)
        injector_start_times = scenario.get("injector_start_times", [0] * num_water_injectors)

        # Process Producers
        for j in range(num_producers):
            if diversify_assumptions:
                rate = sample_range(initial_rate_range, get_dist("dist_initial_rate"))
                di = sample_range(di_range, get_dist("dist_decline")) / 100
                b = sample_range(b_range, get_dist("dist_arpsb"))
            else:
                if j > 0:
                    rate *= degradation_factor

            time_offset = producer_start_times[j] if j < len(producer_start_times) else t[-1]
            production = arps_decline(t - time_offset, rate, di, b) * production_uptime
            production[t < time_offset] = 0
            econ_end = apply_economic_limit(production, time_offset, economic_limit, t)
            producer_productions.append(production)

            well_schedule.append({
                "well": f"P{j+1}",
                "start": time_offset,
                "end": econ_end if econ_end is not None else t[-1],
                "rate": rate,
                "di": di,
                "b": b,
            })

        # Process Water Injectors
        for j in range(num_water_injectors):
            if diversify_assumptions:
                water_injection_rate = sample_range(water_injection_rate_range, get_dist("dist_wi_rate"))
                water_injection_life = np.random.uniform(*water_injection_life_range)
            else:
                if j > 0:
                    water_injection_rate *= degradation_factor
                water_injection_life = np.random.uniform(*water_injection_life_range)

            time_offset = injector_start_times[j] if j < len(injector_start_times) else t[-1]
            end_time = time_offset + water_injection_life
            injection = np.full_like(t, water_injection_rate)
            injection[t < time_offset] = 0
            injection[t > end_time] = 0
            water_injections.append(injection)

            well_schedule.append({
                "well": f"WI{j+1}",
                "start": time_offset,
                "end": end_time,
                "rate": water_injection_rate,
            })

        controller = None
        if wf is not None:
            controller = WaterfloodController(wf, scenario, aquifer_support, water_injection_efficiency, max_water_injection_rate)
        recoverable_k = scenario.get("recoverable_k")
        cum_k = 0.0

        # Combine killed wells
        killed_wells = killed_producers.union(killed_water_injectors)
        active_wells = active_producers + active_water_injectors

        # Slot constraints and production updates.
        for i in range(len(t)):
            # Remove wells whose scheduled life has ended.
            active_wells = [w for w in active_wells if well_schedule[w]["end"] >= t[i]]

            ready_wells = [
                j for j in range(num_producers + num_water_injectors)
                if j not in killed_wells
                and j not in active_wells
                and t[i] >= well_schedule[j]["start"]
                and well_schedule[j]["end"] >= t[i]
            ]

            for j in ready_wells:
                if len(active_wells) >= max_slots:
                    if slot_strategy.startswith("Option A"):
                        kill_pos = 0
                    else:
                        current_vals = []
                        for w in active_wells:
                            if w < num_producers:
                                current_vals.append(producer_productions[w][i])
                            else:
                                current_vals.append(water_injections[w - num_producers][i])
                        kill_pos = int(np.argmin(current_vals))

                    kill_index = active_wells.pop(kill_pos)
                    killed_wells.add(kill_index)
                    if kill_index < num_producers:
                        producer_productions[kill_index][i:] = 0.0
                    else:
                        water_injections[kill_index - num_producers][i:] = 0.0
                    well_schedule[kill_index]["end"] = t[i]

                active_wells.append(j)

            current_active_producers = [w for w in active_wells if w < num_producers]
            current_active_water_injectors = [w for w in active_wells if w >= num_producers]

            # Injectors that are not active (killed / not started) inject nothing.
            for k in range(num_water_injectors):
                if (k + num_producers) not in current_active_water_injectors:
                    water_injections[k][i] = 0.0

            base_production = sum(producer_productions[w][i] for w in current_active_producers)
            water_prod_i = 0.0

            if controller is None:
                # ---------------- LEGACY MODEL (unchanged logic) ----------------
                total_injection = sum(
                    water_injections[w - num_producers][i]
                    for w in current_active_water_injectors
                )
                if total_injection > max_water_injection_rate and total_injection > 0:
                    scaling_factor = max_water_injection_rate / total_injection
                    for well_index in current_active_water_injectors:
                        water_injections[well_index - num_producers][i] *= scaling_factor
                    total_injection = max_water_injection_rate

                uplift = 0.0
                if current_active_producers and base_production > 0:
                    uplift = aquifer_support * total_injection * water_injection_efficiency * value_of_water
                effective_injection_rb[i] = total_injection
            else:
                # ---------------- PATTERN-BASED WATERFLOOD MODEL ----------------
                inj_arrays = [water_injections[w - num_producers] for w in current_active_water_injectors]
                inj_starts = [well_schedule[w]["start"] for w in current_active_water_injectors]
                total_injection, eff_rb = controller.injection_step(i, t[i], inj_arrays, inj_starts, DT_DAYS)
                uplift = controller.engine.potential_oil(eff_rb, DT_DAYS) * production_uptime if current_active_producers else 0.0
                effective_injection_rb[i] = eff_rb

            # Allocate uplift proportionally to active producer base rates (reconciles well vs field).
            if uplift > 0 and current_active_producers:
                base_rates = np.array([producer_productions[w][i] for w in current_active_producers], dtype=float)
                base_sum = float(np.sum(base_rates))
                if base_sum > 0:
                    weights = base_rates / base_sum
                else:
                    weights = np.full(len(current_active_producers), 1.0 / len(current_active_producers))
                for well_index, weight in zip(current_active_producers, weights):
                    producer_productions[well_index][i] += uplift * weight

            total_production = sum(producer_productions[w][i] for w in current_active_producers)

            if total_production > max_oil_rate and total_production > 0:
                scaling_factor = max_oil_rate / total_production
                for well_index in current_active_producers:
                    producer_productions[well_index][i] *= scaling_factor
                total_production = max_oil_rate

            if recoverable_k is not None and total_production > 0:
                remaining = max(recoverable_k - cum_k, 0.0)
                if total_production * DT_DAYS > remaining:
                    s_cap = remaining / (total_production * DT_DAYS)
                    for well_index in current_active_producers:
                        producer_productions[well_index][i] *= s_cap
                    total_production *= s_cap
            cum_k += total_production * DT_DAYS

            if controller is not None:
                # Only the uplift that actually reached the stock tank is booked; the rest is deferred.
                realised_uplift = max(0.0, total_production - min(base_production, total_production))
                water_prod_i = controller.engine.commit(effective_injection_rb[i], DT_DAYS, realised_uplift, t[i])
                incremental_wf_oil[i] = realised_uplift
                controller.prev_voidage_rb = total_production * wf["bo"] + water_prod_i * wf["bw"]

            total_oil_production[i] = total_production
            total_water_injection[i] = total_injection
            total_water_production[i] = water_prod_i

        active_producers = [w for w in active_wells if w < num_producers]
        active_water_injectors = [w for w in active_wells if w >= num_producers]

        extras = {
            "water_production": total_water_production,
            "effective_injection_rb": effective_injection_rb,
            "incremental_wf_oil": incremental_wf_oil,
            "aquifer_support": float(aquifer_support),
            "breakthrough_time": (controller.engine.bt_time if controller is not None else None),
            "mobility_ratio": (controller.M if controller is not None else None),
            "ea_bt": (controller.ea_bt if controller is not None else None),
            "completeness": (wf.get("completeness") if wf is not None else None),
        }

        return (
            total_oil_production,
            total_water_injection,
            len(active_producers),
            len(active_water_injectors),
            well_schedule,
            producer_productions,
            water_injections,
            extras,
        )

#---------------------------------------------------------------------------------------------------------------



#---------------------------------------------------------------------------------------------------------------
# OIL FIELD with WI and GI OPTION
#---------------------------------------------------------------------------------------------------------------

    def calculate_production_profiles_with_WI_GI(
            t, scenario, max_slots, diversify_assumptions, degradation_factor, max_oil_rate, max_water_injection_rate, max_gas_injection_rate):
        
        num_producers = scenario["num_producers"]
        num_water_injectors = scenario["num_water_injectors"]
        num_gas_injectors = scenario["num_gas_injectors"]
        di_range = scenario["decline_rate"]
        b_range = scenario["b"]
        initial_rate_range = scenario["initial_rate"]
        water_injection_rate_range = scenario["water_injection_rate"]
        gas_injection_rate_range = scenario["gas_injection_rate"]
        water_injection_efficiency = scenario["water_injection_efficiency"]
        gas_injection_efficiency = scenario["gas_injection_efficiency"]
        aquifer_strength_range = scenario["aquifer_strength"]
        water_injection_life_range = scenario["water_injection_life"]
        gas_injection_life_range = scenario["gas_injection_life"]
        value_of_water_range = scenario["value_of_water"]  # Add value of water to the scenario
        value_of_gas_range = scenario["value_of_gas"]  # Add value of water to the scenario
        wf = scenario.get("wf_cfg")  # None => legacy uplift model
        total_water_production = np.zeros_like(t)
        effective_injection_rb = np.zeros_like(t)
        incremental_wf_oil = np.zeros_like(t)
    
        producer_productions = []  # Store individual producer production for each well
        water_injections = []  # Store individual water injection rates for each injector
        gas_injections = []  # Store individual gas injection rates for each injector
        total_oil_production = np.zeros_like(t)  # Initialize total oil production array
        total_water_injection = np.zeros_like(t)  # Initialize total water injection array
        total_gas_injection = np.zeros_like(t)  # Initialize total gas injection array
        active_producers = []  # List of currently active producers
        active_water_injectors = []  # List of currently active water injectors
        active_gas_injectors = []  # List of currently active gas injectors
        well_schedule = []  # Well schedules for Gantt chart
        killed_producers = set()  # Track producers that have been permanently killed
        killed_water_injectors = set()  # Track water injectors that have been permanently killed
        killed_gas_injectors = set()  # Track gas injectors that have been permanently killed
        
        water_injection_rate = sample_range(water_injection_rate_range, get_dist("dist_wi_rate"))  # Same injection rate
        gas_injection_rate = sample_range(gas_injection_rate_range, get_dist("dist_gi_rate"))  # Same gas injection rate
        aquifer_support = sample_range(aquifer_strength_range, get_dist("dist_aquifer"))  # Same aquifer strength
        water_injection_life = np.random.uniform(*water_injection_life_range)  # Same water injection life
        gas_injection_life = np.random.uniform(*gas_injection_life_range)  # Same gas injection life
        value_of_water= sample_range(value_of_water_range, get_dist("dist_vow"))
        value_of_gas= sample_range(value_of_gas_range, get_dist("dist_vog"))
    
        # Generate random assumptions if not diversifying
        if not diversify_assumptions:
            rate = sample_range(initial_rate_range, get_dist("dist_initial_rate"))  # Same initial rate for all wells
            di = sample_range(di_range, get_dist("dist_decline")) / 100  # Same decline rate for all wells
            b = sample_range(b_range, get_dist("dist_arpsb"))  # Same Arps b parameter for all wells
          
        producer_start_times_local = scenario.get("producer_start_times", [0] * num_producers)
        water_injector_start_times_local = scenario.get("water_injector_start_times", [0] * num_water_injectors)
        gas_injector_start_times_local = scenario.get("gas_injector_start_times", [0] * num_gas_injectors)

        # Calculate producer schedules
        for j in range(num_producers):
            if diversify_assumptions:
                rate = sample_range(initial_rate_range, get_dist("dist_initial_rate"))
                di = sample_range(di_range, get_dist("dist_decline")) / 100
                b = sample_range(b_range, get_dist("dist_arpsb"))
            else:
                if j > 0:
                    rate *= degradation_factor
    
            time_offset = producer_start_times_local[j] if j < len(producer_start_times_local) else t[-1]
            production = arps_decline(t - time_offset, rate, di, b) * production_uptime
            production[t < time_offset] = 0
            econ_end = apply_economic_limit(production, time_offset, economic_limit, t)
            producer_productions.append(production)
    
            well_schedule.append({
                "well": f"P{j+1}",
                "start": time_offset,
                "end": econ_end if econ_end is not None else t[-1],
                "rate": rate,
                "di": di,
                "b": b,
            })
    
        # Calculate water injector schedules
        for j in range(num_water_injectors):
            if diversify_assumptions:
                water_injection_rate = sample_range(water_injection_rate_range, get_dist("dist_wi_rate"))
                water_injection_life = np.random.uniform(*water_injection_life_range)
            else:
                if j > 0:
                    water_injection_rate *= degradation_factor
                water_injection_life = np.random.uniform(*water_injection_life_range)
    
            time_offset = water_injector_start_times_local[j] if j < len(water_injector_start_times_local) else t[-1]
            # end_time = time_offset + water_injection_life * 365.25
            end_time = time_offset + water_injection_life
            injection = np.full_like(t, water_injection_rate)
            injection[t < time_offset] = 0
            injection[t > end_time] = 0
            water_injections.append(injection)
    
            well_schedule.append({
                "well": f"WI{j+1}",
                "start": time_offset,
                "end": end_time,
                "rate": water_injection_rate,
            })
    
        # Calculate gas injector schedules
        for j in range(num_gas_injectors):
            if diversify_assumptions:
                gas_injection_rate = sample_range(gas_injection_rate_range, get_dist("dist_gi_rate"))
                gas_injection_life = np.random.uniform(*gas_injection_life_range)
            else:
                if j > 0:
                    gas_injection_rate *= degradation_factor
                gas_injection_life = np.random.uniform(*gas_injection_life_range)
    
            time_offset = gas_injector_start_times_local[j] if j < len(gas_injector_start_times_local) else t[-1]
            # end_time = time_offset + gas_injection_life * 365.25
            end_time = time_offset + gas_injection_life  # Lifetime in days, constrained to the end of simulation
            injection = np.full_like(t, gas_injection_rate)
            injection[t < time_offset] = 0
            injection[t > end_time] = 0
            gas_injections.append(injection)
    
            well_schedule.append({
                "well": f"GI{j+1}",
                "start": time_offset,
                "end": end_time,
                "rate": gas_injection_rate,
            })
    
        controller = None
        if wf is not None:
            controller = WaterfloodController(wf, scenario, aquifer_support, water_injection_efficiency, max_water_injection_rate)
        recoverable_k = scenario.get("recoverable_k")
        cum_k = 0.0

        # Combine killed producers, water injectors, and gas injectors
        killed_wells = killed_producers.union(killed_water_injectors).union(killed_gas_injectors)
        active_wells = active_producers + active_water_injectors + active_gas_injectors
    
        # Apply slot constraints for each time step
        # last_active_well_end = 0
        # for i in range(len(t)):
        #     # Check and update active producers, water injectors, and gas injectors
        #     if len(active_wells) >= max_slots:
        #         oldest_well_index = active_wells.pop(0)
        #         killed_wells.add(oldest_well_index)
    
        #         if oldest_well_index < num_producers:
        #             producer_productions[oldest_well_index][i:] = 0
        #         elif oldest_well_index < num_producers + num_water_injectors:
        #             water_injections[oldest_well_index - num_producers][i:] = 0
        #         else:
        #             gas_injections[oldest_well_index - num_producers - num_water_injectors][i:] = 0
    
        #         well_schedule[oldest_well_index]["end"] = t[i]
        #         last_active_well_end = t[i]
                
        for i in range(len(t)):
            # Remove wells whose scheduled life has ended.
            active_wells = [w for w in active_wells if well_schedule[w]["end"] >= t[i]]

            ready_wells = [
                j for j in range(num_producers + num_water_injectors + num_gas_injectors)
                if j not in killed_wells
                and j not in active_wells
                and t[i] >= well_schedule[j]["start"]
                and well_schedule[j]["end"] >= t[i]
            ]

            for j in ready_wells:
                if len(active_wells) >= max_slots:
                    if slot_strategy.startswith("Option A"):
                        kill_pos = 0
                    else:
                        current_vals = []
                        for w in active_wells:
                            if w < num_producers:
                                current_vals.append(producer_productions[w][i])
                            elif w < num_producers + num_water_injectors:
                                current_vals.append(water_injections[w - num_producers][i])
                            else:
                                current_vals.append(
                                    gas_injections[w - num_producers - num_water_injectors][i]
                                )
                        kill_pos = int(np.argmin(current_vals))

                    kill_index = active_wells.pop(kill_pos)
                    killed_wells.add(kill_index)

                    if kill_index < num_producers:
                        producer_productions[kill_index][i:] = 0.0
                    elif kill_index < num_producers + num_water_injectors:
                        water_injections[kill_index - num_producers][i:] = 0.0
                    else:
                        gas_injections[
                            kill_index - num_producers - num_water_injectors
                        ][i:] = 0.0

                    well_schedule[kill_index]["end"] = t[i]

                active_wells.append(j)

            current_active_producers = [
                w for w in active_wells if w < num_producers
            ]
            current_active_water_injectors = [
                w for w in active_wells
                if num_producers <= w < num_producers + num_water_injectors
            ]
            current_active_gas_injectors = [
                w for w in active_wells
                if w >= num_producers + num_water_injectors
            ]

            for k in range(num_water_injectors):
                if (k + num_producers) not in current_active_water_injectors:
                    water_injections[k][i] = 0.0
            for k in range(num_gas_injectors):
                if (k + num_producers + num_water_injectors) not in current_active_gas_injectors:
                    gas_injections[k][i] = 0.0

            total_production = sum(
                producer_productions[w][i] for w in current_active_producers
            )
            base_production = total_production
            current_water_injection = sum(
                water_injections[w - num_producers][i]
                for w in current_active_water_injectors
            )
            current_gas_injection = sum(
                gas_injections[w - num_producers - num_water_injectors][i]
                for w in current_active_gas_injectors
            )

            # Apply facility limits separately; water and gas have different units.
            if controller is not None:
                inj_arrays = [water_injections[w - num_producers] for w in current_active_water_injectors]
                inj_starts = [well_schedule[w]["start"] for w in current_active_water_injectors]
                current_water_injection, eff_rb = controller.injection_step(i, t[i], inj_arrays, inj_starts, DT_DAYS)
                effective_injection_rb[i] = eff_rb
            elif current_water_injection > max_water_injection_rate and current_water_injection > 0:
                scaling_factor = max_water_injection_rate / current_water_injection
                for well_index in current_active_water_injectors:
                    water_injections[well_index - num_producers][i] *= scaling_factor
                current_water_injection = max_water_injection_rate

            if current_gas_injection > max_gas_injection_rate and current_gas_injection > 0:
                scaling_factor = max_gas_injection_rate / current_gas_injection
                for well_index in current_active_gas_injectors:
                    gas_injections[
                        well_index - num_producers - num_water_injectors
                    ][i] *= scaling_factor
                current_gas_injection = max_gas_injection_rate

            total_injection_uplift = 0.0
            water_injection_impact = 0.0
            if current_active_producers and (total_production > 0 or controller is not None):
                if controller is None:
                    water_injection_impact = (
                        aquifer_support
                        * current_water_injection
                        * water_injection_efficiency
                        * value_of_water
                    )
                    effective_injection_rb[i] = current_water_injection
                else:
                    water_injection_impact = controller.engine.potential_oil(effective_injection_rb[i], DT_DAYS) * production_uptime
                gas_injection_impact = (
                    current_gas_injection
                    * gas_injection_efficiency
                    * value_of_gas
                )
                total_injection_uplift = water_injection_impact + gas_injection_impact

                base_rates = np.array(
                    [producer_productions[w][i] for w in current_active_producers],
                    dtype=float,
                )
                base_sum = float(np.sum(base_rates))
                if base_sum > 0 and total_injection_uplift > 0:
                    weights = base_rates / base_sum
                    for well_index, weight in zip(current_active_producers, weights):
                        producer_productions[well_index][i] += total_injection_uplift * weight

            total_production = sum(
                producer_productions[w][i] for w in current_active_producers
            )

            if total_production > max_oil_rate and total_production > 0:
                scaling_factor = max_oil_rate / total_production
                for well_index in current_active_producers:
                    producer_productions[well_index][i] *= scaling_factor
                total_production = max_oil_rate

            if recoverable_k is not None and total_production > 0:
                remaining = max(recoverable_k - cum_k, 0.0)
                if total_production * DT_DAYS > remaining:
                    s_cap = remaining / (total_production * DT_DAYS)
                    for well_index in current_active_producers:
                        producer_productions[well_index][i] *= s_cap
                    total_production *= s_cap
            cum_k += total_production * DT_DAYS

            if controller is not None:
                # Water share of the realised uplift is booked to the waterflood engine (gas share is legacy).
                realised_uplift = max(0.0, total_production - min(base_production, total_production))
                wi_share = 1.0
                if total_injection_uplift > 0:
                    wi_share = float(np.clip(water_injection_impact / total_injection_uplift, 0.0, 1.0))
                water_prod_i = controller.engine.commit(effective_injection_rb[i], DT_DAYS, realised_uplift * wi_share, t[i])
                incremental_wf_oil[i] = realised_uplift * wi_share
                total_water_production[i] = water_prod_i
                controller.prev_voidage_rb = total_production * wf["bo"] + water_prod_i * wf["bw"]

            total_oil_production[i] = total_production
            total_water_injection[i] = current_water_injection
            total_gas_injection[i] = current_gas_injection

        active_producers = [w for w in active_wells if w < num_producers]
        active_water_injectors = [
            w for w in active_wells
            if num_producers <= w < num_producers + num_water_injectors
        ]
        active_gas_injectors = [
            w for w in active_wells
            if w >= num_producers + num_water_injectors
        ]

        extras = {
            "water_production": total_water_production,
            "effective_injection_rb": effective_injection_rb,
            "incremental_wf_oil": incremental_wf_oil,
            "aquifer_support": float(aquifer_support),
            "breakthrough_time": (controller.engine.bt_time if controller is not None else None),
            "mobility_ratio": (controller.M if controller is not None else None),
            "ea_bt": (controller.ea_bt if controller is not None else None),
            "completeness": (wf.get("completeness") if wf is not None else None),
        }

        return (total_oil_production, total_water_injection, total_gas_injection, len(active_producers), len(active_water_injectors), len(active_gas_injectors), well_schedule,
                producer_productions, water_injections, gas_injections, extras)


#---------------------------------------------------------------------------------------------------------------
    # Initialize scenarios
    scenarios = []
    for _ in range(simulation_number): 
        if field_type == "Oil Field" or field_type == "Gas Field":
            if adjust_schedule:
                well_start_times = calculate_drilling_schedule(manual_schedule)
                num_wells = len(well_start_times)  # Use the number of wells from manual schedule
            else:
                num_wells = np.random.randint(num_producers[0], num_producers[1] + 1)  # inclusive slider range
                well_start_times = np.random.uniform(0, simulation_years, size=num_producers[1])
    
            scenario = {
                "initial_rate": initial_rate,
                "decline_rate": yearly_decline,
                "b": arps_b,
                "num_wells": num_wells,
                "drilling_duration": drilling_duration,
                "incremental_factor": sample_range(incremental_factor, get_dist("dist_incremental")),
                "well_start_times": well_start_times if adjust_schedule else None,
            }
    
        elif field_type == "Oil Field with WI":
            if adjust_producer_schedule:
                producer_start_times = calculate_drilling_schedule(manual_producer_schedule)
                num_producers = len(producer_start_times)  # Number of producer wells
            else:
                num_producers = np.random.randint(*num_producers)  # Use range from the slider
                producer_start_times = np.random.uniform(0, simulation_years, size=num_producers)
    
            if adjust_injector_schedule:
                injector_start_times = calculate_drilling_schedule(manual_injector_schedule)
                num_injectors = len(injector_start_times)  # Number of injector wells
            else:
                num_injectors = np.random.randint(*num_injectors)  # Use range from the slider
                injector_start_times = np.random.uniform(0, simulation_years, size=num_injectors)
    
            scenario = {
                "initial_rate": initial_rate,
                "decline_rate": yearly_decline,
                "b": arps_b,
                "num_producers": num_producers,
                "num_injectors": num_injectors,
                "drilling_duration": drilling_duration,
                "water_injection_rate": water_injection_rate,
                "water_injection_efficiency": water_injection_efficiency,
                "aquifer_strength": aquifer_strength_range,  # Add aquifer strength parameter here
                "incremental_factor": sample_range(incremental_factor, get_dist("dist_incremental")),
                "water_injection_well_life": water_injection_well_life,  # Add the slider value here
                "value_of_water": value_of_water,  # Add the slider value here
                "producer_start_times": producer_start_times,  # Ensure this is included
                "injector_start_times": injector_start_times,  # Ensure this is included
            }
    
        elif field_type == "Oil Field with WI & GI":
            if adjust_producer_schedule:
                producer_start_times = calculate_drilling_schedule(manual_producer_schedule)
                num_producers = len(producer_start_times)  # Number of producer wells
            else:
                num_producers = np.random.randint(*num_producers)  # Use range from the slider
                producer_start_times = np.random.uniform(0, simulation_years, size=num_producers)
    
            if adjust_water_injector_schedule:
                water_injector_start_times = calculate_drilling_schedule(manual_injector_schedule)
                num_water_injectors = len(water_injector_start_times)  # Number of water injectors
            else:
                num_water_injectors = np.random.randint(*num_injectors)  # Use range from the slider
                water_injector_start_times = np.random.uniform(0, simulation_years, size=num_water_injectors)
    
            if adjust_gas_injector_schedule:
                gas_injector_start_times = calculate_drilling_schedule(manual_gas_injector_schedule)
                num_gas_injectors = len(gas_injector_start_times)  # Number of gas injectors
            else:
                num_gas_injectors = np.random.randint(*num_gas_injectors)  # Use range from the slider
                gas_injector_start_times = np.random.uniform(0, simulation_years, size=num_gas_injectors)
    
            scenario = {
                "initial_rate": initial_rate,
                "decline_rate": yearly_decline,
                "b": arps_b,
                "num_producers": num_producers,
                "num_water_injectors": num_water_injectors,
                "num_gas_injectors": num_gas_injectors,
                "drilling_duration": drilling_duration,
                "water_injection_rate": water_injection_rate,
                "water_injection_efficiency": water_injection_efficiency,
                "gas_injection_rate": gas_injection_rate,
                "gas_injection_efficiency": gas_injection_efficiency,
                "incremental_factor": sample_range(incremental_factor, get_dist("dist_incremental")),
                "aquifer_strength": aquifer_strength_range,  # Add aquifer strength parameter here
                'water_injection_life':water_injection_well_life,
                'gas_injection_life':gas_injection_well_life,
                "value_of_water": value_of_water,
                "value_of_gas": value_of_gas,
                "producer_start_times": producer_start_times,
                "water_injector_start_times": water_injector_start_times,
                "gas_injector_start_times": gas_injector_start_times,
            }
    
        # ---- v4: per-scenario in-place volume (used for the recoverable cap, pressure and RF) ----
        if field_type == "Gas Field":
            scenario["stoiip"] = float(sample_range(ogiip_range, get_dist("dist_ogiip")))
            scenario["recoverable_k"] = scenario["stoiip"] * gas_recovery_factor * 1000.0 if enforce_volume_cap else None
        else:
            scenario["stoiip"] = float(sample_range(stoiip_range, get_dist("dist_stoiip")))
            scenario["recoverable_k"] = scenario["stoiip"] * (1.0 - residual_oil_fraction) * 1000.0 if enforce_volume_cap else None
        scenario["initial_pressure"] = float(sample_range(initial_pressure_range, get_dist("dist_initial_pressure")))

        # ---- v4: waterflood (pattern model) per-scenario uncertainties ----
        if is_wf_pattern and field_type in ("Oil Field with WI", "Oil Field with WI & GI"):
            n_inj_here = scenario.get("num_injectors", scenario.get("num_water_injectors", 0))
            scenario["wf_cfg"] = resolve_wf_config(wf_cfg, None, scenario["num_producers"], n_inj_here)
            scenario["wf_ev"] = float(sample_range(wf_cfg["ev_range"], get_dist("dist_ev")))
            scenario["wf_muo"] = float(sample_range(wf_cfg["muo_range"], get_dist("dist_muo")))

        scenarios.append(scenario)

    
    # Initialize progress bar and percentage display
    progress_bar = st.progress(0)
    progress_text = st.empty()
    total_steps = len(scenarios)
    current_progress = 0
    
    # Simulation Loop
    production_profiles = []
    cumulative_productions = []
    incremental_productions = []
    active_well_counts = []
    well_schedules = []
    all_well_productions = []
    all_water_injection_profiles = []
    all_gas_injection_profiles = []
    all_wf_extras = []
    
    for idx, scenario in enumerate(scenarios):
        # Calculate production profiles based on the field type
        if field_type == "Oil Field with WI":
            total_production, total_water_injection, active_producers, active_injectors, well_schedule, well_productions, water_injections, wf_extras = calculate_production_profiles_with_WI(
                t, scenario, max_slots, diversify_assumptions, degradation_factor, maximum_rate, max_water_injection_rate
            )
            all_water_injection_profiles.append(water_injections)
            all_wf_extras.append(wf_extras)

    
        elif field_type == "Oil Field with WI & GI":
            total_production, total_water_injection, total_gas_injection, active_producers, active_water_injectors, active_gas_injectors, well_schedule, well_productions, water_injections, gas_injections, wf_extras = calculate_production_profiles_with_WI_GI(
                t, scenario, max_slots, diversify_assumptions, degradation_factor, maximum_rate, max_water_injection_rate, max_gas_injection_rate
            )
            all_water_injection_profiles.append(water_injections)
            all_wf_extras.append(wf_extras)
            all_gas_injection_profiles.append(gas_injections)
    
        else:
            total_production, active_wells, well_schedule, well_productions = calculate_production_profiles(
                t, scenario, max_slots, diversify_assumptions, degradation_factor, maximum_rate
            )
    
        # Append simulation results
        production_profiles.append(total_production)
        cumulative_productions.append(np.cumsum(total_production * DT_DAYS) / 1000)  # Convert to MMSTB
        incremental_productions.append(cumulative_productions[-1] * scenario.get("incremental_factor", 1.0))
    
        # Count active wells
        active_well_count_time_series = [
            len([well for well in well_schedule if well["start"] <= time and well["end"] >= time])
            for time in t
        ]
        active_well_count_time_series = np.clip(active_well_count_time_series, 0, max_slots)  # Enforce slot constraints
        active_well_counts.append(active_well_count_time_series)
    
        # Append well schedules and production details
        well_schedules.append(well_schedule)
        all_well_productions.append(well_productions)
    
        # Update progress bar and text
        current_progress += 1
        percentage = int(current_progress / total_steps * 100)
        progress_bar.progress(percentage)
        progress_text.text(f"Progress: {percentage}%")
    
    # SIMULATION COMPLETED

        
#---------------------------------------------------------------------------------------------------------------
  
   # Convert `active_well_counts` to a 2D array
    # Ensure active_well_counts is not empty and convert to a NumPy array
    if not active_well_counts:
        st.error("Error: active_well_counts is empty. Ensure that the simulation data has been correctly generated.")
    else:
        active_well_counts = np.array(active_well_counts)
    
    # Additional logic for Oil Field with WI or WI and GI to handle separate producer and injector counts
    if field_type in ["Oil Field with WI", "Oil Field with WI & GI"]:
        if not well_schedules:
            st.error("Error: well_schedules is empty. Ensure that the simulation data has been correctly generated.")
        else:
            producer_well_counts = np.array([
                [len([well for well in well_schedule if well["start"] <= time and well["end"] >= time and str(well["well"]).startswith("P")]) for time in t]
                for well_schedule in well_schedules
            ])
    
            water_injector_counts = np.array([
                [len([well for well in well_schedule if well["start"] <= time and well["end"] >= time and str(well["well"]).startswith("WI")]) for time in t]
                for well_schedule in well_schedules
            ])
    
            # Handle gas injectors if "Oil Field with WI & GI" option is selected
            if field_type == "Oil Field with WI & GI":
                gas_injector_counts = np.array([
                    [len([well for well in well_schedule if well["start"] <= time and well["end"] >= time and str(well["well"]).startswith("GI")]) for time in t]
                    for well_schedule in well_schedules
                ])
    
    # Validate the shape of active_well_counts
    if isinstance(active_well_counts, np.ndarray) and active_well_counts.ndim == 2:
        if active_well_counts.shape[1] != len(t):
            st.error(f"Shape mismatch: active_well_counts must have shape (n_scenarios, len(t)), but got {active_well_counts.shape}.")
    else:
        st.error("Error: active_well_counts is not a valid 2D array.")
    
    # Validate producer and injector counts for "Oil Field with WI" and "Oil Field with WI & GI"
    if field_type in ["Oil Field with WI", "Oil Field with WI & GI"]:
        if isinstance(producer_well_counts, np.ndarray) and producer_well_counts.ndim == 2:
            if producer_well_counts.shape[1] != len(t):
                st.error(f"Shape mismatch: producer_well_counts must have shape (n_scenarios, len(t)), but got {producer_well_counts.shape}.")
        else:
            st.error("Error: producer_well_counts is not a valid 2D array.")
    
        if isinstance(water_injector_counts, np.ndarray) and water_injector_counts.ndim == 2:
            if water_injector_counts.shape[1] != len(t):
                st.error(f"Shape mismatch: water_injector_counts must have shape (n_scenarios, len(t)), but got {water_injector_counts.shape}.")
        else:
            st.error("Error: water_injector_counts is not a valid 2D array.")
    
        if field_type == "Oil Field with WI & GI":
            if isinstance(gas_injector_counts, np.ndarray) and gas_injector_counts.ndim == 2:
                if gas_injector_counts.shape[1] != len(t):
                    st.error(f"Shape mismatch: gas_injector_counts must have shape (n_scenarios, len(t)), but got {gas_injector_counts.shape}.")
            else:
                st.error("Error: gas_injector_counts is not a valid 2D array.")

        


    # Compute P90, P50, P10
    def compute_percentiles(data):
        # Ensure the input data is a NumPy array
        if isinstance(data, list):
            data = np.array(data)
        # Check if the array is empty
        if data.size == 0:
            return np.zeros((3, len(t)))
        return np.percentile(data, [10, 50, 90], axis=0)



    P90_prod, P50_prod, P10_prod = compute_percentiles(production_profiles)
    P90_cum, P50_cum, P10_cum = compute_percentiles(cumulative_productions)
    P90_incr, P50_incr, P10_incr = compute_percentiles(incremental_productions)
    P90_wells, P50_wells, P10_wells = compute_percentiles(active_well_counts)
    if field_type == "Oil Field with WI":
        # Calculate Total Water Injection Profiles
        total_water_injection_profiles = np.array([np.sum(water_injections, axis=0) for water_injections in all_water_injection_profiles])

        # Compute P90, P50, P10 for Total Water Injection
        P90_water_injection, P50_water_injection, P10_water_injection = compute_percentiles(total_water_injection_profiles)
    
        # Function to plot water injection rates
        def plot_water_injection_rates(t, profiles, P90, P50, P10):
            """
            Plot water injection rate profiles with P90, P50, P10 and scenario cloud.
            """
            fig, ax = plt.subplots(figsize=(10, 6))
            
            # Plot each scenario as a cloud
            for profile in profiles:
                ax.plot(t, profile, color="deepskyblue", alpha=0.1)
            
            # Plot P90, P50, P10 lines
            ax.plot(t, P90, color="red", linewidth=2, label="P90")
            ax.plot(t, P50, color="black", linewidth=2, label="P50")
            ax.plot(t, P10, color="purple", linewidth=2, label="P10")
            
            # Title, labels, and legend
            ax.set_title("Total Water Injection Rate (Mstb/d)")
            ax.set_xlabel("Time (years)")
            ax.set_ylabel("Water Injection Rate (Mstb/d)")
            ax.legend()
            ax.grid()
            st.pyplot(fig)
            plt.close(fig)
        
        # Plot Total Water Injection Rate (Mstb/d)
        plot_water_injection_rates(
            t,
            total_water_injection_profiles,
            P90_water_injection,
            P50_water_injection,
            P10_water_injection
        )



    # # Function to plot P50 scenario well-by-well water injection rates
    # def plot_p50_well_by_well_injection(t, p50_scenario_water_injections):
    #     """
    #     Plot well-by-well water injection rates for the P50 scenario.
    #     """
    #     fig, ax = plt.subplots(figsize=(12, 8))
    
    #     # Plot each well's water injection profile
    #     for well_idx, well_injection_profile in enumerate(p50_scenario_water_injections):
    #         ax.plot(t, well_injection_profile, label=f"WI{well_idx + 1}")
    
    #     # Title, labels, and legend
    #     ax.set_title("P50 Scenario Well-by-Well Water Injection Rate")
    #     ax.set_xlabel("Time (years)")
    #     ax.set_ylabel("Water Injection Rate (Mstb/d)")
    #     ax.legend(loc="upper right", fontsize="small")
    #     ax.grid()
    
    #     # Display the plot
    #     st.pyplot(fig)
    
    # # Extract P50 scenario water injection profiles
    # # Assuming `all_water_injection_profiles` contains individual well injection profiles for all scenarios
    # p50_index = np.argsort([np.sum(np.sum(water_injections, axis=0)) for water_injections in all_water_injection_profiles])[len(all_water_injection_profiles) // 2]
    # p50_scenario_water_injections = all_water_injection_profiles[p50_index]  # Select P50 scenario
    
    # # Plot the well-by-well injection profiles for the P50 scenario
    # plot_p50_well_by_well_injection(t, p50_scenario_water_injections)





    if field_type == "Oil Field with WI & GI":
        # Calculate Total Water Injection Profiles
        total_water_injection_profiles = np.array([
            np.sum(water_injections, axis=0) for water_injections in all_water_injection_profiles
        ])
        
        # Compute P90, P50, P10 for Total Water Injection
        P90_water_injection, P50_water_injection, P10_water_injection = compute_percentiles(total_water_injection_profiles)
    
        # Calculate Total Gas Injection Profiles
        total_gas_injection_profiles = np.array([
            np.sum(gas_injections, axis=0) for gas_injections in all_gas_injection_profiles
        ])
        
        # Compute P90, P50, P10 for Total Gas Injection
        P90_gas_injection, P50_gas_injection, P10_gas_injection = compute_percentiles(total_gas_injection_profiles)
    
        # Function to plot water injection rates
        def plot_water_injection_rates(t, profiles, P90, P50, P10):
            st.header("Total Water Injection Profile")
            fig, ax = plt.subplots(figsize=(10, 6))
            
            # Plot each scenario as a cloud
            for profile in profiles:
                ax.plot(t, profile, color="deepskyblue", alpha=0.1)
            
            # Plot P90, P50, P10 lines
            ax.plot(t, P90, color="red", linewidth=2, label="P90")
            ax.plot(t, P50, color="black", linewidth=2, label="P50")
            ax.plot(t, P10, color="purple", linewidth=2, label="P10")
            
            # Title, labels, and legend
            ax.set_title("Total Water Injection Rate (Mstb/d)")
            ax.set_xlabel("Time (years)")
            ax.set_ylabel("Water Injection Rate (Mstb/d)")
            ax.legend()
            ax.grid()
            st.pyplot(fig)
            plt.close(fig)
    
        # Function to plot gas injection rates
        def plot_gas_injection_rates(t, profiles, P90, P50, P10):
            st.header("Total Gas Injection Profile")
            fig, ax = plt.subplots(figsize=(10, 6))
            for profile in profiles:
                ax.plot(t, profile, color="red", alpha=0.1)
            
            # Plot P90, P50, P10 lines
            ax.plot(t, P90, color="red", linewidth=2, label="P90")
            ax.plot(t, P50, color="black", linewidth=2, label="P50")
            ax.plot(t, P10, color="purple", linewidth=2, label="P10")
            
            # Title, labels, and legend
            ax.set_title("Total Gas Injection Rate (MMscf/d)")
            ax.set_xlabel("Time (years)")
            ax.set_ylabel("Gas Injection Rate (MMscf/d)")
            ax.legend()
            ax.grid()
            st.pyplot(fig)
            plt.close(fig)
        
        # Plot Total Water Injection Rate (Mstb/d)
        plot_water_injection_rates(
            t,
            total_water_injection_profiles,
            P90_water_injection,
            P50_water_injection,
            P10_water_injection
        )
        
        # Plot Total Gas Injection Rate (MMscf/d)
        plot_gas_injection_rates(
            t,
            total_gas_injection_profiles,
            P90_gas_injection,
            P50_gas_injection,
            P10_gas_injection
        )





    # Function to Describe Scenario (initially tested works fine)
    def describe_scenario(scenario, well_schedule, well_productions):
        description = f"Number of Producers: {len(well_schedule)}\n"
        description += "Well Details:\n"
        for i, well in enumerate(well_schedule):
            start_date = project_start_date + timedelta(days=well["start"] * 365.25)
            drilling_duration_days = int((well["end"] - well["start"]) * 365.25)
            cumulative_oil = np.sum(well_productions[i] * DT_DAYS) / 1000  # Convert to MMSTB
            description += (
                f"  P{i+1}: Oil Rate={well['rate']:.2f}, "
                f"Decline={well['di'] * 100:.2f}%, "
                f"b={well['b']:.2f}, "
                f"Start Date={start_date}, "
                f"Drilling Duration={drilling_duration_days} days, "
                f"Cumulative Oil={cumulative_oil:.2f} MMSTB\n"
            )
        description += f"Incremental Factor: {scenario['incremental_factor']:.2f}\n"
        return description




    #Calculate peak oil rates and put on profile as lable
    def calculate_peak_rates_and_times(production_profiles, t):
        peak_rates = np.max(production_profiles, axis=1)  # Peak oil rates for each scenario
        peak_times = [t[np.argmax(profile)] for profile in production_profiles]  # Times of peak oil rates
        return peak_rates, peak_times

    # Calculate peak oil rates and times for P90, P50, P10
    peak_rates, peak_times = calculate_peak_rates_and_times(production_profiles, t)
    P90_peak_rate = np.percentile(peak_rates, 10)
    P50_peak_rate = np.percentile(peak_rates, 50)
    P10_peak_rate = np.percentile(peak_rates, 90)
    P90_peak_time = t[np.argmax(P90_prod)]
    P50_peak_time = t[np.argmax(P50_prod)]
    P10_peak_time = t[np.argmax(P10_prod)]


    # Plot Total Production Profile with Peak Oil rate callout
    fig, ax = plt.subplots(figsize=(10, 6))
    for profile in production_profiles:
        # ax.plot(t, profile, color="lightblue", alpha=0.1)
        ax.plot(t, profile, color=profile_color, alpha=0.1)  # Use dynamic color    
    # P90, P50, P10 lines
    ax.plot(t, P90_prod, color="red", linewidth=2, label=f"P90 {rate_label}")
    ax.plot(t, P50_prod, color="black", linewidth=2, label=f"P50 {rate_label}")
    ax.plot(t, P10_prod, color="purple", linewidth=2, label=f"P10 {rate_label}")

    # Add callouts for peak rates at the exact peak positions
    ax.text(P90_peak_time, P90_peak_rate, f"{P90_peak_rate:.2f}", color="red", fontsize=10,
            bbox=dict(facecolor="white", edgecolor="red", boxstyle="round,pad=0.5"))
    ax.text(P50_peak_time, P50_peak_rate, f"{P50_peak_rate:.2f}", color="black", fontsize=10,
            bbox=dict(facecolor="white", edgecolor="black", boxstyle="round,pad=0.5"))
    ax.text(P10_peak_time, P10_peak_rate, f"{P10_peak_rate:.2f}", color="purple", fontsize=10,
            bbox=dict(facecolor="white", edgecolor="purple", boxstyle="round,pad=0.5"))

    # Final plot adjustments
    st.header("Total Production Profile")
    # ax.set_title("Total Production Profile (P90, P50, P10)")
    # ax.set_xlabel("Time (years)")
    # ax.set_ylabel("Oil Rate (Mstb/d)")
    # ax.legend()
    # ax.grid()
    
    # Use dynamic labels
    ax.set_title(f"Total {title_suffix} Production Profile")
    ax.set_xlabel("Time (years)")
    ax.set_ylabel(rate_label)
    ax.legend()
    ax.grid()
    st.pyplot(fig)
    plt.close(fig)


    # Cumulative production with callouts
    def plot_with_callouts(t, profiles, P90, p50, P10, title, xlabel, ylabel, colors, labels, final_values):
        """
        General function to plot profiles with P90, P50, and P10 lines and callouts.
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        for profile in profiles:
            ax.plot(t, profile, color=profile_color, alpha=0.1)
        ax.plot(t, P90, color=colors[0], linewidth=2, label=f"P90 {labels}")
        ax.plot(t, p50, color=colors[1], linewidth=2, label=f"P50 {labels}")
        ax.plot(t, P10, color=colors[2], linewidth=2, label=f"P10 {labels}")

        # Adding callouts
        ax.text(t[-1], P90[-1], f"{P90[-1]:.2f}", color=colors[0], fontsize=10,
                bbox=dict(facecolor="white", edgecolor=colors[0], boxstyle="round,pad=0.5"))
        ax.text(t[-1], p50[-1], f"{p50[-1]:.2f}", color=colors[1], fontsize=10,
                bbox=dict(facecolor="white", edgecolor=colors[1], boxstyle="round,pad=0.5"))
        ax.text(t[-1], P10[-1], f"{P10[-1]:.2f}", color=colors[2], fontsize=10,
                bbox=dict(facecolor="white", edgecolor=colors[2], boxstyle="round,pad=0.5"))

        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.legend()
        ax.grid()
        st.pyplot(fig)
        plt.close(fig)


    # Plot cumulative production with callouts
    st.header(cum_label)  # Add a header for cumulative production
    plot_with_callouts(
        t,
        cumulative_productions,
        P90_cum, P50_cum, P10_cum,
        f"Cumulative {title_suffix} Production (P90, P50, P10)",
        "Time (years)",
        f"Cumulative Production ({'MMSTB' if is_oil_field else 'Bcf'})",
        ["red", "black", "purple"],
        "Cumulative",
        [P90_cum[-1], P50_cum[-1], P10_cum[-1]]
    )
    
    # Plot incremental production with callouts
    st.header(incr_label)  # Add a header for incremental production
    plot_with_callouts(
        t,
        incremental_productions,
        P90_incr, P50_incr, P10_incr,
        f"Incremental {title_suffix} Production (P90, P50, P10)",
        "Time (years)",
        f"Incremental Production ({'MMSTB' if is_oil_field else 'Bcf'})",
        ["red", "black", "purple"],
        "Incremental",
        [P90_incr[-1], P50_incr[-1], P10_incr[-1]]
    )




#----------------------------------------------------------------------------------------------------------



#----------------------------------------------------------------------------------------------------------
    # Function to calculate annualized production rates
    def annualize_production(profile):
        if profile is None or len(profile) == 0:
            return []
        months_per_year = 12
        annualized = [
            np.sum(profile[i:i + months_per_year]) / min(months_per_year, len(profile) - i)
            for i in range(0, len(profile), months_per_year)
        ]
        return annualized
    
    
    
        # Function to get year-end values (rate / cumulative / incremental) Added on Dec 2025
    def get_year_end_profile(profile, t):
        """
        Return profile value at the end of each full year
        using the last time step <= integer year.
        t must be in years (same as used to build the profiles).
        """
        if profile is None or len(profile) == 0:
            return []
    
        # Number of full years covered by the simulation
        n_years = int(np.floor(t[-1]))
        values = []
    
        for yr in range(1, n_years + 1):
            # index of last time step within that year
            idx = np.searchsorted(t, yr, side="right") - 1
            if idx < 0:
                idx = 0
            values.append(profile[idx])
    
        return values


#----------------------------------------------------------------------------------------------------------    
    
    
    
    # Check and prepare data for all field types
    if field_type in ["Oil Field", "Gas Field", "Oil Field with WI", "Oil Field with WI & GI"]:
        st.header(f"{field_type}: Annualized Production")

        # Check if production profiles exist
        missing_profiles = []
        required_profiles = [
            "P90_prod", "P50_prod", "P10_prod",
            "P90_cum", "P50_cum", "P10_cum",
            "P90_incr", "P50_incr", "P10_incr"
        ]

        for profile_name in required_profiles:
            if profile_name not in locals() or eval(profile_name) is None:
                missing_profiles.append(profile_name)

        if missing_profiles:
            st.error(
                f"Missing production profiles: {', '.join(missing_profiles)}. "
                "Please run the simulation first."
            )
        else:
            # ------------------------------
            # ANNUALIZED (AVERAGE) PRODUCTION
            # ------------------------------

            # Calculate Annualized Rates, Cumulative, and Incremental Production
            P90_annual_rate = annualize_production(P90_prod)
            P50_annual_rate = annualize_production(P50_prod)
            P10_annual_rate = annualize_production(P10_prod)

            P90_cumulative = annualize_production(P90_cum)
            P50_cumulative = annualize_production(P50_cum)
            P10_cumulative = annualize_production(P10_cum)

            P90_incremental = annualize_production(P90_incr)
            P50_incremental = annualize_production(P50_incr)
            P10_incremental = annualize_production(P10_incr)

            # Ensure alignment of years with annualized rates
            years = np.arange(1, len(P90_annual_rate) + 1)

            # Set labels and units based on field type
            if field_type == "Gas Field":
                y_label_main = "Total Gas Rate (MMscf/d)"
                y_label_secondary = "Incremental Gas (Bcf)"
                table_unit_main = "MMscf/d"
                table_unit_secondary = "Bcf"
            else:
                y_label_main = "Total Oil Rate (Mstb/d)"
                y_label_secondary = "Incremental Oil (MMSTB)"
                table_unit_main = "Mstb/d"
                table_unit_secondary = "MMSTB"

            # Plot the data (annualized)
            fig, ax1 = plt.subplots(figsize=(10, 6))

            # Bar chart for Annualized Rates
            bar_width = 0.25
            ax1.bar(years - bar_width, P90_annual_rate, width=bar_width,
                    label="P90 Rate", color='red', alpha=0.7)
            ax1.bar(years, P50_annual_rate, width=bar_width,
                    label="P50 Rate", color='black', alpha=0.7)
            ax1.bar(years + bar_width, P10_annual_rate, width=bar_width,
                    label="P10 Rate", color='purple', alpha=0.7)

            # Primary y-axis
            ax1.set_xlabel("Years")
            ax1.set_ylabel(y_label_main, color='blue')
            ax1.tick_params(axis='y', labelcolor='blue')

            # Line plot for Incremental (Secondary Y-Axis)
            ax2 = ax1.twinx()
            ax2.plot(years, P90_incremental[:len(years)], "r--", linewidth=2, label="P90 Incremental")
            ax2.plot(years, P50_incremental[:len(years)], "k--", linewidth=2, label="P50 Incremental")
            ax2.plot(years, P10_incremental[:len(years)], "purple", linestyle="--", linewidth=2, label="P10 Incremental")

            # Secondary y-axis label
            ax2.set_ylabel(y_label_secondary, color='green')
            ax2.tick_params(axis='y', labelcolor='green')

            # Title and Grid
            fig.suptitle(f"{field_type}: Annualized Rates and Incremental Production")
            fig.tight_layout()
            ax1.grid(True)

            # Combine legends from both axes
            lines1, labels1 = ax1.get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax1.legend(lines1 + lines2, labels1 + labels2,
                       loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)

            # Display the plot in Streamlit
            st.pyplot(fig)
            plt.close(fig)

            # Prepare and Display Annualized Table
            data = {
                "Year": years,
                f"P90 Annualized Rate ({table_unit_main})": P90_annual_rate,
                f"P50 Annualized Rate ({table_unit_main})": P50_annual_rate,
                f"P10 Annualized Rate ({table_unit_main})": P10_annual_rate,
                f"P90 Cumulative ({table_unit_secondary})": P90_cumulative,
                f"P50 Cumulative ({table_unit_secondary})": P50_cumulative,
                f"P10 Cumulative ({table_unit_secondary})": P10_cumulative,
                f"P90 Incremental ({table_unit_secondary})": P90_incremental,
                f"P50 Incremental ({table_unit_secondary})": P50_incremental,
                f"P10 Incremental ({table_unit_secondary})": P10_incremental,
            }

            output_df = pd.DataFrame(data)

            st.header(f"{field_type}: Annualized Production Table")
            st.dataframe(
                output_df.style.format({
                    f"P90 Annualized Rate ({table_unit_main})": "{:.2f}",
                    f"P50 Annualized Rate ({table_unit_main})": "{:.2f}",
                    f"P10 Annualized Rate ({table_unit_main})": "{:.2f}",
                    f"P90 Cumulative ({table_unit_secondary})": "{:.2f}",
                    f"P50 Cumulative ({table_unit_secondary})": "{:.2f}",
                    f"P10 Cumulative ({table_unit_secondary})": "{:.2f}",
                    f"P90 Incremental ({table_unit_secondary})": "{:.2f}",
                    f"P50 Incremental ({table_unit_secondary})": "{:.2f}",
                    f"P10 Incremental ({table_unit_secondary})": "{:.2f}",
                })
            )

            # ---------------------------------------------
            # YEAR-END (LAST DAY OF EACH YEAR) PRODUCTION
            # ---------------------------------------------

            # Rate, Cumulative and Incremental at year-end
            P90_rate_year_end = get_year_end_profile(P90_prod, t)
            P50_rate_year_end = get_year_end_profile(P50_prod, t)
            P10_rate_year_end = get_year_end_profile(P10_prod, t)

            P90_cum_year_end = get_year_end_profile(P90_cum, t)
            P50_cum_year_end = get_year_end_profile(P50_cum, t)
            P10_cum_year_end = get_year_end_profile(P10_cum, t)

            P90_incr_year_end = get_year_end_profile(P90_incr, t)
            P50_incr_year_end = get_year_end_profile(P50_incr, t)
            P10_incr_year_end = get_year_end_profile(P10_incr, t)

            years_ye = np.arange(1, len(P90_rate_year_end) + 1)

            year_end_data = {
                "Year": years_ye,
                f"P90 Year-End Rate ({table_unit_main})": P90_rate_year_end,
                f"P50 Year-End Rate ({table_unit_main})": P50_rate_year_end,
                f"P10 Year-End Rate ({table_unit_main})": P10_rate_year_end,
                f"P90 Year-End Cumulative ({table_unit_secondary})": P90_cum_year_end,
                f"P50 Year-End Cumulative ({table_unit_secondary})": P50_cum_year_end,
                f"P10 Year-End Cumulative ({table_unit_secondary})": P10_cum_year_end,
                f"P90 Year-End Incremental ({table_unit_secondary})": P90_incr_year_end,
                f"P50 Year-End Incremental ({table_unit_secondary})": P50_incr_year_end,
                f"P10 Year-End Incremental ({table_unit_secondary})": P10_incr_year_end,
            }

            year_end_df = pd.DataFrame(year_end_data)

            st.header(f"{field_type}: Year-End Production Table (Last Day of Year)")
            st.dataframe(
                year_end_df.style.format({
                    f"P90 Year-End Rate ({table_unit_main})": "{:.2f}",
                    f"P50 Year-End Rate ({table_unit_main})": "{:.2f}",
                    f"P10 Year-End Rate ({table_unit_main})": "{:.2f}",
                    f"P90 Year-End Cumulative ({table_unit_secondary})": "{:.2f}",
                    f"P50 Year-End Cumulative ({table_unit_secondary})": "{:.2f}",
                    f"P10 Year-End Cumulative ({table_unit_secondary})": "{:.2f}",
                    f"P90 Year-End Incremental ({table_unit_secondary})": "{:.2f}",
                    f"P50 Year-End Incremental ({table_unit_secondary})": "{:.2f}",
                    f"P10 Year-End Incremental ({table_unit_secondary})": "{:.2f}",
                })
            )

    else:
        st.warning("Production data is missing. Ensure simulations are run to generate production profiles.")

#----------------------------------------------------------------------------------------------------------
    # Function to plot active well count over time
    def plot_active_well_count(active_well_counts, P90_wells, P50_wells, P10_wells, title, max_slots):
        """
        Plots the active well count over time, showing cloud and P90, P50, P10 curves.
        """
        fig, ax = plt.subplots(figsize=(10, 6))

        # Plot each scenario as a cloud
        for scenario in active_well_counts:
            ax.plot(t, scenario, color=profile_color, alpha=0.1)

        # Plot P90, P50, P10 curves
        ax.plot(t, P90_wells, color="red", linewidth=2, label="P90 Active Wells")
        ax.plot(t, P50_wells, color="black", linewidth=2, label="P50 Active Wells")
        ax.plot(t, P10_wells, color="purple", linewidth=2, label="P10 Active Wells")

        # Title, labels, and legend
        ax.set_title(f"{title} (Slot Constraint: {max_slots})")
        ax.set_xlabel("Time (years)")
        ax.set_ylabel("Active Wells")
        ax.legend()
        ax.grid()
        st.pyplot(fig)
        plt.close(fig)

    # Call the function to plot Active Well Count
    st.header("Active Well Count Over Time")
    plot_active_well_count(
        active_well_counts,
        P90_wells,
        P50_wells,
        P10_wells,
        "Active Well Count Over Time",
        max_slots
    )

#----------------------------------------------------------------------------------------------------------
    if field_type in ["Oil Field with WI", "Oil Field with WI & GI"]:
        # Function to plot active well count over time for Oil Field with WI
        def plot_active_well_count_with_WI(active_well_counts, producer_well_counts, injector_well_counts, P90_wells, P50_wells, P10_wells, title, max_slots):
            """
            Plots the active well count over time for Oil Field with WI, showing cloud, P90, P50, P10 curves,
            and differentiating between producers and injectors.
            """
            fig, ax = plt.subplots(figsize=(10, 6))
        
            # Plot each scenario as a cloud for total active wells
            for scenario in active_well_counts:
                ax.plot(t, scenario, color="lightblue", alpha=0.1, label="_nolegend_")
        
            # Plot separate clouds for producers and injectors
            for producer_scenario, injector_scenario in zip(producer_well_counts, injector_well_counts):
                ax.plot(t, producer_scenario, color="green", alpha=0.05, label="_nolegend_")
                ax.plot(t, injector_scenario, color="blue", alpha=0.05, label="_nolegend_")
        
            # Plot P90, P50, P10 curves for total active wells
            ax.plot(t, P90_wells, color="red", linewidth=2, label="P90 Active Wells (Total)")
            ax.plot(t, P50_wells, color="black", linewidth=2, label="P50 Active Wells (Total)")
            ax.plot(t, P10_wells, color="purple", linewidth=2, label="P10 Active Wells (Total)")
        
            # Plot P50 curves separately for producers and injectors
            P50_producers = np.percentile(np.array(producer_well_counts), 50, axis=0)
            P50_injectors = np.percentile(np.array(injector_well_counts), 50, axis=0)
        
            ax.plot(t, P50_producers, color="green", linewidth=2, linestyle="--", label="P50 Producers")
            ax.plot(t, P50_injectors, color="blue", linewidth=2, linestyle="--", label="P50 Injectors")
        
            # Title, labels, and legend
            ax.set_title(f"{title} (Slot Constraint: {max_slots})")
            ax.set_xlabel("Time (years)")
            ax.set_ylabel("Active Wells")
            ax.legend(loc="upper right")
            ax.grid()
            st.pyplot(fig)
            plt.close(fig)
        
        # Calculate P90, P50, P10 for active wells (total, producers, and injectors)
        active_well_counts = np.array(active_well_counts)
    
        
        producer_well_counts = [
            [len([well for well in well_schedule if well["start"] <= time and well["end"] >= time and str(well["well"]).startswith("P")]) for time in t]
            for well_schedule in well_schedules
        ]
        
        injector_well_counts = [
            [len([well for well in well_schedule if well["start"] <= time and well["end"] >= time and str(well["well"]).startswith("WI")]) for time in t]
            for well_schedule in well_schedules
        ]
        
        # Call the function to plot Active Well Count for Oil Field with WI
        st.header("Active Well Count Over Time (Producers and Injectors)")
        plot_active_well_count_with_WI(active_well_counts, producer_well_counts, injector_well_counts, P90_wells, P50_wells, P10_wells, "Active Well Count Over Time", max_slots)

#----------------------------------------------------------------------------------------------------------






    # Identify scenario indices for P90, P50, and P10 based on incremental oil production
    def find_incremental_percentile_indices(incremental_productions, P90_incr, P50_incr, P10_incr):
        """
        Identify actual scenarios closest to the final P90/P50/P10 incremental volumes.
        """
        final_values = np.asarray([profile[-1] for profile in incremental_productions], dtype=float)
        P90_index = int(np.argmin(np.abs(final_values - P90_incr[-1])))
        P50_index = int(np.argmin(np.abs(final_values - P50_incr[-1])))
        P10_index = int(np.argmin(np.abs(final_values - P10_incr[-1])))
        return P90_index, P50_index, P10_index
    
    # Calculate P90, P50, P10 indices based on incremental oil
    P90_index, P50_index, P10_index = find_incremental_percentile_indices(incremental_productions, P90_incr, P50_incr, P10_incr)
   
    # Function to plot well-by-well production for a single scenario
    def plot_well_production(well_productions, title, rate_label):
        fig, ax = plt.subplots(figsize=(10, 6))
        for i, production in enumerate(well_productions):
            ax.plot(t, production, label=f"P{i+1}")
        ax.set_title(title)
        ax.set_xlabel("Time (years)")
        ax.set_ylabel(rate_label)
        ax.legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.15), fancybox=True, shadow=True, ncol=6
        )  # Legend at bottom with horizontal arrangement
        ax.grid()
        st.pyplot(fig)
        plt.close(fig)
    
    # Plotting P90, P50, P10 well-by-well production based on incremental production
    st.header("Well-by-Well Production")
    
    # Adjust titles and labels dynamically based on field type
    plot_well_production(all_well_productions[P90_index], f"P90 Well-by-Well {title_suffix} Rate", rate_label)
    plot_well_production(all_well_productions[P50_index], f"P50 Well-by-Well {title_suffix} Rate", rate_label)
    plot_well_production(all_well_productions[P10_index], f"P10 Well-by-Well {title_suffix} Rate", rate_label)


    # Gantt chart plotting function
    def plot_gantt_chart(well_schedule, title):
        fig, ax = plt.subplots(figsize=(10, 6))
        for entry in well_schedule:
            start = project_start_date + timedelta(days=entry["start"] * 365.25)
            end = project_start_date + timedelta(days=entry["end"] * 365.25)
            ax.barh(entry["well"], (end - start).days, left=mdates.date2num(start))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        plt.xlabel('Time')
        plt.ylabel('Wells')
        plt.title(title)
        plt.grid(True)
        st.pyplot(fig)
        plt.close(fig)
    
    # Plot Gantt charts for P90, P50, P10 based on incremental oil
    st.subheader("P90 Gantt Chart")
    plot_gantt_chart(well_schedules[P90_index], "P90 Well Schedule")
    
    st.subheader("P50 Gantt Chart")
    plot_gantt_chart(well_schedules[P50_index], "P50 Well Schedule")
    
    st.subheader("P10 Gantt Chart")
    plot_gantt_chart(well_schedules[P10_index], "P10 Well Schedule")
    
    # Function to plot histogram with percentiles and include percentiles in legend
    def plot_histogram(data, P90, p50, P10, title, xlabel):
        """
        Plot histogram with percentiles (P90, P50, P10) included in the legend.
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(data, bins=30, alpha=0.7, color=profile_color, label="Data")  # Ensure single dataset
        ax.axvline(P90, color="red", linestyle="--", label=f"P90: {P90:.2f}")
        ax.axvline(p50, color="green", linestyle="--", label=f"P50: {p50:.2f}")
        ax.axvline(P10, color="purple", linestyle="--", label=f"P10: {P10:.2f}")
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Frequency")
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)



    # Prepare data for Initial Rate Histogram
    initial_rates = [
        well[np.argmax(well > 0)]  # Get the first non-zero production rate for each well
        for scenario_well_productions in all_well_productions
        for well in scenario_well_productions
        if np.any(well > 0)  # Ensure well has production
    ]
    
    # Calculate percentiles for Initial Rate
    if initial_rates:
        init_rate_P90, init_rate_p50, init_rate_P10 = np.percentile(initial_rates, [10, 50, 90])
    else:
        init_rate_P90, init_rate_p50, init_rate_P10 = 0, 0, 0
    
    # Plot Initial Rate Histogram
    st.header(f"Initial {title_suffix} Rate Histogram")
    plot_histogram(
        initial_rates,
        init_rate_P90,
        init_rate_p50,
        init_rate_P10,
        f"Initial {title_suffix} Rate Distribution",
        f"Initial {title_suffix} Rate ({'Mstb/d' if is_oil_field else 'MMscf/d'})",
    )
    
    # Calculate EUR per well (Incremental production at the tail end of the simulation for each well)
    EUR_per_well = [
        np.sum(well * DT_DAYS * scenario_data["incremental_factor"]) / 1000
        for scenario_data, scenario_well_productions in zip(scenarios, all_well_productions)
        for well in scenario_well_productions
        if np.sum(well) > 0
    ]
    
    # Calculate percentiles for EUR per well
    if EUR_per_well:
        EUR_P90, EUR_p50, EUR_P10 = np.percentile(EUR_per_well, [10, 50, 90])
    else:
        EUR_P90, EUR_p50, EUR_P10 = 0, 0, 0
    
    # Plot EUR per Well Histogram
    st.header(f"EUR per Well Histogram ({title_suffix})")
    plot_histogram(
        EUR_per_well,
        EUR_P90,
        EUR_p50,
        EUR_P10,
        f"EUR per Well Distribution ({title_suffix})",
        f"EUR per Well ({'MMSTB' if is_oil_field else 'Bcf'})",
    )

    #----------------------------------------------------------------------------------------------------------
    # Function to load and parse type curves
    # Initialize the type_curve variable
    if field_type in ["Oil Field", "Oil Field with WI", "Oil Field with WI & GI"]:
        type_curve = None
        
        # Function to load and parse type curves
        def load_type_curve(uploaded_file):
            if uploaded_file is None:
                return None

            type_curve = pd.read_csv(uploaded_file)
            required_columns = ["Normalized Cum Oil, MMstb"]
            if calculate_water_cut:
                required_columns.append("Water Cut, fr")
            if calculate_gor:
                required_columns.append("GOR, scf/stb")

            missing = [c for c in required_columns if c not in type_curve.columns]
            if missing:
                st.error(f"Invalid CSV format. Missing column(s): {', '.join(missing)}")
                return None

            return type_curve
        
        # Load the oil type curve only when Water Cut and/or GOR is requested.
        if (calculate_water_cut or calculate_gor) and uploaded_csv is not None:
            type_curve = load_type_curve(uploaded_csv)
            if type_curve is None:
                st.error("Oil type-curve CSV could not be loaded. Please check the required columns.")
        elif calculate_water_cut or calculate_gor:
            st.warning("Please upload a valid oil type-curve CSV for the selected Water Cut/GOR calculation.")

        # Function to normalize cumulative oil
        def normalize_cumulative_oil(cumulative_productions):
            cumulative_productions = np.asarray(cumulative_productions, dtype=float)
            denom = np.max(cumulative_productions, axis=1, keepdims=True)
            denom = np.where(denom > 0, denom, 1.0)
            return cumulative_productions / denom
        
        # Function to calculate Water Cut based on normalized cumulative oil and type curve
        def calculate_water_cut_data(normalized_cum_oil, type_curve):
            water_cut_results = []
            if type_curve is not None:
                for scenario in normalized_cum_oil:
                    interpolated_wc = np.interp(
                        scenario, type_curve["Normalized Cum Oil, MMstb"], type_curve["Water Cut, fr"], left=0, right=1)
                    water_cut_results.append(interpolated_wc)
            return np.array(water_cut_results)
        
        # Function to calculate GOR based on normalized cumulative oil and type curve
        def calculate_gor_data(normalized_cum_oil, type_curve):
            gor_results = []
            if type_curve is not None:
                for scenario in normalized_cum_oil:
                    interpolated_gor = np.interp(
                        scenario, type_curve["Normalized Cum Oil, MMstb"], type_curve["GOR, scf/stb"], left=0, right=np.max(type_curve["GOR, scf/stb"]))
                    gor_results.append(interpolated_gor)
            return np.array(gor_results)
        
        # Function to calculate Total Water Rate
        def calculate_water_rate(production_profiles, water_cut_profiles):
            total_water_rate = []
            for oil_rate, water_cut in zip(production_profiles, water_cut_profiles):
                # Cap water cut at 0.99 to avoid division by zero
                water_cut = np.clip(water_cut, 0, 0.99)
                water_rate = oil_rate * (water_cut / (1 - water_cut))
                total_water_rate.append(water_rate)
            return np.array(total_water_rate)
        
        # Function to calculate Total Gas Rate based on GOR
        def calculate_gas_rate(production_profiles, gor_results):
            return production_profiles * gor_results / 1000
        
        # Updated plotting function to visualize Water Cut
        def plot_type_curve_wcut(results, P90, p50, P10, title, ylabel):
            fig, ax = plt.subplots(figsize=(10, 6))
            for profile in results:
                ax.plot(t, profile, color='lightblue', alpha=0.1)
            ax.plot(t, P90, color="red", linestyle="--", linewidth=2, label=f"P90")
            ax.plot(t, p50, color="green", linestyle="--", linewidth=2, label=f"P50")
            ax.plot(t, P10, color="purple", linestyle="--", linewidth=2, label=f"P10")
            ax.set_title(title)
            ax.set_xlabel("Time (years)")
            ax.set_ylabel(ylabel)
            ax.legend()
            ax.grid()
            st.pyplot(fig)
            plt.close(fig)
        # Updated plotting function to visualizeGOR
        def plot_type_curve_gor(results, P90, p50, P10, title, ylabel):
            fig, ax = plt.subplots(figsize=(10, 6))
            for profile in results:
                ax.plot(t, profile, color='red', alpha=0.1)
            ax.plot(t, P90, color="red", linestyle="--", linewidth=2, label=f"P90")
            ax.plot(t, p50, color="green", linestyle="--", linewidth=2, label=f"P50")
            ax.plot(t, P10, color="purple", linestyle="--", linewidth=2, label=f"P10")
            ax.set_title(title)
            ax.set_xlabel("Time (years)")
            ax.set_ylabel(ylabel)
            ax.legend()
            ax.grid()
            st.pyplot(fig)  
            plt.close(fig)
            
        
        # Plot Water Rate
        def plot_water_rate(t, profiles, P90, p50, P10, title, ylabel):
            fig, ax = plt.subplots(figsize=(10, 6))
            for profile in profiles:
                ax.plot(t, profile, color='lightblue', alpha=0.1)
            ax.plot(t, P90, color="red", linestyle="--", linewidth=2, label="P90")
            ax.plot(t, p50, color="green", linestyle="--", linewidth=2, label="P50")
            ax.plot(t, P10, color="purple", linestyle="--", linewidth=2, label="P10")
            ax.set_title(title)
            ax.set_xlabel("Time (years)")
            ax.set_ylabel(ylabel)
            ax.legend()
            ax.grid()
            st.pyplot(fig)
            plt.close(fig)
            
        # Plot Gas Rate
        def plot_gas_rate(t, profiles, P90, p50, P10, title, ylabel):
            fig, ax = plt.subplots(figsize=(10, 6))
            for profile in profiles:
                ax.plot(t, profile, color="red", alpha=0.1)
            ax.plot(t, P90, color="red", linestyle="--", linewidth=2, label="P90")
            ax.plot(t, p50, color="green", linestyle="--", linewidth=2, label="P50")
            ax.plot(t, P10, color="purple", linestyle="--", linewidth=2, label="P10")
            ax.set_title(title)
            ax.set_xlabel("Time (years)")
            ax.set_ylabel(ylabel)
            ax.legend()
            ax.grid()
            st.pyplot(fig)
            plt.close(fig)
        
        
        # Perform Water Cut Calculation
        if calculate_water_cut and type_curve is not None:
            st.header("Water Cut Results")
            normalized_cum_oil = normalize_cumulative_oil(cumulative_productions)
            water_cut_results = calculate_water_cut_data(normalized_cum_oil, type_curve)
            P90_wc, P50_wc, P10_wc = np.percentile(water_cut_results, [10, 50, 90], axis=0)
            plot_type_curve_wcut(
                water_cut_results, P90_wc, P50_wc, P10_wc, "Water Cut over Time", "Water Cut (Fraction)")
            # Calculate Total Water Rate
            water_rate_profiles = calculate_water_rate(np.array(production_profiles), water_cut_results)
            P90_water, P50_water, P10_water = np.percentile(water_rate_profiles, [10, 50, 90], axis=0)
            st.subheader("Total Water Rate (Mstb/d)")
            plot_water_rate(t, water_rate_profiles, P90_water, P50_water, P10_water, "Total Water Rate over Time", "Water Rate (Mstb/d)")
        
        # Perform GOR Calculation
        if calculate_gor and type_curve is not None:
            st.header("GOR Results")
            normalized_cum_oil = normalize_cumulative_oil(cumulative_productions)
            gor_results = calculate_gor_data(normalized_cum_oil, type_curve)
            P90_gor, P50_gor, P10_gor = np.percentile(gor_results, [10, 50, 90], axis=0)
            plot_type_curve_gor(
                gor_results, P90_gor, P50_gor, P10_gor, "GOR over Time", "GOR (scf/stb)")
            # Calculate Total Gas Rate
            gas_rate_profiles = calculate_gas_rate(np.array(production_profiles), gor_results)
            P90_gas, P50_gas, P10_gas = np.percentile(gas_rate_profiles, [10, 50, 90], axis=0)
            # Plot Total Gas Rate
            st.subheader("Total Gas Rate (MMscf/d)")
            plot_gas_rate(t, gas_rate_profiles, P90_gas, P50_gas, P10_gas, "Total Gas Rate over Time", "Gas Rate (MMscf/d)")
        
        # Generate and Display Final Table with Combined Results
        if calculate_water_cut and calculate_gor and type_curve is not None:
            st.header("Annualized Production Table with Water Rate, Gas Rate, Water Cut, and GOR (P90, P50)")
        
            # Step 1: Annualize Water, Gas, and Oil Production for all scenarios
            P90_annual_water_rate = annualize_production(P90_water)  # P90 Water Rate
            P50_annual_water_rate = annualize_production(P50_water)  # P50 Water Rate
        
            P90_annual_gas_rate = annualize_production(P90_gas)  # P90 Gas Rate
            P50_annual_gas_rate = annualize_production(P50_gas)  # P50 Gas Rate
        
            P90_annual_oil_rate = annualize_production(P90_prod)  # P90 Oil Rate
            P50_annual_oil_rate = annualize_production(P50_prod)  # P50 Oil Rate
        
            # Step 2: Calculate Water Cut and GOR
            P90_water_cut = np.array(P90_annual_water_rate) / (np.array(P90_annual_oil_rate) + np.array(P90_annual_water_rate))
            P50_water_cut = np.array(P50_annual_water_rate) / (np.array(P50_annual_oil_rate) + np.array(P50_annual_water_rate))
        
            P90_gor = np.array(P90_annual_gas_rate) / np.array(P90_annual_oil_rate) * 1000
            P50_gor = np.array(P50_annual_gas_rate) / np.array(P50_annual_oil_rate) * 1000
        
            # Clean NaN and divide-by-zero errors
            P90_water_cut = np.nan_to_num(P90_water_cut, nan=0.0)
            P50_water_cut = np.nan_to_num(P50_water_cut, nan=0.0)
            P90_gor = np.nan_to_num(P90_gor, nan=0.0)
            P50_gor = np.nan_to_num(P50_gor, nan=0.0)
        
            # Step 3: Prepare Table Data
            table_data = pd.DataFrame({
                "Year": np.arange(1, len(P90_annual_water_rate) + 1),
                "P90 Annualized Water Rate (Mstb/d)": P90_annual_water_rate,
                "P50 Annualized Water Rate (Mstb/d)": P50_annual_water_rate,
                "P90 Annualized Gas Rate (MMscf/d)": P90_annual_gas_rate,
                "P50 Annualized Gas Rate (MMscf/d)": P50_annual_gas_rate,
                "P90 Water Cut (Fraction)": P90_water_cut,
                "P50 Water Cut (Fraction)": P50_water_cut,
                "P90 GOR (scf/stb)": P90_gor,
                "P50 GOR (scf/stb)": P50_gor
            })
        
            # Step 4: Display Table in Streamlit
            st.dataframe(table_data.style.format({
                "P90 Annualized Water Rate (Mstb/d)": "{:.2f}",
                "P50 Annualized Water Rate (Mstb/d)": "{:.2f}",
                "P90 Annualized Gas Rate (MMscf/d)": "{:.2f}",
                "P50 Annualized Gas Rate (MMscf/d)": "{:.2f}",
                "P90 Water Cut (Fraction)": "{:.2f}",
                "P50 Water Cut (Fraction)": "{:.2f}",
                "P90 GOR (scf/stb)": "{:.0f}",
                "P50 GOR (scf/stb)": "{:.0f}"
            }))


# TORNADO for all field type
#-------------------------------------------------------------------------------------------------------

#-------------------------------------------------------------------------------------------------------

    def calculate_incremental_production(base_params, changed_param=None, changed_value=None):
        """
        Simulates the incremental production based on input parameters.
        Optionally changes one parameter to calculate sensitivity.
        """
        params = base_params.copy()
        if changed_param and changed_value is not None:
            params[changed_param] = changed_value
    
        # Calculate incremental production with realistic weighting for parameters
        production = (
            params["num_producers"]
            * params["initial_rate"]
            * params["incremental_factor"]
            * ((1 - params["yearly_decline"] / 100) ** (params.get("drilling_duration", 365.25) / 365.25))
            * (1 + 0.1 * params["b"])
        )
        if "water_injection_rate" in params:
            production *= (1 + 0.05 * params["water_injection_rate"])
        if "gas_injection_rate" in params:
            production *= (1 + 0.05 * params["gas_injection_rate"])
        return production
    
    # Sensitivity analysis function
    def sensitivity_analysis(base_params, sensitivity_ranges):
        results = {}
        base_incremental_production = calculate_incremental_production(base_params)
    
        for param, (low, high) in sensitivity_ranges.items():
            # Calculate downside and upside
            downside_production = calculate_incremental_production(base_params, param, low)
            downside_delta = downside_production - base_incremental_production
            upside_production = calculate_incremental_production(base_params, param, high)
            upside_delta = upside_production - base_incremental_production
    
            # Store results
            results[param] = {"downside": downside_delta, "upside": upside_delta}
        return results
    
    # Function to plot Tornado chart
    def plot_tornado_chart(results, title="Tornado Plot", unit_label="Incremental Production"):
        sorted_results = sorted(
            results.items(),
            key=lambda x: abs(x[1]["upside"]) + abs(x[1]["downside"]),
            reverse=False
        )
        params = [item[0] for item in sorted_results]
        downsides = [item[1]["downside"] for item in sorted_results]
        upsides = [item[1]["upside"] for item in sorted_results]
    
        fig, ax = plt.subplots(figsize=(10, 6))
        y_positions = np.arange(len(params))
        ax.barh(y_positions, upsides, color="green", label="Upside Case")
        ax.barh(y_positions, downsides, color="red", label="Downside Case")
        ax.axvline(0, color="black", linestyle="--", label="Baseline Incremental Production")
        ax.set_yticks(y_positions)
        ax.set_yticklabels(params)
        ax.set_xlabel(f"{unit_label} Difference")
        ax.set_title(title)
        ax.legend()
        return fig
    
    # Tornado Section Logic
    if calculate_tornado:
        st.subheader("Tornado Sensitivity Analysis")
        # field_type = st.selectbox("Select Field Type:", ["Oil Field", "Gas Field", "Oil Field with WI", "Oil Field with WI & GI"])
    
        # Field-specific configuration
        unit_label, rate_label, default_rate = {
            "Oil Field": ("Incremental Oil (MMSTB)", "Initial Oil Rate (Mstb/d)", 3.0),
            "Gas Field": ("Incremental Gas (Bcf)", "Initial Gas Rate (MMscf/d)", 30.0),
            "Oil Field with WI": ("Incremental Oil with Water Injection (MMSTB)", "Initial Oil Rate (Mstb/d)", 3.0),
            "Oil Field with WI & GI": ("Incremental Oil with Water and Gas Injection (MMSTB)", "Initial Oil Rate (Mstb/d)", 3.0)
        }[field_type]
    
        # Manual or auto base case input
        base_case_option = st.radio(
            "Select Base Case Input Method:",
            ("Use Mean of Input Parameters", "Custom Base Case Input"),
        )
    
        if base_case_option == "Use Mean of Input Parameters":
            if adjust_schedule:
                num_producers = sum(wells for year, wells in manual_schedule)
            base_params = {
                "num_producers": np.mean(num_producers) if not adjust_schedule else num_producers,
                "initial_rate": np.mean(initial_rate),
                "incremental_factor": np.mean(incremental_factor),
                "yearly_decline": np.mean(yearly_decline),
                "b": np.mean(arps_b),
            }
            if not adjust_schedule and drilling_duration is not None:
                base_params["drilling_duration"] = np.mean(drilling_duration)
        elif base_case_option == "Custom Base Case Input":
            base_params = {
                "num_producers": st.number_input("Input Base Case for Number of Producers:", value=30),
                "initial_rate": st.number_input(f"Input Base Case for {rate_label}:", value=default_rate),
                "incremental_factor": st.number_input("Input Base Case for Incremental Factor:", value=0.5),
                "yearly_decline": st.number_input("Input Base Case for Yearly Decline (%):", value=15.0),
                "b": st.number_input("Input Base Case for Arps Decline Parameter b:", value=0.3),
            }
            if not adjust_schedule:
                base_params["drilling_duration"] = st.number_input("Input Base Case for Drilling Duration (days):", value=100)
    
        # Sensitivity ranges, consider adding dynamic factors if applicable
        sensitivity_ranges = {
            "num_producers": (10, 50),
            "initial_rate": (default_rate / 2, default_rate * 2),
            "incremental_factor": (0.2, 1.0),
            "yearly_decline": (5, 30),
            "b": (0.1, 0.5),
        }
        if not adjust_schedule:
            sensitivity_ranges["drilling_duration"] = (30, 200)
    
        # Perform Sensitivity Analysis
        sensitivity_results = sensitivity_analysis(base_params, sensitivity_ranges)
    
        # Plot Tornado Chart
        fig = plot_tornado_chart(
            sensitivity_results,
            title=f"{field_type} Tornado Plot",
            unit_label=unit_label
        )
        st.pyplot(fig)
        plt.close(fig)

    # #------------------------------------------------------------------------------------------------------------------------------------  
    # E C O N O M I C S
    # -----------------------------------------------------------------------------------------------------------------------
    # Checkbox to toggle economics calculation
    # calculate_economics = st.sidebar.checkbox("Calculate Economics")
    
    if calculate_economics:
        # Title
        st.title("Economic Metrics and Analysis")
    
        # Input parameters
        st.sidebar.header("Input Parameters")
    
        # Dynamic labels and defaults based on field type
        if is_oil_field:
            price_label = "Oil Price (USD/bbl)"
            opex_label = "Operating Cost per Barrel (USD/bbl)"
            unit_label = "MMSTB"
            rate_label = "Mstb/d"
            default_price = 70.0
            default_opex = 10.0
        else:  # Gas Field
            price_label = "Gas Price (USD/Mscf)"
            opex_label = "Operating Cost per Mscf (USD/Mscf)"
            unit_label = "Bcf"
            rate_label = "MMscf/d"
            default_price = 3.0
            default_opex = 0.5
    
        product_price = st.sidebar.number_input(price_label, value=default_price)
        discount_rate = st.sidebar.number_input("Discount Rate (%)", value=10.0) / 100
        capex = st.sidebar.number_input("Total CAPEX (MM$)", value=1000.0)
        drilling_cost_per_well = st.sidebar.number_input("Drilling Cost per Well (MM$)", value=10.0)
        opex_per_unit = st.sidebar.number_input(opex_label, value=default_opex)
        royalty_pct = st.sidebar.number_input("Royalty / production tax (% of revenue)", min_value=0.0, max_value=90.0, value=0.0) / 100
        _econ_wi = field_type in ("Oil Field with WI", "Oil Field with WI & GI")
        if _econ_wi:
            injector_cost = st.sidebar.number_input("Drilling Cost per Injector (MM$)", value=float(drilling_cost_per_well))
            wi_cost_bbl = st.sidebar.number_input("Water injection cost (USD/bbl injected)", value=0.5)
            water_handling_bbl = st.sidebar.number_input("Produced-water handling cost (USD/bbl)", value=1.0)
        else:
            injector_cost, wi_cost_bbl, water_handling_bbl = 0.0, 0.0, 0.0
    
        # Function to calculate annualized production
        def annualize_production(profile):
            months_per_year = 12
            return [np.sum(profile[i:i + months_per_year]) / months_per_year for i in range(0, len(profile), months_per_year)]
    
        # Annualized production for P90, P50, P10
        P90_annual_rate = annualize_production(P90_prod)
        P50_annual_rate = annualize_production(P50_prod)
        P10_annual_rate = annualize_production(P10_prod)
    
        # Function to calculate wells per year (v4: prefix filter so producers and injectors can be costed separately)
        def calculate_wells_per_year(well_schedule, simulation_years, prefix=None):
            wells_per_year = np.zeros(simulation_years, dtype=int)
            for well in well_schedule:
                name = str(well.get("well", ""))
                if prefix == "P" and not name.startswith("P"):
                    continue
                if prefix == "I" and name.startswith("P"):
                    continue
                start_year = int(well["start"])
                if start_year < simulation_years:
                    wells_per_year[start_year] += 1
            return wells_per_year
    
        simulation_years = max(len(P90_annual_rate), len(P50_annual_rate), len(P10_annual_rate))
        years = np.arange(1, simulation_years + 1)
    
        # Wells per year for P90, P50, P10 (all wells, for reporting)
        P90_wells_per_year = calculate_wells_per_year(well_schedules[P90_index], simulation_years)
        P50_wells_per_year = calculate_wells_per_year(well_schedules[P50_index], simulation_years)
        P10_wells_per_year = calculate_wells_per_year(well_schedules[P10_index], simulation_years)

        # v4: well CAPEX per year (producers and injectors priced separately)
        def _well_capex(idx):
            prod_w = calculate_wells_per_year(well_schedules[idx], simulation_years, "P")
            inj_w = calculate_wells_per_year(well_schedules[idx], simulation_years, "I")
            return prod_w * drilling_cost_per_well + inj_w * (injector_cost if _econ_wi else drilling_cost_per_well)

        # v4: annual water-injection and produced-water costs (MM$) for the representative scenario
        def _water_costs(idx):
            if not _econ_wi or idx >= len(all_water_injection_profiles):
                return np.zeros(simulation_years)
            inj = np.sum(all_water_injection_profiles[idx], axis=0) if len(all_water_injection_profiles[idx]) else np.zeros_like(t)
            wp = all_wf_extras[idx]["water_production"] if idx < len(all_wf_extras) else np.zeros_like(t)
            inj_a = np.array(annualize_production(inj))[:simulation_years]
            wp_a = np.array(annualize_production(wp))[:simulation_years]
            out = (inj_a * wi_cost_bbl + wp_a * water_handling_bbl) * 365 / 1000  # Mbbl/d -> MM$/yr
            return np.pad(out, (0, simulation_years - len(out)))
    
        # Function to calculate cashflows
        def calculate_cashflows(production, well_capex, capex, water_costs, opex, price, conversion_factor):
            cashflows = [-capex]
            for k, rate in enumerate(production):
                revenue = rate * price * 365 / conversion_factor
                royalty = revenue * royalty_pct
                opex_cost = rate * opex * 365 / conversion_factor
                wc = water_costs[k] if k < len(water_costs) else 0.0
                wcap = well_capex[k] if k < len(well_capex) else 0.0
                cashflows.append(revenue - royalty - opex_cost - wc - wcap)
            return np.array(cashflows)
    
        # Conversion factor
        conversion_factor = 1000  # Applies to both Oil and Gas Fields
    
        # Cashflows for P90, P50, P10
        P90_cashflows = calculate_cashflows(P90_annual_rate, _well_capex(P90_index), capex, _water_costs(P90_index), opex_per_unit, product_price, conversion_factor)
        P50_cashflows = calculate_cashflows(P50_annual_rate, _well_capex(P50_index), capex, _water_costs(P50_index), opex_per_unit, product_price, conversion_factor)
        P10_cashflows = calculate_cashflows(P10_annual_rate, _well_capex(P10_index), capex, _water_costs(P10_index), opex_per_unit, product_price, conversion_factor)
    
        # Function to calculate cumulative cashflows and payback periods
        def calculate_payback_periods(cashflows, discount_rate):
            years = np.arange(len(cashflows))
            cumulative_cashflows = np.cumsum(cashflows)
            discounted_cashflows = cashflows / (1 + discount_rate) ** years
            cumulative_discounted_cashflows = np.cumsum(discounted_cashflows)
    
            # Simple Payback Period (SPP)
            if np.any(cumulative_cashflows >= 0):
                spp_idx = np.argmax(cumulative_cashflows >= 0)
                if spp_idx > 0:
                    spp = spp_idx - 1 + (0 - cumulative_cashflows[spp_idx - 1]) / (
                        cumulative_cashflows[spp_idx] - cumulative_cashflows[spp_idx - 1]
                    )
                else:
                    spp = float(spp_idx)
            else:
                spp = None
    
            # Discounted Payback Period (DPP)
            if np.any(cumulative_discounted_cashflows >= 0):
                dpp_idx = np.argmax(cumulative_discounted_cashflows >= 0)
                if dpp_idx > 0:
                    dpp = dpp_idx - 1 + (0 - cumulative_discounted_cashflows[dpp_idx - 1]) / (
                        cumulative_discounted_cashflows[dpp_idx] - cumulative_discounted_cashflows[dpp_idx - 1]
                    )
                else:
                    dpp = float(dpp_idx)
            else:
                dpp = None
    
            return cumulative_cashflows, cumulative_discounted_cashflows, spp, dpp
    
        # Payback Periods for P90, P50, P10
        P90_cum_cash, P90_disc_cash, P90_spp, P90_dpp = calculate_payback_periods(P90_cashflows, discount_rate)
        P50_cum_cash, P50_disc_cash, P50_spp, P50_dpp = calculate_payback_periods(P50_cashflows, discount_rate)
        P10_cum_cash, P10_disc_cash, P10_spp, P10_dpp = calculate_payback_periods(P10_cashflows, discount_rate)
    
        # Function to plot Payback Periods
        def plot_payback_periods(years, cumulative_cashflows, discounted_cashflows, spp, dpp, title):
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.plot(years, cumulative_cashflows, label="Simple Payback (SPP)", color="blue")
            ax.plot(years, discounted_cashflows, label="Discounted Payback (DPP)", color="orange")
    
            if spp is not None:
                ax.axvline(spp, color="blue", linestyle="--", label=f"SPP: Year {spp:.1f}")
            if dpp is not None:
                ax.axvline(dpp, color="orange", linestyle="--", label=f"DPP: Year {dpp:.1f}")
    
            ax.set_title(title)
            ax.set_xlabel("Years")
            ax.set_ylabel("Cumulative Cashflows (MM$)")
            ax.legend()
            ax.grid(True)
            st.pyplot(fig)
            plt.close(fig)
    
        # Plots for P90, P50, P10 Payback Periods
        st.subheader("P90 Payback Periods")
        plot_payback_periods(years, P90_cum_cash[1:], P90_disc_cash[1:], P90_spp, P90_dpp, "P90")
    
        st.subheader("P50 Payback Periods")
        plot_payback_periods(years, P50_cum_cash[1:], P50_disc_cash[1:], P50_spp, P50_dpp, "P50")
    
        st.subheader("P10 Payback Periods")
        plot_payback_periods(years, P10_cum_cash[1:], P10_disc_cash[1:], P10_spp, P10_dpp, "P10")
    
        # NPV Plot (v4: discounted at the selected discount rate)
        st.subheader(f"Cumulative NPV{discount_rate*100:.0f} Over Time")
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(years, P90_disc_cash[1:], label="P90 NPV", color="red")
        ax.plot(years, P50_disc_cash[1:], label="P50 NPV", color="black")
        ax.plot(years, P10_disc_cash[1:], label="P10 NPV", color="purple")
        ax.axhline(0, color="gray", lw=1)
        ax.set_xlabel("Years")
        ax.set_ylabel("Cumulative discounted cash flow (MM$)")
        ax.legend()
        ax.grid(True)
        st.pyplot(fig)
        plt.close(fig)



    

        # Economic Summary Table
        summary_data = {
            "Metric": [f"NPV{discount_rate*100:.0f} (MM$)", "Undiscounted cash flow (MM$)", "Discounted Payback Period (Years)", "Number of Wells Drilled"],
            "P90": [round(P90_disc_cash[-1], 2), round(P90_cum_cash[-1], 2), P90_dpp if P90_dpp is not None else np.nan, int(sum(P90_wells_per_year))],
            "P50": [round(P50_disc_cash[-1], 2), round(P50_cum_cash[-1], 2), P50_dpp if P50_dpp is not None else np.nan, int(sum(P50_wells_per_year))],
            "P10": [round(P10_disc_cash[-1], 2), round(P10_cum_cash[-1], 2), P10_dpp if P10_dpp is not None else np.nan, int(sum(P10_wells_per_year))],
        }

        summary_df = pd.DataFrame(summary_data)
        st.table(summary_df)

        
        # Updated Yearly Metrics Table
        table_df = pd.DataFrame({
            "Years": years,
            f"P90 Total Rate ({rate_label})": P90_annual_rate,
            f"P50 Total Rate ({rate_label})": P50_annual_rate,
            f"P10 Total Rate ({rate_label})": P10_annual_rate,
            "P90 Number of Wells": P90_wells_per_year,
            "P50 Number of Wells": P50_wells_per_year,
            "P10 Number of Wells": P10_wells_per_year,
            "P90 Cum. NPV (MM$)": P90_disc_cash[1:],  # discounted, excluding the initial cashflow
            "P50 Cum. NPV (MM$)": P50_disc_cash[1:],
            "P10 Cum. NPV (MM$)": P10_disc_cash[1:]
        })
        st.dataframe(table_df)
        
        # Function to calculate number of wells per year and their start dates
        def calculate_wells_per_year(well_schedule, project_start_date, total_years):
            wells_per_year = [0] * total_years  # Initialize with zeros for each year
            start_dates = [[] for _ in range(total_years)]  # List of lists for each year's start dates
            
            for well in well_schedule:
                # Calculate the year in which the well starts production
                start_year = int(well["start"])
                if start_year < total_years:
                    wells_per_year[start_year] += 1
                    # Append the formatted start date
                    start_date = (project_start_date + timedelta(days=well["start"] * 365.25)).strftime("%Y-%m-%d")
                    start_dates[start_year].append(start_date)
            
            return wells_per_year, start_dates
        
        # Project start date
        # project_start_date = datetime(2029, 1, 1)
        
        # Calculate wells per year for P90, P50, and P10
        P90_wells_per_year, P90_start_dates = calculate_wells_per_year(well_schedules[P90_index], project_start_date, len(P90_annual_rate))
        P50_wells_per_year, P50_start_dates = calculate_wells_per_year(well_schedules[P50_index], project_start_date, len(P50_annual_rate))
        P10_wells_per_year, P10_start_dates = calculate_wells_per_year(well_schedules[P10_index], project_start_date, len(P10_annual_rate))
        
        # Determine the last year with drilled wells
        last_drilled_year = max(
            max(np.nonzero(P90_wells_per_year)[0], default=0),
            max(np.nonzero(P50_wells_per_year)[0], default=0),
            max(np.nonzero(P10_wells_per_year)[0], default=0),
        )
        
        # Truncate the data to only include years with wells drilled
        P90_wells_per_year = P90_wells_per_year[:last_drilled_year + 1]
        P50_wells_per_year = P50_wells_per_year[:last_drilled_year + 1]
        P10_wells_per_year = P10_wells_per_year[:last_drilled_year + 1]
        P90_start_dates = P90_start_dates[:last_drilled_year + 1]
        P50_start_dates = P50_start_dates[:last_drilled_year + 1]
        P10_start_dates = P10_start_dates[:last_drilled_year + 1]
        P90_annual_rate = P90_annual_rate[:last_drilled_year + 1]
        P50_annual_rate = P50_annual_rate[:last_drilled_year + 1]
        P10_annual_rate = P10_annual_rate[:last_drilled_year + 1]
        years = np.arange(1, last_drilled_year + 2)  # Adjust years accordingly
        
        # Prepare data for well details printout
        well_details_data = {
            "Years": years,
            "P90 Wells/Year": P90_wells_per_year,
            "P50 Wells/Year": P50_wells_per_year,
            "P10 Wells/Year": P10_wells_per_year,
            "P90 Start Dates": P90_start_dates,
            "P50 Start Dates": P50_start_dates,
            "P10 Start Dates": P10_start_dates,
        }
        
        # Convert to DataFrame
        well_details_df = pd.DataFrame(well_details_data)
        
        # Display the well details
        st.header("Well Details Per Year")
        st.write(
            "The table below shows the number of wells and their respective start dates for each year "
            "for P90, P50, and P10 cases."
        )
        st.dataframe(well_details_df)

        

#-------------------------------------------------------------------------------------------------------------------------------------    
    
    # S Curve Calculation and Plot
    # Extract tail-end cumulative incremental production for each simulation
    tail_end_incremental = [profile[-1] for profile in incremental_productions]
    
    # Sort the tail-end values to create S-Curve
    sorted_incremental = np.sort(tail_end_incremental)
    cumulative_prob = np.linspace(0, 100, len(sorted_incremental))
    
    # Calculate P90, P50, P10 from the tail-end values
    P90 = np.percentile(sorted_incremental, 10)
    p50 = np.percentile(sorted_incremental, 50)
    P10 = np.percentile(sorted_incremental, 90)
    
    # Identify indices of scenarios corresponding to P90, P50, P10
    P90_index = np.argmin(np.abs(tail_end_incremental - P90))
    P50_index = np.argmin(np.abs(tail_end_incremental - p50))
    P10_index = np.argmin(np.abs(tail_end_incremental - P10))
    
    # Use these scenarios for time-series plotting
    P90_incr = incremental_productions[P90_index]
    P50_incr = incremental_productions[P50_index]
    P10_incr = incremental_productions[P10_index]
    
    # S-Curve Plot
    fig_s, ax_s = plt.subplots(figsize=(10, 6))
    ax_s.plot(sorted_incremental, cumulative_prob, '--', linewidth=2, color='blue', label='S-Curve')
    ax_s.scatter([P90, p50, P10], [10, 50, 90], color='red', zorder=5)
    
    # Annotate P90, P50, P10
    for prob, value, label in zip([10, 50, 90], [P90, p50, P10], ["P90", "P50", "P10"]):
        ax_s.text(value, prob, f"{label}: {value:.2f} {'MMSTB' if is_oil_field else 'Bcf'}", ha='center', fontsize=10, color='red')
    
    ax_s.set_xlabel(f"Incremental {title_suffix} Production ({'MMSTB' if is_oil_field else 'Bcf'})")
    ax_s.set_ylabel("Cumulative Probability (%)")
    ax_s.set_title(f"Probabilistic S-Curve Distribution of Incremental {title_suffix}")
    ax_s.grid(True)
    ax_s.legend()
    st.pyplot(fig_s)
    plt.close(fig_s)
    
    # Time-Series Plot for Selected Scenarios
    fig_t, ax_t = plt.subplots(figsize=(10, 6))
    ax_t.plot(t, P90_incr, 'r', label=f'P90 Incremental ({P90:.2f} {"MMSTB" if is_oil_field else "Bcf"})')
    ax_t.plot(t, P50_incr, 'k', label=f'P50 Incremental ({p50:.2f} {"MMSTB" if is_oil_field else "Bcf"})')
    ax_t.plot(t, P10_incr, 'purple', label=f'P10 Incremental ({P10:.2f} {"MMSTB" if is_oil_field else "Bcf"})')
    
    ax_t.set_xlabel("Time (years)")
    ax_t.set_ylabel(f"Incremental Production ({'MMSTB' if is_oil_field else 'Bcf'})")
    ax_t.set_title(f"Incremental {title_suffix} Production (P90, P50, P10)")
    ax_t.legend()
    ax_t.grid(True)
    st.pyplot(fig_t)
    plt.close(fig_t)


    #----------------------------------------------------------------------------------------------------------

    # Cloud of Reservoir Pressure and Recovery Factor across simulations
    reservoir_pressure_cloud = []
    recovery_factor_cloud = []

    # STOIIP/OGIIP and Initial Pressure for each simulation (v4: the SAME values the scenario was run with)
    STOIIP_values = np.array([sc["stoiip"] for sc in scenarios], dtype=float)
    oil_in_place = STOIIP_values
    initial_pressure_values = np.array([sc["initial_pressure"] for sc in scenarios], dtype=float)
    _has_wi = field_type in ("Oil Field with WI", "Oil Field with WI & GI") and len(all_wf_extras) == len(scenarios)
    _bo_p = wf_cfg.get("bo", 1.0) if is_wf_pattern else 1.0
    _bw_p = wf_cfg.get("bw", 1.0) if is_wf_pattern else 1.0

    # Compute reservoir pressure and recovery factor for all simulations
    for i in range(len(scenarios)):
        stoiip = STOIIP_values[i]
        initial_pressure = initial_pressure_values[i]
        cumulative_oil = cumulative_productions[i]  # Cumulative production profile for this simulation

        if _has_wi:
            # Net reservoir withdrawal: oil + produced water - injected water - aquifer influx (tank model)
            cum_inj = np.cumsum(np.sum(all_water_injection_profiles[i], axis=0) * DT_DAYS) / 1000.0
            cum_wp = np.cumsum(all_wf_extras[i]["water_production"] * DT_DAYS) / 1000.0
            influx = all_wf_extras[i]["aquifer_support"] * cumulative_oil * _bo_p
            net_rb = cumulative_oil * _bo_p + cum_wp * _bw_p - cum_inj * _bw_p - influx
            reservoir_pressure = initial_pressure * (1.0 - net_rb / (stoiip * _bo_p))
            reservoir_pressure = np.clip(reservoir_pressure, 0.0, 1.2 * initial_pressure)
        else:
            # Reservoir Pressure Decline (simple depletion tank)
            reservoir_pressure = initial_pressure - (cumulative_oil / stoiip) * initial_pressure
        reservoir_pressure_cloud.append(reservoir_pressure)

        # Recovery Factor Progression
        recovery_factor = cumulative_oil / stoiip
        recovery_factor_cloud.append(recovery_factor)

    # Convert to numpy arrays
    reservoir_pressure_cloud = np.array(reservoir_pressure_cloud)
    recovery_factor_cloud = np.array(recovery_factor_cloud)

    # Calculate P90, P50, P10 for both pressure and recovery factor
    P90_pressure, P50_pressure, P10_pressure = compute_percentiles(reservoir_pressure_cloud)
    P90_rf, P50_rf, P10_rf = compute_percentiles(recovery_factor_cloud)

    # Plot Reservoir Pressure Cloud with P90, P50, and P10
    fig_pressure, ax_pressure = plt.subplots(figsize=(10, 6))
    for pressure in reservoir_pressure_cloud:
        ax_pressure.plot(t, pressure, color=profile_color, alpha=0.1)  # Pressure cloud
    ax_pressure.plot(t, P90_pressure, 'r', linewidth=2, label="P90 Pressure")
    ax_pressure.plot(t, P50_pressure, 'k', linewidth=2, label="P50 Pressure")
    ax_pressure.plot(t, P10_pressure, 'purple', linewidth=2, label="P10 Pressure")
    ax_pressure.set_xlabel("Time (years)")
    ax_pressure.set_ylabel("Reservoir Pressure (psia)")
    ax_pressure.set_title("Reservoir Pressure Decline Cloud with P90, P50, P10")
    ax_pressure.legend()
    ax_pressure.grid()
    st.pyplot(fig_pressure)
    plt.close(fig_pressure)  # Close figure to release memory

    # Plot Recovery Factor Cloud with P90, P50, and P10
    fig_rf, ax_rf = plt.subplots(figsize=(10, 6))
    for rf in recovery_factor_cloud:
        ax_rf.plot(t, rf, color=profile_color, alpha=0.1)  # Recovery factor cloud
    ax_rf.plot(t, P90_rf, 'r', linewidth=2, label="P90 Recovery Factor")
    ax_rf.plot(t, P50_rf, 'k', linewidth=2, label="P50 Recovery Factor")
    ax_rf.plot(t, P10_rf, 'purple', linewidth=2, label="P10 Recovery Factor")
    ax_rf.set_xlabel("Time (years)")
    ax_rf.set_ylabel("Recovery Factor (Fraction)")
    ax_rf.set_title("Recovery Factor Cloud with P90, P50, P10")
    ax_rf.legend()
    ax_rf.grid()
    st.pyplot(fig_rf)
    plt.close(fig_rf)  # Close figure to release memory



    # Generate a single STOIIP and Initial Pressure for calculations
    # Determine field-specific parameters
    if field_type == "Oil Field" or field_type == "Oil Field with WI" or field_type == "Oil Field with WI & GI" :
        STOIIP = np.mean(stoiip_range)  # Average STOIIP
        residual_fraction = residual_oil_fraction
        volume_label = "STOIIP"
        cumulative_label = "Cumulative Oil Production (MMSTB)"
    else:  # Gas Field
        STOIIP = np.mean(ogiip_range)  # Average OGIIP
        residual_fraction = 1.0 - gas_recovery_factor
        volume_label = "OGIIP"
        cumulative_label = "Cumulative Gas Production (Bcf)"
    
    # Calculate Reduced Extractable Volume
    extractable_volume = STOIIP * (1 - residual_fraction)
    
    # Calculate Total Cumulative Production for All Scenarios
    total_cumulative_production = [cumulative_production[-1] for cumulative_production in cumulative_productions]
    max_cum_production = np.max(total_cumulative_production)
    min_cum_production = np.min(total_cumulative_production)
    
    # Check if Total Cumulative Production is within Extractable Volume Constraints
    if max_cum_production > extractable_volume:
        st.error(
            f"Warning: Total cumulative production ({max_cum_production:.2f}) exceeds the extractable {volume_label} "
            f"({extractable_volume:.2f}). Consider increasing {volume_label} or reducing production."
        )
    elif min_cum_production < STOIIP * 0.1:
        st.warning(
            f"Warning: Total cumulative production ({min_cum_production:.2f}) is too low compared to {volume_label} "
            f"({STOIIP:.2f}). Check your input parameters for underproduction."
        )
    else:
        st.success(
            f"Total cumulative production is within the extractable {volume_label} limits ({extractable_volume:.2f})."
        )
    
    # Display Residual Volume (for Oil Field)
    if field_type == "Oil Field":
        st.subheader("Residual Oil Volume")
        residual_volume = STOIIP * residual_fraction
        st.write(f"**Residual Oil Remaining in Reservoir:** {residual_volume:.2f} MMSTB ({residual_fraction:.0%} of STOIIP)")
    
    # Plot Extractable Volume Cloud
    fig_volume, ax_volume = plt.subplots(figsize=(10, 6))
    
    # Plot cloud of cumulative production for all scenarios
    for i in range(simulation_number):
        ax_volume.plot(t, cumulative_productions[i], color=profile_color, alpha=0.1)
    
    # Overlay P90, P50, P10 cumulative production
    ax_volume.plot(t, P90_cum, color='red', linewidth=2, label=f'P90 Cumulative ({P90_cum[-1]:.2f})')
    ax_volume.plot(t, P50_cum, color='black', linewidth=2, label=f'P50 Cumulative ({P50_cum[-1]:.2f})')
    ax_volume.plot(t, P10_cum, color='purple', linewidth=2, label=f'P10 Cumulative ({P10_cum[-1]:.2f})')
    
    # Plot Extractable Volume as a horizontal line
    ax_volume.axhline(y=STOIIP, color='blue', linestyle='--', linewidth=2, label=f"{volume_label} ({STOIIP:.2f})")
    ax_volume.axhline(y=extractable_volume, color='green', linestyle='--', linewidth=2, 
                      label=f"Extractable {volume_label} ({extractable_volume:.2f})")
    
    # Labels and Titles
    ax_volume.set_title(f"{volume_label} Cloud with P90, P50, and P10 Cumulative Production")
    ax_volume.set_xlabel("Time (years)")
    ax_volume.set_ylabel(cumulative_label)
    ax_volume.legend()
    ax_volume.grid()
    
    # Display the plot in Streamlit
    st.pyplot(fig_volume)
    plt.close(fig_volume)





    # =====================================================================================
    # v4: WATERFLOOD DIAGNOSTICS (pattern-based model)
    # =====================================================================================
    if is_wf_pattern and field_type in ("Oil Field with WI", "Oil Field with WI & GI") and all_wf_extras:
        st.header(f"Waterflood Diagnostics – {wf_cfg['scheme']}")
        _bo, _bw = wf_cfg["bo"], wf_cfg["bw"]
        wp_profiles = np.array([ex["water_production"] for ex in all_wf_extras])
        inj_profiles = np.array([np.sum(w, axis=0) for w in all_water_injection_profiles])
        oil_profiles = np.array(production_profiles)
        wf_oil_profiles = np.array([ex["incremental_wf_oil"] for ex in all_wf_extras])
        with np.errstate(divide="ignore", invalid="ignore"):
            wc_profiles = np.where(oil_profiles + wp_profiles > 0, wp_profiles / (oil_profiles + wp_profiles), 0.0)
            cum_void = np.cumsum(oil_profiles * _bo + wp_profiles * _bw, axis=1)
            cum_inj_rb = np.cumsum(inj_profiles * _bw, axis=1)
            vrr_profiles = np.where(cum_void > 0, cum_inj_rb / cum_void, 0.0)

        bt_times = np.array([ex["breakthrough_time"] for ex in all_wf_extras if ex["breakthrough_time"] is not None])
        cum_inj_end = inj_profiles.sum(axis=1) * DT_DAYS / 1000.0          # MMbbl
        cum_wf_end = wf_oil_profiles.sum(axis=1) * DT_DAYS / 1000.0        # MMSTB
        with np.errstate(divide="ignore", invalid="ignore"):
            oil_per_water = np.where(cum_inj_end > 0, cum_wf_end / cum_inj_end, 0.0)
        Ms = [ex["mobility_ratio"] for ex in all_wf_extras]
        EAs = [ex["ea_bt"] for ex in all_wf_extras]
        comp = [ex["completeness"] for ex in all_wf_extras]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Mobility ratio M (P50)", f"{np.median(Ms):.2f}")
        c2.metric("Areal sweep at BT (P50)", f"{np.median(EAs):.2f}")
        c3.metric("Pattern completeness (P50)", f"{np.median(comp):.0%}",
                  help="injectors x nominal P:I ratio / producers. Below 100% = not enough injectors for this scheme.")
        c4.metric("Scenarios with breakthrough", f"{len(bt_times) / len(all_wf_extras):.0%}")
        c5, c6, c7, c8 = st.columns(4)
        c5.metric("Breakthrough time P50 (yr)", f"{np.median(bt_times):.1f}" if len(bt_times) else "none")
        c6.metric("Waterflood oil P50 (MMSTB)", f"{np.median(cum_wf_end):.1f}")
        c7.metric("Water injected P50 (MMbbl)", f"{np.median(cum_inj_end):.1f}")
        c8.metric("Oil gained / water injected (P50)", f"{np.median(oil_per_water):.2f} bbl/bbl")
        if np.median(comp) < 0.8:
            st.warning(
                f"The injector count is low for a {wf_cfg['scheme']} (nominal {wf_cfg.get('pi_ratio', 1):.0f} producers per injector). "
                "Only part of the reservoir is under flood. Add injectors or pick a scheme with a higher P:I ratio (peripheral, inverted 9-spot)."
            )

        def _cloud(ax, data, color, title, ylabel):
            for prof in data[: min(len(data), 300)]:
                ax.plot(t, prof, color=color, alpha=0.08)
            p90, p50, p10 = np.percentile(data, [10, 50, 90], axis=0)
            ax.plot(t, p90, color="red", lw=2, label="P90")
            ax.plot(t, p50, color="black", lw=2, label="P50")
            ax.plot(t, p10, color="purple", lw=2, label="P10")
            ax.set_title(title)
            ax.set_xlabel("Time (years)")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.4)
            ax.legend(fontsize=8)

        fig_d, axs = plt.subplots(2, 2, figsize=(13, 9))
        _cloud(axs[0, 0], wf_oil_profiles, "springgreen", "Injection-driven (incremental) oil rate", "Mstb/d")
        _cloud(axs[0, 1], wp_profiles, "deepskyblue", "Produced water rate (injection-driven)", "Mstb/d")
        _cloud(axs[1, 0], wc_profiles, "lightblue", "Water cut", "fraction")
        _cloud(axs[1, 1], vrr_profiles, "orange", "Cumulative voidage replacement ratio (VRR)", "VRR (-)")
        axs[1, 1].axhline(1.0, color="gray", ls="--", lw=1)
        fig_d.tight_layout()
        st.pyplot(fig_d)
        plt.close(fig_d)

        if len(bt_times):
            fig_bt, ax_bt = plt.subplots(figsize=(10, 4))
            ax_bt.hist(bt_times, bins=30, color="deepskyblue", alpha=0.8)
            for q, col, lab in zip(np.percentile(bt_times, [10, 50, 90]), ["red", "black", "purple"], ["P10 (early)", "P50", "P90 (late)"]):
                ax_bt.axvline(q, color=col, ls="--", label=f"{lab}: {q:.1f} yr")
            ax_bt.set_title("Water breakthrough time")
            ax_bt.set_xlabel("Years from project start")
            ax_bt.set_ylabel("Frequency")
            ax_bt.legend()
            st.pyplot(fig_bt)
            plt.close(fig_bt)

        p50_vrr_end = float(np.median(vrr_profiles[:, -1]))
        if p50_vrr_end < 0.8:
            st.info(f"P50 cumulative VRR at end is {p50_vrr_end:.2f} (< 0.8): pressure will keep falling. Consider more injection capacity or VRR control.")
        elif p50_vrr_end > 1.3:
            st.info(f"P50 cumulative VRR at end is {p50_vrr_end:.2f} (> 1.3): over-injection. Check fracture pressure, cycling and water handling capacity.")


    # CGR WGR Section
# -------------------------------------------------------------------------------------------------------
    # Function to load and parse gas type curve
    def load_gas_type_curve(file):
        if file is None:
            return None

        df = pd.read_csv(file)
        required_columns = ["Normalized Cumulative Gas (Bcf)"]
        if calculate_cgr:
            required_columns.append("CGR (bbl/MMscf)")
        if calculate_wgr:
            required_columns.append("WGR (bbl/MMscf)")

        missing = [c for c in required_columns if c not in df.columns]
        if missing:
            st.error(f"Invalid CSV format. Missing column(s): {', '.join(missing)}")
            return None
        return df
    
    # Function to normalize cumulative gas
    def normalize_cumulative_gas(cumulative_productions):
        cumulative_productions = np.asarray(cumulative_productions, dtype=float)
        denom = np.max(cumulative_productions, axis=1, keepdims=True)
        denom = np.where(denom > 0, denom, 1.0)
        return cumulative_productions / denom

    # Plot Water Rate
    def plot_water_rate(t, profiles, P90, p50, P10, title, ylabel):
        fig, ax = plt.subplots(figsize=(10, 6))
        for profile in profiles:
            ax.plot(t, profile, color='lightblue', alpha=0.1)
        ax.plot(t, P90, color="red", linestyle="--", linewidth=2, label="P90")
        ax.plot(t, p50, color="green", linestyle="--", linewidth=2, label="P50")
        ax.plot(t, P10, color="purple", linestyle="--", linewidth=2, label="P10")
        ax.set_title(title)
        ax.set_xlabel("Time (years)")
        ax.set_ylabel(ylabel)
        ax.legend()
        ax.grid()
        st.pyplot(fig)
        plt.close(fig)
        
    # Plot Gas Rate
    def plot_gas_rate(t, profiles, P90, p50, P10, title, ylabel):
        fig, ax = plt.subplots(figsize=(10, 6))
        for profile in profiles:
            ax.plot(t, profile, color='red', alpha=0.1)
        ax.plot(t, P90, color="red", linestyle="--", linewidth=2, label="P90")
        ax.plot(t, p50, color="green", linestyle="--", linewidth=2, label="P50")
        ax.plot(t, P10, color="purple", linestyle="--", linewidth=2, label="P10")
        ax.set_title(title)
        ax.set_xlabel("Time (years)")
        ax.set_ylabel(ylabel)
        ax.legend()
        ax.grid()
        st.pyplot(fig)
        plt.close(fig)
        
    
    # Plot Gondensate Rate
    def plot_con_rate(t, profiles, P90, p50, P10, title, ylabel):
        fig, ax = plt.subplots(figsize=(10, 6))
        for profile in profiles:
            ax.plot(t, profile, color="green", alpha=0.1)
        ax.plot(t, P90, color="red", linestyle="--", linewidth=2, label="P90")
        ax.plot(t, p50, color="green", linestyle="--", linewidth=2, label="P50")
        ax.plot(t, P10, color="purple", linestyle="--", linewidth=2, label="P10")
        ax.set_title(title)
        ax.set_xlabel("Time (years)")
        ax.set_ylabel(ylabel)
        ax.legend()
        ax.grid()
        st.pyplot(fig)    
        plt.close(fig)
        
    # Function to calculate CGR based on normalized cumulative gas and type curve
    def calculate_cgr_data(normalized_cum_gas, type_curve):
        cgr_results = []
        if type_curve is not None:
            for scenario in normalized_cum_gas:
                interpolated_cgr = np.interp(
                    scenario,
                    type_curve["Normalized Cumulative Gas (Bcf)"],
                    type_curve["CGR (bbl/MMscf)"],
                    left=0,
                    right=np.max(type_curve["CGR (bbl/MMscf)"])
                )
                cgr_results.append(interpolated_cgr)
        return np.array(cgr_results)
    
    # Function to calculate WGR based on normalized cumulative gas and type curve
    def calculate_wgr_data(normalized_cum_gas, type_curve):
        wgr_results = []
        if type_curve is not None:
            for scenario in normalized_cum_gas:
                interpolated_wgr = np.interp(
                    scenario,
                    type_curve["Normalized Cumulative Gas (Bcf)"],
                    type_curve["WGR (bbl/MMscf)"],
                    left=0,
                    right=np.max(type_curve["WGR (bbl/MMscf)"])
                )
                wgr_results.append(interpolated_wgr)
        return np.array(wgr_results)
    
    # Function to calculate Total Water Rate
    def calculate_water_rate(production_profiles, water_cut_profiles):
        total_water_rate = []
        for oil_rate, water_cut in zip(production_profiles, water_cut_profiles):
            # Cap water cut at 0.99 to avoid division by zero
            water_cut = np.clip(water_cut, 0, 0.99)
            water_rate = oil_rate * (water_cut / (1 - water_cut))
            total_water_rate.append(water_rate)
        return np.array(total_water_rate)
    
    # Function to calculate Total Gas Rate based on GOR
    def calculate_gas_rate(production_profiles, gor_results):
        return production_profiles * gor_results / 1000
    
    # # Function to plot type curve results
    def plot_type_curve_results(results, P90, p50, P10, title, ylabel):
        fig, ax = plt.subplots(figsize=(10, 6))
        for profile in results:
            ax.plot(t, profile, color=profile_color, alpha=0.1)  # Adjust the color as needed            
        # Plot P90, P50, and P10 percentiles
        ax.plot(t, P90, color="red", linestyle="--", linewidth=2, label="P90")
        ax.plot(t, p50, color="green", linestyle="--", linewidth=2, label="P50")
        ax.plot(t, P10, color="purple", linestyle="--", linewidth=2, label="P10")        
        # Adding title and labels
        ax.set_title(title)
        ax.set_xlabel("Time (years)")
        ax.set_ylabel(ylabel)
        
        # Display the legend
        ax.legend()
        ax.grid(True)
        
        # Display the plot
        st.pyplot(fig)
        plt.close(fig)
    
    # Gas Field Specific Options
    if field_type == "Gas Field":
        # st.sidebar.subheader("Gas Field Calculations")
    
        # # File uploader for Gas Type Curve CSV
        # uploaded_gas_type_curve = st.sidebar.file_uploader(
        #     "Upload Gas Type Curve CSV",
        #     type=["csv"],
        #     help="Ensure the CSV contains columns: 'Normalized Cumulative Gas (Bcf)', 'CGR (bbl/MMscf)', 'WGR (bbl/MMscf)'."
        # )
    
        # Load and parse gas type curve
        gas_type_curve = load_gas_type_curve(uploaded_gas_type_curve)
    
        # Proceed only if type curve is uploaded
        if gas_type_curve is not None:
            # Normalize cumulative gas
            normalized_cum_gas = normalize_cumulative_gas(cumulative_productions)
    
            # Calculate CGR and WGR if selected
            if calculate_cgr or calculate_wgr:
                if calculate_cgr:
                    st.header("Condensate Gas Ratio Plot")
                    cgr_results = calculate_cgr_data(normalized_cum_gas, gas_type_curve)
                    P90_cgr, P50_cgr, P10_cgr = np.percentile(cgr_results, [10, 50, 90], axis=0)
                    plot_gas_rate(t, cgr_results, P90_cgr, P50_cgr, P10_cgr, "CGR over Time", "CGR (bbl/MMscf)")
    
                if calculate_wgr:
                    st.header("Water Gas Ratio Plot")
                    wgr_results = calculate_wgr_data(normalized_cum_gas, gas_type_curve)
                    P90_wgr, P50_wgr, P10_wgr = np.percentile(wgr_results, [10, 50, 90], axis=0)
                    plot_water_rate(t, wgr_results, P90_wgr, P50_wgr, P10_wgr, "WGR over Time", "WGR (bbl/MMscf)")
    
            # Calculate and plot Condensate and Water Rates
            if calculate_cgr:
                st.header("Condensate Rate Plot")
                condensate_rate_profiles = np.array(production_profiles) * cgr_results / 1000  # Convert CGR to Mstb/d
                P90_condensate, P50_condensate, P10_condensate = np.percentile(condensate_rate_profiles, [10, 50, 90], axis=0)
                plot_con_rate(t, condensate_rate_profiles, P90_condensate, P50_condensate, P10_condensate,"Condensate Rate over Time", "Condensate Rate (Mstb/d)")
    
            if calculate_wgr:
                st.header("Water Rate Plot")
                water_rate_profiles = np.array(production_profiles) * wgr_results / 1000  # Convert WGR to Mstb/d
                P90_water, P50_water, P10_water = np.percentile(water_rate_profiles, [10, 50, 90], axis=0)
                plot_water_rate(
                    t, water_rate_profiles, P90_water, P50_water, P10_water,
                    "Water Rate over Time", "Water Rate (Mstb/d)"
                )


    #------------------------------------------------------------------------------------------------------------------------------------
    # Scenario descriptions
    #------------------------------------------------------------------------------------------------------------------------------------
    def describe_scenario(scenario, well_schedule, well_productions, field_type):
        def get_single_value(value):
            if value is None:
                return 0.0
            if isinstance(value, (tuple, list, np.ndarray)):
                if len(value) == 0:
                    return 0.0
                return float(np.mean(value))
            return float(value)

        is_gas = field_type == "Gas Field"
        rate_name = "Initial Gas Rate (MMscf/d)" if is_gas else "Initial Oil Rate (Mstb/d)"
        cumulative_name = "Cumulative Gas (Bcf)" if is_gas else "Cumulative Oil (MMSTB)"

        producers = [w for w in well_schedule if str(w.get("well", "")).startswith("P")]
        water_injectors = [w for w in well_schedule if str(w.get("well", "")).startswith("WI")]
        gas_injectors = [w for w in well_schedule if str(w.get("well", "")).startswith("GI")]

        description = f"Field Type: {field_type}\n"
        description += f"Number of Producers: {len(producers)}\n"
        if water_injectors:
            description += f"Number of Water Injectors: {len(water_injectors)}\n"
        if gas_injectors:
            description += f"Number of Gas Injectors: {len(gas_injectors)}\n"

        description += "Scenario Details:\n"
        description += f"{rate_name}: {get_single_value(scenario.get('initial_rate', 0)):.2f}\n"
        description += f"Decline Rate: {get_single_value(scenario.get('decline_rate', 0)):.2f}%\n"
        description += f"Decline Parameter (b): {get_single_value(scenario.get('b', 0)):.2f}\n"
        description += f"Incremental Factor: {get_single_value(scenario.get('incremental_factor', 1.0)):.2f}\n"

        if scenario.get("drilling_duration") is not None:
            description += f"Drilling Duration: {get_single_value(scenario.get('drilling_duration')):.0f} days\n"

        description += "\nProducer Details:\n"
        for producer_idx, well in enumerate(producers):
            start_date = project_start_date + timedelta(days=float(well["start"]) * 365.25)
            cumulative_production = 0.0
            if producer_idx < len(well_productions):
                cumulative_production = (
                    np.sum(well_productions[producer_idx] * DT_DAYS) / 1000
                )
            description += (
                f"  {well['well']}: Rate={well.get('rate', 0):.2f}, "
                f"Start Date={start_date.strftime('%Y-%m-%d')}, "
                f"{cumulative_name}={cumulative_production:.2f}\n"
            )

        return description

    st.subheader("Scenario Descriptions")

    st.text("P90 Scenario Description")
    st.text(describe_scenario(
        scenarios[P90_index],
        well_schedules[P90_index],
        all_well_productions[P90_index],
        field_type,
    ))

    st.text("P50 Scenario Description")
    st.text(describe_scenario(
        scenarios[P50_index],
        well_schedules[P50_index],
        all_well_productions[P50_index],
        field_type,
    ))

    st.text("P10 Scenario Description")
    st.text(describe_scenario(
        scenarios[P10_index],
        well_schedules[P10_index],
        all_well_productions[P10_index],
        field_type,
    ))

    # EXPORTING SECTION
    # -------------------------------------------------------------------------------------------------------
    total_steps = len(scenarios) + (2 if export_csvs else 0)  # Add 2 steps if CSV export is enabled
    
    # Function to convert DataFrame to CSV and generate a download button
    def generate_csv_download_button(dataframe, file_name, button_label):
        """
        Generate a CSV download button for a given DataFrame.
        """
        csv_buffer = io.StringIO()
        dataframe.to_csv(csv_buffer, index=False)
        st.download_button(
            label=button_label,
            data=csv_buffer.getvalue(),
            file_name=file_name,
            mime="text/csv",
        )
    

    # =====================================================================================
    # v4: INJECTION SCHEME COMPARISON (same random numbers for every scheme)
    # =====================================================================================
    if is_wf_pattern and field_type in ("Oil Field with WI", "Oil Field with WI & GI") and wf_cfg.get("compare") and wf_cfg.get("compare_list"):
        st.header("Water Injection Scheme Comparison")
        st.caption(
            "Every scheme is run on the same producer schedule and the same random draws. "
            + ("Injector count is sized to each scheme's nominal producer:injector ratio."
               if wf_cfg.get("compare_scale") else "Every scheme uses the injectors from your schedule.")
        )
        n_cmp = int(min(wf_cfg["compare_sims"], len(scenarios)))
        cmp_seed = random_seed if random_seed > 0 else int(np.random.randint(1, 2**31 - 1))
        cmp_bar = st.progress(0)
        cmp_rows, cmp_p50_profiles = [], {}

        def _scenario_npv(q_o, ws, wp, sched):
            """Quick per-scenario NPV (MM$) with the Economics inputs; yearly buckets, mid-project discounting as in Economics."""
            n_y = int(np.ceil(t[-1] + 1e-9))
            yi = np.clip(np.floor(t).astype(int), 0, n_y - 1)
            oil_y = np.bincount(yi, weights=q_o * DT_DAYS, minlength=n_y) / 1000.0           # MMstb
            inj_t = np.sum(ws, axis=0) if len(ws) else np.zeros_like(t)
            inj_y = np.bincount(yi, weights=inj_t * DT_DAYS, minlength=n_y) / 1000.0         # MMbbl
            wp_y = np.bincount(yi, weights=wp * DT_DAYS, minlength=n_y) / 1000.0
            wells_y = np.zeros(n_y)
            for w in sched:
                y0 = min(int(w["start"]), n_y - 1)
                wells_y[y0] += drilling_cost_per_well if str(w["well"]).startswith("P") else injector_cost
            rev = oil_y * product_price
            cf = rev * (1 - royalty_pct) - oil_y * opex_per_unit - inj_y * wi_cost_bbl - wp_y * water_handling_bbl - wells_y
            disc = (1 + discount_rate) ** np.arange(1, n_y + 1)
            return float(-capex + np.sum(cf / disc))
        scheme_list = wf_cfg["compare_list"]
        for s_idx, scheme_name in enumerate(scheme_list):
            np.random.seed(cmp_seed)
            prof_s, cum_s, incr_s, wf_s, inj_s, bt_s, ninj_s, wc_s, npv_s = [], [], [], [], [], [], [], [], []
            for sc in scenarios[:n_cmp]:
                sc2 = dict(sc)
                n_prod = sc["num_producers"]
                key_n = "num_injectors" if field_type == "Oil Field with WI" else "num_water_injectors"
                key_t = "injector_start_times" if field_type == "Oil Field with WI" else "water_injector_start_times"
                orig_starts = np.asarray(sc.get(key_t) or [0.0], dtype=float)
                pi_ratio = resolve_wf_config(wf_cfg, scheme_name)["pi_ratio"]
                if wf_cfg.get("compare_scale"):
                    n_inj = int(max(1, np.ceil(n_prod / pi_ratio)))
                    starts = list(np.quantile(orig_starts, np.linspace(0, 1, n_inj))) if len(orig_starts) else [0.0] * n_inj
                else:
                    n_inj = sc[key_n]
                    starts = list(orig_starts)
                sc2[key_n] = n_inj
                sc2[key_t] = starts
                sc2["wf_cfg"] = resolve_wf_config(wf_cfg, scheme_name, n_prod, n_inj)
                if field_type == "Oil Field with WI":
                    out = calculate_production_profiles_with_WI(t, sc2, max_slots, diversify_assumptions, degradation_factor, maximum_rate, max_water_injection_rate)
                    q_o, ws, ex, sched = out[0], out[6], out[7], out[4]
                else:
                    out = calculate_production_profiles_with_WI_GI(t, sc2, max_slots, diversify_assumptions, degradation_factor, maximum_rate, max_water_injection_rate, max_gas_injection_rate)
                    q_o, ws, ex, sched = out[0], out[8], out[10], out[6]
                if calculate_economics:
                    npv_s.append(_scenario_npv(q_o, ws, ex["water_production"], sched))
                cum = np.cumsum(q_o * DT_DAYS) / 1000.0
                prof_s.append(q_o)
                cum_s.append(cum[-1])
                incr_s.append(cum[-1] * sc.get("incremental_factor", 1.0))
                wf_s.append(ex["incremental_wf_oil"].sum() * DT_DAYS / 1000.0)
                inj_s.append(np.sum(ws) * DT_DAYS / 1000.0 if len(ws) else 0.0)
                bt_s.append(ex["breakthrough_time"] if ex["breakthrough_time"] is not None else np.nan)
                ninj_s.append(n_inj)
                tot_l = q_o[-1] + ex["water_production"][-1]
                wc_s.append(ex["water_production"][-1] / tot_l if tot_l > 0 else 0.0)
            cmp_p50_profiles[scheme_name] = np.percentile(np.array(prof_s), 50, axis=0)
            inj_med = float(np.median(inj_s))
            cmp_rows.append({
                "Scheme": WI_SCHEME_SHORT.get(scheme_name, scheme_name),
                "Injectors (P50)": int(np.median(ninj_s)),
                "Cum oil P90 (MMSTB)": np.percentile(cum_s, 10),
                "Cum oil P50 (MMSTB)": np.percentile(cum_s, 50),
                "Cum oil P10 (MMSTB)": np.percentile(cum_s, 90),
                "Incremental P50 (MMSTB)": np.percentile(incr_s, 50),
                "Waterflood oil P50 (MMSTB)": float(np.median(wf_s)),
                "Peak rate P50 (Mstb/d)": float(np.max(cmp_p50_profiles[scheme_name])),
                "Water injected P50 (MMbbl)": inj_med,
                "Oil / water inj. (bbl/bbl)": float(np.median(wf_s)) / inj_med if inj_med > 0 else 0.0,
                "WF oil per injector (MMSTB)": float(np.median(wf_s)) / max(np.median(ninj_s), 1),
                "Breakthrough P50 (yr)": float(np.nanmedian(bt_s)) if np.any(~np.isnan(bt_s)) else np.nan,
                "Final water cut P50": float(np.median(wc_s)),
            })
            if calculate_economics and npv_s:
                cmp_rows[-1][f"NPV{discount_rate*100:.0f} P90 (MM$)"] = float(np.percentile(npv_s, 10))
                cmp_rows[-1][f"NPV{discount_rate*100:.0f} P50 (MM$)"] = float(np.percentile(npv_s, 50))
                cmp_rows[-1][f"NPV{discount_rate*100:.0f} P10 (MM$)"] = float(np.percentile(npv_s, 90))
            cmp_bar.progress(int((s_idx + 1) / len(scheme_list) * 100))

        cmp_df = pd.DataFrame(cmp_rows).sort_values("Cum oil P50 (MMSTB)", ascending=False).reset_index(drop=True)
        cmp_df.insert(0, "Rank", np.arange(1, len(cmp_df) + 1))
        best = cmp_df.iloc[0]
        eff_best = cmp_df.sort_values("WF oil per injector (MMSTB)", ascending=False).iloc[0]
        msg = (
            f"Highest P50 cumulative oil: **{best['Scheme']}** ({best['Cum oil P50 (MMSTB)']:.1f} MMSTB with {best['Injectors (P50)']} injectors). "
            f"Most oil per injector: **{eff_best['Scheme']}** ({eff_best['WF oil per injector (MMSTB)']:.2f} MMSTB/injector)."
        )
        npv_col = f"NPV{discount_rate*100:.0f} P50 (MM$)" if calculate_economics else None
        if npv_col and npv_col in cmp_df.columns:
            nb = cmp_df.sort_values(npv_col, ascending=False).iloc[0]
            msg += f" Highest P50 NPV: **{nb['Scheme']}** ({nb[npv_col]:,.0f} MM$)."
        else:
            msg += " Tick 'Calculate Economics' to rank schemes by NPV (injector cost and water handling included)."
        st.success(msg)
        num_cols = [c for c in cmp_df.columns if c not in ("Rank", "Scheme", "Injectors (P50)")]
        st.dataframe(cmp_df.style.format({c: "{:.2f}" for c in num_cols}))

        fig_c, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [1.4, 1]})
        cmap = plt.get_cmap("tab10")
        for k, (name, prof) in enumerate(cmp_p50_profiles.items()):
            ax_a.plot(t, prof, lw=2, color=cmap(k % 10), label=WI_SCHEME_SHORT.get(name, name))
        ax_a.set_title("P50 oil rate by injection scheme")
        ax_a.set_xlabel("Time (years)")
        ax_a.set_ylabel("Oil Rate (Mstb/d)")
        ax_a.grid(alpha=0.4)
        ax_a.legend(fontsize=8)
        order = cmp_df.iloc[::-1]
        y = np.arange(len(order))
        p50v = order["Cum oil P50 (MMSTB)"].values
        lo = p50v - order["Cum oil P90 (MMSTB)"].values
        hi = order["Cum oil P10 (MMSTB)"].values - p50v
        ax_b.barh(y, p50v, xerr=[lo, hi], color="seagreen", alpha=0.8, capsize=4)
        ax_b.set_yticks(y)
        ax_b.set_yticklabels(order["Scheme"].values)
        ax_b.set_xlabel("Cumulative oil (MMSTB): bar = P50, whiskers = P90-P10")
        ax_b.set_title("Cumulative oil at end of project")
        ax_b.grid(axis="x", alpha=0.4)
        fig_c.tight_layout()
        st.pyplot(fig_c)
        plt.close(fig_c)

        with st.expander("Scheme sketches", expanded=False):
            n_sk = len(scheme_list)
            ncol = min(4, n_sk)
            nrow = int(np.ceil(n_sk / ncol))
            fig_k, axk = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 3.4 * nrow), squeeze=False)
            for k, name in enumerate(scheme_list):
                draw_pattern_schematic(name, axk[k // ncol][k % ncol])
            for k in range(n_sk, nrow * ncol):
                axk[k // ncol][k % ncol].axis("off")
            fig_k.tight_layout()
            st.pyplot(fig_k)
            plt.close(fig_k)

        generate_csv_download_button(cmp_df, "injection_scheme_comparison.csv", "Download scheme comparison (CSV)")


    # Step: Prepare CSVs (only if export_csvs is checked)
    if export_csvs:
        st.text("Preparing CSV files...")
    
        # Create `well_results.csv`
        dates = [project_start_date + timedelta(days=365.25 * x) for x in t]
        well_results = []
    
        for scenario_idx, (scenario, well_schedule, well_productions) in enumerate(zip(scenarios, well_schedules, all_well_productions)):
            for well_idx, (well_data, production) in enumerate(zip(well_schedule, well_productions)):
                cumulative_production = np.cumsum(production * DT_DAYS) / 1000
                incremental_production = cumulative_production * scenario["incremental_factor"]
                for time_idx, date in enumerate(dates):
                    if production[time_idx] > 0:  # Only include times where the well is producing
                        well_results.append({
                            "Date": date,
                            "Scenario": scenario_idx + 1,
                            "Well": well_data["well"],
                            rate_label: production[time_idx],  # Dynamic Rate Label
                            cum_label: cumulative_production[time_idx],  # Dynamic Cumulative Label
                            incr_label: incremental_production[time_idx]  # Dynamic Incremental Label
                        })
    
        well_results_df = pd.DataFrame(well_results)
    
        # Update progress bar and text after well results are ready
        current_progress += 1
        percentage = int(current_progress / total_steps * 100)
        progress_bar.progress(percentage)
        progress_text.text(f"Progress: {percentage}%")
    
        # Create `total_results.csv`
        total_results = []
    
        for scenario_idx, (production_profile, cumulative_production, incremental_production) in enumerate(zip(production_profiles, cumulative_productions, incremental_productions)):
            for time_idx, date in enumerate(dates):
                total_results.append({
                    "Date": date,
                    "Scenario": scenario_idx + 1,
                    rate_label: production_profile[time_idx],  # Dynamic Rate Label
                    cum_label: cumulative_production[time_idx],  # Dynamic Cumulative Label
                    incr_label: incremental_production[time_idx]  # Dynamic Incremental Label
                })
    
        total_results_df = pd.DataFrame(total_results)
    
        # Update progress bar and text after total results are ready
        current_progress += 1
        progress_bar.progress(100)  # Mark as complete
        progress_text.text("Progress: 100% (Complete)")
    
        # Display download buttons
        st.header("Export Results")
    
        # Button to export Well-by-Well Results
        st.subheader("Export Well-by-Well Results")
        generate_csv_download_button(well_results_df, "well_results.csv", "Download Well-by-Well Results")
    
        # Button to export Total Rates
        st.subheader("Export Total Rates")
        generate_csv_download_button(total_results_df, "total_results.csv", "Download Total Rates")
    else:
        # Complete progress bar without CSV generation
        progress_bar.progress(100)
        progress_text.text("Progress: 100% (Complete)")
    
        st.text("CSV export skipped. Use the checkbox to enable CSV generation.")

    #------------------------------------------------------------------------------------------------------------------------------------
        print("Simulation Completed")

    #     st.success("Simulation completed successfully!")
    # else:
    #     st.write("Click 'Run Simulation' in the sidebar to start the Hyperion Simulation.")

    # Project saving is handled in the sidebar Simulation Control section above.

else:
    st.warning("Please create or load a project to proceed.")












