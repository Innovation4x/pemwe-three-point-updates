"""Generate Supplementary Figure S6.

This dedicated entry point renders the figure and its hash-bound bundle
without regenerating or overwriting Supplementary Figures S1--S5.
"""
from pathlib import Path

from make_si_figures import *  # noqa: F401,F403


BASE_SCRIPT = Path(__file__).resolve().with_name("make_si_figures.py")


def fig_s6() -> None:
    record_path = (ROOT / "data" / "external" / "aries_nrel_mc250" /
                   "characterization_200.csv")
    audit_path = ROOT / "results" / "characterization_burden_audit.json"
    fidelity_path = ROOT / "results" / "mc250_holdout_fidelity.json"
    raw = pd.read_csv(record_path)
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    fid = json.loads(fidelity_path.read_text(encoding="utf-8"))
    mc = audit["mc250_timing_audit"]

    # --- record reconstruction, verified against the frozen masters ----------
    stamp = pd.to_datetime(raw.iloc[:, 0])
    step_s = stamp.diff().dt.total_seconds().to_numpy()[1:]
    if np.unique(step_s).size != 1 or float(step_s[0]) != 1.0:
        raise AssertionError("the stack record is not uniformly sampled at 1 Hz")
    sample_s = float(step_s[0])
    sample_hz = 1.0 / sample_s
    elapsed_s = (stamp - stamp.iloc[0]).dt.total_seconds().to_numpy()
    timestamp_span_s = float(elapsed_s[-1] - elapsed_s[0])
    hours = elapsed_s / 3600.0
    cmd = raw["H2E_f_NLR_CurrentCmd (A)"].to_numpy()
    seg = pd.Series((cmd != np.roll(cmd, 1)).cumsum())
    seg.iloc[0] = seg.iloc[1] if len(seg) > 1 else seg.iloc[0]
    holds = (pd.DataFrame({"seg": seg, "h": hours, "A": cmd})
             .groupby("seg").agg(start_h=("h", "min"), end_h=("h", "max"),
                                 current_A=("A", "first"),
                                 n_samples=("h", "size")).reset_index(drop=True))
    holds["duration_min"] = holds["n_samples"] * sample_s / 60.0
    n_holds = int(len(holds))
    if not (n_holds == int(mc["n_load_steps"])
            == int(fid["record"]["n_command_holds"]) == 10):
        raise AssertionError("command-hold counts disagree across frozen masters")
    if not (len(raw) == int(mc["n_rows"]) == int(fid["record"]["n_raw_rows"])):
        raise AssertionError("raw sample counts disagree across frozen masters")
    if (sorted(float(v) for v in holds["current_A"])
            != sorted(float(v) for v in fid["record"]["command_grid_A"])):
        raise AssertionError("the reconstructed command grid is not the frozen grid")

    # Anchor commands are read from the frozen fixed-command contract; the
    # figure never hard-codes them.
    anchors = [float(v) for v in fid["canonical_K3"]["anchor_commands_A"]]
    if [float(v) for v in fid["analysis_contract"]["anchor_commands_A"]] != anchors:
        raise AssertionError("anchor commands disagree between contract and result")
    if fid["canonical_K3"]["predictor_coordinate"] != "command_current_A":
        raise AssertionError("the frozen anchors are not command-current coordinates")
    sel = [i for i, value in enumerate(holds["current_A"].astype(float))
           if value in set(anchors)]
    if len(sel) != len(anchors) or len(sel) != 3:
        raise AssertionError("the frozen anchor commands do not select three holds")

    # --- exact dwell accounting from sample counts --------------------------
    n_samples_total = int(holds["n_samples"].sum())
    n_anchor_samples = int(holds["n_samples"].iloc[sel].sum())
    n_other_samples = n_samples_total - n_anchor_samples
    record_h = n_samples_total * sample_s / 3600.0
    anchor_h = n_anchor_samples * sample_s / 3600.0
    remainder_h = record_h - anchor_h
    dwell_min = float(mc["dwell_per_step_min"])
    timing = fid["timing_arithmetic"]
    for value, reference in ((record_h, mc["total_duration_h"]),
                             (record_h, timing["ten_30_min_holds_h"]),
                             (anchor_h, mc["k3_duration_h"]),
                             (anchor_h, timing["three_30_min_holds_h"])):
        if abs(value - float(reference)) > 1e-9:
            raise AssertionError("sample-count dwell disagrees with the frozen audit")
    if set(np.round(holds["duration_min"].to_numpy(), 1)) != {dwell_min}:
        raise AssertionError("per-hold dwell is not 30.0 min at one decimal place")
    n_transitions = n_holds - 1
    cut = int(holds["n_samples"].iloc[0])
    if float(cmd[cut - 1]) == float(cmd[cut]):
        raise AssertionError("no command change at the first internal boundary")
    cmd_before, cmd_after = float(cmd[cut - 1]), float(cmd[cut])
    # The hold census and a direct scan of adjacent command values are two
    # independent routes to the same internal boundaries; they must agree.
    change_indices = np.flatnonzero(cmd[1:] != cmd[:-1]) + 1
    if len(change_indices) != n_transitions:
        raise AssertionError("command-boundary count disagrees with the hold census")
    if int(change_indices[0]) != cut:
        raise AssertionError("the first boundary index disagrees with the hold census")
    # N/fs sample support exceeds the first-to-last timestamp span by exactly
    # one sampling interval; the two timing bases are never interchanged.
    if abs((n_samples_total * sample_s - timestamp_span_s) - sample_s) > 1e-9:
        raise AssertionError(
            "sample support and timestamp span differ by other than one sample")

    # --- reserved vocabulary (suite-wide) -----------------------------------
    NA_FACE, NA_EDGE = "#DCE0E4", "#8A9098"   # extent not recorded; no value implied
    HOLD_FACE, HOLD_EDGE = "#FFFFFF", C["ink"]
    ANCHOR = C["blue"]

    def fmt_a(value) -> str:
        return f"{float(value):,.0f}"

    with mpl.rc_context({"hatch.linewidth": 0.5}):
        # Physical layout in millimetres: one content column per panel and a
        # single shared key band.  Panel separations are set here and asserted
        # below, so the reading rhythm survives any later height change.
        H = 109.0
        L, W = 0.0787, 0.8994
        A_Y, A_H = 68.0, 36.0
        B_Y, B_H = 20.0, 31.0
        K_Y, K_H = 2.0, 9.5
        GAP_AB = A_Y - (B_Y + B_H)
        GAP_BK = B_Y - (K_Y + K_H)
        if not (GAP_AB == 17.0 and GAP_BK == 8.5):
            raise AssertionError("the S6 panel separations are not the declared ones")
        if A_Y + A_H > H or min(GAP_AB, GAP_BK) <= 0.0:
            raise AssertionError("the S6 panel stack does not fit the canvas")
        fig = fc.make_figure(H)
        ax_a = fig.add_axes([L, A_Y / H, W, A_H / H])
        ax_b = fig.add_axes([L, B_Y / H, W, B_H / H])
        ax_k = fig.add_axes([L, K_Y / H, W, K_H / H])
        rend = fig.canvas.get_renderer()
        # Every fill vocabulary drawn in a panel is registered here and matched
        # against the key roster below, so a mark can never lose its decode and
        # the key can never keep an entry that decodes nothing.
        drawn_vocab, key_vocab = set(), set()
        # Panel-b bars are quantitative sample-count ledgers. Every sample is
        # retained, including samples adjacent to command boundaries, so each
        # row is continuous and contains no schematic internal gap.
        counted_spans = {"ledger": [], "packed": []}
        undefined_spans = {"ledger": [], "packed": []}
        chip_styles = {
            # face, edge, text colour, weight, dashed
            "observed": ("#E7EEF4", "#9FB6C9", C["ink"], "normal", False),
            "calculated": ("#FFFFFF", ANCHOR, ANCHOR, "normal", True),
            "posthoc": ("#F3EEF7", C["purple"], C["purple"], "bold", False),
            "unrecorded": ("#EBEEF1", C["grey"], C["grey"], "normal", True),
        }

        def label_w(ax, text, fs):
            """Measured text width as a fraction of the axes width."""
            probe = ax.text(0.0, 0.0, text, fontsize=fs)
            width = probe.get_window_extent(rend).width
            probe.remove()
            return width / ax.get_window_extent(rend).width

        def chip_w(ax, text, fs=5.0):
            """Measured chip width, including the rounded-box padding."""
            pad = 2.0 * 0.30 * fs / 72.0 * fig.dpi
            return label_w(ax, text, fs) + pad / ax.get_window_extent(rend).width

        def chip(ax, x, y, text, style, *, ha="center", fs=5.0, axes_frac=True):
            """Status chip: shape + colour + explicit text, never colour alone."""
            face, edge, colour, weight, dashed = chip_styles[style]
            ax.text(x, y, text, ha=ha, va="center", fontsize=fs, color=colour,
                    fontweight=weight, zorder=4,
                    transform=ax.transAxes if axes_frac else ax.transData,
                    bbox=dict(boxstyle="round,pad=0.30,rounding_size=0.55",
                              facecolor=face, edgecolor=edge, linewidth=0.55,
                              linestyle=(0, (2.2, 1.6)) if dashed else "solid"))

        def hatched(ax, x0, x1, y0, y1, *, label=None, fs=5.0, row=None):
            """Hatched grey band: extent not recorded, no value implied."""
            drawn_vocab.add("not_recorded_hatch")
            if row is not None:
                undefined_spans.setdefault(row, []).append((x0, x1))
            for face, edge, lw, hatch in ((NA_FACE, "none", 0.0, None),
                                          ("none", NA_EDGE, 0.0, "////"),
                                          ("none", NA_EDGE, 0.5, None)):
                ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0,
                                       facecolor=face, edgecolor=edge,
                                       linewidth=lw, hatch=hatch, zorder=0.6))
            if label:
                # Translucent plaque keeps the wording crisp over the hatch.
                ax.text((x0 + x1) / 2, (y0 + y1) / 2, label, rotation=90,
                        ha="center", va="center", fontsize=fs, color=NA_EDGE,
                        zorder=3, bbox=dict(facecolor="#FFFFFF", alpha=0.78,
                                            edgecolor="none", pad=0.9))

        def hold_cell(ax, x0, x1, y0, y1, *, is_anchor, label=None, fs=5.0,
                      row=None):
            """Recorded command hold: anchor fill or plain fill, never hatched."""
            drawn_vocab.add("anchor_hold" if is_anchor else "other_hold")
            if row is not None:
                counted_spans.setdefault(row, []).append((x0, x1))
            ax.add_patch(Rectangle(
                (x0, y0), x1 - x0, y1 - y0,
                facecolor=ANCHOR if is_anchor else HOLD_FACE,
                edgecolor=ANCHOR if is_anchor else HOLD_EDGE,
                linewidth=0.5, zorder=2))
            if label is not None:
                ax.text((x0 + x1) / 2, (y0 + y1) / 2, label, ha="center",
                        va="center", fontsize=fs, zorder=3,
                        color="#FFFFFF" if is_anchor else C["ink"])

        # --- a: the recorded command sequence, drawn once -------------------
        ax = ax_a
        fc.panel_label(ax, "a", x=-0.052, y=1.040)
        pad_a = 0.34
        y_lo, y_hi = 60.0, 3320.0
        ax.set_xlim(-pad_a, record_h + pad_a)
        ax.set_ylim(y_lo, y_hi)
        hatched(ax, -pad_a, 0.0, y_lo, y_hi, label="not recorded")
        hatched(ax, record_h, record_h + pad_a, y_lo, y_hi, label="not recorded")
        for edge in (0.0, record_h):
            ax.plot([edge, edge], [y_lo, y_hi], color=NA_EDGE, lw=0.5,
                    ls=(0, (2.2, 1.6)), zorder=0.9)
        TRACE_LW = 0.8          # the trace stays the heaviest line in panel a
        ax.step(hours, cmd, where="post", color=C["grey"], lw=TRACE_LW,
                zorder=2)
        top_command = max(float(v) for v in holds["current_A"])
        for i in sel:
            r = holds.iloc[i]
            value = float(r["current_A"])
            mid = (float(r["start_h"]) + float(r["end_h"])) / 2.0
            drawn_vocab.add("anchor_hold")
            ax.plot([r["start_h"], r["end_h"]], [value] * 2, color=ANCHOR,
                    lw=2.2, solid_capstyle="butt", zorder=3)
            ax.plot([mid], [value], marker="s", ms=2.6, color=ANCHOR, ls="none",
                    zorder=4)
            below = value == top_command
            ax.text(mid, value - 150.0 if below else value + 150.0,
                    f"{fmt_a(value)} A", ha="center",
                    va="top" if below else "bottom", fontsize=5.0,
                    fontweight="bold", color=ANCHOR, zorder=4)
        ticks = sorted(float(v) for v in holds["current_A"])
        ax.set_yticks(ticks)
        ax.set_yticklabels([fmt_a(v) for v in ticks], fontsize=5.4)
        for label, value in zip(ax.get_yticklabels(), ticks):
            label.set_color(ANCHOR if value in set(anchors) else C["grey"])
            label.set_fontweight("bold" if value in set(anchors) else "normal")
        hour_ticks = np.arange(0.0, record_h + 0.01, 1.0)
        ax.set_xticks(hour_ticks)
        ax.set_xticklabels([f"{v:g}" for v in hour_ticks], fontsize=5.8)
        # The two halves of the observed/commanded boundary sit on the axis
        # each one governs: values are a logged setpoint, durations are read
        # from the record timestamps.
        ax.set_xlabel("elapsed time from the record timestamps (h)",
                      fontsize=5.8)
        ax.set_ylabel("logged current command (A)", fontsize=5.8)
        fc.clean_axis(ax)

        # --- annotation-connector contract for panel a ----------------------
        # Annotation connectors must never read as signal.  They are drawn
        # thinner than the trace, dotted, orthogonal only, and every one is
        # registered so that its origin sits on the feature it leaves and its
        # terminus stops inside a stand-off band from the frame it lands on.
        CONN_LW = 0.32
        CONN_LS = (0, (0.9, 1.5))
        CONN_STANDOFF_MM = (0.10, 0.70)
        CONN_ORIGIN_TOL_MM = 0.10
        connectors = []
        a_w_mm, a_h_mm = W * fc.FULL_WIDTH_MM, A_H

        def a_frac(x_h, y_A):
            """Panel-a data coordinates as an axes fraction."""
            return ((x_h + pad_a) / (record_h + 2.0 * pad_a),
                    (y_A - y_lo) / (y_hi - y_lo))

        def frac_gap_mm(p, q):
            return (((p[0] - q[0]) * a_w_mm) ** 2
                    + ((p[1] - q[1]) * a_h_mm) ** 2) ** 0.5

        def connect(ax, path, *, name, origin, terminus, head=True):
            """Orthogonal, dotted, subordinate connector; never a data line."""
            if CONN_LW >= TRACE_LW:
                raise AssertionError("an S6 connector is not thinner than the trace")
            for (x0, y0), (x1, y1) in zip(path, path[1:]):
                if abs(x0 - x1) > 1e-9 and abs(y0 - y1) > 1e-9:
                    raise AssertionError(f"S6 connector {name!r} has a diagonal leg")
            ax.plot([p[0] for p in path], [p[1] for p in path],
                    transform=ax.transAxes, color=C["grey"], lw=CONN_LW,
                    ls=CONN_LS, zorder=1.6, solid_joinstyle="miter",
                    solid_capstyle="butt")
            if head:
                ax.annotate("", xy=path[-1], xytext=path[-2],
                            xycoords="axes fraction", textcoords="axes fraction",
                            arrowprops=dict(arrowstyle="-|>", lw=CONN_LW,
                                            shrinkA=0, shrinkB=0,
                                            mutation_scale=3.0, color=C["grey"]),
                            zorder=1.7)
            connectors.append({
                "name": name,
                "origin_gap_mm": frac_gap_mm(path[0], origin),
                "standoff_mm": frac_gap_mm(path[-1], terminus),
                "legs": len(path) - 1,
                "linewidth_pt": CONN_LW,
            })

        # 1-Hz detail: the command changes inside one sample interval, so the
        # record cannot contain a transition or stabilization duration.
        DET_L, DET_B, DET_W, DET_H = 0.52, 0.655, 0.365, 0.275
        det = ax.inset_axes([DET_L, DET_B, DET_W, DET_H])
        window = np.arange(cut - 3, cut + 4)
        det.step(window * sample_s, cmd[cut - 3:cut + 4], where="post",
                 color=C["grey"], lw=0.8)
        det.plot(window * sample_s, cmd[cut - 3:cut + 4], ls="none", marker="o",
                 ms=1.7, color=C["ink"])
        det.set_xlim(float(window[0]) - 0.5, float(window[-1]) + 0.5)
        det.set_ylim(cmd_after - 260.0, cmd_before + 160.0)
        det.set_xticks([float(window[0]), float(cut), float(window[-1])])
        det.set_xticklabels([f"{int(v):d}" for v in
                             (window[0], cut, window[-1])], fontsize=5.0)
        det.set_yticks([cmd_after, cmd_before])
        det.set_yticklabels([fmt_a(cmd_after), fmt_a(cmd_before)], fontsize=5.0)
        det.tick_params(length=1.5, width=0.5, pad=1.0)
        det.set_xlabel("s from record start", fontsize=5.0, labelpad=1.2)
        det.grid(False)
        for side in ("top", "right", "bottom", "left"):
            det.spines[side].set_visible(True)
            det.spines[side].set_linewidth(0.5)
            det.spines[side].set_color(C["light_grey"])
        # The span the record actually resolves, measured where it happens:
        # one sampling interval between the two adjacent command values.
        gauge = mpl.transforms.blended_transform_factory(det.transData,
                                                         det.transAxes)
        det.plot([cut - 1, cut], [0.07, 0.07], transform=gauge, color=NA_EDGE,
                 lw=0.5, solid_capstyle="butt", zorder=4)
        for edge_x in (cut - 1, cut):
            det.plot([edge_x, edge_x], [0.045, 0.095], transform=gauge,
                     color=NA_EDGE, lw=0.5, zorder=4)
        det.text(cut - 0.5, 0.10, f"{sample_s:g} s", transform=gauge,
                 ha="center", va="bottom", fontsize=5.0, color=NA_EDGE,
                 zorder=4)
        # Zoom connector.  The magnified feature is the first internal command
        # boundary, which spans one sample and is therefore a POINT at panel-a
        # scale: it is marked with an open circle on the trace, never with a
        # highlight band, because any visible band would claim a magnified
        # span far wider than the six seconds the inset actually covers.
        boundary_h = float(elapsed_s[cut]) / 3600.0
        if not (float(cmd[cut - 1]) == cmd_before
                and float(cmd[cut]) == cmd_after):
            raise AssertionError("the zoom origin is not the first command boundary")
        if abs(boundary_h * 3600.0 - float(cut)) > 1e-9:
            raise AssertionError("the zoom origin is not the boundary timestamp")
        origin = a_frac(boundary_h, cmd_before)
        ax.plot([origin[0]], [origin[1]], transform=ax.transAxes, marker="o",
                ms=2.6, mfc="#FFFFFF", mec=C["grey"], mew=0.5, ls="none",
                zorder=4.5)
        run_y = 0.972                     # annotation band, clear of every tread
        land_x = DET_L + 0.04
        land_y = DET_B + DET_H            # the inset's top frame
        stand = 0.010
        if run_y <= a_frac(0.0, max(float(v) for v in holds["current_A"]))[1]:
            raise AssertionError("the zoom connector runs at a data height")
        connect(ax, [origin,
                     (origin[0], run_y),
                     (land_x, run_y),
                     (land_x, land_y + stand)],
                name="a_zoom_to_inset", origin=origin,
                terminus=(land_x, land_y))

        # Channel tag: in the empty area under the descending staircase, near
        # the horizontal centre, attached to its own tread by a thin leader.
        mid_h = record_h / 2.0
        tag_i = min((i for i in range(n_holds) if i not in sel),
                    key=lambda i: (abs((float(holds["start_h"].iloc[i])
                                        + float(holds["end_h"].iloc[i])) / 2.0
                                       - mid_h), i))
        if tag_i in sel:
            raise AssertionError("the channel tag would sit on an anchor hold")
        tag_value = float(holds["current_A"].iloc[tag_i])
        tag_x = (float(holds["start_h"].iloc[tag_i])
                 + float(holds["end_h"].iloc[tag_i])) / 2.0
        tag_text = f"plotted channel: logged setpoint, {sample_hz:g} Hz"
        tag_w_h = label_w(ax, tag_text, 5.2) * (record_h + 2.0 * pad_a)
        span0, span1 = tag_x - tag_w_h / 2.0, tag_x + tag_w_h / 2.0
        spanned = [float(holds["current_A"].iloc[k]) for k in range(n_holds)
                   if float(holds["end_h"].iloc[k]) > span0
                   and float(holds["start_h"].iloc[k]) < span1]
        if not spanned:
            raise AssertionError("the channel tag spans no recorded hold")
        tag_top = min(spanned) - 0.037 * (y_hi - y_lo)
        leader_bottom = tag_top + 0.012 * (y_hi - y_lo)
        if leader_bottom >= tag_value:
            raise AssertionError("the channel-tag leader has no run to its tread")
        connect(ax, [a_frac(tag_x, tag_value), a_frac(tag_x, leader_bottom)],
                name="a_tag_to_trace", origin=a_frac(tag_x, tag_value),
                terminus=a_frac(tag_x, tag_top), head=False)
        tag_art = ax.text(tag_x, tag_top, tag_text, ha="center", va="top",
                          fontsize=5.2, color=C["grey"], zorder=5)

        # The tag must stay inside the panel and clear of the trace, the
        # inset and the outside-record pads.
        fig.canvas.draw()
        tb = tag_art.get_window_extent(rend)
        if not (ax.get_window_extent(rend).contains(tb.x0, tb.y0)
                and ax.get_window_extent(rend).contains(tb.x1, tb.y1)):
            raise AssertionError("the channel tag leaves panel a")
        if tb.overlaps(det.get_window_extent(rend)):
            raise AssertionError("the channel tag collides with the 1-Hz inset")
        inv = ax.transData.inverted()
        tag_x0 = float(inv.transform((tb.x0, tb.y0))[0])
        tag_x1 = float(inv.transform((tb.x1, tb.y1))[0])
        tag_y1 = float(inv.transform((tb.x1, tb.y1))[1])
        if tag_x0 < 0.0 or tag_x1 > record_h:
            raise AssertionError("the channel tag overlaps an outside-record pad")
        for value in spanned:
            if value <= tag_y1:
                raise AssertionError("the channel tag collides with the step trace")

        # ---- connector contract ---------------------------------------------
        if len(connectors) != 2:
            raise AssertionError("panel a did not register both annotation connectors")
        for item in connectors:
            if item["origin_gap_mm"] > CONN_ORIGIN_TOL_MM:
                raise AssertionError(
                    f"connector {item['name']!r} starts "
                    f"{item['origin_gap_mm']:.3f} mm off its anchor")
            if not (CONN_STANDOFF_MM[0] <= item["standoff_mm"]
                    <= CONN_STANDOFF_MM[1]):
                raise AssertionError(
                    f"connector {item['name']!r} terminates "
                    f"{item['standoff_mm']:.3f} mm from its target, outside the "
                    f"{CONN_STANDOFF_MM[0]}-{CONN_STANDOFF_MM[1]} mm band")

        # --- b: dwell-time ledger -------------------------------------------
        ax = ax_b
        fc.panel_label(ax, "b", x=-0.052, y=1.055)
        pad_b = 0.30
        ax.set_xlim(-pad_b, record_h + pad_b)
        ax.set_ylim(0.0, 1.0)
        x_text = -pad_b
        # Panel-b vertical plan, specified in millimetres and converted to axes
        # fractions.  Every separation is named, so the header sits above its
        # bar and the footer keeps air on both sides at any panel height.
        B_ROW_H = 2.82          # status-chip height at 5 pt
        B_BAR_H = 4.60          # ledger and packed bar height
        B_BOX_INSET = 1.20      # dashed calculated-group box, beyond the bar
        B_GAP_FOOT_AXIS = 2.60  # footer row down to the duration axis
        B_GAP_PACK_FOOT = 2.60  # packed-bar group up from the footer row
        B_GAP_BAR_PACK = 6.20   # ledger bar down to the packed-bar group
        B_GAP_HEAD_BAR = 2.00   # header row up from the ledger bar
        B_PLAN = (B_GAP_FOOT_AXIS + B_ROW_H + B_GAP_PACK_FOOT
                  + 2 * B_BOX_INSET + B_BAR_H + B_GAP_BAR_PACK + B_BAR_H
                  + B_GAP_HEAD_BAR + B_ROW_H)
        if B_PLAN > B_H:
            raise AssertionError(
                f"the panel-b vertical plan needs {B_PLAN:.2f} mm of {B_H} mm")

        def bmm(value):
            """Millimetres within panel b as an axes fraction."""
            return value / B_H

        FOOT_CHIP_Y = bmm(B_GAP_FOOT_AXIS + B_ROW_H / 2.0)
        FOOT_BASE_Y = bmm(B_GAP_FOOT_AXIS + B_ROW_H / 2.0 - 0.76)
        B_BOT = bmm(B_GAP_FOOT_AXIS + B_ROW_H + B_GAP_PACK_FOOT + B_BOX_INSET)
        B_TOP = B_BOT + bmm(B_BAR_H)
        A_BOT = B_TOP + bmm(B_BOX_INSET + B_GAP_BAR_PACK)
        A_TOP = A_BOT + bmm(B_BAR_H)
        HEAD_CHIP_Y = A_TOP + bmm(B_GAP_HEAD_BAR + B_ROW_H / 2.0)
        HEAD_BASE_Y = A_TOP + bmm(B_GAP_HEAD_BAR + B_ROW_H / 2.0 - 0.76)
        if A_TOP + bmm(B_GAP_HEAD_BAR + B_ROW_H) > 1.0:
            raise AssertionError("the panel-b header row overruns the panel top")
        ledger_edges_h = np.r_[
            0.0,
            np.cumsum(holds["n_samples"].to_numpy(dtype=float))
            * sample_s / 3600.0,
        ]
        if abs(float(ledger_edges_h[-1]) - record_h) > 1e-12:
            raise AssertionError("the sample-count ledger does not end at N/fs")
        for i, r in holds.iterrows():
            x0 = float(ledger_edges_h[i])
            x1 = float(ledger_edges_h[i + 1])
            hold_cell(ax, x0, x1, A_BOT, A_TOP, is_anchor=i in sel,
                      label=fmt_a(r["current_A"]), row="ledger")
        for edge in (0.0, record_h):
            ax.plot([edge, edge], [A_BOT, A_TOP], color=NA_EDGE, lw=0.5,
                    ls=(0, (2.2, 1.6)), zorder=2.5)
        def run(ax, x, y, items, *, gap=0.020):
            """Left-to-right text run on one baseline, spaced by measured width."""
            for text_value, fs, weight, colour in items:
                ax.text(x, y, text_value, transform=ax.transAxes, ha="left",
                        va="baseline", fontsize=fs, fontweight=weight,
                        color=colour, zorder=3)
                x += label_w(ax, text_value, fs) + gap
            return x - gap

        # Header: the quantity, its value, its status flag and the arithmetic
        # that produces it, on the baseline immediately above its bar.
        head_end = run(ax, 0.0, HEAD_BASE_Y, (
            ("sample-count-equivalent dwell", 5.8, "bold", C["ink"]),
            (f"{record_h:.1f} h", 6.0, "bold", C["ink"])))
        head_end += 0.020
        chip(ax, head_end, HEAD_CHIP_Y, "N/fs calculation", "observed",
             ha="left")
        head_end += chip_w(ax, "N/fs calculation") + 0.020
        sample_census = f"{n_samples_total:,} samples at {sample_hz:g} Hz"
        ax.text(head_end, HEAD_BASE_Y, sample_census,
                transform=ax.transAxes, ha="left", va="baseline", fontsize=5.2,
                color=C["grey"], zorder=3)
        head_end += label_w(ax, sample_census, 5.2)
        # The bar-label unit sits over the bar whose labels it decodes.
        unit_note = "labels: command (A)"
        unit_x = 1.0 - label_w(ax, unit_note, 5.2)
        if unit_x < head_end + 0.02:
            raise AssertionError("the S6 panel-b header row overruns its column")
        ax.text(1.0, HEAD_BASE_Y, unit_note, transform=ax.transAxes, ha="right",
                va="baseline", fontsize=5.2, color=C["grey"], zorder=3)
        packed, cursor = [], 0.0
        for i in sel:
            span = float(holds["n_samples"].iloc[i]) * sample_s / 3600.0
            packed.append((i, cursor, cursor + span,
                           float(holds["current_A"].iloc[i])))
            cursor += span
        if abs(cursor - anchor_h) > 1e-9:
            raise AssertionError("the packed anchor holds do not sum to the ledger")
        ax.add_patch(Rectangle((-0.02, B_BOT - bmm(B_BOX_INSET)), anchor_h + 0.04,
                               (B_TOP - B_BOT) + 2 * bmm(B_BOX_INSET), facecolor="none",
                               edgecolor=ANCHOR, linewidth=0.55,
                               linestyle=(0, (2.2, 1.6)), zorder=1.5))
        for _i, x0, x1, value in packed:
            hold_cell(ax, x0, x1, B_BOT, B_TOP, is_anchor=True,
                      label=fmt_a(value), row="packed")
        rails = tuple(A_BOT - bmm(v) for v in (1.7, 3.2, 4.6))
        for k, (i, x0, x1, _value) in enumerate(packed):
            src_x = (float(ledger_edges_h[i])
                     + float(ledger_edges_h[i + 1])) / 2.0
            dst_x = (x0 + x1) / 2.0
            if abs(src_x - dst_x) > 1e-9:
                ax.plot([src_x, src_x, dst_x, dst_x],
                        [A_BOT - 0.008, rails[k], rails[k], B_TOP + 0.035],
                        color=C["grey"], lw=0.5, solid_capstyle="butt", zorder=2)
                start_y = B_TOP + 0.036
            else:
                start_y = A_BOT - 0.008
            ax.annotate("", xy=(dst_x, B_TOP + 0.008), xytext=(dst_x, start_y),
                        arrowprops=dict(arrowstyle="-|>", lw=0.5,
                                        mutation_scale=3.4, color=C["grey"],
                                        shrinkA=0, shrinkB=0), zorder=2)
        # The remainder caveat rides on the span it qualifies.
        ax.plot([anchor_h, record_h], [(B_BOT + B_TOP) / 2] * 2,
                color=C["light_grey"], lw=0.6, ls=(0, (2.2, 1.6)), zorder=1)
        remainder_note = (f"{remainder_h:.1f} h remainder  ·  not an "
                          "elapsed-time saving")
        ax.text((anchor_h + record_h) / 2, (B_BOT + B_TOP) / 2 + 0.035,
                remainder_note, ha="center", va="bottom", fontsize=5.0,
                color=C["grey"], zorder=3)
        # Footer: the calculated quantity, its post-hoc status flag and the
        # sample census, on the baseline under the packed bar they describe.
        posthoc_chip = "post-hoc  ·  not a tested sequence"
        foot_x = run(ax, 0.0, FOOT_BASE_Y, (
            ("three-anchor dwell", 6.0, "bold", C["ink"]),
            (f"{anchor_h:.1f} h", 6.0, "bold", ANCHOR)))
        foot_x += 0.020
        chip(ax, foot_x, FOOT_CHIP_Y, "calculated", "calculated", ha="left")
        foot_x += chip_w(ax, "calculated") + 0.020
        chip(ax, foot_x, FOOT_CHIP_Y, posthoc_chip, "posthoc", ha="left")
        foot_x += chip_w(ax, posthoc_chip) + 0.020
        census = f"{n_anchor_samples:,} of {n_samples_total:,} samples"
        ax.text(foot_x, FOOT_BASE_Y, census, transform=ax.transAxes, ha="left",
                va="baseline", fontsize=5.2, color=C["grey"], zorder=3)
        if foot_x + label_w(ax, census, 5.2) > 1.0:
            raise AssertionError("the S6 panel-b footer row overruns its column")
        ax.set_xticks(hour_ticks)
        ax.set_xticklabels([f"{v:g}" for v in hour_ticks], fontsize=5.8)
        ax.set_yticks([])
        ax.set_xlabel("sample-count-equivalent duration, N/fs (h)",
                      fontsize=5.8)
        ax.grid(False)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="x", direction="out")

        # --- shared key and claim ceiling ------------------------------------
        # The key carries the whole decode: every fill vocabulary drawn in a
        # and b, and the roster of components the hatching stands for.
        ax = ax_k
        blank(ax)

        def swatch(x, y, label, *, token, face, edge, hatch=None, fs=5.2):
            # Matplotlib draws hatching in the edge colour, so a hatched swatch
            # needs the same fill / hatch / outline layering as hatched().
            key_vocab.add(token)
            layers = (((face, "none", 0.0, None), ("none", edge, 0.0, hatch),
                       ("none", edge, 0.5, None)) if hatch
                      else ((face, edge, 0.5, None),))
            for fill, line, lw, pattern in layers:
                ax.add_patch(Rectangle((x, y - 0.13), 0.0165, 0.26,
                                       facecolor=fill, edgecolor=line,
                                       linewidth=lw, hatch=pattern, zorder=2))
            ax.text(x + 0.0225, y, label, ha="left", va="center", fontsize=fs,
                    color=C["ink"], zorder=3)
            return x + 0.0225 + label_w(ax, label, fs) + 0.030

        cursor = swatch(0.0, 0.855, "hold summed into the three-anchor dwell",
                        token="anchor_hold", face=ANCHOR, edge=ANCHOR)
        cursor = swatch(cursor, 0.855, "other recorded command hold",
                        token="other_hold", face=HOLD_FACE, edge=HOLD_EDGE)
        cursor = swatch(cursor, 0.855,
                        "outside recorded span: no value implied, width is a "
                        "marker", token="not_recorded_hatch", face=NA_FACE,
                        edge=NA_EDGE, hatch="////")
        if cursor - 0.030 > 1.0:
            raise AssertionError("the shared key overruns its column")
        roster = (
            "Additional setup or transition/stabilization overhead was not "
            "separately identified or quantified; no extra duration was added."
        )
        ax.text(0.0, 0.545, roster, ha="left", va="center", fontsize=5.2,
                color=C["ink"], zorder=3)
        if label_w(ax, roster, 5.2) > 1.0:
            raise AssertionError("the S6 overhead-scope line overruns its column")
        ceiling = (f"Neither the {anchor_h:.1f}-h quantity nor the "
                   f"{remainder_h:.1f}-h arithmetic difference is a validated "
                   "elapsed-time saving; neither is multiplied across cells, "
                   "stacks or fleets.")
        if (f"{anchor_h:.1f}" not in ceiling
                or f"{remainder_h:.1f}" not in ceiling):
            raise AssertionError("the claim-ceiling line does not name both quantities")
        ax.text(0.0, 0.175, ceiling, fontsize=5.2, color=C["vermillion"],
                ha="left", va="center")
        # Both ways: no drawn fill without a key entry, no key entry without a
        # drawn fill.
        if drawn_vocab != key_vocab:
            raise AssertionError(
                "key and drawn marks disagree; only in panels "
                f"{sorted(drawn_vocab - key_vocab)}, only in key "
                f"{sorted(key_vocab - drawn_vocab)}")
        if drawn_vocab != {"anchor_hold", "other_hold", "not_recorded_hatch"}:
            raise AssertionError(f"unexpected mark vocabulary: {sorted(drawn_vocab)}")
        # Panel b is a quantitative sample-count ledger; the 0--5 h row and
        # the packed 0--1.5 h row contain no schematic internal gap.
        if set(counted_spans) != {"ledger", "packed"}:
            raise AssertionError("the panel-b span census lost a row")
        if any(undefined_spans[row] for row in ("ledger", "packed")):
            raise AssertionError("panel b contains a schematic internal gap")
        if (abs(counted_spans["ledger"][0][0]) > 1e-12
                or abs(counted_spans["ledger"][-1][1] - record_h) > 1e-12):
            raise AssertionError("the full-record ledger does not cover 0--N/fs")
        for row in ("ledger", "packed"):
            for left, right in zip(counted_spans[row], counted_spans[row][1:]):
                if abs(left[1] - right[0]) > 1e-12:
                    raise AssertionError(f"the {row} row is not continuous")
        mark_census = {"ledger_holds": len(counted_spans["ledger"]),
                       "ledger_undefined": len(undefined_spans["ledger"]),
                       "packed_holds": len(counted_spans["packed"]),
                       "packed_undefined": len(undefined_spans["packed"])}
        if mark_census != {"ledger_holds": n_holds,
                           "ledger_undefined": 0,
                           "packed_holds": len(sel),
                           "packed_undefined": 0}:
            raise AssertionError(f"panel-b mark census disagrees: {mark_census}")

        pack_order = {i: str(k + 1) for k, (i, _a, _b, _c) in enumerate(packed)}
        pack_bounds = {i: (x0, x1) for i, x0, x1, _value in packed}
        hold_rows = holds.assign(
            hold_index=[i + 1 for i in range(n_holds)],
            full_record_ledger_start_h=ledger_edges_h[:-1],
            full_record_ledger_end_h=ledger_edges_h[1:],
            dwell_role=[
                "full_record_dwell_and_three_anchor_dwell" if i in sel
                else "full_record_dwell_only" for i in range(n_holds)
            ],
            three_anchor_pack_order=[
                pack_order.get(i, "not_in_three_anchor_dwell")
                for i in range(n_holds)],
            three_anchor_ledger_start_h=[
                pack_bounds[i][0] if i in pack_bounds else np.nan
                for i in range(n_holds)
            ],
            three_anchor_ledger_end_h=[
                pack_bounds[i][1] if i in pack_bounds else np.nan
                for i in range(n_holds)
            ],
            included_in_sample_count_equivalent_full_record_dwell=[
                "yes"
            ] * n_holds,
            counted_in_three_anchor_dwell=[
                "yes" if i in sel else "no" for i in range(n_holds)])
        quantity_rows = pd.DataFrame([
            {"quantity": "sample_count_equivalent_full_record_dwell",
             "value_h": record_h,
             "n_command_holds": n_holds, "n_samples": n_samples_total,
             "basis": (f"N/fs from {n_samples_total:,} recorded samples at "
                       f"{sample_hz:g} Hz"),
             "status":
                 "calculated_from_recorded_sample_count_and_sampling_rate"},
            {"quantity": "three_anchor_dwell", "value_h": anchor_h,
             "n_command_holds": len(sel), "n_samples": n_anchor_samples,
             "basis": (f"arithmetic sum of {len(sel)} of the same recorded "
                       "holds at the fixed command-current anchors"),
             "status": "calculated_post_hoc_same_record_arithmetic"},
            {"quantity": "full_record_dwell_not_in_three_anchor_dwell",
             "value_h": remainder_h, "n_command_holds": n_holds - len(sel),
             "n_samples": n_other_samples,
             "basis": "arithmetic difference within the same record",
             "status": "not_a_validated_elapsed_time_saving"}])
        overhead_rows = pd.DataFrame([
            {
                "component": name,
                "duration_status": "not_separately_identified_or_quantified",
                "additional_duration_added": "no",
                "boundary_response_samples_retained": "yes",
                "figure_mark": "text_only_scope_statement",
            }
            for name in ("setup", "transition_or_stabilization")
        ])
        sampling_rows = pd.DataFrame([
            {"metric": key, "value": value, "unit": unit} for key, value, unit in (
                ("sampling_interval", f"{sample_s:g}", "s"),
                ("sampling_rate", f"{sample_hz:g}", "Hz"),
                ("raw_samples", str(n_samples_total), "count"),
                ("sample_count_equivalent_duration",
                 f"{n_samples_total * sample_s:g}", "s"),
                ("first_to_last_timestamp_span", f"{timestamp_span_s:g}", "s"),
                ("command_holds", str(n_holds), "count"),
                ("internal_command_transitions", str(n_transitions), "count"),
                ("first_internal_transition_sample_index", str(cut), "index"),
                ("command_before_first_transition", f"{cmd_before:g}", "A"),
                ("command_after_first_transition", f"{cmd_after:g}", "A"),
                ("adjacent_command_sample_interval", f"{sample_s:g}", "s"),
                ("boundary_response_samples_retained", "yes", "status"),
                ("physical_transition_duration", "not_quantified", "status"))])

        # Figure-wide honesty gates on the rendered text itself.
        rendered = [t.get_text() for t in fig.findobj(mpl.text.Text)
                    if t.get_text().strip()]
        if any("%" in item for item in rendered):
            raise AssertionError(
                "S6 must never render a percentage: the remainder is not a saving")
        if any("$" in item for item in rendered):
            raise AssertionError(
                "mathtext would typeset glyphs below the font floor; use literal text")
        if not any("post-hoc" in item for item in rendered):
            raise AssertionError("the post-hoc status flag is missing from the figure")
        if not any("not a tested sequence" in item for item in rendered):
            raise AssertionError("the untested-sequence caveat is missing from the figure")
        if not any("setpoint" in item for item in rendered):
            raise AssertionError("the commanded-channel statement is missing from panel a")
        if not any("sample-count-equivalent dwell" in item for item in rendered):
            raise AssertionError("the N/fs quantity is not named in panel b")
        if not any("N/fs calculation" in item for item in rendered):
            raise AssertionError("the N/fs calculation status is missing")
        if not any("not separately identified or quantified" in item
                   for item in rendered):
            raise AssertionError("the additional-overhead scope line is missing")
        prohibited = (
            "none is counted in either quantity", "failed runs",
            "components excluded from both quantities", "recorded dwell",
        )
        if any(term in text for term in prohibited for text in rendered):
            raise AssertionError("S6 contains superseded timing semantics")
        min_font = round(fc.observed_min_font(fig), 3)
        if min_font < fc.MIN_FONT_PT:
            raise AssertionError(
                f"S6 renders {min_font} pt text, below the {fc.MIN_FONT_PT} pt floor")

        src = SDIR / "Supplementary_Figure_S6_source_data.csv"
        fc.write_source_data(
            [("a,b: recorded command holds", record_path, hold_rows),
             ("a: sampling and first command transition", record_path,
              sampling_rows),
             ("b: dwell-time quantities", fidelity_path, quantity_rows),
             ("scope: unquantified additional overhead", audit_path,
              overhead_rows)],
            src)
        fc.save_bundle(
            fig, stem="Supplementary_Figure_S6", output_dir=FDIR,
            source_inputs=[
                BASE_SCRIPT, record_path, audit_path, fidelity_path
            ],
            source_data_path=src, script_path=Path(__file__),
            assertions={
                "minimum_font_pt_observed": min_font,
                "sampling_interval_s": sample_s,
                "raw_samples": n_samples_total,
                "sample_count_equivalent_duration_s":
                    n_samples_total * sample_s,
                "first_to_last_timestamp_span_s": timestamp_span_s,
                "sample_support_minus_timestamp_span_s":
                    n_samples_total * sample_s - timestamp_span_s,
                "command_holds": n_holds,
                "hold_sample_counts": [
                    int(v) for v in holds["n_samples"].to_numpy()],
                "internal_command_transitions": n_transitions,
                "dwell_per_hold_min": dwell_min,
                "sample_count_equivalent_full_record_dwell_h": record_h,
                "three_anchor_dwell_h": anchor_h,
                "full_record_dwell_not_in_three_anchor_dwell_h": remainder_h,
                "three_anchor_samples_of_total":
                    f"{n_anchor_samples:,} of {n_samples_total:,}",
                "anchor_commands_A": anchors,
                "anchor_commands_read_from":
                    "canonical_K3.anchor_commands_A "
                    "(fixed command-current contract)",
                "anchor_selection_status": "post-hoc",
                "panel_titles": "removed; panel descriptions live in the caption",
                "panels": ["a", "b"],
                "panel_heights_mm": {"a": A_H, "b": B_H, "key": K_H},
                "panel_separations_mm": {"a_to_b": GAP_AB, "b_to_key": GAP_BK},
                "panel_b_internal_gaps_mm": {
                    "header_row_to_ledger_bar": B_GAP_HEAD_BAR,
                    "ledger_bar_to_packed_group": B_GAP_BAR_PACK,
                    "packed_group_to_footer_row": B_GAP_PACK_FOOT,
                    "footer_row_to_duration_axis": B_GAP_FOOT_AXIS},
                "text_below_the_key_swatch_row": {
                    "additional_overhead_scope": "scope statement; retained",
                    "claim_ceiling": "claim boundary; retained",
                    "descriptive_lines": 0},
                "panel_letter_x_axes_fraction": -0.052,
                "panel_a_trace_linewidth_pt": TRACE_LW,
                "panel_a_connector_linewidth_pt": CONN_LW,
                "panel_a_connectors": [
                    {"name": item["name"], "legs": item["legs"],
                     "origin_gap_mm": round(item["origin_gap_mm"], 4),
                     "standoff_mm": round(item["standoff_mm"], 4)}
                    for item in connectors],
                "zoom_origin": {
                    "feature": "first internal command boundary",
                    "sample_index": cut,
                    "timestamp_s": float(elapsed_s[cut]),
                    "elapsed_h": round(float(elapsed_s[cut]) / 3600.0, 6),
                    "command_before_A": cmd_before,
                    "command_after_A": cmd_after,
                    "mark": "open circle on the trace; no highlight band, "
                            "because the magnified span is one sample wide"},
                "channel_tag": {
                    "text": tag_text, "hold_index": tag_i + 1,
                    "hold_command_A": tag_value,
                    "is_anchor_hold": tag_i in sel},
                "sample_count_versus_timestamp_decode":
                    "commanded channel tagged on the plotted trace; panel b "
                    "uses N/fs and panel a reports elapsed timestamps",
                "fill_vocabulary_drawn": sorted(drawn_vocab),
                "fill_vocabulary_in_key": sorted(key_vocab),
                "key_decodes_every_drawn_fill_both_ways": True,
                "panel_b_mark_census": mark_census,
                "panel_b_quantitative_axis_continuous": True,
                "additional_overhead_scope": (
                    "setup or transition/stabilization overhead was not "
                    "separately identified or quantified; no duration added"
                ),
                "boundary_response_samples_retained": True,
                "quantity_status_flags":
                    "N/fs calculation and calculated chips beside their "
                    "quantities in b",
                "unrecorded_component_encoding":
                    "panel-a outside-record spans only; hatched grey; no value "
                    "implied; widths are markers",
                "flag_encoding": "chip shape + colour + explicit text",
                "percentage_rendering": "absent by assertion",
                "claim_ceiling": ("same-record dwell arithmetic; not a validated "
                                  "elapsed-time saving and not multiplied across "
                                  "cells, stacks or fleets"),
            })
    print("S6 done")

if __name__ == "__main__":
    FDIR.mkdir(parents=True, exist_ok=True)
    fig_s6()
