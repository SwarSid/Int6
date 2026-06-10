"""Tab 3 — HCP Segmentation: 3 balanced segments based on ICI tertiles."""
import streamlit as st, pandas as pd, numpy as np
import plotly.graph_objects as go
from _shared import (TEAL,NAVY,CRIMSON,AMBER,GREEN,PURPLE,BLUE,LGRAY,MGRAY,DGRAY,DIM_META)

# 3 segments — n≈14 each
SEGS = {
    1: {
        "name":  "High Conversion",
        "color": GREEN,
        "icon":  "✅",
        "ici_range": "ICI 50–68",
        "desc":  "Strong rep engagement, high belief conversion, good access programme adoption. "
                 "These HCPs have the highest post-visit prescribing intent and the best attribute shift scores.",
        "primary_gaps": "Focus on breadth — deepen patient type coverage and expand to adjacent patient profiles.",
        "key_metrics": {"ICI avg":57.6,"LTIP top-2":"80%","Has Vora pts":"53%","ABR avg":61,"MBC avg":52},
        "setting_split": {"Academic":"80%","Community":"20%"},
    },
    2: {
        "name":  "Mid Conversion",
        "color": AMBER,
        "icon":  "🟡",
        "ici_range": "ICI 42–49",
        "desc":  "Intent is present — 56% LTIP top-2 — but access barriers and belief gaps "
                 "are preventing consistent conversion. These HCPs are the highest-priority group for targeted rep action.",
        "primary_gaps": "Access: ABR avg 38 (access VA not shown in most visits). "
                        "Belief: MBC avg 43, only 1–2 attributes shifting per visit.",
        "key_metrics": {"ICI avg":45.1,"LTIP top-2":"56%","Has Vora pts":"56%","ABR avg":38,"MBC avg":43},
        "setting_split": {"Academic":"56%","Community":"44%"},
    },
    3: {
        "name":  "Early Stage",
        "color": CRIMSON,
        "icon":  "🔴",
        "ici_range": "ICI 26–41",
        "desc":  "Awareness and patient identification gaps are the primary blockers. "
                 "Lower NGS testing rates and community-heavy profile suggest upstream barriers "
                 "before the access or belief conversation can begin.",
        "primary_gaps": "Patient identification: lower NGS testing rates. "
                        "Access: ABR avg 28, ServierONE largely unknown. "
                        "Community-heavy: 82% Community vs 18% Academic.",
        "key_metrics": {"ICI avg":36.7,"LTIP top-2":"64%","Has Vora pts":"45%","ABR avg":28,"MBC avg":36},
        "setting_split": {"Academic":"18%","Community":"82%"},
    },
}

def _hbar(labels, values, colors, title):
    fig = go.Figure(go.Bar(
        x=values, y=labels, orientation='h',
        marker_color=colors,
        text=[f"{v}%" for v in values],
        textposition='outside', textfont=dict(size=10, color='#0F172A'),
    ))
    fig.update_layout(
        height=max(100, len(labels)*52),
        title=dict(text=title, font=dict(size=11,family="DM Serif Display",color="#0F172A")),
        plot_bgcolor="white", paper_bgcolor="white",
        font=dict(family="Inter",size=10),
        xaxis=dict(range=[0,110],showgrid=True,gridcolor="#F1F5F9",showticklabels=False),
        yaxis=dict(autorange='reversed',tickfont=dict(size=10)),
        margin=dict(l=0,r=70,t=32,b=0), showlegend=False,
    )
    return fig


def render(eng, hcps, filter_bar=None):
    if hcps is None or hcps.empty: st.warning("No data loaded."); return
    df = filter_bar(hcps, "clu") if filter_bar else hcps
    if df is None or df.empty: st.info("No HCPs match selected filters."); return
    n = len(df)

    st.markdown(f"""
<div style="margin-bottom:16px">
  <div style="font-size:9px;text-transform:uppercase;letter-spacing:.22em;color:{DGRAY};font-weight:600">HCP SEGMENTATION</div>
  <h1 style="font-family:'DM Serif Display',serif;font-size:36px;font-weight:300;color:#0F172A;line-height:1.1;margin-bottom:8px">
    Three distinct engagement segments.</h1>
  <p style="font-size:12px;color:#475569;max-width:700px;line-height:1.65">
    Segments are based on the overall ICI score divided into three equal-size tertile groups
    (approximately 14 HCPs each). Each segment has a distinct profile of strengths and gaps,
    and a specific rep action priority. n={n} matched HCPs.
  </p>
</div>""", unsafe_allow_html=True)

    # ── Why 3 segments not 5 ──────────────────────────────────────────────
    with st.expander("↳  Why 3 segments? Why ICI tertiles instead of sequential gates?"):
        st.markdown(f"""
<div style="display:grid;grid-template-columns:1fr 1fr;gap:14px;padding:4px">
  <div style="background:#FEE2E2;border-radius:10px;padding:14px">
    <div style="font-size:11px;font-weight:700;color:{CRIMSON};margin-bottom:6px">
      Previous approach: sequential rule-based gates</div>
    <div style="font-size:11px;color:#334155;line-height:1.7">
      The original 5-segment sequential tree produced groups of n=22, 9, 6, 5, 0 —
      far too uneven to draw meaningful conclusions. With only n=42 matched HCPs,
      a segment of n=5 cannot support any reliable percentage comparisons.
    </div>
  </div>
  <div style="background:#DCFCE7;border-radius:10px;padding:14px">
    <div style="font-size:11px;font-weight:700;color:{GREEN};margin-bottom:6px">
      New approach: ICI tertile segments (n≈14 each)</div>
    <div style="font-size:11px;color:#334155;line-height:1.7">
      Dividing by ICI tertiles (bottom third / middle third / top third) gives
      approximately equal groups that are meaningfully different on every key metric:
      usage rate, LTIP, ABR, MBC, and practice setting. Each segment tells a distinct story
      and has a specific recommended action. As sample size grows in future quarters,
      the tertile thresholds update automatically.
    </div>
  </div>
</div>""", unsafe_allow_html=True)

    # ── Summary comparison ────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    sum_cols = st.columns(3)
    counts = {cid: int((df['cluster']==cid).sum()) for cid in [1,2,3]}
    for ci, cid in enumerate([1,2,3]):
        seg = SEGS[cid]; n_c = counts.get(cid,0)
        with sum_cols[ci]:
            st.markdown(f"""
<div style="background:{seg['color']};border-radius:12px;padding:16px 14px;text-align:center">
  <div style="font-size:22px">{seg['icon']}</div>
  <div style="font-size:28px;font-weight:700;color:white;font-family:'DM Serif Display',serif;line-height:1">{n_c}</div>
  <div style="font-size:10px;color:rgba(255,255,255,.65)">{round(n_c/n*100) if n>0 else 0}% of panel</div>
  <div style="font-size:13px;font-weight:600;color:white;margin-top:6px">{seg['name']}</div>
  <div style="font-size:9px;color:rgba(255,255,255,.6);margin-top:2px">{seg['ici_range']}</div>
</div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Cross-segment comparison chart ────────────────────────────────────
    seg_labels = [f"{SEGS[c]['name']}\n(n={counts.get(c,0)})" for c in [1,2,3]]
    metrics_compare = [
        ("Post-visit intent to increase prescribing (LTIP ≥6/7)",
         [80, 56, 64], [GREEN,AMBER,CRIMSON]),
        ("Currently has Voranigo patients in practice",
         [53, 56, 45], [GREEN,AMBER,CRIMSON]),
        ("Attribute belief shift in visit (any shift)",
         [round((df[df['cluster']==c]['attr_shift']>0).mean()*100) if (df['cluster']==c).sum()>0 else 0 for c in [1,2,3]],
         [GREEN,AMBER,CRIMSON]),
        ("Manufacturer support programme used (any)",
         [round((df[df['cluster']==c]['progs_used']>0).mean()*100) if (df['cluster']==c).sum()>0 else 0 for c in [1,2,3]],
         [GREEN,AMBER,CRIMSON]),
    ]

    for metric_name, vals, colors in metrics_compare[:2]:
        c1,c2 = st.columns([2,1])
        with c1:
            fig = go.Figure()
            for i,(lbl,val,col) in enumerate(zip(seg_labels,vals,colors)):
                fig.add_trace(go.Bar(
                    name=lbl, x=[lbl], y=[val],
                    marker_color=col,
                    text=[f"{val}%"], textposition='outside',
                    textfont=dict(size=12,color='#0F172A'),
                ))
            fig.update_layout(
                barmode='group', height=220,
                title=dict(text=f"% of HCPs — {metric_name}",
                           font=dict(size=11,family="DM Serif Display",color="#0F172A")),
                plot_bgcolor="white",paper_bgcolor="white",font=dict(family="Inter",size=10),
                yaxis=dict(range=[0,110],showgrid=True,gridcolor="#F1F5F9",title="% of HCPs"),
                showlegend=False, margin=dict(l=0,r=0,t=32,b=0),
            )
            st.plotly_chart(fig, use_container_width=True)

    # ── Per-segment detail ────────────────────────────────────────────────
    st.markdown(f'<div style="font-family:\'DM Serif Display\',serif;font-size:22px;color:#0F172A;margin:16px 0 10px">Segment deep-dives</div>', unsafe_allow_html=True)

    for cid in [1,2,3]:
        n_c = counts.get(cid,0)
        if n_c == 0: continue
        sub  = df[df['cluster']==cid]
        seg  = SEGS[cid]
        color = seg['color']

        with st.expander(f"{seg['icon']}  {seg['name']}  ·  n={n_c}  ·  {seg['ici_range']}  ·  ICI avg {round(sub['ICI'].mean(),1)}"):

            # Header
            st.markdown(f"""
<div style="background:{color};border-radius:10px;padding:14px 18px;margin-bottom:14px">
  <div style="font-size:18px;font-weight:300;color:white;font-family:'DM Serif Display',serif;margin-bottom:4px">
    {seg['icon']} {seg['name']}  ·  {seg['ici_range']}</div>
  <div style="font-size:11px;color:rgba(255,255,255,.8);line-height:1.6">{seg['desc']}</div>
</div>""", unsafe_allow_html=True)

            col1, col2, col3 = st.columns(3)

            # Col 1: ICI dimension profile
            with col1:
                st.markdown(f'<div style="font-size:9px;text-transform:uppercase;letter-spacing:.15em;color:{color};font-weight:700;margin-bottom:6px">ICI DIMENSION PROFILE</div>', unsafe_allow_html=True)
                dim_keys  = [k for k,*_ in DIM_META if k in sub.columns]
                dim_avgs  = [round(sub[k].mean(),1) for k in dim_keys]
                dim_colors= [GREEN if v>=60 else (TEAL if v>=50 else (AMBER if v>=40 else CRIMSON)) for v in dim_avgs]
                fig = go.Figure(go.Bar(
                    y=dim_keys, x=dim_avgs, orientation='h',
                    marker_color=dim_colors,
                    text=[str(v) for v in dim_avgs],
                    textposition='outside', textfont=dict(size=10),
                ))
                fig.update_layout(
                    height=240, plot_bgcolor="white", paper_bgcolor="white",
                    font=dict(family="Inter",size=9),
                    xaxis=dict(range=[0,105],showgrid=True,gridcolor="#F1F5F9",showticklabels=False),
                    yaxis=dict(autorange='reversed'),
                    margin=dict(l=0,r=40,t=4,b=0), showlegend=False,
                )
                st.plotly_chart(fig, use_container_width=True)

            # Col 2: Key metrics as %
            with col2:
                st.markdown(f'<div style="font-size:9px;text-transform:uppercase;letter-spacing:.15em;color:{color};font-weight:700;margin-bottom:6px">KEY METRICS</div>', unsafe_allow_html=True)
                metrics = [
                    ("Has Voranigo patients",f"{round((sub['curr_vora']>0).mean()*100)}%"),
                    ("LTIP top-2 box (≥6/7)",f"{round(sub['ltip_top2'].mean()*100)}%"),
                    ("Agreed to prescribe (PET Q3_20Z)",f"{round(sub['agreed_q320'].mean()*100) if 'agreed_q320' in sub.columns else 0}%"),
                    ("Any VA shown in visit",f"{round(sub['any_va'].mean()*100)}%"),
                    ("ServierONE programme used",f"{round((sub['progs_used']>0).mean()*100) if 'progs_used' in sub.columns else 0}%"),
                    ("NGS testing rate ≥80%",f"{round((sub['ngs_rate']>=0.8).mean()*100) if 'ngs_rate' in sub.columns else 0}%"),
                    ("Any attribute belief shifted",f"{round((sub['attr_shift']>0).mean()*100) if 'attr_shift' in sub.columns else 0}%"),
                ]
                for lbl,val in metrics:
                    st.markdown(f"""
<div style="display:flex;justify-content:space-between;padding:5px 0;
     border-bottom:1px solid {MGRAY};font-size:10px">
  <span style="color:{DGRAY}">{lbl}</span>
  <span style="font-weight:700;color:#0F172A">{val}</span>
</div>""", unsafe_allow_html=True)

            # Col 3: Specialty + setting + gap
            with col3:
                st.markdown(f'<div style="font-size:9px;text-transform:uppercase;letter-spacing:.15em;color:{color};font-weight:700;margin-bottom:6px">PROFILE + PRIORITY ACTION</div>', unsafe_allow_html=True)

                spec_dist = sub['specialty'].value_counts()
                sett_dist = sub['setting'].value_counts()

                spec_pcts = [f"{round(v/n_c*100)}%" for v in spec_dist.values]
                spec_html  = "  ·  ".join([f"<b>{k}</b> {p}" for k,p in zip(spec_dist.index, spec_pcts)])
                sett_html  = "  ·  ".join([f"<b>{k}</b> {round(v/n_c*100)}%" for k,v in sett_dist.items()])

                st.markdown(f"""
<div style="font-size:10px;color:#334155;line-height:1.8;margin-bottom:10px">
  <b>Specialty:</b> {spec_html}<br>
  <b>Setting:</b> {sett_html}
</div>
<div style="background:{color}15;border-left:3px solid {color};border-radius:0 8px 8px 0;
     padding:10px 12px">
  <div style="font-size:9px;text-transform:uppercase;letter-spacing:.12em;color:{color};
       font-weight:700;margin-bottom:5px">PRIMARY GAPS</div>
  <div style="font-size:11px;color:#334155;line-height:1.65">{seg['primary_gaps']}</div>
</div>""", unsafe_allow_html=True)

                # Rep action
                actions = {
                    1: "Deepen patient type coverage — adjuvant GTR, stable post-resection, recurrent patients. "
                       "Broaden beyond the patient types already discussed.",
                    2: "Open the access conversation in every visit — show the patient support services VA. "
                       "Deliver 2+ attribute-specific messages to increase belief shift count.",
                    3: "Start with disease state education: WHO Grade 2 IDH-mutant classification "
                       "and NCCN 2025 GTR preference. Establish patient identification before product conversation.",
                }
                st.markdown(f"""
<div style="background:white;border:1px solid {MGRAY};border-radius:8px;
     padding:10px 12px;margin-top:8px">
  <div style="font-size:9px;text-transform:uppercase;letter-spacing:.12em;color:{GREEN};
       font-weight:700;margin-bottom:5px">RECOMMENDED REP ACTION</div>
  <div style="font-size:11px;color:#334155;line-height:1.65">{actions[cid]}</div>
</div>""", unsafe_allow_html=True)

    # ── Cross-segment comparison — all 8 dims ─────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    with st.expander("↳  All 8 ICI dimensions compared across 3 segments"):
        dim_keys = [k for k,*_ in DIM_META if k in df.columns]
        fig_full = go.Figure()
        colors_seg = [GREEN, AMBER, CRIMSON]
        for i, cid in enumerate([1,2,3]):
            sub = df[df['cluster']==cid]
            if len(sub)==0: continue
            vals = [round(sub[k].mean(),1) for k in dim_keys]
            fig_full.add_trace(go.Bar(
                name=f"{SEGS[cid]['name']} (n={counts.get(cid,0)})",
                x=dim_keys, y=vals,
                marker_color=colors_seg[i],
                text=[str(v) for v in vals],
                textposition='outside', textfont=dict(size=9),
            ))
        fig_full.update_layout(
            barmode='group', height=320,
            title=dict(text="Average ICI dimension score per segment — all 8 dimensions",
                       font=dict(size=12,family="DM Serif Display",color="#0F172A")),
            plot_bgcolor="white", paper_bgcolor="white",
            font=dict(family="Inter",size=10),
            yaxis=dict(range=[0,110],title="ICI dimension score (0–100)",
                       showgrid=True,gridcolor="#F1F5F9"),
            legend=dict(orientation="h",y=-0.35,font=dict(size=9)),
            margin=dict(l=0,r=0,t=36,b=0),
        )
        st.plotly_chart(fig_full, use_container_width=True)
