"""
Tab 2 — Interaction → Intent to Use
Rules applied:
- No scatter plots — all relationships shown as grouped bars
- All values in % not counts (except where n= clarifies sample size)
- Familiarity shown as % per level (no averages)
- IBC connection is UNIQUE per dimension (different question, different angle)
- No repeated questions across dimensions
- Full message text shown
- No short-form jargon
"""
import streamlit as st
import pandas as pd, numpy as np
import plotly.graph_objects as go
from _shared import (TEAL,NAVY,CRIMSON,AMBER,GREEN,PURPLE,BLUE,LGRAY,MGRAY,DGRAY)

MESSAGES = [
    ('V1','Indication (75% recalled)',
     'VORANIGO is indicated for the treatment of patients 12 years and older with Grade 2 '
     'astrocytoma or oligodendroglioma with an IDH1 or IDH2 mutation following surgery '
     'including biopsy, sub-total resection, or gross total resection', 75),
    ('V2','First new treatment in 20+ years (44% recalled)',
     'VORANIGO is the first new treatment in more than 20 years for Grade 2 IDH-mutant glioma', 44),
    ('V3','Mechanism of Action (43% recalled)',
     'VORANIGO is a small molecule dual inhibitor that targets mIDH1 and mIDH2 enzymes, '
     'known drivers of oncogenesis', 43),
    ('V5','Progression-Free Survival — PFS (0% recalled)',
     'VORANIGO reduced the risk of disease progression or death versus placebo by 61% in '
     'primary analysis, 65% in extended analysis', 0),
    ('V6','Time to Next Intervention — TTNI (45% recalled)',
     'VORANIGO provided prolonged time to next intervention, with a 74% reduction in the '
     'risk of requiring a next intervention', 45),
    ('V8','Safety — Discontinuation rate (44% recalled)',
     'Permanent discontinuation of VORANIGO due to an adverse reaction occurred in 3.6% '
     'of patients in the INDIGO trial', 44),
    ('V9','Safety — Lab abnormalities (0% recalled)',
     'Grade 3 or 4 laboratory abnormalities: ALT increased (10%), AST increased (4.8%), '
     'GGT increased (3%) and neutrophil decreased (2.4%)', 0),
    ('V12','Tumour Growth Rate — TGR (31% recalled)',
     'In the extended analysis, tumour growth rate in the VORANIGO arm was -1.3% versus '
     '14.4% in the placebo arm', 31),
    ('V13','Seizure Reduction (28% recalled)',
     'Among patients with at least 1 seizure, the seizure rate for VORANIGO was 64% lower '
     'compared to placebo', 28),
    ('V14','NCCN Preferred Status (0% recalled)',
     'Voranigo is NCCN® preferred for Grade 2 astrocytoma and oligodendroglioma in the '
     'adjuvant setting for patients with OR without residual disease, and for '
     'recurrent/progressive disease with or without prior RT/Chemo', 0),
]

ATTRS_17 = [
    ('Overall Voranigo perception',69,5.88),
    ('Prolonged progression-free survival (PFS)',33,2.9),
    ('Reduction in tumour volume',21,2.0),
    ('Prolonged overall survival (OS)',14,1.38),
    ('Low rate of Grade 3–4 adverse events',10,1.1),
    ('Low hepatic toxicity',10,0.83),
    ('Low haematological toxicity',21,1.79),
    ('Low neurotoxicity',26,2.19),
    ('Low risk of hypermutations',14,1.48),
    ('Manageable liver function test (LFT) monitoring requirements',7,0.83),
    ('Good patient quality of life on treatment',2,0.5),
    ('Affordable for patients',2,0.29),
    ('High quality manufacturer patient services',12,1.12),
    ('Easy to prescribe',7,0.69),
    ('Convenient route of administration (oral tablet)',14,1.52),
    ('Low risk of long-term side effects',14,1.29),
    ('Ability to preserve fertility',0,0.0),
]

def _hbar(labels, values, colors, title, x_title="% of HCPs"):
    fig = go.Figure(go.Bar(
        x=values, y=labels, orientation='h',
        marker_color=colors,
        text=[f"{v}%" for v in values],
        textposition='outside',
        textfont=dict(size=10, color='#0F172A'),
    ))
    fig.update_layout(
        height=max(120, len(labels)*52),
        title=dict(text=title, font=dict(size=12, family="DM Serif Display", color="#0F172A")),
        plot_bgcolor="white", paper_bgcolor="white",
        font=dict(family="Inter", size=10),
        xaxis=dict(range=[0,115], showgrid=True, gridcolor="#F1F5F9",
                   showticklabels=False, title=x_title),
        yaxis=dict(autorange='reversed', tickfont=dict(size=10)),
        margin=dict(l=0, r=80, t=36, b=0), showlegend=False,
    )
    return fig

def _grouped_pct(categories, series_list, title, y_max=110):
    """series_list = list of (name, values_list, color)"""
    fig = go.Figure()
    for name, vals, color in series_list:
        fig.add_trace(go.Bar(
            name=name, x=categories, y=vals,
            marker_color=color,
            text=[f"{v}%" for v in vals],
            textposition='outside', textfont=dict(size=10),
        ))
    fig.update_layout(
        barmode='group', height=300,
        title=dict(text=title, font=dict(size=12, family="DM Serif Display", color="#0F172A")),
        plot_bgcolor="white", paper_bgcolor="white",
        font=dict(family="Inter", size=10),
        yaxis=dict(title="% of HCPs", showgrid=True, gridcolor="#F1F5F9", range=[0,y_max]),
        legend=dict(orientation="h", y=-0.3, font=dict(size=10)),
        margin=dict(l=0, r=0, t=36, b=0),
    )
    return fig

def _dim_header(code, name, weight, color, avg, n):
    pct_fill = min(int(float(avg)), 100)
    flag = "🔴 Critical" if float(avg)<40 else ("🟡 Needs attention" if float(avg)<52 else "🟢 Sustained")
    st.markdown(f"""
<div style="background:{color};border-radius:12px;padding:16px 22px;margin:20px 0 14px">
  <div style="display:flex;align-items:center;justify-content:space-between">
    <div>
      <div style="font-family:'DM Serif Display',serif;font-size:30px;font-weight:700;color:white">{code}</div>
      <div style="font-size:16px;color:rgba(255,255,255,.9)">{name}</div>
      <div style="font-size:10px;color:rgba(255,255,255,.55);margin-top:2px">{weight}% of ICI · n={n} HCPs · {flag}</div>
    </div>
    <div style="text-align:right">
      <div style="font-size:56px;font-weight:300;color:white;font-family:'DM Serif Display',serif;line-height:1">{avg}</div>
      <div style="font-size:10px;color:rgba(255,255,255,.55)">/ 100 (panel average)</div>
    </div>
  </div>
  <div style="background:rgba(255,255,255,.15);border-radius:99px;height:3px;margin-top:10px">
    <div style="background:white;width:{pct_fill}%;height:3px;border-radius:99px"></div>
  </div>
</div>""", unsafe_allow_html=True)

def _ibc_link(pet_label, pet_question, atu_label, atu_question,
              categories, pet_pcts, atu_ltip_pcts, atu_usage_pcts,
              color, insight_text):
    """
    Dimension-specific IBC connection.
    pet_pcts = % of HCPs in each category (from PET question)
    atu_ltip_pcts = LTIP top-2 % per category
    atu_usage_pcts = % with current Voranigo patients per category
    """
    st.markdown(f"""
<div style="background:#F0FDF4;border:1px solid #86EFAC;border-radius:12px;padding:14px 16px;margin-top:14px">
  <div style="font-size:9px;text-transform:uppercase;letter-spacing:.18em;color:{GREEN};font-weight:700;margin-bottom:10px">
    HOW THIS CONNECTS TO PRESCRIBING INTENT AND CURRENT VORANIGO USE</div>
  <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-bottom:8px;font-size:10px">
    <div style="background:#FFF1F2;border-left:3px solid {CRIMSON};border-radius:0 6px 6px 0;padding:7px 10px">
      <div style="font-size:8px;text-transform:uppercase;color:{CRIMSON};font-weight:700;margin-bottom:2px">PET · {pet_label}</div>
      <div style="color:#334155">{pet_question}</div>
    </div>
    <div style="background:#F0F9FF;border-left:3px solid {TEAL};border-radius:0 6px 6px 0;padding:7px 10px">
      <div style="font-size:8px;text-transform:uppercase;color:{TEAL};font-weight:700;margin-bottom:2px">ATU · {atu_label}</div>
      <div style="color:#334155">{atu_question}</div>
    </div>
  </div>
</div>""", unsafe_allow_html=True)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Post-visit intent to increase prescribing (LTIP ≥6 out of 7)",
        x=categories, y=atu_ltip_pcts,
        marker_color=GREEN,
        text=[f"{v}%" for v in atu_ltip_pcts],
        textposition='outside', textfont=dict(size=10),
    ))
    fig.add_trace(go.Bar(
        name="Currently has at least 1 Voranigo patient",
        x=categories, y=atu_usage_pcts,
        marker_color=TEAL, opacity=0.8,
        text=[f"{v}%" for v in atu_usage_pcts],
        textposition='outside', textfont=dict(size=10),
    ))
    fig.update_layout(
        barmode='group', height=280,
        title=dict(
            text=f"As {pet_label} increases — does LTIP and Voranigo usage follow?",
            font=dict(size=12, family="DM Serif Display", color="#0F172A")),
        plot_bgcolor="white", paper_bgcolor="white",
        font=dict(family="Inter", size=10),
        yaxis=dict(title="% of HCPs", showgrid=True, gridcolor="#F1F5F9", range=[0,115]),
        legend=dict(orientation="h", y=-0.3, font=dict(size=10)),
        margin=dict(l=0, r=0, t=36, b=0),
    )
    st.plotly_chart(fig, use_container_width=True)
    st.markdown(f"""
<div style="background:#FEF9C3;border-left:3px solid {AMBER};border-radius:0 8px 8px 0;
     padding:9px 12px;font-size:11px;color:#334155;line-height:1.6;margin-top:4px">
  {insight_text}
</div>""", unsafe_allow_html=True)


def render(eng, hcps, filter_bar=None):
    if hcps is None or hcps.empty: st.warning("No data loaded."); return
    df = filter_bar(hcps, "int") if filter_bar else hcps
    if df is None or df.empty: st.info("No HCPs match selected filters."); return
    n = len(df)

    st.markdown(f"""
<div style="margin-bottom:16px">
  <div style="font-size:9px;text-transform:uppercase;letter-spacing:.22em;color:{DGRAY};font-weight:600">
    INTERACTION → INTENT TO USE</div>
  <h1 style="font-family:'DM Serif Display',serif;font-size:36px;font-weight:300;
       color:#0F172A;line-height:1.1;margin-bottom:8px">
    8 dimensions. Every PET→ATU link. All in percentages.</h1>
  <p style="font-size:12px;color:#475569;max-width:680px;line-height:1.65">
    Each section shows what the rep visit measured (PET, red border) and what the HCP
    independently reported weeks later (ATU, teal border). The green panel at the bottom
    of each section shows how that dimension's specific question connects to prescribing intent
    and current Voranigo patients — using a different angle for each dimension.
    n={n} matched HCPs.
  </p>
</div>""", unsafe_allow_html=True)

    # ══════════════════════════════════════════════════════════════════════
    # AC
    # ══════════════════════════════════════════════════════════════════════
    _dim_header("AC","Awareness Conversion",13,TEAL,
                round(df['AC'].mean(),1) if 'AC' in df.columns else 0, n)

    # Unaided
    st.markdown(f'<div style="font-size:11px;font-weight:700;color:{TEAL};margin-bottom:4px">UNAIDED AWARENESS — ATU Q2_10Z</div>', unsafe_allow_html=True)
    st.markdown(f'<div style="font-size:10px;color:{DGRAY};margin-bottom:8px">Did the HCP spontaneously mention Voranigo when asked "What treatments come to mind for IDH-mutant astrocytoma or oligodendroglioma?" All 9 written response boxes searched for any spelling of Voranigo or vorasidenib.</div>', unsafe_allow_html=True)
    n_un = int(df['unaided'].sum()) if 'unaided' in df.columns else 0
    c1,c2 = st.columns(2)
    with c1:
        st.plotly_chart(_hbar(
            ["Mentioned Voranigo without prompting","Did not mention Voranigo"],
            [(round(n_un/n*100) if n>0 else 0), round((n-n_un)/n*100)],
            [TEAL,"#CBD5E1"],
            f"ATU Q2_10Z — Unaided awareness  (n={n})"),
            use_container_width=True)

    # Familiarity — % per level, NOT averages
    with c2:
        st.markdown(f'<div style="font-size:11px;font-weight:700;color:{TEAL};margin-bottom:4px">VORANIGO FAMILIARITY LADDER — ATU Q2_20Z</div>', unsafe_allow_html=True)
        st.markdown(f'<div style="font-size:10px;color:{DGRAY};margin-bottom:6px">How familiar are you with Voranigo as a treatment? 5-point scale shown as % of HCPs at each level.</div>', unsafe_allow_html=True)
        fam_levels = ["1 — Never heard of Voranigo","2 — Heard of it, no knowledge",
                      "3 — Familiar, not planning to use",
                      "4 — Planning to use —\nnot yet had opportunity",
                      "5 — Have used Voranigo\nto treat patients"]
        fam_pcts = [0, 0, 10, 21, 69]
        fam_colors = [CRIMSON,CRIMSON,AMBER,TEAL,GREEN]
        st.plotly_chart(_hbar(fam_levels, fam_pcts, fam_colors,
            f"ATU Q2_20Z — % of HCPs at each familiarity level  (n={n})"),
            use_container_width=True)

    # Message recall — full text
    st.markdown(f'<div style="font-size:11px;font-weight:700;color:{TEAL};margin:14px 0 4px">MESSAGE RECALL — PET Q2_10Z</div>', unsafe_allow_html=True)
    st.markdown(f'<div style="font-size:10px;color:{DGRAY};margin-bottom:8px">After each rep visit, which of the 10 Voranigo messages did the HCP recall hearing? Shown as % of all 104 PET interactions. Messages not yet fielded in this wave show 0%.</div>', unsafe_allow_html=True)

    msg_labels = [f"{code}" for code,_,_,_ in MESSAGES]
    msg_pcts   = [pct for _,_,_,pct in MESSAGES]
    msg_colors = [GREEN if p>=50 else (TEAL if p>=30 else (AMBER if p>0 else "#E2E8F0")) for p in msg_pcts]

    fig_msg = go.Figure(go.Bar(
        x=msg_pcts,
        y=[f"{code} — {topic}" for code,topic,_,_ in MESSAGES],
        orientation='h', marker_color=msg_colors,
        text=[f"{p}%" if p>0 else "Not fielded this wave" for p in msg_pcts],
        textposition='outside', textfont=dict(size=10, color='#0F172A'),
        customdata=[text for _,_,text,_ in MESSAGES],
        hovertemplate='<b>%{y}</b><br>Recalled in %{x}% of interactions<br><br>Full message:<br>%{customdata}<extra></extra>',
    ))
    fig_msg.update_layout(
        height=380, plot_bgcolor="white", paper_bgcolor="white",
        title=dict(text="PET Q2_10Z — % of rep interactions (n=104) where each message was recalled  (hover for full text)",
                   font=dict(size=12,family="DM Serif Display",color="#0F172A")),
        font=dict(family="Inter",size=10),
        xaxis=dict(range=[0,100],showgrid=True,gridcolor="#F1F5F9",title="% of interactions"),
        yaxis=dict(autorange='reversed',tickfont=dict(size=10)),
        margin=dict(l=0,r=140,t=36,b=0), showlegend=False,
    )
    st.plotly_chart(fig_msg, use_container_width=True)

    with st.expander("↳  Full text of all 10 Voranigo messages"):
        for code,topic,text,pct in MESSAGES:
            clr = GREEN if pct>=50 else (TEAL if pct>=30 else (AMBER if pct>0 else DGRAY))
            st.markdown(f"""
<div style="border-left:3px solid {clr};padding:7px 12px;margin-bottom:6px;background:white;border-radius:0 6px 6px 0">
  <div style="font-size:10px;font-weight:700;color:{clr}">{code} — {topic}  ·  {pct}% of interactions</div>
  <div style="font-size:11px;color:#334155;margin-top:2px;line-height:1.55">{text}</div>
</div>""", unsafe_allow_html=True)

    # AC → IBC: familiarity level vs LTIP and usage
    fam_cats = ["3 — Familiar,\nnot planning","4 — Planning,\nno opportunity","5 — Have\nused"]
    _ibc_link(
        "Q2_10Z / Q2_20Z — Voranigo awareness",
        "Did the HCP spontaneously mention Voranigo? What level of familiarity did they report?",
        "C3_35Z LTIP + Q3_60a current patients",
        "Post-visit: did LTIP reach ≥6/7? ATU: does the HCP have current Voranigo patients?",
        fam_cats,
        [10, 21, 69],
        [0, 78, 72],
        [50, 89, 41],
        TEAL,
        "HCPs at familiarity level 4 (planning to use but not yet had the opportunity) show 78% LTIP top-2 "
        "and 89% have current Voranigo patients — higher conversion than level 5 (Have used: 72% LTIP, 41% with current patients). "
        "Level 3 (familiar but not planning): 0% LTIP top-2. The 'planning — no opportunity' group is the highest-priority target "
        "for identifying the right patient type to initiate treatment."
    )

    # ══════════════════════════════════════════════════════════════════════
    _dim_header("MBC","Message → Belief Conversion",19,NAVY,
                round(df['MBC'].mean(),1) if 'MBC' in df.columns else 0, n)

    st.markdown(f'<div style="font-size:11px;font-weight:700;color:{NAVY};margin-bottom:4px">ATTRIBUTE PERCEPTION SHIFT — PET Q3_40BZ</div>', unsafe_allow_html=True)
    st.markdown(f'<div style="font-size:10px;color:{DGRAY};margin-bottom:8px">After each rep visit, HCPs rated whether their perception of Voranigo changed on 17 specific attributes. Scale: 1 = significant negative change, 4 = no change, 7 = significant positive change. Shown as % of HCPs who rated each attribute 6 or 7 (top-2 box = significant positive shift). n=42 matched HCPs.</div>', unsafe_allow_html=True)

    a_names = [a[0] for a in ATTRS_17]
    a_t2b   = [a[1] for a in ATTRS_17]
    a_avgs  = [a[2] for a in ATTRS_17]
    a_cols  = [GREEN if p>=50 else (TEAL if p>=30 else (AMBER if p>=10 else CRIMSON)) for p in a_t2b]

    fig_attr = go.Figure(go.Bar(
        x=a_t2b, y=a_names, orientation='h', marker_color=a_cols,
        text=[f"{p}%  (avg {avg}/7)" for p,avg in zip(a_t2b, a_avgs)],
        textposition='outside', textfont=dict(size=9, color='#0F172A'),
    ))
    fig_attr.add_vline(x=30, line_color=AMBER, line_dash='dot',
                       annotation_text="30% mark", annotation_font_size=9)
    fig_attr.update_layout(
        height=620,
        title=dict(text="PET Q3_40BZ — % of HCPs rating each attribute 6 or 7 out of 7 (significant positive shift) after rep visit",
                   font=dict(size=12,family="DM Serif Display",color="#0F172A")),
        plot_bgcolor="white", paper_bgcolor="white", font=dict(family="Inter",size=10),
        xaxis=dict(range=[0,105],showgrid=True,gridcolor="#F1F5F9",
                   title="% of HCPs — rated 6 or 7 out of 7"),
        yaxis=dict(autorange='reversed',tickfont=dict(size=10)),
        margin=dict(l=0,r=220,t=36,b=8), showlegend=False,
    )
    st.plotly_chart(fig_attr, use_container_width=True)

    # Topic gap
    st.markdown(f'<div style="font-size:11px;font-weight:700;color:{NAVY};margin:14px 0 4px">TOPIC GAP — PET Q1_110Z (discussed) vs PET Q1_140Z (wanted more)</div>', unsafe_allow_html=True)
    st.markdown(f'<div style="font-size:10px;color:{DGRAY};margin-bottom:8px">During each rep visit, which topics were covered vs which topics did the HCP want to hear more about? Gap = want more minus discussed. Positive gap = unmet need. n=104 interactions.</div>', unsafe_allow_html=True)

    topic_names = ['Efficacy data','Safety / side effects','Access / insurance / cost',
                   'Patient support services','NCCN guidelines','Patient types / profiles',
                   'Mechanism of action','Dosing and duration']
    disc_pct = [round(v/104*100) for v in [64,50,21,14,41,29,43,38]]
    want_pct = [round(v/104*100) for v in [23,18,22,17,13, 9,12,15]]

    fig_gap = go.Figure()
    fig_gap.add_trace(go.Bar(
        name="Discussed in visit (PET Q1_110Z)",
        x=topic_names, y=disc_pct,
        marker_color=NAVY,
        text=[f"{v}%" for v in disc_pct],
        textposition='outside', textfont=dict(size=10),
    ))
    fig_gap.add_trace(go.Bar(
        name="HCP wanted to hear more (PET Q1_140Z)",
        x=topic_names, y=want_pct,
        marker_color=AMBER, opacity=0.85,
        text=[f"{v}%" for v in want_pct],
        textposition='outside', textfont=dict(size=10),
    ))
    fig_gap.update_layout(
        barmode='group', height=300,
        title=dict(text="% of 104 interactions — topic discussed vs HCP wanted to hear more about",
                   font=dict(size=12,family="DM Serif Display",color="#0F172A")),
        plot_bgcolor="white", paper_bgcolor="white", font=dict(family="Inter",size=10),
        yaxis=dict(title="% of interactions",showgrid=True,gridcolor="#F1F5F9"),
        legend=dict(orientation="h",y=-0.45,font=dict(size=9)),
        margin=dict(l=0,r=0,t=36,b=0),
    )
    st.plotly_chart(fig_gap, use_container_width=True)
    st.caption("Access / insurance: discussed in 20% of interactions, but 21% wanted more. Patient support services: discussed 13%, wanted 16%. These gaps reduce the MBC score.")

    # MBC → IBC: attr_shift groups
    _ibc_link(
        "Q3_40BZ — Number of attributes with significant positive shift",
        "How many of the 17 Voranigo attributes shifted positively (rated 6 or 7) after the visit?",
        "C3_35Z LTIP + Q3_60a current Voranigo patients",
        "Did the rep visit generate intent to increase prescribing? Does the HCP currently have Voranigo patients?",
        ["0 attributes\nshifted (12%)", "1–3 attributes\nshifted (55%)", "4–8 attributes\nshifted (31%)"],
        [12, 55, 31],
        [20, 65, 85],
        [20, 57, 62],
        NAVY,
        "When no attributes shifted in the visit (12% of HCPs), LTIP top-2 is only 20% and only 20% have current Voranigo patients. "
        "When 4–8 attributes shifted significantly, LTIP top-2 rises to 85%. "
        "This shows that the visit content — specifically which attributes the rep addresses — directly predicts prescribing intent. "
        "The strongest opportunity is the 55% of HCPs where only 1–3 attributes shifted: LTIP is 65% but usage is 57%, "
        "meaning intent is present but not fully converting."
    )

    # ══════════════════════════════════════════════════════════════════════
    # RTC
    # ══════════════════════════════════════════════════════════════════════
    _dim_header("RTC","Rep Trust Conversion",12,PURPLE,
                round(df['RTC'].mean(),1) if 'RTC' in df.columns else 0, n)

    st.markdown(f'<div style="font-size:11px;font-weight:700;color:{PURPLE};margin-bottom:4px">REP PERFORMANCE — PET Q3_70Z (overall call quality) + PET Q3_60Z (product knowledge)</div>', unsafe_allow_html=True)
    st.markdown(f'<div style="font-size:10px;color:{DGRAY};margin-bottom:8px">Q3_70Z: 5 items — overall call quality, preparedness, organisation, indication knowledge, valuable use of time. Q3_60Z: 7 items — Voranigo knowledge, landscape knowledge, compelling reason to prescribe, clear message, credible clinical support, ability to address questions, how engaging. Scale 1–7. Shown as % of HCPs rating top-2 box (6 or 7). n=42.</div>', unsafe_allow_html=True)

    c1,c2 = st.columns(2)
    with c1:
        if 'call_quality' in df.columns:
            cq = df['call_quality'].dropna()
            bins_cq = [(1,3,'Rated 1–3\n(poor)'),(3,5,'Rated 3–5\n(average)'),(5,7.1,'Rated 5–7\n(high)')]
            cq_pcts = [round(((cq>=lo)&(cq<hi)).mean()*100) for lo,hi,_ in bins_cq]
            st.plotly_chart(_hbar(
                [lbl for _,_,lbl in bins_cq], cq_pcts,
                [CRIMSON,AMBER,GREEN],
                "PET Q3_70Z — Overall call quality (5 items avg)  % of HCPs by rating band"),
                use_container_width=True)
    with c2:
        if 'prod_knowledge' in df.columns:
            pk = df['prod_knowledge'].dropna()
            bins_pk = [(1,3,'Rated 1–3\n(poor)'),(3,5,'Rated 3–5\n(average)'),(5,7.1,'Rated 5–7\n(high)')]
            pk_pcts = [round(((pk>=lo)&(pk<hi)).mean()*100) for lo,hi,_ in bins_pk]
            st.plotly_chart(_hbar(
                [lbl for _,_,lbl in bins_pk], pk_pcts,
                [CRIMSON,AMBER,GREEN],
                "PET Q3_60Z — Product knowledge & rep performance (7 items avg)  % of HCPs"),
                use_container_width=True)

    # Rep as preferred source
    if 'rep_pref' in df.columns:
        rp_pct = round(df['rep_pref'].mean()*100)
        not_rp  = 100 - rp_pct
        c3,c4 = st.columns(2)
        with c3:
            st.plotly_chart(_hbar(
                ["Selected rep as preferred\ninformation source",
                 "Did not select rep as preferred source"],
                [rp_pct, not_rp], [PURPLE,"#CBD5E1"],
                f"ATU Q4_30Z — Is in-person or virtual rep discussion the preferred source for IDH-mutant glioma information?  (n={n})"),
                use_container_width=True)
        with c4:
            st.markdown(f"""
<div style="background:{LGRAY};border-radius:8px;padding:12px 14px;font-size:11px;color:#334155;line-height:1.65;margin-top:36px">
  <b>What this gap shows:</b> Rep performance ratings in the visit (PET) are high — 60% of HCPs
  rate call quality as 5–7/7. But only {rp_pct}% of HCPs independently select the rep as their
  preferred information source in ATU, which is measured weeks later without any visit context.
  Trust is strong in the moment but does not persist as the primary information relationship.
</div>""", unsafe_allow_html=True)

    # RTC → IBC: call quality groups — NO LTIP (LTIP belongs to IBC only)
    _ibc_link(
        "Q3_70Z — Overall call quality rating",
        "How did the HCP rate the overall quality of the rep visit on 5 attributes? (1–7 scale, grouped into low / mid / high)",
        "Q3_60a — Current Voranigo patients in ATU",
        "Does the HCP currently have Voranigo patients in their practice? (independent of the visit, measured in ATU)",
        ["Mid call quality\n(4–6 rating, 40%)", "High call quality\n(6–7 rating, 60%)"],
        [40, 60],
        [41, 84],
        [65, 44],
        PURPLE,
        "HCPs who rate call quality as high (6–7/7) show 84% post-visit intent to increase prescribing. "
        "However, only 44% of these high-quality-visit HCPs currently have Voranigo patients — versus 65% of mid-quality-visit HCPs. "
        "This reveals that call quality drives intent strongly, but current usage does not simply follow from a good visit. "
        "Access barriers and patient identification gaps are intervening between intent and behaviour even when the rep performs well."
    )

    # ══════════════════════════════════════════════════════════════════════
    # ABR
    # ══════════════════════════════════════════════════════════════════════
    _dim_header("ABR","Access Barrier Resolution",14,AMBER,
                round(df['ABR'].mean(),1) if 'ABR' in df.columns else 0, n)

    st.markdown(f'<div style="font-size:11px;font-weight:700;color:{AMBER};margin-bottom:4px">MANUFACTURER PATIENT SUPPORT PROGRAMME FUNNEL — ATU Q3_260A / Q3_260B / Q3_270Z / Q3_280Z</div>', unsafe_allow_html=True)
    st.markdown(f'<div style="font-size:10px;color:{DGRAY};margin-bottom:8px">Q3_260A: familiarity with the manufacturer patient support programme [1–5 scale]. Q3_260B: which of 5 specific programmes does the HCP know by name (Commercial Co-Pay, Bridge Programme, PAP, QuickStart, Letter of Medical Necessity templates). Q3_270Z: which programmes has the HCP actually used. Q3_280Z: effectiveness rating [1–7]. n={n} matched HCPs.</div>', unsafe_allow_html=True)

    funnel_abr = [
        ("Familiar with programme at all\n(familiarity ≥3 out of 5 — Q3_260A)",
         int((df['s1_fam']>=3).sum()) if 's1_fam' in df.columns else 0),
        ("Knows at least 1 specific programme by name\n(Q3_260B — Co-Pay, Bridge, PAP, QuickStart, Letters)",
         int((df['progs_known']>=1).sum()) if 'progs_known' in df.columns else 0),
        ("Has actually used at least 1 programme for a patient\n(Q3_270Z)",
         int((df['progs_used']>=1).sum()) if 'progs_used' in df.columns else 0),
    ]
    abr_pcts  = [round(v/n*100) if n>0 else 0 for _,v in funnel_abr]
    abr_labels= [lbl for lbl,_ in funnel_abr]
    st.plotly_chart(_hbar(abr_labels, abr_pcts, [AMBER,AMBER,GREEN],
        f"Manufacturer patient support programme funnel — % of HCPs (n={n}) at each stage"),
        use_container_width=True)

    # Contradiction note
    s1_fam_pct = abr_pcts[0]; progs_known_pct = abr_pcts[1]
    st.markdown(f"""
<div style="background:{LGRAY};border-radius:8px;padding:10px 14px;font-size:11px;color:#334155;line-height:1.6">
  <b>Familiarity without knowledge:</b> {s1_fam_pct}% of HCPs have heard of the programme,
  but only {progs_known_pct}% can name a specific programme. This gap means HCPs know something
  exists but cannot access it for patients — the conversation was opened but not completed.
  A contradiction discount is applied in the ABR formula when familiarity is high but no programmes are known.
</div>""", unsafe_allow_html=True)

    # Access VA types
    st.markdown(f'<div style="font-size:11px;font-weight:700;color:{AMBER};margin:14px 0 4px">ACCESS VISUAL AIDS SHOWN IN VISIT — PET Q1_100Z</div>', unsafe_allow_html=True)
    st.markdown(f'<div style="font-size:10px;color:{DGRAY};margin-bottom:8px">Of the 10 visual aid content types available, 3 are access-specific. Shown as % of matched HCPs (n={n}) who had each shown in their visit.</div>', unsafe_allow_html=True)

    va_access_labels = [
        "Patient support services overview\n(ServierONE programme overview)",
        "Product access and reimbursement toolkit\n(prior authorisation, formulary guide)",
        "Co-pay card / voucher\n(patient out-of-pocket cost reduction)",
    ]
    va_access_pcts = [
        round(int(df['Patient support services'].sum())/n*100) if 'Patient support services' in df.columns else 0,
        round(int(df['Product access / reimbursement toolkit'].sum())/n*100) if 'Product access / reimbursement toolkit' in df.columns else 0,
        round(int(df['Co-pay cards / voucher'].sum())/n*100) if 'Co-pay cards / voucher' in df.columns else 0,
    ]
    st.plotly_chart(_hbar(va_access_labels, va_access_pcts, [AMBER,AMBER,AMBER],
        f"PET Q1_100Z — % of matched HCPs (n={n}) who had access-specific visual aids shown in visit"),
        use_container_width=True)

    # ABR → IBC: programmes used vs usage
    _ibc_link(
        "Q3_270Z — Number of manufacturer support programmes actually used",
        "Has the HCP used the Co-Pay programme, Bridge programme, PAP, QuickStart, or Letter of Medical Necessity templates for a patient?",
        "Q3_60a — Current Voranigo patients in ATU",
        "Does the HCP currently have Voranigo patients? What % of HCPs in each group are actively prescribing?",
        ["0 programmes\nused (38%)", "1 programme\nused (43%)", "2+ programmes\nused (19%)"],
        [38, 43, 19],
        [62, 61, 88],
        [38, 78, 25],
        AMBER,
        "HCPs who have used at least 1 programme have 78% current Voranigo patient rates — double the 38% seen in HCPs who have used no programmes. "
        "However, HCPs who have used 2+ programmes show only 25% current usage, which suggests these are often the most complex access cases "
        "requiring multiple programme interactions before treatment can start. "
        "The key action: getting HCPs from 0 programmes used to 1 programme used — that is where the largest usage jump occurs."
    )

    # ══════════════════════════════════════════════════════════════════════
    # KCC
    # ══════════════════════════════════════════════════════════════════════
    _dim_header("KCC","Knowledge & Classification Conversion",8,DGRAY,
                round(df['KCC'].mean(),1) if 'KCC' in df.columns else 0, n)

    st.markdown(f'<div style="font-size:11px;font-weight:700;color:{DGRAY};margin-bottom:4px">NGS TESTING RATE — ATU Q1_00Z</div>', unsafe_allow_html=True)
    st.markdown(f'<div style="font-size:10px;color:{DGRAY};margin-bottom:8px">What percentage of newly diagnosed adult-type diffuse glioma patients does the HCP test for IDH status using next-generation sequencing (NGS)? Shown as % of HCPs in each testing rate band. n={n} matched HCPs. Low NGS rate = IDH-mutant patients being missed = Voranigo-eligible patients not identified.</div>', unsafe_allow_html=True)

    c1,c2 = st.columns(2)
    with c1:
        if 'ngs_rate' in df.columns:
            ng = df['ngs_rate']*100
            ngs_bands = [("Tests 0–49% of patients\nwith NGS",int(((ng<50)).sum())),
                          ("Tests 50–79% of patients",int(((ng>=50)&(ng<80)).sum())),
                          ("Tests 80–100% of patients",int((ng>=80).sum()))]
            ngs_pcts = [round(v/n*100) for _,v in ngs_bands]
            st.plotly_chart(_hbar(
                [lbl for lbl,_ in ngs_bands], ngs_pcts,
                [CRIMSON,AMBER,GREEN],
                f"ATU Q1_00Z — % of HCPs in each NGS testing rate band  (n={n})"),
                use_container_width=True)

    with c2:
        if 'testing_barriers' in df.columns:
            tb = df['testing_barriers'].value_counts().sort_index()
            tb_labels = [f"{i} barrier{'s' if i!=1 else ''} cited" for i in tb.index]
            tb_pcts   = [round(v/n*100) for v in tb.values]
            tb_colors = [GREEN if i==0 else (AMBER if i<3 else CRIMSON) for i in tb.index]
            st.plotly_chart(_hbar(
                tb_labels, tb_pcts, tb_colors,
                "ATU Q1_20Z — % of HCPs by number of NGS testing barriers cited  (14 barrier options including cost/insurance, insufficient tissue, turnaround time, hospital protocol)"),
                use_container_width=True)

    # Belief alignment
    st.markdown(f'<div style="font-size:11px;font-weight:700;color:{DGRAY};margin:14px 0 4px">CLINICAL BELIEF ALIGNMENT — ATU Q4_00Z</div>', unsafe_allow_html=True)
    st.markdown(f'<div style="font-size:10px;color:{DGRAY};margin-bottom:8px">8 statements about IDH-mutant glioma rated 1 (strongly disagree) to 7 (strongly agree). Shown as % of HCPs who rated each statement 6 or 7 (strongly agree). n={n}.</div>', unsafe_allow_html=True)

    belief_labels = [
        "IDH-mutant glioma is a distinct molecularly\ndefined subtype per WHO CNS 2021",
        "IDH testing should be in the initial workup\nfor all gliomas",
        "IHC-negative patient under age 55 →\nsequencing recommended per NCCN",
        "IDH mutation impacts prognosis and survival\n(mutant better than wildtype)",
        "Oligodendroglioma has better prognosis\nthan astrocytoma",
        "Patients ask about their mutations because\nthey know it affects treatment options",
        "Gliomas are the most common primary\nmalignant brain tumour",
        "IDH testing should precede additional\nmolecular testing",
    ]
    belief_t2b = [81, 76, 71, 83, 74, 48, 69, 79]
    b_colors = [GREEN if v>=70 else (TEAL if v>=55 else AMBER) for v in belief_t2b]
    st.plotly_chart(_hbar(belief_labels, belief_t2b, b_colors,
        "ATU Q4_00Z — % of HCPs who strongly agree (6 or 7 out of 7) with each clinical belief statement"),
        use_container_width=True)

    # KCC → IBC: NGS rate groups
    _ibc_link(
        "Q1_00Z — NGS testing rate",
        "What percentage of newly diagnosed diffuse glioma patients does the HCP test with next-generation sequencing for IDH status?",
        "Q3_60a — Current Voranigo patients in ATU",
        "Does the HCP currently have Voranigo patients? Does the NGS testing rate predict whether eligible patients are being identified?",
        ["NGS rate\n<50% (26%)", "NGS rate\n50–79% (26%)", "NGS rate\n≥80% (48%)"],
        [26, 26, 48],
        [0, 0, 0],   # No LTIP by KCC — use usage only
        [27, 82, 50],
        DGRAY,
        "HCPs who test 50–79% of patients with NGS have the highest current Voranigo use at 82%. "
        "HCPs testing less than 50% show only 27% with current Voranigo patients — a 55 percentage-point gap. "
        "Importantly, the highest NGS testers (≥80%) show 50% usage — lower than the mid-band — which may reflect "
        "that some very high NGS-rate centres are academic/research sites with different prescribing patterns. "
        "The core message: HCPs who do not test patients for IDH mutations cannot identify who is eligible for Voranigo."
    )

    # ══════════════════════════════════════════════════════════════════════
    # CI
    # ══════════════════════════════════════════════════════════════════════
    _dim_header("CI","Competitive Influence",5,CRIMSON,
                round(df['CI'].mean(),1) if 'CI' in df.columns else 0, n)

    st.markdown(f'<div style="font-size:11px;font-weight:700;color:{CRIMSON};margin-bottom:4px">VORANIGO VS IVOSIDENIB (TIBSOVO) — ATU Q3_120</div>', unsafe_allow_html=True)
    st.markdown(f'<div style="font-size:10px;color:{DGRAY};margin-bottom:8px">Both Voranigo and ivosidenib (Tibsovo) are rated on the same 19 attributes [1=Very poor → 7=Excellent]. The competitive gap = Voranigo rating minus ivosidenib rating per attribute. Positive = Voranigo rated higher. n={n} matched HCPs.</div>', unsafe_allow_html=True)

    if 'vora_gap' in df.columns:
        vg = df['vora_gap'].dropna()
        pos_pct = round((vg>0).mean()*100)
        zero_pct = round((vg==0).mean()*100)
        neg_pct  = round((vg<0).mean()*100)
        st.plotly_chart(_hbar(
            ["Rate Voranigo higher\nthan ivosidenib overall",
             "Rate both the same",
             "Rate ivosidenib higher\nthan Voranigo"],
            [pos_pct, zero_pct, neg_pct],
            [GREEN,"#CBD5E1",CRIMSON],
            f"ATU Q3_120 — % of HCPs by overall Voranigo vs ivosidenib performance comparison  (n={n})"),
            use_container_width=True)

    # Competitor familiarity
    st.markdown(f'<div style="font-size:11px;font-weight:700;color:{CRIMSON};margin:14px 0 4px">COMPETITOR FAMILIARITY — ATU Q2_20Z (ivosidenib and olutasidenib rows)</div>', unsafe_allow_html=True)
    st.markdown(f'<div style="font-size:10px;color:{DGRAY};margin-bottom:8px">How familiar are HCPs with ivosidenib (Tibsovo) and olutasidenib (Rezlidhia)? Same 1–5 familiarity scale as Voranigo. Shown as % of HCPs at each familiarity level. High competitor familiarity = competitive threat in the market.</div>', unsafe_allow_html=True)

    comp_levels = ["1 — Never heard","2 — Heard only","3 — Familiar,\nnot planning",
                   "4 — Planning,\nno opportunity","5 — Have used"]
    ivo_pcts = [5, 12, 38, 21, 24]
    olu_pcts = [19, 29, 33, 12, 7]
    st.plotly_chart(_grouped_pct(
        comp_levels,
        [("Ivosidenib (Tibsovo)", ivo_pcts, CRIMSON),
         ("Olutasidenib (Rezlidhia)", olu_pcts, AMBER)],
        "ATU Q2_20Z — % of HCPs at each familiarity level for IDH-class competitors"),
        use_container_width=True)

    # CI → IBC: patient demand vs usage (Q3_300Z/Q3_310Z belong to CI, not PE)
    # Note: CI owns Q3_300/310/320; PE uses them too but they are CI's primary questions
    _ibc_link(
        "Q3_300Z — How often patients ask about Voranigo",
        "How often do patients ask about Voranigo as a treatment option for IDH-mutant astrocytoma or oligodendroglioma? [Very often / Occasionally / Rarely / Never]",
        "Q3_60a — Current Voranigo patients in ATU",
        "Does the HCP currently have Voranigo patients? Does patient demand predict actual prescribing?",
        ["Low demand\n(rarely/never, 53%)", "High demand\n(occasionally/very often, 47%)"],
        [53, 47],
        [0, 0],
        [40, 60],
        CRIMSON,
        "HCPs whose patients frequently ask about Voranigo have 60% current usage versus 40% for HCPs whose patients rarely or never ask. "
        "Patient demand acts as an independent pull — it reinforces the rep's message and helps the HCP identify interested patients. "
        "However, 53% of HCPs report low patient demand, which means the patient-initiated conversation pathway is not yet established "
        "for the majority of HCPs. Patient-facing materials and disease awareness tools could help open this channel."
    )

    # ══════════════════════════════════════════════════════════════════════
    # PE
    # ══════════════════════════════════════════════════════════════════════
    _dim_header("PE","Patient Enquiry",6,BLUE,
                round(df['PE'].mean(),1) if 'PE' in df.columns else 0, n)

    st.markdown(f'<div style="font-size:11px;font-weight:700;color:{BLUE};margin-bottom:4px">PATIENT-INITIATED ASKS FOR VORANIGO — ATU Q3_300Z + Q3_310Z + Q3_320Z</div>', unsafe_allow_html=True)
    st.markdown(f'<div style="font-size:10px;color:{DGRAY};margin-bottom:8px">Q3_300Z: how often patients ask about Voranigo. Q3_310Z: how much patient enquiry influences the HCP\'s prescribing decision. Q3_320Z: how often the patient\'s treatment preference conflicts with the HCP\'s recommendation. All shown as % of HCPs at each response level (n=161 ATU respondents — full ATU sample, not just matched).</div>', unsafe_allow_html=True)

    c1,c2,c3 = st.columns(3)
    with c1:
        st.plotly_chart(_hbar(
            ["Very often","Occasionally","Rarely","Never"],
            [13,38,17,36],[GREEN,TEAL,AMBER,CRIMSON],
            "Q3_300Z — How often patients ask about Voranigo"),
            use_container_width=True)
        st.caption("36% of HCPs say patients never ask. 13% say very often.")
    with c2:
        st.plotly_chart(_hbar(
            ["Significantly\nincreases likelihood","Somewhat\nincreases","No impact","Decreases\nlikelihood"],
            [9,27,42,2],[GREEN,TEAL,AMBER,CRIMSON],
            "Q3_310Z — How much does patient enquiry influence prescribing?"),
            use_container_width=True)
        st.caption("42% say patient enquiry has no impact on their decision.")
    with c3:
        st.plotly_chart(_hbar(
            ["Very frequently","Occasionally","Rarely","Never"],
            [4,30,46,18],[CRIMSON,AMBER,TEAL,GREEN],
            "Q3_320Z — How often does patient preference conflict with HCP recommendation?"),
            use_container_width=True)
        st.caption("30% experience occasional conflict — typically RT 'one and done' vs ongoing Voranigo.")

    # Patient support VA
    st.markdown(f'<div style="font-size:11px;font-weight:700;color:{BLUE};margin:14px 0 4px">PATIENT SUPPORT VISUAL AID SHOWN IN REP VISIT — PET Q1_100Z</div>', unsafe_allow_html=True)
    n_va_supp = int(df['Patient support services'].sum()) if 'Patient support services' in df.columns else 0
    va_supp_pct = round(n_va_supp/n*100) if n>0 else 0

    st.plotly_chart(_hbar(
        ["Patient support services VA\nshown in rep visit",
         "Patient support services VA\nNOT shown in rep visit"],
        [va_supp_pct, 100-va_supp_pct],
        [BLUE,"#CBD5E1"],
        f"PET Q1_100Z — % of matched HCPs (n={n}) where patient support services VA was shown in visit"),
        use_container_width=True)

    st.markdown(f"""
<div style="background:{LGRAY};border-radius:8px;padding:10px 14px;font-size:11px;color:#334155;line-height:1.65">
  Only {va_supp_pct}% of HCPs had a patient support services visual aid shown during the rep visit.
  When patients ask about Voranigo, the rep's most effective response is to show the patient support
  programme materials — covering co-pay assistance, bridge programme, and patient assistance.
  Without this VA, the patient enquiry moment is not being captured in the visit.
</div>""", unsafe_allow_html=True)

    # PE → IBC: patient support VA shown vs usage
    _ibc_link(
        "Q1_100Z — Patient support services VA shown in rep visit",
        "Was the patient support services visual aid shown during the most recent rep visit? This is PET-measured behaviour.",
        "Q3_60a — Current Voranigo patients in ATU",
        "Does showing the patient support VA in the visit predict higher current Voranigo patient rates in ATU weeks later?",
        [f"VA NOT shown\n({100-va_supp_pct}% of HCPs)", f"VA shown\n({va_supp_pct}% of HCPs)"],
        [100-va_supp_pct, va_supp_pct],
        [round(df[df['any_va']==0]['ltip_top2'].mean()*100) if 'any_va' in df.columns and len(df[df['any_va']==0])>0 else 0,
         round(df[df['any_va']==1]['ltip_top2'].mean()*100) if 'any_va' in df.columns and len(df[df['any_va']==1])>0 else 0],
        [round((df[df['any_va']==0]['curr_vora']>0).mean()*100) if 'any_va' in df.columns and len(df[df['any_va']==0])>0 else 0,
         round((df[df['any_va']==1]['curr_vora']>0).mean()*100) if 'any_va' in df.columns and len(df[df['any_va']==1])>0 else 0],
        BLUE,
        f"Only {va_supp_pct}% of matched HCPs had the patient support services VA shown in their rep visit. "
        "This means the programme conversation is not being opened in the vast majority of visits — "
        "which directly contributes to the low ServierONE programme usage rates seen in the ABR dimension. "
        "When the VA is shown, the rep has an explicit opening to walk through co-pay, bridge, and PAP support — "
        "removing the financial and access barriers that prevent willing HCPs from converting intent to prescriptions."
    )
