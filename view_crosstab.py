"""
Tab 6 — Interaction vs No Interaction Cross-Tab View
Loads from raw-data-export CSV uploaded via sidebar.
3 data captures + additional quantitative metrics.
Conditional formatting throughout.
"""
import streamlit as st
import pandas as pd, numpy as np, re
import plotly.graph_objects as go

TEAL="#0F4C5C"; NAVY="#1E293B"; CRIMSON="#832232"; AMBER="#B8860B"; GREEN="#15803D"
PURPLE="#7C3AED"; BLUE="#0369A1"; LGRAY="#F8FAFC"; MGRAY="#E2E8F0"; DGRAY="#64748B"
INT_COL = 'Interaction vs no interaction Q1+Q2 ATU (Q4 to Q2 PET) (PET before ATU)'

BRAND = {
    'B1':'Voranigo','B2':'Tibsovo (ivosidenib)','B3':'Temozolomide',
    'B4':'PCV regimen','B5':'Bevacizumab','B6':'CCNU (lomustine)',
    'B7':'BCNU (carmustine)','B8':'Radiation therapy',
    'B9':'Active observation','B10':'TMZ + radiation','B11':'Other','B12':'None'
}
PT_TYPES = {
    1:'Gr2 Astrocytoma GTR IDH-mut',   2:'Gr2 Astrocytoma STR IDH-mut',
    3:'Gr2 Oligodendroglioma GTR',      4:'Gr2 Oligodendroglioma STR',
    5:'Gr3 Astrocytoma IDH-mut',        6:'Gr3 Oligodendroglioma',
    7:'Gr3 Astrocytoma IDH-wt',         8:'Gr4 GBM IDH-mut',
    9:'Gr4 GBM IDH-wt',                 10:'Recurrent IDH-mut glioma',
    11:'Recurrent IDH-wt glioma',       12:'Other brain tumour',
}
ATTR = {
    'B1':'Prolonged PFS','B2':'Prolonged OS','B3':'Tumour volume reduction',
    'B4':'Low Grade 3-4 AEs','B5':'Low hepatic toxicity','B6':'Low haematological tox',
    'B7':'Low neurotoxicity','B8':'Low hypermutation risk','B9':'LFT monitoring manageable',
    'B10':'Good patient QoL','B11':'Affordable','B12':'High quality pt services',
    'B13':'Easy to prescribe','B14':'Convenient route (oral)','B15':'Low long-term SEs',
    'B16':'Preserve fertility','B17':'Overall Vora performance',
    'B18':'Overall clinical benefit','B19':'Overall tolerability',
}
FAM_LABELS = {1:'Never heard',2:'Heard only',3:'Familiar',4:'Planning — no opp yet',5:'Have used'}

def _parse_section(lines, start):
    m = re.search(r'Question code: ([^,\n]+)', lines[start])
    qcode = m.group(1).strip() if m else ''
    col_headers, data_rows = None, []
    for i in range(start+1, min(start+400, len(lines))):
        l = lines[i].strip()
        if not l: continue
        if l.startswith('Project id:') or l.startswith('Multiple Question'): break
        parts = [p.strip().strip('"') for p in l.split(',')]
        if parts[0] in ('users_wave_id','Id','id','ID'):
            col_headers = parts; continue
        if col_headers and len(parts) >= len(col_headers)-1:
            try: int(parts[0]); data_rows.append(parts[:len(col_headers)])
            except: pass
    if not col_headers or not data_rows: return qcode, None
    df = pd.DataFrame(data_rows, columns=col_headers[:len(data_rows[0])])
    return qcode, df

@st.cache_data(show_spinner="Parsing cross-tab data…")
def load_csv(csv_bytes):
    lines = csv_bytes.decode('utf-8-sig').splitlines()
    sections = {}
    for i, line in enumerate(lines):
        if line.strip().startswith('Project id:'):
            m = re.search(r'Question code: ([^,\n]+)', line)
            qc = m.group(1).strip() if m else ''
            if qc and qc not in sections:
                sections[qc] = i
    parsed = {}
    want = (['Q2_20Z','Q3_110Z','Q3_120Z','Q3_300Z','Q3_310Z','Q3_320Z',
             'Q1_00Z','Q1_20Z','Q1_60Z','Q1_80Z'] +
            [f'Q3_60Z_{i}' for i in range(1,13)] +
            [f'VQ_Q3_60Z_{i}' for i in range(1,13)])
    for qc in want:
        if qc in sections:
            _, df = _parse_section(lines, sections[qc])
            if df is not None: parsed[qc] = df
    return parsed

def _int_noint(df):
    if df is None or INT_COL not in df.columns: return None, None
    return df[df[INT_COL]=='Interaction reported'], df[df[INT_COL]=='No Interaction']

# ── Conditional formatting helper ────────────────────────────────────────
def _cf_color(val_int, val_noi, higher_is_better=True):
    """Return (int_bg, noi_bg) hex fill colors based on which is higher."""
    if val_int is None or val_noi is None: return "#FFFFFF","#FFFFFF"
    diff = val_int - val_noi
    if abs(diff) < 2: return "#FFFBF0","#FFFBF0"   # near-equal: light amber
    if higher_is_better:
        int_bg = "#DCFCE7" if diff > 0 else "#FEE2E2"
        noi_bg = "#FEE2E2" if diff > 0 else "#DCFCE7"
    else:
        int_bg = "#FEE2E2" if diff > 0 else "#DCFCE7"
        noi_bg = "#DCFCE7" if diff > 0 else "#FEE2E2"
    return int_bg, noi_bg

def _cf_table(rows, title, note=""):
    """rows = list of (label, int_val, noi_val, higher_is_better)"""
    n_int = rows[0][1] if rows else "—"
    n_noi = rows[0][2] if rows else "—"
    header = f"""
<div style="font-size:11px;font-weight:700;color:{NAVY};margin:14px 0 6px">{title}</div>
<table style="width:100%;border-collapse:collapse;font-family:Inter,sans-serif;font-size:11px">
  <thead>
    <tr style="background:{NAVY};color:white">
      <th style="padding:7px 10px;text-align:left;width:55%">Metric</th>
      <th style="padding:7px 10px;text-align:center">Interaction<br><span style="font-size:9px;font-weight:400">n={rows[0][1] if isinstance(rows[0][1],str) else '—'}</span></th>
      <th style="padding:7px 10px;text-align:center">No Interaction<br><span style="font-size:9px;font-weight:400">n={rows[0][2] if isinstance(rows[0][2],str) else '—'}</span></th>
      <th style="padding:7px 10px;text-align:center">Δ</th>
    </tr>
  </thead><tbody>"""
    body = ""
    for label, vi, vn, hib in rows[1:]:
        try:
            vi_f, vn_f = float(vi), float(vn)
            ib, nb = _cf_color(vi_f, vn_f, hib)
            diff = vi_f - vn_f
            diff_str = f"<b style='color:{'#15803D' if diff>2 else '#991B1B' if diff<-2 else '#B45309'}'>{diff:+.0f}pp</b>"
            vi_str = f"{vi_f:.0f}%"
            vn_str = f"{vn_f:.0f}%"
        except:
            ib = nb = "#F8FAFC"
            diff_str = "—"; vi_str = str(vi); vn_str = str(vn)
        body += f"""
    <tr style="border-bottom:1px solid {MGRAY}">
      <td style="padding:6px 10px;color:#334155">{label}</td>
      <td style="padding:6px 10px;text-align:center;background:{ib};font-weight:700">{vi_str}</td>
      <td style="padding:6px 10px;text-align:center;background:{nb};font-weight:700">{vn_str}</td>
      <td style="padding:6px 10px;text-align:center">{diff_str}</td>
    </tr>"""
    st.markdown(header + body + "</tbody></table>", unsafe_allow_html=True)
    if note:
        st.caption(note)

def _grouped_bar(cats, int_vals, noi_vals, title, y_title="% of HCPs"):
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Interaction (n=52)", x=cats, y=int_vals,
                         marker_color=TEAL, text=[f"{v}%" for v in int_vals],
                         textposition='outside', textfont=dict(size=10)))
    fig.add_trace(go.Bar(name="No Interaction (n=36)", x=cats, y=noi_vals,
                         marker_color=CRIMSON, opacity=0.8,
                         text=[f"{v}%" for v in noi_vals],
                         textposition='outside', textfont=dict(size=10)))
    fig.update_layout(
        barmode='group', height=300,
        title=dict(text=title, font=dict(size=12,family="DM Serif Display",color="#0F172A")),
        plot_bgcolor="white", paper_bgcolor="white", font=dict(family="Inter",size=10),
        yaxis=dict(title=y_title, showgrid=True, gridcolor="#F1F5F9", range=[0,110]),
        legend=dict(orientation="h",y=-0.35,font=dict(size=9)),
        margin=dict(l=0,r=0,t=36,b=0),
    )
    return fig

def render(eng, hcps, filter_bar=None):
    st.markdown(f"""
<div style="margin-bottom:16px">
  <div style="font-size:9px;text-transform:uppercase;letter-spacing:.22em;color:{DGRAY};font-weight:600">
    INTERACTION vs NO INTERACTION</div>
  <h1 style="font-family:'DM Serif Display',serif;font-size:36px;font-weight:300;
       color:#0F172A;line-height:1.1;margin-bottom:8px">
    Does a Servier rep visit make a difference?</h1>
  <p style="font-size:12px;color:#475569;max-width:700px;line-height:1.65">
    Comparing ATU responses from HCPs who had a rep interaction (n=52) versus those who had no interaction (n=36).
    <b style="color:{GREEN}">Green = interaction group higher</b> · 
    <b style="color:{CRIMSON}">Red = no-interaction group higher</b> ·
    <b style="color:{AMBER}">Amber = within 2pp</b>. Upload the raw data export CSV to enable this view.
  </p>
</div>""", unsafe_allow_html=True)

    # ── CSV upload ────────────────────────────────────────────────────────
    csv_file = st.sidebar.file_uploader("📁 Raw Data Export CSV", type=['csv'],
                                         key="crosstab_csv")
    if csv_file is None:
        st.info("Upload the ZoomRx raw data export CSV via the sidebar to load this view. "
                "The file contains question-level data with Interaction vs No Interaction segmentation.")
        return

    parsed = load_csv(csv_file.read())
    if not parsed:
        st.error("Could not parse the CSV. Please check the file format."); return

    n_int, n_noi = 52, 36   # from full sample

    # ══════════════════════════════════════════════════════════════════════
    # DATA CAPTURE 1 — AWARENESS & FAMILIARITY
    # ══════════════════════════════════════════════════════════════════════
    st.markdown(f'<div style="font-family:\'DM Serif Display\',serif;font-size:24px;color:#0F172A;margin:20px 0 12px">Data Capture 1 — Awareness and Familiarity</div>', unsafe_allow_html=True)
    st.markdown(f'<div style="font-size:10px;color:{DGRAY};margin-bottom:10px">Source: ATU Q2_20Z — Voranigo familiarity 1–5 scale (1=Never heard → 5=Have used). Shown as % of HCPs at each level. Interaction n=52 · No Interaction n=36.</div>', unsafe_allow_html=True)

    q220 = parsed.get('Q2_20Z')
    if q220 is not None:
        INT, NOI = _int_noint(q220)
        c1, c2 = st.columns(2)
        for col, grp, name, color in [(c1,INT,"Interaction (n=52)",TEAL),
                                       (c2,NOI,"No Interaction (n=36)",CRIMSON)]:
            with col:
                vals = pd.to_numeric(grp['Q2_20Z_A1'], errors='coerce').dropna()
                pcts = [round((vals==v).mean()*100) for v in range(1,6)]
                labels = [FAM_LABELS[v] for v in range(1,6)]
                bar_clrs = [CRIMSON,CRIMSON,AMBER,TEAL,GREEN]
                fig = go.Figure(go.Bar(
                    x=labels, y=pcts, marker_color=bar_clrs,
                    text=[f"{p}%" for p in pcts],
                    textposition='outside', textfont=dict(size=11,color='#0F172A'),
                ))
                fig.update_layout(
                    height=260,
                    title=dict(text=f"Voranigo familiarity — {name}",
                               font=dict(size=12,family="DM Serif Display",color="#0F172A")),
                    plot_bgcolor="white", paper_bgcolor="white",
                    font=dict(family="Inter",size=10),
                    yaxis=dict(range=[0,110],showgrid=True,gridcolor="#F1F5F9",title="% of HCPs"),
                    margin=dict(l=0,r=0,t=36,b=0), showlegend=False,
                )
                st.plotly_chart(fig, use_container_width=True)

        # Conditional formatting table
        INT_v = pd.to_numeric(INT['Q2_20Z_A1'],errors='coerce').dropna()
        NOI_v = pd.to_numeric(NOI['Q2_20Z_A1'],errors='coerce').dropna()
        rows_fam = [
            ("BASE n", str(len(INT)), str(len(NOI)), True),
            ("Have used Voranigo (level 5)", round((INT_v==5).mean()*100), round((NOI_v==5).mean()*100), True),
            ("Planning to use — not yet had opp (level 4)", round((INT_v==4).mean()*100), round((NOI_v==4).mean()*100), True),
            ("Familiar but not planning (level 3)", round((INT_v==3).mean()*100), round((NOI_v==3).mean()*100), False),
            ("Heard only / never heard (level 1–2)", round(((INT_v<=2)).mean()*100), round(((NOI_v<=2)).mean()*100), False),
            ("T2B — planning or have used (level 4–5)", round((INT_v>=4).mean()*100), round((NOI_v>=4).mean()*100), True),
        ]
        _cf_table(rows_fam, "Q2_20Z — Voranigo familiarity % by interaction status",
                  "Green = interaction group more likely to be at that level (higher is better for 4/5, lower is better for 1/2/3)")

        # Competitors
        st.markdown(f'<div style="font-size:11px;font-weight:700;color:{TEAL};margin:16px 0 6px">Competitor familiarity comparison — Tibsovo, Olutasidenib, Temozolomide (Q2_20Z A2–A4)</div>', unsafe_allow_html=True)
        comp_map = {'Q2_20Z_A2':'Tibsovo (ivosidenib)','Q2_20Z_A3':'Olutasidenib (Rezlidhia)','Q2_20Z_A4':'Temozolomide'}
        comp_rows = [("BASE n", str(len(INT)), str(len(NOI)), True)]
        for col_name, drug in comp_map.items():
            if col_name in INT.columns:
                iv = pd.to_numeric(INT[col_name],errors='coerce').dropna()
                nv = pd.to_numeric(NOI[col_name],errors='coerce').dropna()
                comp_rows.append((f"{drug} — T2B (4–5)", round((iv>=4).mean()*100), round((nv>=4).mean()*100), False))
                comp_rows.append((f"{drug} — Have used (5)", round((iv==5).mean()*100), round((nv==5).mean()*100), False))
        _cf_table(comp_rows, "Competitor familiarity T2B — interaction vs no interaction (lower = better for Voranigo)")

    # ══════════════════════════════════════════════════════════════════════
    # DATA CAPTURE 2 — PATIENT SHARE (CURRENT + FUTURE)
    # ══════════════════════════════════════════════════════════════════════
    st.markdown(f'<div style="font-family:\'DM Serif Display\',serif;font-size:24px;color:#0F172A;margin:24px 0 10px">Data Capture 2 — Patient Share by Treatment</div>', unsafe_allow_html=True)
    st.markdown(f'<div style="font-size:10px;color:{DGRAY};margin-bottom:10px">Source: VQ_Q3_60Z_1–12 (future share — out of 10 next patients). Share % = brand patients ÷ total patients across all brands for that patient type × 100. Each patient type sums to 100%. Select a patient type below.</div>', unsafe_allow_html=True)

    # Patient type selector
    pt_sel = st.selectbox("Select patient type", options=list(PT_TYPES.keys()),
                           format_func=lambda x: PT_TYPES[x], key="pt_type_sel")

    for pfx, label in [('VQ_Q3_60Z_','Future share (next 10 patients — Q3_60Z A2)'),
                        ('Q3_60Z_','Current patients (actual count)')]:
        qc = f'{pfx}{pt_sel}'
        df_pt = parsed.get(qc)
        if df_pt is None: continue
        INT, NOI = _int_noint(df_pt)
        if INT is None: continue

        st.markdown(f'<div style="font-size:11px;font-weight:700;color:{NAVY};margin:12px 0 4px">{label} — {PT_TYPES[pt_sel]}</div>', unsafe_allow_html=True)

        # Get brand columns
        if pfx == 'VQ_Q3_60Z_':
            brand_cols = [c for c in df_pt.columns if re.search(r'_A2_B(\d+)$', c)]
            bkey = lambda c: re.search(r'_A2_B(\d+)$', c).group(1)
        else:
            brand_cols = [c for c in df_pt.columns if re.search(r'_B(\d+)_A1$', c)]
            bkey = lambda c: re.search(r'_B(\d+)_A1$', c).group(1)

        def get_shares(grp):
            totals = {BRAND.get(f'B{bkey(c)}',f'B{bkey(c)}'): 
                      pd.to_numeric(grp[c],errors='coerce').fillna(0).sum()
                      for c in brand_cols if c in grp.columns}
            total = sum(totals.values())
            if total == 0: return {}
            return {k: round(v/total*100,1) for k,v in totals.items() if v>0}

        int_shares = get_shares(INT)
        noi_shares = get_shares(NOI)
        all_brands = sorted(set(list(int_shares.keys())+list(noi_shares.keys())))

        # Stacked bar
        fig = go.Figure()
        BCOLORS = {'Voranigo':GREEN,'Tibsovo (ivosidenib)':CRIMSON,'Temozolomide':NAVY,
                   'Active observation':TEAL,'PCV regimen':PURPLE,'Radiation therapy':AMBER,
                   'BCNU (carmustine)':'#94A3B8','CCNU (lomustine)':'#64748B',
                   'Bevacizumab':'#CBD5E1','TMZ + radiation':'#475569','None':'#E2E8F0'}
        all_brands = [b[:30]+'…' if len(b)>30 else b for b in all_brands]
        int_shares = {(k[:30]+'…' if len(k)>30 else k):v for k,v in int_shares.items()}
        noi_shares = {(k[:30]+'…' if len(k)>30 else k):v for k,v in noi_shares.items()}
        for brand in all_brands:
            iv = int_shares.get(brand,0); nv = noi_shares.get(brand,0)
            fig.add_trace(go.Bar(
                name=brand, x=["Interaction","No Interaction"],
                y=[iv, nv],
                marker_color=BCOLORS.get(brand,'#94A3B8'),
                text=[f"{iv:.0f}%" if iv>3 else "", f"{nv:.0f}%" if nv>3 else ""],
                textposition='inside', textfont=dict(size=10,color='white'),
            ))
        fig.update_layout(
            barmode='stack', height=300,
            title=dict(text=f"Treatment share % — {PT_TYPES[pt_sel]} · {label}",
                       font=dict(size=11,family="DM Serif Display",color="#0F172A")),
            plot_bgcolor="white", paper_bgcolor="white", font=dict(family="Inter",size=10),
            yaxis=dict(title="% share",showgrid=True,gridcolor="#F1F5F9",range=[0,105]),
            legend=dict(orientation="h",y=-0.4,font=dict(size=9)),
            margin=dict(l=0,r=0,t=36,b=0),
        )
        st.plotly_chart(fig, use_container_width=True)

        # CF table
        rows_share = [("BASE n", str(len(INT)), str(len(NOI)), True)]
        all_brands = [b[:30]+'…' if len(b)>30 else b for b in all_brands]
        int_shares = {(k[:30]+'…' if len(k)>30 else k):v for k,v in int_shares.items()}
        noi_shares = {(k[:30]+'…' if len(k)>30 else k):v for k,v in noi_shares.items()}
        for brand in all_brands:
            iv = int_shares.get(brand,0); nv = noi_shares.get(brand,0)
            is_voranigo = brand == 'Voranigo'
            rows_share.append((f"{brand} share %", iv, nv, is_voranigo))
        _cf_table(rows_share, f"Treatment share % — {label}",
                  "Green = interaction group has higher share. For Voranigo, green = better. For competitors, red = better.")

    # ══════════════════════════════════════════════════════════════════════
    # DATA CAPTURE 3 — IMPORTANCE & PERFORMANCE
    # ══════════════════════════════════════════════════════════════════════
    st.markdown(f'<div style="font-family:\'DM Serif Display\',serif;font-size:24px;color:#0F172A;margin:24px 0 10px">Data Capture 3 — Attribute Importance and Voranigo Performance</div>', unsafe_allow_html=True)
    st.markdown(f'<div style="font-size:10px;color:{DGRAY};margin-bottom:10px">Source: Q3_110Z A1 (adjuvant treatment importance [1–7]) and Q3_120Z A1 (Voranigo performance [1–7]). Top-2 box = rated 6 or 7. All 19 attributes shown ranked by interaction group T2B.</div>', unsafe_allow_html=True)

    q110 = parsed.get('Q3_110Z')
    q120 = parsed.get('Q3_120Z')

    for qdata, q_label, ax in [(q110,"Q3_110Z — Adjuvant treatment importance (T2B ≥6/7)",'A1'),
                                 (q120,"Q3_120Z — Voranigo performance rating (T2B ≥6/7)",'A1')]:
        if qdata is None: continue
        INT, NOI = _int_noint(qdata)
        qpfx = 'Q3_110Z' if 'Q3_110Z' in qdata.columns[11] else 'Q3_120Z'
        qpfx = [c for c in qdata.columns if 'Q3_' in c and '_A1_B1' in c]
        if not qpfx: continue
        qpfx = qpfx[0].split('_A1_B1')[0]

        int_t2b, noi_t2b, labels = [], [], []
        for b in range(1,20):
            col = f'{qpfx}_A1_B{b}'
            if col not in qdata.columns: continue
            attr_name = ATTR.get(f'B{b}',f'B{b}')
            iv = pd.to_numeric(INT[col],errors='coerce').dropna()
            nv = pd.to_numeric(NOI[col],errors='coerce').dropna()
            int_t2b.append(round((iv>=6).mean()*100) if len(iv)>0 else 0)
            noi_t2b.append(round((nv>=6).mean()*100) if len(nv)>0 else 0)
            labels.append(attr_name)

        # Sort by interaction T2B desc
        order = sorted(range(len(int_t2b)), key=lambda i:-int_t2b[i])
        labels_s   = [labels[i] for i in order]
        int_t2b_s  = [int_t2b[i] for i in order]
        noi_t2b_s  = [noi_t2b[i] for i in order]

        # Chart
        fig = go.Figure()
        fig.add_trace(go.Bar(name="Interaction (n=52)", x=int_t2b_s, y=labels_s,
                             orientation='h', marker_color=TEAL,
                             text=[f"{v}%" for v in int_t2b_s],
                             textposition='outside', textfont=dict(size=9)))
        fig.add_trace(go.Bar(name="No Interaction (n=36)", x=noi_t2b_s, y=labels_s,
                             orientation='h', marker_color=CRIMSON, opacity=0.8,
                             text=[f"{v}%" for v in noi_t2b_s],
                             textposition='outside', textfont=dict(size=9)))
        fig.update_layout(
            barmode='group', height=560,
            title=dict(text=q_label, font=dict(size=12,family="DM Serif Display",color="#0F172A")),
            plot_bgcolor="white", paper_bgcolor="white", font=dict(family="Inter",size=10),
            xaxis=dict(range=[0,105],showgrid=True,gridcolor="#F1F5F9",title="% rated 6 or 7 out of 7"),
            yaxis=dict(autorange='reversed',tickfont=dict(size=9)),
            legend=dict(orientation="h",y=-0.12),
            margin=dict(l=4,r=110,t=36,b=8),
        )
        st.plotly_chart(fig, use_container_width=True)

        # CF table
        rows_imp = [("BASE n", str(len(INT)), str(len(NOI)), True)]
        for lbl, iv, nv in zip(labels_s, int_t2b_s, noi_t2b_s):
            rows_imp.append((lbl, iv, nv, True))
        _cf_table(rows_imp, q_label)

    # ══════════════════════════════════════════════════════════════════════
    # ADDITIONAL — PATIENT ENQUIRY, NGS, DISPENSING
    # ══════════════════════════════════════════════════════════════════════
    st.markdown(f'<div style="font-family:\'DM Serif Display\',serif;font-size:24px;color:#0F172A;margin:24px 0 10px">Additional Quantitative Metrics</div>', unsafe_allow_html=True)

    # Q3_300Z / Q3_310Z / Q3_320Z — patient enquiry
    st.markdown(f'<div style="font-size:11px;font-weight:700;color:{BLUE};margin-bottom:6px">Patient Enquiry — Q3_300Z / Q3_310Z / Q3_320Z</div>', unsafe_allow_html=True)

    pe_rows = [("BASE n", str(n_int), str(n_noi), True)]
    pe_map = {
        'Q3_300Z': [
            ('Patients ask: Very often',   lambda v: v=='Very often'),
            ('Patients ask: Occasionally', lambda v: v=='Occasionally'),
            ('Patients ask: Rarely',       lambda v: v=='Rarely'),
            ('Patients ask: Never',        lambda v: v=='Never'),
        ],
        'Q3_310Z': [
            ('Inquiry significantly increases Rx', lambda v: v=='Significantly increases likelihood'),
            ('Inquiry somewhat increases Rx',      lambda v: v=='Somewhat increases likelihood'),
            ('Inquiry has no impact',              lambda v: v=='No Impact'),
        ],
        'Q3_320Z': [
            ('Patient conflict: Very frequently', lambda v: v=='Very Frequently'),
            ('Patient conflict: Occasionally',    lambda v: v=='Occasionally'),
            ('Patient conflict: Rarely',          lambda v: v=='Rarely'),
            ('Patient conflict: Never',           lambda v: v=='Never'),
        ],
    }
    for qc, items in pe_map.items():
        df_q = parsed.get(qc)
        if df_q is None: continue
        INT, NOI = _int_noint(df_q)
        for label, fn in items:
            iv = round(INT[qc].apply(fn).mean()*100) if len(INT)>0 else 0
            nv = round(NOI[qc].apply(fn).mean()*100) if len(NOI)>0 else 0
            hib = 'ask: Very often' in label or 'increases' in label or 'Never' in label
            pe_rows.append((label, iv, nv, hib))
    _cf_table(pe_rows, "Patient enquiry — % of HCPs by interaction status",
              "Green = interaction group higher. Higher 'Very often' / 'Significantly increases' = better for interaction.")

    # Q1_00Z — NGS testing rate
    st.markdown(f'<div style="font-size:11px;font-weight:700;color:{DGRAY};margin:14px 0 6px">NGS Testing — Q1_00Z (% of patients tested with NGS, A2 = IHC + NGS, A4 = NGS only)</div>', unsafe_allow_html=True)
    q100 = parsed.get('Q1_00Z')
    if q100 is not None:
        INT, NOI = _int_noint(q100)
        ngs_rows = [("BASE n", str(len(INT)), str(len(NOI)), True)]
        for col_suf, label in [('A2','IHC + NGS (combined testing)'),
                                ('A4','NGS only'),
                                ('A1','IHC only (no NGS)')]:
            col = f'Q1_00Z_{col_suf}'
            if col in INT.columns:
                iv = pd.to_numeric(INT[col],errors='coerce').dropna()
                nv = pd.to_numeric(NOI[col],errors='coerce').dropna()
                ngs_rows.append((f"{label} — avg % of patients",
                                  round(iv.mean(),1) if len(iv)>0 else 0,
                                  round(nv.mean(),1) if len(nv)>0 else 0,
                                  col_suf in ('A2','A4')))
        _cf_table(ngs_rows, "NGS testing rate by interaction status")

    # Q1_20Z — testing barriers
    st.markdown(f'<div style="font-size:11px;font-weight:700;color:{DGRAY};margin:14px 0 6px">NGS Testing Barriers — Q1_20Z (% of HCPs citing each barrier, Y/N per item)</div>', unsafe_allow_html=True)
    q120z = parsed.get('Q1_20Z')
    if q120z is not None:
        INT, NOI = _int_noint(q120z)
        barrier_labels = {
            'A1':'Cost / insurance concerns','A2':'NGS results not actionable',
            'A3':'Turnaround time too long','A4':'Patient prefers not to be tested',
            'A5':'Patient prognosis poor','A6':'Insufficient tissue available',
            'A7':'Hospital / institution protocol','A8':'Referred without NGS results',
            'A9':'Other tests used instead','A10':'Alternative molecular methods',
            'A11':'Too resource intensive','A12':'Less reliable','A13':'Referred with testing done',
        }
        barrier_rows = [("BASE n", str(len(INT)), str(len(NOI)), True)]
        for suf, lbl in barrier_labels.items():
            col = f'Q1_20Z_{suf}'
            if col in INT.columns:
                iv = round((INT[col]=='Y').mean()*100) if len(INT)>0 else 0
                nv = round((NOI[col]=='Y').mean()*100) if len(NOI)>0 else 0
                barrier_rows.append((lbl, iv, nv, False))
        barrier_rows.sort(key=lambda x: -(x[1]-x[2]) if isinstance(x[1],(int,float)) else 0)
        _cf_table(barrier_rows[:10], "Top NGS barriers — % citing each (sorted by interaction>no-interaction gap)",
                  "Green = interaction group LESS likely to cite this barrier (interaction resolved the barrier)")

    # Q1_60Z — insurance denial
    st.markdown(f'<div style="font-size:11px;font-weight:700;color:{DGRAY};margin:14px 0 6px">NGS Insurance Denial — Q1_60Z</div>', unsafe_allow_html=True)
    q160 = parsed.get('Q1_60Z')
    if q160 is not None:
        INT, NOI = _int_noint(q160)
        denial_vals = INT['Q1_60Z'].value_counts(normalize=True)*100
        denial_noi  = NOI['Q1_60Z'].value_counts(normalize=True)*100
        all_opts = sorted(set(list(denial_vals.index)+list(denial_noi.index)))
        denial_rows = [("BASE n", str(len(INT)), str(len(NOI)), True)]
        for opt in all_opts:
            iv = round(denial_vals.get(opt,0),0)
            nv = round(denial_noi.get(opt,0),0)
            hib = 'appeal' in opt.lower() or 'Yes' in opt
            denial_rows.append((opt, iv, nv, hib))
        _cf_table(denial_rows, "Q1_60Z — NGS insurance denial in last 3 months (%)")
