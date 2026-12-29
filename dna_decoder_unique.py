"""FASTA Sequence Analyzer - run with:  streamlit run dna_decoder_unique-v5.py"""
import base64, io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# Standard genetic code, codons ordered T, C, A, G
BASES = "TCAG"
AMINO = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
CODONS = {a + b + c: AMINO[16*i + 4*j + k]
          for i, a in enumerate(BASES) for j, b in enumerate(BASES) for k, c in enumerate(BASES)}
STOPS = ("TAA", "TAG", "TGA")


# 1 + 2: read FASTA, get ID, description, sequence
def parse_fasta(text):
    records, current = [], None
    for line in text.lstrip("\ufeff").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            parts = line[1:].split(maxsplit=1)
            current = {"id": parts[0] if parts else f"seq{len(records)+1}",
                       "description": parts[1] if len(parts) > 1 else "", "seq": ""}
            records.append(current)
        elif current is None:
            raise ValueError("A FASTA file must start with a '>' header line.")
        else:
            current["seq"] += "".join(line.split()).upper()
    return records


# 3: validate
def invalid_letters(seq):
    return sorted(set(seq) - set("ATGC"))


# 4 + 5: length, composition, GC, AT
def stats(seq):
    n = len(seq)
    out = {"Length": n, **{b: seq.count(b) for b in "ATGC"}}
    out["GC %"] = round(100 * (out["G"] + out["C"]) / n, 2) if n else 0
    out["AT %"] = round(100 * (out["A"] + out["T"]) / n, 2) if n else 0
    return out


# 6, 7, 8
def complement(seq):
    return seq.translate(str.maketrans("ATGC", "TACG"))


def reverse_complement(seq):
    return complement(seq)[::-1]


def transcribe(seq):  # input is the coding strand
    return seq.replace("T", "U")


def translate(seq):  # reading frame 1; * marks a stop
    return "".join(CODONS[seq[i:i+3]] for i in range(0, len(seq) - 2, 3))


# 9 + 10: positions start at 1, overlapping matches are counted
def find_motif(seq, motif):
    return [i + 1 for i in range(len(seq) - len(motif) + 1) if motif and seq.startswith(motif, i)]


def start_stop(seq):
    rows = []
    for codon in ("ATG",) + STOPS:
        for pos in find_motif(seq, codon):
            rows.append({"Codon": codon, "Type": "Start" if codon == "ATG" else "Stop",
                         "Position": pos, "Frame": (pos - 1) % 3 + 1})
    return sorted(rows, key=lambda r: r["Position"])


# 11: global alignment (Needleman-Wunsch: match 1, mismatch -1, gap -2)
def align(a, b):
    score = [[-2 * (i + j) if not (i and j) else 0 for j in range(len(b)+1)] for i in range(len(a)+1)]
    for i in range(1, len(a)+1):
        for j in range(1, len(b)+1):
            score[i][j] = max(score[i-1][j-1] + (1 if a[i-1] == b[j-1] else -1),
                              score[i-1][j] - 2, score[i][j-1] - 2)
    i, j, x, y = len(a), len(b), [], []
    while i or j:
        if i and j and score[i][j] == score[i-1][j-1] + (1 if a[i-1] == b[j-1] else -1):
            i, j = i-1, j-1; x.append(a[i]); y.append(b[j])
        elif i and score[i][j] == score[i-1][j] - 2:
            i -= 1; x.append(a[i]); y.append("-")
        else:
            j -= 1; x.append("-"); y.append(b[j])
    x, y = "".join(x[::-1]), "".join(y[::-1])
    identity = 100 * sum(p == q for p, q in zip(x, y)) / len(x) if x else 0
    return x, y, round(identity, 2), score[-1][-1]


# 12: the four charts (soft pastel dashboard palette)
def charts(records):
    ids = [r["id"] for r in records]
    table = [stats(r["seq"]) for r in records]
    figs = {}

    # A=soft sage/mint, T=dusty rose, G=muted peach, C=soft slate-teal
    pastel_palette = ["#9FC5B8", "#E5B4AE", "#E9A98A", "#2C6B74"]

    fig, ax = plt.subplots(facecolor="#FFFFFF")
    ax.set_facecolor("#FAFBFB")
    pd.DataFrame(table, index=ids)[list("ATGC")].plot.bar(ax=ax, color=pastel_palette, edgecolor="#E6ECEC")
    ax.set_title("Nucleotide composition", color="#1E2B2E", fontsize=11, fontweight="bold")
    ax.set_ylabel("Count", color="#1E2B2E")
    ax.tick_params(colors="#4A5A5E")
    ax.grid(True, linestyle="--", alpha=0.45, color="#D8E2E2")
    figs["composition"] = fig

    for key, title, label, bar_color in (
        ("GC %", "GC content comparison", "gc", "#2C6B74"),
        ("AT %", "AT content comparison", "at", "#E9A98A"),
    ):
        fig, ax = plt.subplots(facecolor="#FFFFFF")
        ax.set_facecolor("#FAFBFB")
        ax.bar(ids, [t[key] for t in table], color=bar_color, edgecolor="none")
        ax.set_title(title, color="#1E2B2E", fontsize=11, fontweight="bold")
        ax.set_ylabel(key, color="#1E2B2E")
        ax.set_ylim(0, 100)
        ax.tick_params(colors="#4A5A5E")
        ax.grid(True, linestyle="--", alpha=0.45, color="#D8E2E2")
        figs[label] = fig

    fig, ax = plt.subplots(facecolor="#FFFFFF")
    ax.set_facecolor("#FAFBFB")
    ax.hist([t["Length"] for t in table], bins=min(10, len(table)), edgecolor="white", color="#9FC5B8")
    ax.set_title("Sequence length distribution", color="#1E2B2E", fontsize=11, fontweight="bold")
    ax.set_xlabel("Length (bp)", color="#1E2B2E")
    ax.set_ylabel("Number of sequences", color="#1E2B2E")
    ax.tick_params(colors="#4A5A5E")
    ax.grid(True, linestyle="--", alpha=0.45, color="#D8E2E2")
    figs["length"] = fig

    for f in figs.values():
        for a in f.axes:
            a.tick_params(axis="x", labelrotation=45)
        f.tight_layout()
    return figs


# 13 + report
def summary_table(records, motif=""):
    rows = []
    for r in records:
        s = r["seq"]
        row = {"ID": r["id"], "Description": r["description"], **stats(s),
               "Start codons": sum(c["Type"] == "Start" for c in start_stop(s)),
               "Stop codons": sum(c["Type"] == "Stop" for c in start_stop(s))}
        if motif:
            row["Motif"] = motif
            row["Motif positions"] = " ".join(map(str, find_motif(s, motif)))
        row.update({"Complement": complement(s), "Reverse complement": reverse_complement(s),
                    "RNA": transcribe(s), "Protein": translate(s)})
        rows.append(row)
    return pd.DataFrame(rows)


def text_report(filename, records, motif=""):
    lines = ["FASTA ANALYSIS REPORT", f"File name: {filename}", f"Number of sequences: {len(records)}"]
    for row in summary_table(records, motif).to_dict("records"):
        lines.append("")
        lines += [f"{k}: {v}" for k, v in row.items()]
    if not motif:
        lines += ["", "Motif analysis: no motif entered."]
    return "\n".join(lines)


def html_report(filename, records, motif=""):
    from html import escape
    body = f"<pre style='white-space:pre-wrap;word-break:break-all'>{escape(text_report(filename, records, motif))}</pre><h2>Summary visualizations</h2>"
    for fig in charts(records).values():
        buf = io.BytesIO(); fig.savefig(buf, format="png"); plt.close(fig)
        body += f"<img style='max-width:100%' src='data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}'>"
    return f"<meta charset='utf-8'><title>FASTA report</title>{body}"


# GUI - Clean white dashboard with centered pastel cards matching reference style
COLORS = {"A": "#9FC5B8", "T": "#E5B4AE", "G": "#E9A98A", "C": "#2C6B74"}
STYLE = """<style>
.stApp {
    background: #FFFFFF;
    color: #1E2B2E;
}
.stApp header {
    background: transparent !important;
}
.block-container {
    max-width: 1120px !important;
    padding: 2.2rem clamp(1.2rem, 3vw, 2.8rem) 2.8rem !important;
    margin: 0 auto !important;
}
.stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label {
    color: #1E2B2E;
}
.hero-wrap {
    text-align: center;
    padding: 0.5rem 0 1.4rem 0;
}
.hero-title {
    font-size: clamp(1.9rem, 3.2vw, 2.6rem);
    font-weight: 800;
    color: #1E2B2E;
    letter-spacing: 0.4px;
    margin: 0;
    line-height: 1.2;
}
.hero-sub {
    color: #5C6F73;
    font-size: 0.98rem;
    margin-top: 0.35rem;
}
/* Metric cards with soft pastel tints matching the dashboard screenshot */
[data-testid="stHorizontalBlock"] [data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 16px !important;
    border: 1px solid #EEF2F2 !important;
    padding: 0.9rem 1rem !important;
    box-shadow: 0 2px 8px rgba(30, 43, 46, 0.04);
}
[data-testid="stHorizontalBlock"] > [data-testid="column"]:nth-child(1) [data-testid="stVerticalBlockBorderWrapper"] {
    background: #F4E9E7 !important;
}
[data-testid="stHorizontalBlock"] > [data-testid="column"]:nth-child(2) [data-testid="stVerticalBlockBorderWrapper"] {
    background: #E8F1EF !important;
}
[data-testid="stHorizontalBlock"] > [data-testid="column"]:nth-child(3) [data-testid="stVerticalBlockBorderWrapper"] {
    background: #EDF0F6 !important;
}
[data-testid="stHorizontalBlock"] > [data-testid="column"]:nth-child(4) [data-testid="stVerticalBlockBorderWrapper"] {
    background: #EFF3EC !important;
}
.stApp [data-testid="stMetricLabel"] p {
    color: #556569 !important;
    font-size: 0.85rem !important;
    font-weight: 600 !important;
}
.stApp [data-testid="stMetricValue"] {
    color: #1E2B2E !important;
    font-weight: 800 !important;
}
/* File uploader & Motif input */
.stApp [data-testid="stFileUploader"] section {
    background: #F7F9F9 !important;
    border: 1px solid #E3EAEA !important;
    border-radius: 14px !important;
    padding: 0.7rem 1.2rem !important;
    min-height: 54px !important;
}
.stApp [data-testid="stFileUploader"] section * {
    color: #1E2B2E !important;
}
.stApp button[kind="secondary"] {
    background: #2C6B74 !important;
    border: none !important;
    border-radius: 8px !important;
    color: #FFFFFF !important;
}
.stApp button[kind="secondary"] p {
    color: #FFFFFF !important;
}
.stApp [data-testid="stTextInput"] input {
    color: #1E2B2E !important;
    background: #F7F9F9 !important;
    border: 1px solid #E3EAEA !important;
    border-radius: 14px !important;
    min-height: 54px !important;
    padding: 0 1rem !important;
}
.stApp [data-testid="stAlert"] {
    background: #F4F7F7 !important;
    border: 1px solid #E3EAEA !important;
    border-radius: 12px !important;
    color: #1E2B2E !important;
    margin-top: 0.6rem !important;
}
/* Tabs styled like the sidebar active pill */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    border-bottom: 1px solid #E8EFEF;
    padding-bottom: 6px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 10px;
    padding: 6px 14px;
    background: #F5F7F7;
    color: #3A4A4E;
}
.stTabs [aria-selected="true"] {
    background: #2C6B74 !important;
    color: #FFFFFF !important;
}
.stTabs [aria-selected="true"] p {
    color: #FFFFFF !important;
}
.ribbon {display:flex;height:20px;border-radius:10px;overflow:hidden;margin:4px 0 14px;background:#EEF2F2}
.dna {font-family:Consolas,monospace;line-height:2;word-break:break-all}
.dna span {color:#FFFFFF;padding:3px 6px;margin:1px;border-radius:50%;display:inline-block;font-weight:bold}
</style>"""


def ribbon(seq):
    parts = "".join(f"<div style='flex:{seq.count(b)};background:{c}'></div>" for b, c in COLORS.items())
    return f"<div class='ribbon'>{parts}</div>"


def colored(seq):
    spans = "".join(f"<span style='background:{COLORS[b]}'>{b}</span>" for b in seq[:600])
    return f"<div class='dna'>{spans}</div>"


def main():
    import streamlit as st
    from html import escape
    st.set_page_config(page_title="DNA Decoder", page_icon="🧬", layout="wide")
    st.markdown(STYLE, unsafe_allow_html=True)
    st.markdown("<div class='hero-wrap'><div class='hero-title'>🧬 DNA Decoder</div></div>", unsafe_allow_html=True)
    left, right = st.columns([2, 1], gap="medium")
    upload = left.file_uploader("Step 1: Upload your FASTA file", type=["fasta", "fa", "fna", "txt"])
    motif = right.text_input("Step 2: Motif to search (optional)", placeholder="ATG").strip().upper()
    if not upload:
        st.info("Upload a FASTA file to begin."); return
    try:
        everything = parse_fasta(upload.getvalue().decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as e:
        st.error(str(e)); return
    records = []
    for r in everything:
        bad = invalid_letters(r["seq"])
        if bad or not r["seq"]:
            st.warning(f"{r['id']} skipped: " + (f"invalid letters {bad}" if bad else "empty sequence"))
        else:
            records.append(r)
    if not records:
        st.error("No valid DNA sequences found."); return
    if invalid_letters(motif):
        st.warning("A motif can only contain A, T, G and C."); motif = ""

    total = "".join(r["seq"] for r in records)
    cards = (("Valid sequences", f"{len(records)} / {len(everything)}"), ("Total bases", len(total)),
             ("GC content", f"{stats(total)['GC %']}%"), ("AT content", f"{stats(total)['AT %']}%"))
    for col, (label, value) in zip(st.columns(4), cards):
        with col.container(border=True):
            st.metric(label, value)

    by_id = {f"{n}. {r['id']}": r for n, r in enumerate(records, 1)}
    overview, convert, codons, search, compare, graphs, export = st.tabs(
        ["📋 Overview", "🔁 Convert", "🚦 Codons", "🔍 Motif", "⚖️ Compare", "📊 Charts", "💾 Export"])
    with overview:
        for r in records:
            st.markdown(f"<b>{escape(r['id'])}</b>" + ribbon(r["seq"]), unsafe_allow_html=True)
        st.dataframe(pd.DataFrame([{"ID": r["id"], "Description": r["description"], **stats(r["seq"])} for r in records]), hide_index=True)
        picked = st.selectbox("Show sequence (first 600 bases)", list(by_id))
        st.markdown(colored(by_id[picked]["seq"]), unsafe_allow_html=True)
    with convert:
        seq = by_id[st.selectbox("Sequence", list(by_id), key="convert")]["seq"]
        for name, fn in (("Complement", complement), ("Reverse complement", reverse_complement),
                         ("RNA", transcribe), ("Protein (frame 1, * = stop)", translate)):
            st.subheader(name); st.code(fn(seq) or "(too short)", wrap_lines=True)
    with codons:
        seq = by_id[st.selectbox("Sequence", list(by_id), key="codons")]["seq"]
        st.dataframe(pd.DataFrame(start_stop(seq)), hide_index=True)
    with search:
        if motif:
            st.dataframe(pd.DataFrame([{"ID": r["id"], "Matches": len(find_motif(r["seq"], motif)),
                                        "Positions": str(find_motif(r["seq"], motif))} for r in records]), hide_index=True)
        else:
            st.info("Type a motif in Step 2.")
    with compare:
        chosen = st.multiselect("Pick two or more (the first is the reference)", list(by_id))
        for other in chosen[1:]:
            a, b = by_id[chosen[0]]["seq"], by_id[other]["seq"]
            if len(a) * len(b) > 4_000_000:
                st.warning("These sequences are too long to align here (limit about 2,000 bp each)."); continue
            x, y, identity, sc = align(a, b)
            st.write(f"**{chosen[0]} vs {other}**: identity {identity}%, score {sc}")
            st.progress(identity / 100)
            marks = "".join("|" if p == q else " " for p, q in zip(x, y))
            st.code("\n\n".join(f"{x[i:i+60]}\n{marks[i:i+60]}\n{y[i:i+60]}" for i in range(0, len(x), 60)))
    with graphs:
        cols = st.columns(2)
        for n, fig in enumerate(charts(records).values()):
            cols[n % 2].pyplot(fig); plt.close(fig)
    with export:
        st.download_button("⬇️ CSV", summary_table(records, motif).to_csv(index=False), "results.csv")
        st.download_button("⬇️ Text report", text_report(upload.name, records, motif), "report.txt")
        st.download_button("⬇️ Report with charts", html_report(upload.name, records, motif), "report.html")


if __name__ == "__main__":
    main()
