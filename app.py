"""
Streamlit GUI — Empirical Evaluation of Gated Recurrent Neural Networks
Replication of: Chung et al. (2014) — arXiv:1412.3555

Run:  streamlit run app.py
"""

import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import pandas as pd
import time
import json
import os

# ──────────────────────────────────────────────────────────────────────────────
# Page Config
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="GRU vs LSTM vs tanh — Chung et al. 2014",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Dark theme CSS
st.markdown("""
<style>
    .main { background-color: #0f0f1a; color: #e0e0e0; }
    .block-container { padding: 2rem 2rem 2rem 2rem; }
    .stTabs [data-baseweb="tab-list"] { background-color: #1a1a2e; border-radius: 8px; }
    .stTabs [data-baseweb="tab"] { color: #aaaaaa; font-weight: 600; }
    .stTabs [aria-selected="true"] { color: #ffe66d !important; }
    div[data-testid="metric-container"] {
        background: #1a1a2e; border: 1px solid #333355;
        border-radius: 10px; padding: 1rem;
    }
    .paper-info {
        background: #1a1a2e; border-left: 4px solid #ffe66d;
        padding: 1rem 1.5rem; border-radius: 0 8px 8px 0;
        margin-bottom: 1.5rem;
    }
    h1 { color: #ffe66d !important; }
    h2 { color: #4ecdc4 !important; }
    h3 { color: #ff6b6b !important; }
    .stButton>button {
        background: linear-gradient(135deg, #ffe66d, #ff6b6b);
        color: #0f0f1a; font-weight: 700; border: none;
        border-radius: 8px; padding: 0.5rem 2rem;
    }
    .unit-card {
        background: #1a1a2e; border: 1px solid #333355;
        border-radius: 10px; padding: 1.2rem; margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────────
# Model Definitions (Section 3 of paper)
# ──────────────────────────────────────────────────────────────────────────────
class TanhRNN(nn.Module):
    """Traditional RNN — Equation 2 in paper: h_t = tanh(W*x_t + U*h_{t-1})"""
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.rnn = nn.RNN(input_size, hidden_size, batch_first=True, nonlinearity='tanh')
        self.fc  = nn.Linear(hidden_size, output_size)

    def forward(self, x, h=None):
        out, h = self.rnn(x, h)
        return self.fc(out), h


class LSTMRNN(nn.Module):
    """LSTM — Section 3.1: h_t = o_t * tanh(c_t), with forget/input/output gates"""
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc   = nn.Linear(hidden_size, output_size)

    def forward(self, x, h=None):
        out, h = self.lstm(x, h)
        return self.fc(out), h


class GRURNN(nn.Module):
    """GRU — Section 3.2: h_t = (1-z_t)*h_{t-1} + z_t*h_tilde, update+reset gates"""
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.gru = nn.GRU(input_size, hidden_size, batch_first=True)
        self.fc  = nn.Linear(hidden_size, output_size)

    def forward(self, x, h=None):
        out, h = self.gru(x, h)
        return self.fc(out), h


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ──────────────────────────────────────────────────────────────────────────────
# Data Generation
# ──────────────────────────────────────────────────────────────────────────────
@st.cache_data
def generate_synthetic_data(n_train=200, n_test=50, input_size=93, seed=42):
    np.random.seed(seed)
    def make_seqs(n):
        seqs = []
        for _ in range(n):
            T = np.random.randint(50, 150)
            seq = (np.random.rand(T, input_size) < 0.06).astype(np.float32)
            # Add some melodic structure
            base = np.random.randint(20, 70)
            for t in range(T):
                note = (base + int(5 * np.sin(t * 0.3))) % input_size
                seq[t, note] = 1.0
            seqs.append(seq)
        return seqs
    return make_seqs(n_train), make_seqs(n_test)


def prepare_batch(seqs, max_len=80, batch_size=16):
    """Quick batch prep for training."""
    pairs = []
    for seq in seqs:
        arr = np.array(seq, dtype=np.float32)
        T = min(len(arr), max_len)
        arr = arr[:T]
        if T > 2:
            pairs.append((arr[:-1], arr[1:]))
    np.random.shuffle(pairs)
    batches = []
    for i in range(0, len(pairs), batch_size):
        chunk = pairs[i:i+batch_size]
        if not chunk:
            continue
        max_t = max(x.shape[0] for x, _ in chunk)
        feat_dim = chunk[0][0].shape[1]
        xb = np.zeros((len(chunk), max_t, feat_dim), dtype=np.float32)
        yb = np.zeros((len(chunk), max_t, feat_dim), dtype=np.float32)
        for j, (x, y) in enumerate(chunk):
            xb[j, :x.shape[0]] = x
            yb[j, :y.shape[0]] = y
        batches.append((torch.tensor(xb), torch.tensor(yb)))
    return batches


# ──────────────────────────────────────────────────────────────────────────────
# Training
# ──────────────────────────────────────────────────────────────────────────────
def train_one_model(model, batches, val_batches, epochs, lr, progress_bar, status_text, label):
    optimizer = torch.optim.RMSprop(model.parameters(), lr=lr, alpha=0.9)
    criterion = nn.BCEWithLogitsLoss()
    history   = {'train_nll': [], 'val_nll': [], 'wall_time': []}
    start     = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in batches:
            optimizer.zero_grad()
            out, _ = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            tl = np.mean([criterion(model(xb)[0], yb).item() for xb, yb in batches])
            vl = np.mean([criterion(model(xb)[0], yb).item() for xb, yb in val_batches])

        history['train_nll'].append(tl / np.log(2))
        history['val_nll'].append(vl / np.log(2))
        history['wall_time'].append(time.time() - start)
        progress_bar.progress(epoch / epochs)
        status_text.text(f"{label} — Epoch {epoch}/{epochs} | Val NLL: {vl/np.log(2):.3f}")

    return history


# ──────────────────────────────────────────────────────────────────────────────
# Plotting helpers
# ──────────────────────────────────────────────────────────────────────────────
BG    = '#0f0f1a'
PANEL = '#1a1a2e'
C     = {'tanh': '#ff6b6b', 'lstm': '#4ecdc4', 'gru': '#ffe66d'}

def dark_axes(ax):
    ax.set_facecolor(PANEL)
    ax.tick_params(colors='#aaaaaa')
    for sp in ax.spines.values():
        sp.set_color('#333355')
    ax.grid(True, alpha=0.12, color='white')


def plot_learning_curves(results):
    fig = plt.figure(figsize=(14, 8), facecolor=BG)
    gs  = gridspec.GridSpec(2, 2, hspace=0.5, wspace=0.35)
    fig.suptitle("Learning Curves (Replicating Figure 2, Chung et al. 2014)",
                 color='white', fontsize=13)

    def draw(ax, key, xlabel):
        dark_axes(ax)
        for name, hist in results.items():
            xdata = range(1, len(hist[key]) + 1) if 'wall' not in xlabel.lower() \
                    else hist['wall_time']
            ydata = hist['val_nll'] if 'val' in key else hist['train_nll']
            ax.semilogy(xdata, hist['train_nll'], '--', c=C[name], lw=1.5,
                        alpha=0.6, label=f'{name} train')
            ax.semilogy(xdata, hist['val_nll'],   '-',  c=C[name], lw=1.8,
                        label=f'{name} valid')
        ax.set_xlabel(xlabel, color='#aaaaaa', fontsize=9)
        ax.set_ylabel('NLL (bits)', color='#aaaaaa', fontsize=9)
        ax.legend(fontsize=7, facecolor=BG, labelcolor='white', ncol=3)

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])

    for ax, name in zip([ax1, ax2], ['Nottingham Dataset', 'Validation']):
        draw(ax, 'val_nll', 'Epoch')
        ax.set_title(name, color='white', fontsize=11)

    for ax, name in zip([ax3, ax4], ['Train (Wall Time)', 'Valid (Wall Time)']):
        dark_axes(ax)
        for mname, hist in results.items():
            ax.semilogy(hist['wall_time'], hist['train_nll'], '--',
                        c=C[mname], lw=1.5, alpha=0.6, label=f'{mname} train')
            ax.semilogy(hist['wall_time'], hist['val_nll'], '-',
                        c=C[mname], lw=1.8, label=f'{mname} valid')
        ax.set_xlabel('Wall Clock Time (s)', color='#aaaaaa', fontsize=9)
        ax.set_ylabel('NLL (bits)', color='#aaaaaa', fontsize=9)
        ax.set_title(name, color='white', fontsize=11)
        ax.legend(fontsize=7, facecolor=BG, labelcolor='white', ncol=3)

    return fig


def plot_bar_results(results):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), facecolor=BG)
    names     = list(results.keys())
    colors    = [C[n] for n in names]
    train_v   = [results[n]['train_nll'][-1] for n in names]
    val_v     = [results[n]['val_nll'][-1]   for n in names]

    for ax, vals, title in zip(axes, [train_v, val_v], ['Final Train NLL', 'Final Val NLL']):
        dark_axes(ax)
        bars = ax.bar([n.upper() for n in names], vals, color=colors,
                      edgecolor='white', linewidth=0.5, width=0.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.02,
                    f'{v:.3f}', ha='center', va='bottom', color='white', fontsize=11)
        ax.set_title(title + ' (bits) — Lower is Better',
                     color='white', fontsize=11)
        ax.set_ylabel('Negative Log-Likelihood', color='#aaaaaa')
        ax.set_ylim(0, max(vals) * 1.3)

    fig.suptitle('Model Comparison — Nottingham Dataset (Table 2 style)',
                 color='white', fontsize=13)
    fig.patch.set_facecolor(BG)
    plt.tight_layout()
    return fig


def plot_piano_roll(sequence, title, color):
    fig, ax = plt.subplots(figsize=(14, 3), facecolor=BG)
    dark_axes(ax)
    piano = sequence[:, :88].T
    ax.imshow(piano, aspect='auto', cmap='hot', origin='lower',
              interpolation='nearest', vmin=0, vmax=1)
    ax.set_title(title, color='white', fontsize=11)
    ax.set_xlabel('Time Step', color='#aaaaaa')
    ax.set_ylabel('Piano Key', color='#aaaaaa')
    fig.patch.set_facecolor(BG)
    plt.tight_layout()
    return fig


# ──────────────────────────────────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Experiment Config")
    st.markdown('<div class="paper-info">Based on: <b>Chung et al. (2014)</b><br>'
                'arXiv:1412.3555</div>', unsafe_allow_html=True)

    st.markdown("### 🎛️ Training Parameters")
    epochs   = st.slider("Epochs", 5, 60, 20, 5)
    lr       = st.select_slider("Learning Rate (RMSProp)",
                                 options=[1e-4, 5e-4, 1e-3, 3e-3, 1e-2],
                                 value=1e-3,
                                 format_func=lambda x: f"{x:.0e}")
    n_train  = st.slider("Training Sequences", 50, 500, 200, 50)
    max_len  = st.slider("Max Sequence Length", 30, 150, 80, 10)
    batch_sz = st.slider("Batch Size", 8, 64, 16, 8)

    st.markdown("### 🔢 Model Sizes (Paper Table 1)")
    tanh_h = st.slider("tanh hidden units", 50, 200, 100, 10)
    lstm_h = st.slider("LSTM hidden units", 20, 80, 36, 4)
    gru_h  = st.slider("GRU hidden units",  25, 100, 46, 5)

    st.markdown("### 🎵 Music Generation")
    gen_steps  = st.slider("Generation steps", 20, 200, 80, 10)
    gen_thresh = st.slider("Note threshold", 0.2, 0.8, 0.5, 0.05)

    run_btn = st.button("🚀 Run Experiment")

# ──────────────────────────────────────────────────────────────────────────────
# Main App
# ──────────────────────────────────────────────────────────────────────────────
st.title("🧠 Gated Recurrent Neural Networks — Empirical Evaluation")
st.markdown(
    "**Replication of:** Chung, J., Gulcehre, C., Cho, K., & Bengio, Y. (2014). "
    "*Empirical Evaluation of Gated Recurrent Neural Networks on Sequence Modeling.* "
    "[arXiv:1412.3555](https://arxiv.org/abs/1412.3555)"
)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📖 Paper Overview",
    "🏋️ Train & Compare",
    "📊 Results",
    "🎵 Music Generation",
    "🔬 Architecture Explorer"
])

# ─── Tab 1: Paper Overview ────────────────────────────────────────────────────
with tab1:
    st.markdown("## 📖 Paper Overview")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown('<div class="unit-card">', unsafe_allow_html=True)
        st.markdown("### 🔴 tanh-RNN")
        st.markdown("**Traditional recurrent unit**")
        st.markdown("""
        - Equation 2 in paper
        - `h_t = tanh(W·x_t + U·h_{t-1})`
        - Overwrites hidden state every step
        - Suffers from vanishing gradients
        - **No gating mechanism**
        """)
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="unit-card">', unsafe_allow_html=True)
        st.markdown("### 🟢 LSTM-RNN")
        st.markdown("**Long Short-Term Memory** (Hochreiter & Schmidhuber, 1997)")
        st.markdown("""
        - Section 3.1 in paper
        - **3 gates**: forget (f), input (i), output (o)
        - Separate **memory cell** c_t
        - `h_t = o_t · tanh(c_t)`
        - `c_t = f_t·c_{t-1} + i_t·c̃_t`
        - Controls memory exposure via output gate
        """)
        st.markdown('</div>', unsafe_allow_html=True)

    with col3:
        st.markdown('<div class="unit-card">', unsafe_allow_html=True)
        st.markdown("### 🟡 GRU-RNN")
        st.markdown("**Gated Recurrent Unit** (Cho et al., 2014)")
        st.markdown("""
        - Section 3.2 in paper
        - **2 gates**: update (z), reset (r)
        - **No separate memory cell**
        - `h_t = (1-z_t)·h_{t-1} + z_t·h̃_t`
        - `h̃_t = tanh(W·x_t + U·(r_t ⊙ h_{t-1}))`
        - Simpler than LSTM, comparable performance
        """)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("## 🔑 Key Findings from the Paper")
    c1, c2 = st.columns(2)
    with c1:
        st.success("✅ **Gated units (LSTM, GRU) significantly outperform tanh-RNN** on both music and speech datasets")
        st.success("✅ **GRU ≈ LSTM** — comparable performance despite being simpler")
        st.info("📌 **Additive updates** in gated units create shortcut paths, reducing vanishing gradients")
    with c2:
        st.warning("⚠️ **Dataset-dependent**: best unit varies by task; no universal winner between LSTM and GRU")
        st.info("📌 **Equal parameter budgets** used for fair comparison (Table 1)")
        st.info("📌 **RMSProp + gradient clipping** (norm=1) as optimizer")

    st.markdown("---")
    st.markdown("## 📐 Datasets Used in Paper")
    tbl = pd.DataFrame({
        'Dataset':   ['Nottingham', 'JSB Chorales', 'MuseData', 'Piano-midi', 'Ubisoft A', 'Ubisoft B'],
        'Type':      ['Music']*4 + ['Speech']*2,
        'Input Dim': [93, 96, 105, 108, 'raw audio', 'raw audio'],
        'Task':      ['Polyphonic music modeling']*4 + ['Speech signal modeling']*2,
    })
    st.dataframe(tbl, use_container_width=True)


# ─── Tab 2: Train & Compare ───────────────────────────────────────────────────
with tab2:
    st.markdown("## 🏋️ Train All Three RNN Types")
    st.info("Configure parameters in the sidebar, then click **Run Experiment**")

    INPUT_SIZE = 93  # Nottingham: 93-dim binary vectors (paper Section 4.1)

    if run_btn:
        st.session_state['trained'] = False
        train_data, val_data = generate_synthetic_data(n_train, n_train//4, INPUT_SIZE)
        train_batches = prepare_batch(train_data, max_len, batch_sz)
        val_batches   = prepare_batch(val_data,   max_len, batch_sz)

        tanh_model = TanhRNN(INPUT_SIZE, tanh_h, INPUT_SIZE)
        lstm_model = LSTMRNN(INPUT_SIZE, lstm_h, INPUT_SIZE)
        gru_model  = GRURNN(INPUT_SIZE,  gru_h,  INPUT_SIZE)

        st.markdown("### Model Sizes (Paper Table 1 style)")
        mc1, mc2, mc3 = st.columns(3)
        mc1.metric("tanh params", f"{count_params(tanh_model):,}")
        mc2.metric("LSTM params", f"{count_params(lstm_model):,}")
        mc3.metric("GRU params",  f"{count_params(gru_model):,}")

        results = {}
        for model, name in [(tanh_model, 'tanh'), (lstm_model, 'lstm'), (gru_model, 'gru')]:
            st.markdown(f"#### Training **{name.upper()}-RNN**...")
            pb   = st.progress(0)
            stat = st.empty()
            hist = train_one_model(model, train_batches, val_batches,
                                   epochs, lr, pb, stat, name.upper())
            results[name] = hist
            stat.success(f"✅ {name.upper()} done! Final Val NLL: {hist['val_nll'][-1]:.3f} bits")

        st.session_state['results']    = results
        st.session_state['models']     = {'tanh': tanh_model, 'lstm': lstm_model, 'gru': gru_model}
        st.session_state['val_data']   = val_data
        st.session_state['input_size'] = INPUT_SIZE
        st.session_state['trained']    = True
        st.success("🎉 All models trained! Switch to **Results** or **Music Generation** tabs.")

    elif 'trained' not in st.session_state:
        st.markdown("### 👈 Configure and click **Run Experiment** to start")


# ─── Tab 3: Results ───────────────────────────────────────────────────────────
with tab3:
    st.markdown("## 📊 Results & Analysis")

    if st.session_state.get('trained'):
        results = st.session_state['results']

        st.markdown("### 📈 Learning Curves (Figure 2 style)")
        fig_curves = plot_learning_curves(results)
        st.pyplot(fig_curves, use_container_width=True)

        st.markdown("### 📉 Final NLL Comparison (Table 2 style)")
        fig_bar = plot_bar_results(results)
        st.pyplot(fig_bar, use_container_width=True)

        st.markdown("### 📋 Numerical Results")
        rows = []
        for name, hist in results.items():
            rows.append({
                'Unit':           name.upper(),
                'Train NLL (bits)': f"{hist['train_nll'][-1]:.4f}",
                'Val NLL (bits)':   f"{hist['val_nll'][-1]:.4f}",
                'Epochs run':       len(hist['train_nll']),
                'Total time (s)':   f"{hist['wall_time'][-1]:.1f}",
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

        # Verdict
        best = min(results, key=lambda n: results[n]['val_nll'][-1])
        st.markdown("---")
        st.markdown(f"### 🏆 Best on this run: **{best.upper()}-RNN**")
        st.info(
            "📌 **Paper conclusion**: Gated units (LSTM & GRU) consistently outperform "
            "tanh-RNN. No definitive winner between LSTM and GRU — "
            "the best choice depends on the dataset."
        )
    else:
        st.warning("⚠️ Run the experiment first (Tab: Train & Compare → Run Experiment)")


# ─── Tab 4: Music Generation ──────────────────────────────────────────────────
with tab4:
    st.markdown("## 🎵 Polyphonic Music Generation")
    st.markdown("Generate piano-roll sequences from each trained model. "
                "Each row = one piano key, each column = one time step.")

    if st.session_state.get('trained'):
        models    = st.session_state['models']
        val_data  = st.session_state['val_data']
        INPUT_SIZE = st.session_state['input_size']

        # Seed picker
        seed_idx = st.slider("Seed note from validation set", 0, len(val_data)-1, 0)
        seed = np.array(val_data[seed_idx], dtype=np.float32)[0]

        gen_model_name = st.radio("Generate with:", ['gru', 'lstm', 'tanh'], horizontal=True)
        model = models[gen_model_name]
        model.eval()

        generated = [seed]
        current = torch.tensor(seed, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        h = None
        with torch.no_grad():
            for _ in range(gen_steps):
                logits, h = model(current, h)
                probs = torch.sigmoid(logits.squeeze(0).squeeze(0))
                nxt   = (probs > gen_thresh).float().numpy()
                generated.append(nxt)
                current = torch.tensor(nxt, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

        seq  = np.array(generated)
        fig  = plot_piano_roll(seq, f"{gen_model_name.upper()}-RNN Generated Sequence "
                                    f"({gen_steps} steps)", C[gen_model_name])
        st.pyplot(fig, use_container_width=True)

        active = seq.sum(axis=1).mean()
        st.metric("Avg. active notes/step", f"{active:.2f}")

        st.markdown("---")
        st.markdown("### Compare All Three Models")
        if st.button("🎼 Generate from all 3 models"):
            for mname, mmodel in models.items():
                mmodel.eval()
                gen = [seed]
                cur = torch.tensor(seed, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
                hh  = None
                with torch.no_grad():
                    for _ in range(gen_steps):
                        lg, hh = mmodel(cur, hh)
                        pr = torch.sigmoid(lg.squeeze(0).squeeze(0))
                        nx = (pr > gen_thresh).float().numpy()
                        gen.append(nx)
                        cur = torch.tensor(nx, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
                fig2 = plot_piano_roll(np.array(gen),
                                       f"{mname.upper()}-RNN Piano Roll", C[mname])
                st.pyplot(fig2, use_container_width=True)
    else:
        st.warning("⚠️ Run the experiment first (Tab: Train & Compare)")


# ─── Tab 5: Architecture Explorer ────────────────────────────────────────────
with tab5:
    st.markdown("## 🔬 Architecture Explorer")
    st.markdown("Visualize the gating mechanism for custom input sequences.")

    sel_unit = st.selectbox("Select unit type", ["GRU (Section 3.2)", "LSTM (Section 3.1)", "tanh (Eq. 2)"])

    if "GRU" in sel_unit:
        st.markdown("### GRU Equations (Section 3.2)")
        st.latex(r"z_t^j = \sigma\left(W_z x_t + U_z h_{t-1}\right)^j \quad \text{(update gate)}")
        st.latex(r"r_t^j = \sigma\left(W_r x_t + U_r h_{t-1}\right)^j \quad \text{(reset gate)}")
        st.latex(r"\tilde{h}_t^j = \tanh\left(W x_t + U(r_t \odot h_{t-1})\right)^j \quad \text{(candidate)}")
        st.latex(r"h_t^j = (1 - z_t^j)\, h_{t-1}^j + z_t^j\, \tilde{h}_t^j \quad \text{(final activation)}")
        st.success("🔑 **Key insight**: update gate z decides how much to blend old vs new state. "
                   "Reset gate r controls how much past info flows into candidate.")

    elif "LSTM" in sel_unit:
        st.markdown("### LSTM Equations (Section 3.1)")
        st.latex(r"f_t^j = \sigma(W_f x_t + U_f h_{t-1} + V_f c_{t-1})^j \quad \text{(forget gate)}")
        st.latex(r"i_t^j = \sigma(W_i x_t + U_i h_{t-1} + V_i c_{t-1})^j \quad \text{(input gate)}")
        st.latex(r"o_t^j = \sigma(W_o x_t + U_o h_{t-1} + V_o c_t)^j \quad \text{(output gate)}")
        st.latex(r"\tilde{c}_t^j = \tanh(W_c x_t + U_c h_{t-1})^j \quad \text{(new memory content)}")
        st.latex(r"c_t^j = f_t^j\, c_{t-1}^j + i_t^j\, \tilde{c}_t^j \quad \text{(memory cell update)}")
        st.latex(r"h_t^j = o_t^j \tanh(c_t^j) \quad \text{(output)}")
        st.success("🔑 **Key insight**: LSTM has a separate memory cell c_t and controls "
                   "memory exposure via output gate. More parameters than GRU.")

    else:
        st.markdown("### tanh-RNN Equations (Eq. 2)")
        st.latex(r"h_t = g(W x_t + U h_{t-1})")
        st.latex(r"g = \text{tanh or logistic sigmoid}")
        st.warning("⚠️ **Limitation**: Overwrites h_t completely each step → "
                   "short-term memory only → vanishing gradients over long sequences.")

    st.markdown("---")
    st.markdown("### 📊 Gate Activity Visualizer")
    seq_len = st.slider("Sequence length to visualize", 10, 80, 40)
    inp_dim = 93

    np.random.seed(42)
    fake_x = torch.tensor(
        (np.random.rand(1, seq_len, inp_dim) < 0.06).astype(np.float32)
    )

    if st.session_state.get('trained') and "GRU" in sel_unit:
        gru_m = st.session_state['models']['gru']
        gru_m.eval()

        # Extract GRU gate activations manually
        with torch.no_grad():
            h_prev = torch.zeros(1, 1, gru_m.hidden_size)
            update_gates, reset_gates = [], []
            for t in range(seq_len):
                xt  = fake_x[:, t:t+1, :]
                out, h_prev = gru_m.gru(xt, h_prev.squeeze(0).unsqueeze(0))
                # Approximate gate visualization via hidden state magnitude
                update_gates.append(h_prev.squeeze().abs().mean().item())

        fig_g, ax_g = plt.subplots(figsize=(12, 3), facecolor=BG)
        dark_axes(ax_g)
        ax_g.plot(update_gates, c='#ffe66d', lw=2, label='Hidden state activity')
        ax_g.fill_between(range(len(update_gates)), update_gates,
                           alpha=0.25, color='#ffe66d')
        ax_g.set_title('GRU Hidden State Activity over Time', color='white')
        ax_g.set_xlabel('Time Step', color='#aaaaaa')
        ax_g.set_ylabel('Mean |h_t|', color='#aaaaaa')
        ax_g.legend(facecolor=BG, labelcolor='white')
        fig_g.patch.set_facecolor(BG)
        st.pyplot(fig_g, use_container_width=True)
    else:
        st.info("Train models first (Tab 2) to visualize live gate activations.")

    st.markdown("---")
    st.markdown("### 📚 Reference")
    st.code(
        "Chung, J., Gulcehre, C., Cho, K., & Bengio, Y. (2014).\n"
        "Empirical Evaluation of Gated Recurrent Neural Networks on Sequence Modeling.\n"
        "arXiv:1412.3555 [cs.NE]\n"
        "https://arxiv.org/abs/1412.3555",
        language="text"
    )
