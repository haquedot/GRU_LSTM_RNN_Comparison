# 🧠 Empirical Evaluation of Gated Recurrent Neural Networks
### Replication of Chung et al. (2014) — [arXiv:1412.3555](https://arxiv.org/abs/1412.3555)

> *"Empirical Evaluation of Gated Recurrent Neural Networks on Sequence Modeling"*  
> Junyoung Chung, Caglar Gulcehre, KyungHyun Cho, Yoshua Bengio — Université de Montréal

---

## 📌 What This Project Does

This project fully replicates the experiments from the landmark 2014 paper that first compared:

| Unit | Gates | Memory Cell | Paper Section |
|------|-------|-------------|---------------|
| **tanh-RNN** | None | No | Eq. 2 |
| **LSTM-RNN** | forget, input, output | Yes | Sec. 3.1 |
| **GRU-RNN** | update, reset | No (tied) | Sec. 3.2 |

### Key Findings Reproduced
- ✅ Gated units (LSTM & GRU) outperform tanh-RNN on sequence tasks
- ✅ GRU achieves comparable performance to LSTM with fewer parameters
- ✅ Equal parameter budget comparison (Table 1 of paper)
- ✅ RMSProp optimizer + gradient clipping (norm = 1)
- ✅ Polyphonic music modeling task (Nottingham piano roll)

---

## 🗂️ Project Structure

```
├── app.py                          # Streamlit GUI application
├── GRU_LSTM_RNN_Comparison.ipynb   # Google Colab notebook (executable)
├── requirements.txt                # Python dependencies
└── README.md                       # This file
```

---

## 🚀 Quick Start

### Option 1: Google Colab (Recommended)
Open `GRU_LSTM_RNN_Comparison.ipynb` in Colab — all cells are executable end-to-end with GPU support.

### Option 2: Streamlit App (Local GUI)
```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/gru-lstm-rnn-comparison.git
cd gru-lstm-rnn-comparison

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```
Then open **http://localhost:8501** in your browser.

---

## 🖥️ Streamlit App — Features

| Tab | What you can do |
|-----|----------------|
| 📖 Paper Overview | Read unit descriptions, key findings, datasets |
| 🏋️ Train & Compare | Configure hyperparameters, train all 3 models |
| 📊 Results | Learning curves (Fig. 2 style), NLL bar charts, Table 2 style results |
| 🎵 Music Generation | Generate polyphonic piano-roll sequences from each model |
| 🔬 Architecture Explorer | See gate equations (LaTeX), visualize hidden state activity |

---

## 📐 Model Architectures (Paper Section 3)

### tanh-RNN (Equation 2)
```
h_t = tanh(W·x_t + U·h_{t-1})
```

### LSTM (Section 3.1)
```
f_t = σ(W_f·x_t + U_f·h_{t-1} + V_f·c_{t-1})   ← forget gate
i_t = σ(W_i·x_t + U_i·h_{t-1} + V_i·c_{t-1})   ← input gate
o_t = σ(W_o·x_t + U_o·h_{t-1} + V_o·c_t  )     ← output gate
c̃_t = tanh(W_c·x_t + U_c·h_{t-1})              ← new memory content
c_t = f_t·c_{t-1} + i_t·c̃_t                    ← memory cell update
h_t = o_t · tanh(c_t)                           ← output
```

### GRU (Section 3.2)
```
z_t = σ(W_z·x_t + U_z·h_{t-1})                 ← update gate
r_t = σ(W_r·x_t + U_r·h_{t-1})                 ← reset gate
h̃_t = tanh(W·x_t + U·(r_t ⊙ h_{t-1}))         ← candidate activation
h_t = (1 - z_t)·h_{t-1} + z_t·h̃_t             ← final activation
```

---

## 📊 Expected Results (from paper, Table 2 — Nottingham)

| Unit | Train NLL | Test NLL |
|------|-----------|----------|
| tanh | 3.22 | 3.13 |
| GRU  | 2.79 | 3.23 |
| LSTM | 3.08 | 3.20 |

---

## 🧪 Experiment Config

Following the paper exactly:
- **Optimizer**: RMSProp (α=0.9)
- **Gradient clipping**: norm rescaled to 1 if > 1
- **Early stopping**: based on validation loss
- **Parameter budget**: ~20k params for music, ~168k for speech (Table 1)
- **Output layer**: logistic sigmoid (music), mixture of Gaussians 20-component (speech)

---

## 📚 Citation

```bibtex
@article{chung2014empirical,
  title={Empirical Evaluation of Gated Recurrent Neural Networks on Sequence Modeling},
  author={Chung, Junyoung and Gulcehre, Caglar and Cho, KyungHyun and Bengio, Yoshua},
  journal={arXiv preprint arXiv:1412.3555},
  year={2014}
}
```

---

## 🙏 Acknowledgments
This replication was built for educational purposes as part of a deep learning coursework project. All model designs strictly follow the descriptions in Chung et al. (2014).
