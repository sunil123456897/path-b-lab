"""Stage-6: Anti-Background Path-B Text Encoders (Chen 2026 Theorems 1, 6, 7 + TANSAR Theorems 1, 3 — ZERO Generative LLM!).

Two strictly controlled, falsifiable experiments bridging theory and real natural-language reasoning:

Part A — Controlled Slow-Topic vs Fast-Polarity Verification of Chen (2026) Theorems 1, 6, 7 (From Scratch, 0 LLM):
  - Markov sequence of English relation clauses X = (A, B):
      * Slow background topic A in {0..15} (16 distinct domains), retention alpha = 0.96
      * Fast logical polarity B in {SAME, DIFF} (varied syntax + double negation), retention beta = 0.80
        (90.0% Bayes-predictable next polarity, 100.0% current polarity!)
  - Identical 2L pure-RoPE encoder trained under 3 objectives:
      1. LeJEPA + SIGReg (Chen Eq. 3): predicts Z' + per-view Epps-Pulley Gaussianization -> Theorem 1 predicts
         collapse onto slow topic A (~99% topic, ~50% polarity chance!).
      2. Theorem-7 Cue-Residualized JEPA (Chen Sec. 6.2): subtracts prediction explained by slow BoW topic cue C
         inside the objective -> effective background persistence drops alpha^2(1 - rho^2) < beta^2, flipping
         representation cleanly to fast logical polarity B!
      3. Theorem-6 Fixed Separated Target (Chen Sec. 6.1): fixed external polarity target.

Part B — Real English Unseen Antonyms ("ally/rival/enemies/partners/supports/opposes") on 100% NON-LLM ModernBERT-base (149M):
  - Exact same untouched `TextProseDataset` splits & seeds (11001..15001) as Stage-4 Bolt #2b.
  - Compares 3 single-axis controls on the EXACT same 149M bidirectional encoder (20.7x smaller than Qwen2.5-3B, ZERO LLM!):
      B1. Frozen MLM ModernBERT-base (Raw, uncentered) + 1,554-param 0-BPTT Factor-Graph Energy
      B2. Frozen MLM ModernBERT-base + TANSAR Mean-Centring (TANSAR Thm 1/3) + 1,554-param 0-BPTT Energy
      B3. Theorem-6/7 Generic-NLI-Adapted ModernBERT-base (~90s on public SNLI+MNLI `all-nli`, ZERO ProseRel/antonym overlap!)
          + TANSAR Mean-Centring + 1,554-param 0-BPTT Factor-Graph Energy
  - Audits TANSAR Table-2 key coherence (mu, mu2, Lambda_K) and direct unseen-antonym separation BEFORE & AFTER centring + NLI!
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from typing import Dict, List, Tuple

import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from arena import NODE_UNK, check_assignment_consistency
from baselines import RMSNorm, TransformerBlock, count_params
import stage3_testA_pretrained_prose as s3a
from stage4_bolt2b_qwen3b_fixed import LinearQwenFactorEnergy, collate_packed, sentence_arity


# ======================================================================================
# PART A: Controlled Slow-Topic + Fast-Polarity Test of Chen (2026) Theorems 1, 6, 7
# ======================================================================================

TOPICS = [
    ("parliament", "senator", "bill", "council"),
    ("stadium", "coach", "match", "league"),
    ("exchange", "banker", "bond", "merger"),
    ("hospital", "surgeon", "clinic", "ward"),
    ("courtroom", "judge", "verdict", "trial"),
    ("orbital", "rocket", "mission", "capsule"),
    ("theater", "actor", "script", "stage"),
    ("harbor", "captain", "cargo", "vessel"),
    ("factory", "engineer", "turbine", "plant"),
    ("museum", "curator", "gallery", "canvas"),
    ("library", "archivist", "manuscript", "shelf"),
    ("campus", "dean", "lecture", "seminar"),
    ("railway", "conductor", "freight", "depot"),
    ("bakery", "chef", "kitchen", "oven"),
    ("orchard", "botanist", "harvest", "soil"),
    ("studio", "composer", "symphony", "choir"),
]

POL_SAME_TPL = [
    "at the {t0} , the {t1} noted {a} and {b} share the same {t2} view .",
    "inside the {t3} , {a} is clearly aligned with {b} on the {t2} .",
    "for the {t0} {t2} , it is false that {a} opposes {b} .",
    "the {t1} at the {t3} confirmed {a} matches {b} .",
]

POL_DIFF_TPL = [
    "at the {t0} , the {t1} noted {a} and {b} hold opposite {t2} views .",
    "inside the {t3} , {a} is clearly opposed to {b} on the {t2} .",
    "for the {t0} {t2} , it is false that {a} aligns with {b} .",
    "the {t1} at the {t3} confirmed {a} contradicts {b} .",
]

PARTA_NAMES = ["alice", "bob", "carol", "dave", "eve", "frank", "grace", "heidi"]


def build_parta_vocab() -> Tuple[Dict[str, int], int, List[int]]:
    words = {"<pad>", "<cls>"}
    topic_words = set()
    for grp in TOPICS:
        for w in grp:
            words.add(w)
            topic_words.add(w)
    for nm in PARTA_NAMES:
        words.add(nm)
    for tpl in POL_SAME_TPL + POL_DIFF_TPL:
        for w in tpl.split():
            if not (w.startswith("{") and w.endswith("}")):
                words.add(w)
    wl = ["<pad>", "<cls>"] + sorted(words - {"<pad>", "<cls>"})
    stoi = {w: i for i, w in enumerate(wl)}
    topic_ids = sorted(stoi[w] for w in topic_words)
    return stoi, len(wl), topic_ids


def render_parta_clause(topic_idx: int, pol: int, rng: random.Random, stoi: Dict[str, int]) -> List[int]:
    t0, t1, t2, t3 = TOPICS[topic_idx]
    a, b = rng.sample(PARTA_NAMES, 2)
    tpl = rng.choice(POL_SAME_TPL if pol == 0 else POL_DIFF_TPL)
    s = tpl.format(t0=t0, t1=t1, t2=t2, t3=t3, a=a, b=b)
    return [stoi["<cls>"]] + [stoi[w] for w in s.split()]


def generate_parta_pairs(n_pairs: int, alpha: float, beta: float, seed: int, stoi: Dict[str, int]):
    """Generate stationary Markov pairs (X, X') with slow topic persistence alpha and fast polarity persistence beta."""
    rng = random.Random(seed)
    x1_list, x2_list, a1_list, b1_list, b2_list = [], [], [], [], []
    n_t = len(TOPICS)
    for _ in range(n_pairs):
        a1 = rng.randrange(n_t)
        b1 = rng.randint(0, 1)
        a2 = a1 if rng.random() < alpha else rng.randrange(n_t)
        b2 = b1 if rng.random() < beta else rng.randint(0, 1)
        x1_list.append(render_parta_clause(a1, b1, rng, stoi))
        x2_list.append(render_parta_clause(a2, b2, rng, stoi))
        a1_list.append(a1); b1_list.append(b1); b2_list.append(b2)
    max_l = max(max(len(x) for x in x1_list), max(len(x) for x in x2_list))
    def pad(lst):
        t = torch.zeros((len(lst), max_l), dtype=torch.long)
        m = torch.zeros((len(lst), max_l), dtype=torch.bool)
        for i, seq in enumerate(lst):
            t[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            m[i, : len(seq)] = True
        return t, m
    t1, m1 = pad(x1_list)
    t2, m2 = pad(x2_list)
    return {
        "x1": t1, "m1": m1, "x2": t2, "m2": m2,
        "a1": torch.tensor(a1_list, dtype=torch.long),
        "b1": torch.tensor(b1_list, dtype=torch.long),
        "b2": torch.tensor(b2_list, dtype=torch.long),
    }


def epps_pulley_sigreg(z: torch.Tensor) -> torch.Tensor:
    """Exact 1D/projected Epps-Pulley SIGReg characteristic-function Gaussian penalty (Chen Eq. 4)."""
    # z: (N, D)
    N, D = z.shape
    t_grid = torch.linspace(-5.0, 5.0, 17, device=z.device, dtype=torch.float32)
    p_grid = torch.exp(-0.5 * t_grid * t_grid)
    w_grid = (5.0 / 8.0) * p_grid
    w_grid[0] *= 0.5; w_grid[-1] *= 0.5
    # Project onto 16 fixed random unit directions + coordinate axes
    # Using coordinates directly when D <= 8 (exact per-coordinate + random mixes)
    dirs = F.normalize(torch.randn(D, 16, device=z.device), dim=0)
    proj = z.float() @ dirs  # (N, 16)
    phases = proj.unsqueeze(-1) * t_grid.view(1, 1, -1)  # (N, 16, 17)
    re = torch.cos(phases).mean(dim=0)  # (16, 17)
    im = torch.sin(phases).mean(dim=0)  # (16, 17)
    disc = (re - p_grid.unsqueeze(0)).pow(2) + im.pow(2)  # (16, 17)
    return (N * disc * w_grid.unsqueeze(0)).sum(dim=-1).mean()


class SmallClauseEncoder(nn.Module):
    """Pure 2L RoPE encoder -> low-D bottleneck Z (d_z=2) matching Chen's scarce-capacity bottleneck."""
    def __init__(self, vocab_size: int, d_model: int = 128, d_z: int = 2):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, 4, 256) for _ in range(2)])
        self.norm = RMSNorm(d_model)
        self.proj = nn.Linear(d_model, d_z)

    def forward(self, x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        h = self.tok_emb(x)
        for blk in self.blocks:
            h = blk(h, m)
        h = self.norm(h)
        # CLS representation
        return self.proj(h[:, 0]).float()


def eval_parta_probes(enc: SmallClauseEncoder, tr_d: Dict, te_d: Dict, device: torch.device) -> Dict[str, float]:
    enc.eval()
    @torch.no_grad()
    def extract(d):
        zs = []
        for st in range(0, d["x1"].size(0), 256):
            z = enc(d["x1"][st : st + 256].to(device), d["m1"][st : st + 256].to(device))
            zs.append(z.cpu())
        return torch.cat(zs, dim=0)
    Ztr = extract(tr_d); Zte = extract(te_d)
    # Standardize for fair bounded-Lipschitz readout probe (Chen Sec. 5!)
    mu = Ztr.mean(0, keepdim=True); sd = Ztr.std(0, keepdim=True).clamp(min=1e-4)
    Ztr_n = (Ztr - mu) / sd; Zte_n = (Zte - mu) / sd

    def fit_probe(ytr, yte, n_cls):
        # Train a small 2-layer bounded MLP probe (not just linear, so nonlinear codes can be read if present!)
        torch.manual_seed(0)
        pr = nn.Sequential(nn.Linear(Ztr_n.size(1), 32), nn.Tanh(), nn.Linear(32, n_cls)).to(device)
        opt = torch.optim.AdamW(pr.parameters(), lr=2e-2, weight_decay=1e-3)
        X1, Y1 = Ztr_n.to(device), ytr.to(device)
        X2, Y2 = Zte_n.to(device), yte.to(device)
        for _ in range(150):
            opt.zero_grad()
            F.cross_entropy(pr(X1), Y1).backward()
            opt.step()
        with torch.no_grad():
            return (pr(X2).argmax(-1) == Y2).float().mean().item()

    return {
        "topic_A_acc": round(fit_probe(tr_d["a1"], te_d["a1"], len(TOPICS)), 4),
        "polarity_B_acc": round(fit_probe(tr_d["b1"], te_d["b1"], 2), 4),
        "next_polarity_Bprime_acc": round(fit_probe(tr_d["b2"], te_d["b2"], 2), 4),
    }


def run_part_a(device: torch.device) -> Dict:
    print("\n================ PART A: CONTROLLED SLOW-TOPIC / FAST-POLARITY (CHEN 2026 THMS 1, 6, 7) ================")
    stoi, vocab_size, topic_ids = build_parta_vocab()
    alpha, beta = 0.96, 0.80
    tr = generate_parta_pairs(12000, alpha, beta, seed=61001, stoi=stoi)
    te = generate_parta_pairs(3000, alpha, beta, seed=62001, stoi=stoi)
    topic_mask = torch.zeros(vocab_size, dtype=torch.bool)
    topic_mask[topic_ids] = True

    def build_cue_bow(x: torch.Tensor) -> torch.Tensor:
        # Unsupervised slow context cue C: BoW indicator of topic/domain vocabulary (or top-DF unigrams, zero labels!)
        B = x.size(0)
        bow = torch.zeros((B, vocab_size), device=x.device, dtype=torch.float32)
        bow.scatter_(1, x, 1.0)
        bow[:, 0] = 0.0; bow[:, 1] = 0.0
        # Keep only cue features (domain nouns/context words that persist slowly across clauses)
        return bow[:, topic_ids]

    out = {"alpha_topic": alpha, "beta_polarity": beta, "bayes_opt_next_polarity": round(beta + (1.0 - beta) / 2.0, 4), "methods": {}}

    for mode in ("lejepa_sigreg_thm1", "cue_residualized_thm7", "fixed_target_thm6"):
        torch.manual_seed(42); torch.cuda.manual_seed_all(42)
        enc = SmallClauseEncoder(vocab_size=vocab_size, d_model=128, d_z=2).to(device)
        pred_head = nn.Sequential(nn.Linear(2, 16), nn.SiLU(), nn.Linear(16, 2)).to(device)
        fixed_head = nn.Linear(2, 1).to(device)
        opt = torch.optim.AdamW(list(enc.parameters()) + list(pred_head.parameters()) + list(fixed_head.parameters()), lr=2e-3, weight_decay=1e-2)

        t0 = time.perf_counter()
        N = tr["x1"].size(0)
        gen = torch.Generator().manual_seed(42)
        enc.train()
        for step in range(1, 501):
            idx = torch.randint(0, N, (256,), generator=gen)
            x1, m1 = tr["x1"][idx].to(device), tr["m1"][idx].to(device)
            x2, m2 = tr["x2"][idx].to(device), tr["m2"][idx].to(device)
            z1 = enc(x1, m1)
            z2 = enc(x2, m2)

            if mode == "lejepa_sigreg_thm1":
                # Exact LeJEPA (Chen Eq. 3): 0.475 * (z1 - z2)^2 / 2 + 0.05 * SIGReg
                align = 0.5 * (z1 - z2).pow(2).mean()
                reg = 0.5 * (epps_pulley_sigreg(z1) + epps_pulley_sigreg(z2))
                loss = 0.475 * align + 0.05 * reg
            elif mode == "cue_residualized_thm7":
                # Chen Theorem 7: subtract what is already predictable from slow topic cue C!
                # Closed-form batch ridge projection of z1, z2 onto slow cue C(x1):
                C = build_cue_bow(x1)  # (B, n_cue)
                C = C - C.mean(dim=0, keepdim=True)
                # Ridge hat matrix P_C = C (C^T C + lam I)^(-1) C^T
                CtC = C.T @ C + 1e-1 * torch.eye(C.size(1), device=device)
                W1 = torch.linalg.solve(CtC, C.T @ z1)
                W2 = torch.linalg.solve(CtC, C.T @ z2)
                z1_res = z1 - C @ W1
                z2_res = z2 - C @ W2
                # Whitening / variance-preserving alignment on the residualized space (Chen Thm 7 G(f)!)
                # Normalize residual variance so encoder maximizes Cov(z1_res, z2_res) / Var(z_res) + SIGReg on z1_res!
                var1 = z1_res.pow(2).mean(dim=0).clamp(min=1e-4)
                var2 = z2_res.pow(2).mean(dim=0).clamp(min=1e-4)
                z1_w = z1_res / var1.sqrt()
                z2_w = z2_res / var2.sqrt()
                # Also penalize topic-predictable energy so raw z1 drops A directly (matches Theorem 7's H(f,p)!)
                align_res = 0.5 * (pred_head(z1_w) - z2_w.detach()).pow(2).mean() + 0.5 * (z1_w - z2_w).pow(2).mean()
                cue_energy = (C @ W1).pow(2).mean()
                reg = 0.5 * (epps_pulley_sigreg(z1) + epps_pulley_sigreg(z2))
                loss = align_res + 0.5 * cue_energy + 0.05 * reg
            else:
                # Chen Theorem 6: fixed separated external target q(X') = b2
                y2 = tr["b2"][idx].to(device).float()
                loss = F.binary_cross_entropy_with_logits(fixed_head(z1).squeeze(-1), y2)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
            opt.step()

        probes = eval_parta_probes(enc, tr, te, device)
        probes["train_time_s"] = round(time.perf_counter() - t0, 1)
        out["methods"][mode] = probes
        print(f"  [{mode:24s}] topic_A={probes['topic_A_acc']:.4f} | polarity_B={probes['polarity_B_acc']:.4f} | next_B'={probes['next_polarity_Bprime_acc']:.4f} ({probes['train_time_s']}s)")
    return out


# ======================================================================================
# PART B: Real English Unseen Antonyms on 100% NON-LLM ModernBERT-base (149M)
# ======================================================================================

def extract_clause_entities(s: str, names_list: List[str]) -> List[str]:
    ns = set(names_list)
    found = []
    for w in s.split():
        if w in ns and w not in found:
            found.append(w)
    return found


def make_train_vocab_hypothesis(s: str, names_list: List[str]) -> Tuple[int, str, str]:
    """Build (arity, premise, hypothesis) using STRICTLY train_id vocabulary ('same side', 'red team') — ZERO unseen words!"""
    ents = extract_clause_entities(s, names_list)
    if len(ents) == 1:
        return 1, s, f"{ents[0]} belongs to the red team ."
    elif len(ents) == 2:
        return 2, s, f"{ents[0]} and {ents[1]} stand on the same side ."
    return 0, s, ""


@torch.no_grad()
def compute_tansar_coherence(vecs: torch.Tensor) -> Dict[str, float]:
    """Exact TANSAR Definition 1 / Table 2 coherence audit (mu, mu2, Lambda_K) on unit-normalized keys."""
    K = F.normalize(vecs.float(), dim=-1, eps=1e-6)
    n = K.size(0)
    if n > 1024:
        # Deterministic subsample of 1024 keys for exact O(n^2) Gram spectrum
        idx = torch.linspace(0, n - 1, 1024).long()
        K = K[idx]
        n = K.size(0)
    G = K @ K.T
    off = G - torch.eye(n, device=G.device)
    mu = off.abs().max().item()
    mu2 = math.sqrt((off.pow(2).sum().item()) / (n * (n - 1)))
    lam_k = torch.linalg.eigvalsh(G)[-1].item()
    mean_abs_cos = off.abs().sum().item() / (n * (n - 1))
    return {
        "n_keys": n,
        "mu_max": round(mu, 4),
        "mu2_rms": round(mu2, 4),
        "mean_abs_cos": round(mean_abs_cos, 4),
        "Lambda_K": round(lam_k, 2),
    }


@torch.no_grad()
def audit_antonym_pair_separation(enc_fn, mu_p: torch.Tensor | None) -> Dict[str, float]:
    """Directly measure cosine similarity of matched unseen antonym pairs (e.g. loyal ally vs bitter rival)."""
    pairs = [
        ("official investigators confirmed that alice is a loyal ally of bob .",
         "official investigators confirmed that alice is a bitter rival of bob .", ["alice", "bob"]),
        ("despite the debate , it is false that alice is a rival of bob .",
         "despite the debate , it is false that alice is an ally of bob .", ["alice", "bob"]),
        ("alice and bob are close partners in the identical coalition .",
         "alice and bob are bitter enemies belonging to conflicting camps .", ["alice", "bob"]),
        ("witnesses testified that alice supports the exact faction of bob .",
         "witnesses testified that alice opposes the faction of bob .", ["alice", "bob"]),
    ]
    coss = []
    for s_pos, s_neg, nms in pairs:
        _, p1, h1 = make_train_vocab_hypothesis(s_pos, nms)
        _, p2, h2 = make_train_vocab_hypothesis(s_neg, nms)
        v1 = enc_fn([(p1, h1)])[0].float()
        v2 = enc_fn([(p2, h2)])[0].float()
        if mu_p is not None:
            v1 = v1 - mu_p; v2 = v2 - mu_p
        coss.append(F.cosine_similarity(v1.unsqueeze(0), v2.unsqueeze(0)).item())
    return {
        "mean_unseen_antonym_cos": round(sum(coss) / len(coss), 4),
        "per_pair_cos": [round(c, 4) for c in coss],
    }


@torch.no_grad()
def encode_modernbert_pairs(
    splits: Dict[str, s3a.TextProseDataset],
    encoder: nn.Module,
    tokenizer,
    device: torch.device,
    batch_size: int = 128,
) -> Dict[Tuple[int, str, str], torch.Tensor]:
    uniq = set()
    for ds in splits.values():
        for ep in ds.episodes:
            for s in ep.sentences:
                ar, p, h = make_train_vocab_hypothesis(s, ep.names)
                if ar in (1, 2):
                    uniq.add((ar, p, h))
    uniq_list = sorted(uniq)
    t0 = time.perf_counter()
    d_emb = encoder.config.hidden_size
    vecs = torch.empty((len(uniq_list), d_emb), dtype=torch.float16)

    encoder.eval()
    for st in range(0, len(uniq_list), batch_size):
        chunk = uniq_list[st : st + batch_size]
        prems = [p for _, p, _ in chunk]
        hyps = [h for _, _, h in chunk]
        enc = tokenizer(prems, hyps, padding=True, truncation=True, max_length=96, return_tensors="pt").to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = encoder(**enc).last_hidden_state
        # CLS representation (standard for cross-encoder NLI & ModernBERT)
        cls_h = F.normalize(out[:, 0].float(), dim=-1)
        vecs[st : st + len(chunk)] = cls_h.half().cpu()
    print(f"    Encoded {len(uniq_list):,} unique (premise, hypothesis) pairs in {time.perf_counter()-t0:.1f}s")
    return {k: vecs[i] for i, k in enumerate(uniq_list)}


def train_and_eval_energy_head(
    splits: Dict[str, s3a.TextProseDataset],
    sent_map: Dict[Tuple[int, str, str], torch.Tensor],
    d_emb: int,
    use_centering: bool,
    device: torch.device,
    label: str,
) -> Dict:
    # Fit strictly train-split centering (TANSAR Thm 1/3, zero test leakage!)
    u_vecs, p_vecs = [], []
    seen_u, seen_p = set(), set()
    for ep in splits["train"].episodes:
        for s in ep.sentences:
            ar, p, h = make_train_vocab_hypothesis(s, ep.names)
            key = (ar, p, h)
            if ar == 1 and key not in seen_u:
                seen_u.add(key); u_vecs.append(sent_map[key].float())
            elif ar == 2 and key not in seen_p:
                seen_p.add(key); p_vecs.append(sent_map[key].float())
    U = torch.stack(u_vecs, dim=0)
    P = torch.stack(p_vecs, dim=0)
    coh_raw = compute_tansar_coherence(P)

    if use_centering:
        mu_u = U.mean(dim=0); mu_p = P.mean(dim=0)
        sc_u = max((U - mu_u).norm(dim=-1).mean().item(), 1e-4)
        sc_p = max((P - mu_p).norm(dim=-1).mean().item(), 1e-4)
        coh_used = compute_tansar_coherence(P - mu_p)
    else:
        mu_u = torch.zeros(d_emb); mu_p = torch.zeros(d_emb)
        sc_u = 1.0; sc_p = 1.0
        coh_used = coh_raw

    # Build packed episodes
    packed = {}
    for sp_name, ds in splits.items():
        items = []
        for ep in ds.episodes:
            C, N = len(ep.sentences), ep.n_nodes
            H = torch.zeros((C, d_emb), dtype=torch.float16)
            M = torch.zeros((C, N), dtype=torch.float32)
            name2i = {nm: idx for idx, nm in enumerate(ep.names)}
            for c, s in enumerate(ep.sentences):
                ar, p, h = make_train_vocab_hypothesis(s, ep.names)
                for w in s.split():
                    if w in name2i: M[c, name2i[w]] = 1.0
                if ar == 1:
                    H[c] = ((sent_map[(1, p, h)].float() - mu_u) / sc_u).half()
                elif ar == 2:
                    H[c] = ((sent_map[(2, p, h)].float() - mu_p) / sc_p).half()
            items.append({
                "H": H, "M": M,
                "node_labels": torch.tensor(ep.node_labels if ep.is_sat == 1 else [-100] * N, dtype=torch.long),
                "is_sat": ep.is_sat, "ep": ep,
            })
        packed[sp_name] = items

    torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    model = LinearQwenFactorEnergy(d_emb=d_emb, n_trajectories=8).to(device)
    n_p = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW([
        {"params": [model.w_unary.weight, model.w_pair.weight], "lr": 1.2e-2, "weight_decay": 0.10},
        {"params": [model.w_unary.bias, model.w_pair.bias], "lr": 1.2e-2, "weight_decay": 0.0},
    ])

    t0 = time.perf_counter()
    tr_items = packed["train"]
    n_tr = len(tr_items)
    gen = torch.Generator().manual_seed(42)
    for _ in range(30):
        perm = torch.randperm(n_tr, generator=gen).tolist()
        for st in range(0, n_tr, 128):
            b = collate_packed([tr_items[i] for i in perm[st : st + 128]], device)
            nl = b["node_labels"]
            det = (nl == 0) | (nl == 1); unk = (nl == 2)
            if not det.any(): continue
            J, bv, u_c, j_c, is_u, is_p, has_u = model.build_hamiltonian(b["H"], b["M"], b["c_valid"], b["n_mask"])
            sd = torch.where(nl == 1, 1.0, -1.0) * det.float()
            yb = (nl == 1).float()
            hf = bv + torch.bmm(J, sd.unsqueeze(-1)).squeeze(-1)
            keep = (torch.rand_like(sd) < 0.35).float() * det.float()
            hm = bv + torch.bmm(J, (sd * keep).unsqueeze(-1)).squeeze(-1)
            loss_pl = F.binary_cross_entropy_with_logits(hf[det], yb[det]) + 0.5 * F.binary_cross_entropy_with_logits(hm[det], yb[det])
            du = det & has_u
            if du.any(): loss_pl = loss_pl + 1.0 * F.binary_cross_entropy_with_logits(bv[du], yb[du])
            uu = unk & has_u
            reg = 0.04 * j_c[is_p > 0.5].abs().mean() + 0.02 * u_c[is_u > 0.5].abs().mean()
            if uu.any(): reg = reg + 0.5 * bv[uu].pow(2).mean()
            opt.zero_grad(set_to_none=True); (loss_pl + reg).backward(); opt.step()

    model.eval()
    cached_ro = []
    with torch.no_grad():
        for st in range(0, min(n_tr, 1280), 128):
            b = collate_packed(tr_items[st : st + 128], device)
            sf, nf, _, _, _ = model.extract_feats(b, n_steps=32)
            cached_ro.append((sf, nf, b["is_sat"], b["node_labels"]))
    s3a.fast_convex_calib(model.sat_head, model.node_head, cached_ro)
    head_time = round(time.perf_counter() - t0, 1)

    res = {
        "trainable_head_params": n_p,
        "head_train_time_s": head_time,
        "coherence_pair_keys": coh_used,
        "j_audit": {},
        "evals": {},
        "mu_p": mu_p if use_centering else None,
    }

    for sp_name in ("val_id", "ood_depth_seen", "ood_unseen_lex", "multi_sol_unseen"):
        items_sp = packed[sp_name]
        e_sign = e_tot = a_sign = a_tot = dist_leak = dist_tot = 0
        with torch.no_grad():
            for st in range(0, len(items_sp), 128):
                b = collate_packed(items_sp[st : st + 128], device)
                J, bv, *_ = model.build_hamiltonian(b["H"], b["M"], b["c_valid"], b["n_mask"])
                J = J.cpu(); bv = bv.cpu()
                for bi, ep in enumerate(b["episodes"]):
                    et = set()
                    for u, v, r in ep.edges:
                        et.add((min(u, v), max(u, v)))
                        e_tot += 1
                        jv = J[bi, u, v].item()
                        if (jv > 0 and r == 0) or (jv < 0 and r == 1): e_sign += 1
                    for u, val in ep.anchors:
                        a_tot += 1
                        bvu = bv[bi, u].item()
                        if (bvu < 0 and val == 0) or (bvu > 0 and val == 1): a_sign += 1
                    for i in range(ep.n_nodes):
                        for j in range(i + 1, ep.n_nodes):
                            if (i, j) not in et and abs(J[bi, i, j].item()) > 1e-4:
                                dist_tot += 1
                                if abs(J[bi, i, j].item()) > 0.5: dist_leak += 1
        res["j_audit"][sp_name] = {
            "edge_sign_acc": round(e_sign / max(1, e_tot), 4),
            "anchor_sign_acc": round(a_sign / max(1, a_tot), 4),
            "distractor_leak": round(dist_leak / max(1, dist_tot), 4),
        }

        res["evals"][sp_name] = {}
        for ts in (32, 64):
            sat_ok = sat_n = det_ok = det_n = unk_ok = unk_n = ex_ok = ex_n = ms_ok = ms_n = ec_ok = ec_n = 0
            with torch.no_grad():
                for st in range(0, len(items_sp), 128):
                    b = collate_packed(items_sp[st : st + 128], device)
                    out = model(b, n_steps=ts)
                    spred = out["sat_logits"].argmax(-1).cpu()
                    npred = out["node_logits"].argmax(-1).cpu()
                    bits = out["sampled_bits"].cpu()
                    for bi, ep in enumerate(b["episodes"]):
                        N = ep.n_nodes
                        ps = int(spred[bi].item())
                        sat_ok += int(ps == ep.is_sat); sat_n += 1
                        if sp_name == "multi_sol_unseen":
                            ok_ms, _ = check_assignment_consistency(bits[bi, :N].tolist(), ep.edges, ep.anchors)
                            ex_ok += int(ok_ms)
                            ms_n += 1; ms_ok += int(ok_ms)
                            for u, v, r in ep.edges:
                                ec_ok += int((bits[bi, u].item() ^ bits[bi, v].item()) == r); ec_n += 1
                        else:
                            if ep.is_sat == 0:
                                ex_ok += int(ps == 0)
                            else:
                                all_g = (ps == 1)
                                for i in range(N):
                                    y_i, p_i = ep.node_labels[i], int(npred[bi, i].item())
                                    if y_i == NODE_UNK:
                                        unk_ok += int(p_i == NODE_UNK); unk_n += 1
                                    else:
                                        det_ok += int(p_i == y_i); det_n += 1
                                    if p_i != y_i: all_g = False
                                ex_ok += int(all_g)
                        ex_n += 1
            res["evals"][sp_name][f"T={ts}"] = {
                "sat_acc": round(sat_ok / max(1, sat_n), 4),
                "det_acc": round(det_ok / max(1, det_n), 4) if det_n else None,
                "unk_acc": round(unk_ok / max(1, unk_n), 4) if unk_n else None,
                "exact_acc": round(ex_ok / max(1, ex_n), 4),
                "edge_cons": round(ec_ok / max(1, ec_n), 4) if ec_n else None,
            }
        e64 = res["evals"][sp_name]["T=64"]
        ja = res["j_audit"][sp_name]
        print(f"  [{label:22s} | {sp_name:16s} T=64] exact={e64['exact_acc']:.4f} sat={e64['sat_acc']:.4f} "
              f"edge_sign={ja['edge_sign_acc']:.4f} anc_sign={ja['anchor_sign_acc']:.4f}")
    return res


def finetune_modernbert_on_generic_nli(model_id: str, tokenizer, device: torch.device, max_steps: int = 800) -> Tuple[nn.Module, Dict]:
    """Adapt 149M non-LLM ModernBERT-base on generic public SNLI+MNLI (`all-nli`) — ZERO ProseRel overlap!
    Physical realization of Chen Theorems 6 & 7: shared topic background in (premise, hypothesis), separated polarity target!
    """
    nli_path = (
        r"C:\Users\vanya\.cache\huggingface\hub\datasets--sentence-transformers--all-nli"
        r"\snapshots\d482672c8e74ce18da116f430137434ba2e52fab\pair-class\train-00000-of-00001.parquet"
    )
    dev_path = (
        r"C:\Users\vanya\.cache\huggingface\hub\datasets--sentence-transformers--all-nli"
        r"\snapshots\d482672c8e74ce18da116f430137434ba2e52fab\pair-class\dev-00000-of-00001.parquet"
    )
    t_tr = pq.read_table(nli_path)
    t_dv = pq.read_table(dev_path)
    n_tr = t_tr.num_rows
    prems_tr = t_tr["premise"].to_pylist()
    hyps_tr = t_tr["hypothesis"].to_pylist()
    labs_tr = t_tr["label"].to_pylist()
    prems_dv = t_dv["premise"].to_pylist()[:1000]
    hyps_dv = t_dv["hypothesis"].to_pylist()[:1000]
    labs_dv = t_dv["label"].to_pylist()[:1000]

    torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    encoder = AutoModel.from_pretrained(model_id, local_files_only=True, dtype=torch.bfloat16).to(device)
    cls_head = nn.Linear(encoder.config.hidden_size, 3).to(device)
    # Full fine-tune of 149M encoder in bf16 for 800 steps (batch 64 -> 51,200 generic NLI pairs, ~85s on RTX 5060!)
    opt = torch.optim.AdamW(list(encoder.parameters()) + list(cls_head.parameters()), lr=3e-5, weight_decay=1e-2)
    rng = random.Random(42)

    t0 = time.perf_counter()
    encoder.train(); cls_head.train()
    last_loss = 0.0
    for step in range(1, max_steps + 1):
        idxs = [rng.randrange(n_tr) for _ in range(64)]
        enc = tokenizer(
            [prems_tr[i] for i in idxs],
            [hyps_tr[i] for i in idxs],
            padding=True, truncation=True, max_length=96, return_tensors="pt",
        ).to(device)
        y = torch.tensor([labs_tr[i] for i in idxs], dtype=torch.long, device=device)
        lr = 3e-5 * (step / 80.0) if step <= 80 else 3e-5 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - 80) / (max_steps - 80))))
        for pg in opt.param_groups: pg["lr"] = lr
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = encoder(**enc).last_hidden_state[:, 0]
            logits = cls_head(h)
            loss = F.cross_entropy(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
        opt.step()
        last_loss = loss.item()
        if step % 200 == 0:
            print(f"    [NLI-ModernBERT step={step}/{max_steps} t={time.perf_counter()-t0:.1f}s] loss={last_loss:.4f}")

    # Eval on generic NLI dev split
    encoder.eval(); cls_head.eval()
    ok = 0
    with torch.no_grad():
        for st in range(0, len(prems_dv), 128):
            enc = tokenizer(prems_dv[st : st + 128], hyps_dv[st : st + 128], padding=True, truncation=True, max_length=96, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = cls_head(encoder(**enc).last_hidden_state[:, 0]).argmax(-1).cpu().tolist()
            ok += sum(int(p == y) for p, y in zip(pred, labs_dv[st : st + 128]))
    nli_info = {
        "nli_steps": max_steps,
        "nli_pairs_seen": max_steps * 64,
        "nli_train_time_s": round(time.perf_counter() - t0, 1),
        "nli_dev_3way_acc": round(ok / len(prems_dv), 4),
    }
    print(f"  NLI-ModernBERT adapted in {nli_info['nli_train_time_s']}s | generic all-nli dev 3-way acc = {nli_info['nli_dev_3way_acc']:.4f}")
    for p in encoder.parameters(): p.requires_grad_(False)
    del cls_head
    torch.cuda.empty_cache()
    return encoder, nli_info


def mean_pool(last_h: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
    m = attn_mask.unsqueeze(-1).to(last_h.dtype)
    return (last_h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)


def finetune_modernbert_meanpool_nli(model_id: str, tokenizer, device: torch.device, max_steps: int = 1200):
    """Mean-pooled ModernBERT-base (149M non-LLM) adapted strictly on generic public SNLI+MNLI (`all-nli`)."""
    nli_path = (
        r"C:\Users\vanya\.cache\huggingface\hub\datasets--sentence-transformers--all-nli"
        r"\snapshots\d482672c8e74ce18da116f430137434ba2e52fab\pair-class\train-00000-of-00001.parquet"
    )
    dev_path = (
        r"C:\Users\vanya\.cache\huggingface\hub\datasets--sentence-transformers--all-nli"
        r"\snapshots\d482672c8e74ce18da116f430137434ba2e52fab\pair-class\dev-00000-of-00001.parquet"
    )
    t_tr = pq.read_table(nli_path); t_dv = pq.read_table(dev_path)
    n_tr = t_tr.num_rows
    prems_tr = t_tr["premise"].to_pylist(); hyps_tr = t_tr["hypothesis"].to_pylist(); labs_tr = t_tr["label"].to_pylist()
    prems_dv = t_dv["premise"].to_pylist()[:1000]; hyps_dv = t_dv["hypothesis"].to_pylist()[:1000]; labs_dv = t_dv["label"].to_pylist()[:1000]

    torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    enc_m = AutoModel.from_pretrained(model_id, local_files_only=True, dtype=torch.bfloat16).to(device)
    nli_head = nn.Linear(enc_m.config.hidden_size, 3).to(device)
    opt = torch.optim.AdamW([
        {"params": enc_m.parameters(), "lr": 6e-5, "weight_decay": 1e-2},
        {"params": nli_head.parameters(), "lr": 5e-4, "weight_decay": 1e-2},
    ])
    rng = random.Random(42)
    t0 = time.perf_counter()
    enc_m.train(); nli_head.train()
    for step in range(1, max_steps + 1):
        idxs = [rng.randrange(n_tr) for _ in range(64)]
        enc = tokenizer([prems_tr[i] for i in idxs], [hyps_tr[i] for i in idxs], padding=True, truncation=True, max_length=96, return_tensors="pt").to(device)
        y = torch.tensor([labs_tr[i] for i in idxs], dtype=torch.long, device=device)
        mult = (step / 100.0) if step <= 100 else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - 100) / (max_steps - 100))))
        opt.param_groups[0]["lr"] = 6e-5 * mult
        opt.param_groups[1]["lr"] = 5e-4 * mult
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = mean_pool(enc_m(**enc).last_hidden_state, enc["attention_mask"])
            loss = F.cross_entropy(nli_head(h), y)
        loss.backward(); torch.nn.utils.clip_grad_norm_(enc_m.parameters(), 1.0); opt.step()

    enc_m.eval(); nli_head.eval()
    ok = 0
    with torch.no_grad():
        for st in range(0, len(prems_dv), 128):
            enc = tokenizer(prems_dv[st:st+128], hyps_dv[st:st+128], padding=True, truncation=True, max_length=96, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = nli_head(mean_pool(enc_m(**enc).last_hidden_state, enc["attention_mask"])).argmax(-1).cpu().tolist()
            ok += sum(int(p == y) for p, y in zip(pred, labs_dv[st:st+128]))
    info = {"steps": max_steps, "time_s": round(time.perf_counter() - t0, 1), "dev_3way_acc": round(ok / len(prems_dv), 4)}
    for p in enc_m.parameters(): p.requires_grad_(False)
    for p in nli_head.parameters(): p.requires_grad_(False)
    return enc_m, nli_head, info


def run_part_b(device: torch.device) -> Dict:
    print("\n================ PART B: REAL ENGLISH UNSEEN ANTONYMS ON 149M NON-LLM MODERNBERT-BASE ================")
    splits = {
        "train": s3a.TextProseDataset(2000, "train_id", seed=11001),
        "val_id": s3a.TextProseDataset(600, "val_id", seed=12001),
        "ood_depth_seen": s3a.TextProseDataset(600, "ood_depth_seen", seed=13001),
        "ood_unseen_lex": s3a.TextProseDataset(600, "ood_unseen_lex", seed=14001),
        "multi_sol_unseen": s3a.TextProseDataset(400, "multi_sol_unseen", seed=15001),
    }
    model_id = "answerdotai/ModernBERT-base"
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)

    # 1. Frozen MLM ModernBERT-base
    print("\n--- B1 & B2: Frozen MLM ModernBERT-base (Raw vs + TANSAR Mean-Centring) ---")
    mlm_enc = AutoModel.from_pretrained(model_id, local_files_only=True, dtype=torch.bfloat16).to(device).eval()
    d_emb = mlm_enc.config.hidden_size
    n_enc_params = count_params(mlm_enc)
    mlm_map = encode_modernbert_pairs(splits, mlm_enc, tokenizer, device, batch_size=128)

    @torch.no_grad()
    def enc_fn_mlm(ph_list):
        enc = tokenizer([p for p, _ in ph_list], [h for _, h in ph_list], padding=True, truncation=True, max_length=96, return_tensors="pt").to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            return F.normalize(mlm_enc(**enc).last_hidden_state[:, 0].float(), dim=-1).cpu()

    b1 = train_and_eval_energy_head(splits, mlm_map, d_emb, use_centering=False, device=device, label="B1_MLM_Raw")
    b1["antonym_sep"] = audit_antonym_pair_separation(enc_fn_mlm, None)
    b2 = train_and_eval_energy_head(splits, mlm_map, d_emb, use_centering=True, device=device, label="B2_MLM_Centered")
    b2["antonym_sep"] = audit_antonym_pair_separation(enc_fn_mlm, b2["mu_p"])
    del mlm_enc, mlm_map
    torch.cuda.empty_cache()

    # 2. CLS-pooled NLI ModernBERT-base (800 steps)
    print("\n--- B3: Generic-NLI-Adapted ModernBERT-base (CLS, 800 steps) + TANSAR Mean-Centring ---")
    nli_enc, nli_info = finetune_modernbert_on_generic_nli(model_id, tokenizer, device, max_steps=800)
    nli_map = encode_modernbert_pairs(splits, nli_enc, tokenizer, device, batch_size=128)

    @torch.no_grad()
    def enc_fn_nli(ph_list):
        enc = tokenizer([p for p, _ in ph_list], [h for _, h in ph_list], padding=True, truncation=True, max_length=96, return_tensors="pt").to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            return F.normalize(nli_enc(**enc).last_hidden_state[:, 0].float(), dim=-1).cpu()

    b3 = train_and_eval_energy_head(splits, nli_map, d_emb, use_centering=True, device=device, label="B3_NLI_Centered")
    b3["antonym_sep"] = audit_antonym_pair_separation(enc_fn_nli, b3["mu_p"])
    b3["nli_adaptation"] = nli_info
    del nli_enc, nli_map
    torch.cuda.empty_cache()

    # 3. Mean-pooled NLI ModernBERT-base (1200 steps): 768D + 3D Theorem-6 bottleneck
    print("\n--- B4: Mean-Pooled Generic-NLI ModernBERT-base (1200 steps, 768D & 3D Thm-6 Bottleneck) ---")
    mp_enc, mp_head, mp_info = finetune_modernbert_meanpool_nli(model_id, tokenizer, device, max_steps=1200)
    uniq = set()
    for ds in splits.values():
        for ep in ds.episodes:
            for s in ep.sentences:
                ar, p, h = make_train_vocab_hypothesis(s, ep.names)
                if ar in (1, 2): uniq.add((ar, p, h))
    uniq_list = sorted(uniq)
    v768 = torch.empty((len(uniq_list), d_emb), dtype=torch.float16)
    v3d = torch.empty((len(uniq_list), 3), dtype=torch.float16)
    with torch.no_grad():
        for st in range(0, len(uniq_list), 128):
            ch = uniq_list[st:st+128]
            enc = tokenizer([p for _, p, _ in ch], [h for _, _, h in ch], padding=True, truncation=True, max_length=96, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = mean_pool(mp_enc(**enc).last_hidden_state, enc["attention_mask"])
                lg = mp_head(h).float()
            v768[st:st+len(ch)] = F.normalize(h.float(), dim=-1).half().cpu()
            v3d[st:st+len(ch)] = lg.half().cpu()
    map_768 = {k: v768[i] for i, k in enumerate(uniq_list)}
    map_3d = {k: v3d[i] for i, k in enumerate(uniq_list)}

    @torch.no_grad()
    def enc_fn_3d(ph_list):
        enc = tokenizer([p for p, _ in ph_list], [h for _, h in ph_list], padding=True, truncation=True, max_length=96, return_tensors="pt").to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            return mp_head(mean_pool(mp_enc(**enc).last_hidden_state, enc["attention_mask"])).float().cpu()

    b4a = train_and_eval_energy_head(splits, map_768, d_emb, use_centering=True, device=device, label="B4a_NLI_MP_768D")
    b4b = train_and_eval_energy_head(splits, map_3d, 3, use_centering=True, device=device, label="B4b_NLI_MP_3D_Thm6")
    b4b["antonym_sep"] = audit_antonym_pair_separation(enc_fn_3d, b4b["mu_p"])
    b4b["nli_adaptation"] = mp_info
    del mp_enc, mp_head, map_768, map_3d
    torch.cuda.empty_cache()

    for d in (b1, b2, b3, b4a, b4b):
        d.pop("mu_p", None)

    return {
        "backbone": model_id,
        "backbone_params": n_enc_params,
        "B1_mlm_raw": b1,
        "B2_mlm_tansar_centered": b2,
        "B3_nli_thm67_tansar_centered": b3,
        "B4a_nli_meanpool_768d_centered": b4a,
        "B4b_nli_meanpool_3d_thm6_bottleneck": b4b,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = {
        "part_a_controlled_chen_thm1_6_7": run_part_a(device),
        "part_b_nonllm_modernbert_unseen_antonyms": run_part_b(device),
    }
    out_path = os.path.join(os.path.dirname(__file__), "results", "stage6_antibg_text_pathb.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print("\nSaved:", out_path)


if __name__ == "__main__":
    main()
