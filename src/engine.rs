use crate::math::{apply_rope, matmul, qk_norm, rms_norm, softmax};
use crate::model::{Config, Weights};

pub struct KVCache {
    pub keys: Vec<f32>, // [n_layers * max_seq_len * kv_dim]
    pub vals: Vec<f32>, // [n_layers * max_seq_len * kv_dim]
}

impl KVCache {
    pub fn new(cfg: &Config) -> Self {
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let total = cfg.n_layers * cfg.max_seq_len * kv_dim;
        Self {
            keys: vec![0.0; total],
            vals: vec![0.0; total],
        }
    }
}

/// zero-copy Grouped-Query Attention reading directly from flat KV cache slices
pub fn gqa_attention(
    out: &mut [f32],
    q: &[f32],
    key_cache: &[f32],
    val_cache: &[f32],
    pos: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
) {
    let kv_dim = n_kv_heads * head_dim;
    let kv_mul = n_heads / n_kv_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();

    for i in 0..out.len() {
        out[i] = 0.0;
    }

    for h in 0..n_heads {
        let q_head = &q[h * head_dim..(h + 1) * head_dim];
        let kv_h = h / kv_mul;
        let mut scores = vec![0.0; pos + 1];

        for t in 0..=pos {
            let k_offset = t * kv_dim + kv_h * head_dim;
            let k_head = &key_cache[k_offset..k_offset + head_dim];

            let mut dot = 0.0;
            for d in 0..head_dim {
                dot += q_head[d] * k_head[d];
            }
            scores[t] = dot * scale;
        }

        softmax(&mut scores);

        let out_head = &mut out[h * head_dim..(h + 1) * head_dim];
        for t in 0..=pos {
            let v_offset = t * kv_dim + kv_h * head_dim;
            let v_head = &val_cache[v_offset..v_offset + head_dim];

            for d in 0..head_dim {
                out_head[d] += scores[t] * v_head[d];
            }
        }
    }
}

/// runs a single autoregressive forward step for 'token' at 'pos'
pub fn forward_token(
    token: usize,
    pos: usize,
    cfg: &Config,
    w: &Weights,
    cache: &mut KVCache,
) -> usize {
    let kv_dim = cfg.n_kv_heads * cfg.head_dim;
    let layer_cache_size = cfg.max_seq_len * kv_dim;

    // 1. embedding lookup + post-embedding RMSNorm
    let mut x = vec![0.0; cfg.dim];
    let emb_offset = token * cfg.dim;
    for i in 0..cfg.dim {
        x[i] = w.token_emb[emb_offset + i];
    }
    let mut x_norm = vec![0.0; cfg.dim];
    rms_norm(&mut x_norm, &x);
    x = x_norm;

    let mut xb = vec![0.0; cfg.dim];
    let mut q = vec![0.0; cfg.dim];
    let mut att_out = vec![0.0; cfg.dim];
    let mut hidden = vec![0.0; cfg.hidden_dim];

    // 2. transformer layers
    for l in 0..cfg.n_layers {
        let wq = &w.w_q[l * cfg.dim * cfg.dim..(l + 1) * cfg.dim * cfg.dim];
        let wk = &w.w_k[l * kv_dim * cfg.dim..(l + 1) * kv_dim * cfg.dim];
        let wv = &w.w_v[l * kv_dim * cfg.dim..(l + 1) * kv_dim * cfg.dim];
        let wo = &w.w_o[l * cfg.dim * cfg.dim..(l + 1) * cfg.dim * cfg.dim];

        let k_layer = &mut cache.keys[l * layer_cache_size..(l + 1) * layer_cache_size];
        let v_layer = &mut cache.vals[l * layer_cache_size..(l + 1) * layer_cache_size];

        rms_norm(&mut xb, &x);
        matmul(&mut q, &xb, wq, cfg.dim, cfg.dim);

        let pos_offset = pos * kv_dim;
        let k_slot = &mut k_layer[pos_offset..pos_offset + kv_dim];
        let v_slot = &mut v_layer[pos_offset..pos_offset + kv_dim];
        matmul(k_slot, &xb, wk, kv_dim, cfg.dim);
        matmul(v_slot, &xb, wv, kv_dim, cfg.dim);

        apply_rope(&mut q, pos, cfg.n_heads, cfg.head_dim);
        apply_rope(k_slot, pos, cfg.n_kv_heads, cfg.head_dim);
        qk_norm(&mut q, cfg.n_heads, cfg.head_dim);
        qk_norm(k_slot, cfg.n_kv_heads, cfg.head_dim);

        gqa_attention(
            &mut att_out,
            &q,
            k_layer,
            v_layer,
            pos,
            cfg.n_heads,
            cfg.n_kv_heads,
            cfg.head_dim,
        );
        matmul(&mut xb, &att_out, wo, cfg.dim, cfg.dim);
        for i in 0..cfg.dim {
            x[i] += xb[i];
        }

        // ReLU^2 MLP
        let wup = &w.w_up[l * cfg.hidden_dim * cfg.dim..(l + 1) * cfg.hidden_dim * cfg.dim];
        let wdown = &w.w_down[l * cfg.dim * cfg.hidden_dim..(l + 1) * cfg.dim * cfg.hidden_dim];

        rms_norm(&mut xb, &x);
        matmul(&mut hidden, &xb, wup, cfg.hidden_dim, cfg.dim);
        for i in 0..cfg.hidden_dim {
            let relu = hidden[i].max(0.0);
            hidden[i] = relu * relu;
        }
        matmul(&mut xb, &hidden, wdown, cfg.dim, cfg.hidden_dim);
        for i in 0..cfg.dim {
            x[i] += xb[i];
        }
    }

    // 3. final norm + LM head + softcapping
    rms_norm(&mut xb, &x);
    let mut logits = vec![0.0; cfg.vocab_size];
    matmul(&mut logits, &xb, &w.lm_head, cfg.vocab_size, cfg.dim);
    for i in 0..cfg.vocab_size {
        logits[i] = 15.0 * (logits[i] / 15.0).tanh();
    }

    let mut best_token = 0;
    let mut best_score = logits[0];
    for i in 1..cfg.vocab_size {
        if logits[i] > best_score {
            best_score = logits[i];
            best_token = i;
        }
    }
    best_token
}