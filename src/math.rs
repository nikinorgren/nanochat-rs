/// parameterless RMSNorm (matches Karpathy's 'F.rms_norm(x, (x.size(-1),))')
pub fn rms_norm(out: &mut [f32], x: &[f32]) {
    let mut sum_sq = 0.0;
    for i in 0..x.len() {
        sum_sq += x[i] * x[i];
    }
    let inv_rms = 1.0 / (sum_sq / (x.len() as f32) + 1e-6).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv_rms;
    }
}

/// matrix-vector multiply: W (rows x cols) * x (cols) -> out (rows)
pub fn matmul(out: &mut [f32], x: &[f32], w: &[f32], rows: usize, cols: usize) {
    for r in 0..rows {
        let mut sum = 0.0;
        let row_offset = r * cols;
        for c in 0..cols {
            sum += w[row_offset + c] * x[c];
        }
        out[r] = sum;
    }
}

/// numerically stable Softmax in-place
pub fn softmax(x: &mut [f32]) {
    let mut max_val = x[0];
    for i in 1..x.len() {
        if x[i] > max_val {
            max_val = x[i];
        }
    }
    let mut sum = 0.0;
    for i in 0..x.len() {
        x[i] = (x[i] - max_val).exp();
        sum += x[i];
    }
    for i in 0..x.len() {
        x[i] /= sum;
    }
}

/// Rotary Position Embeddings (RoPE) using nanochat's split-half layout
pub fn apply_rope(vec: &mut [f32], pos: usize, n_heads: usize, head_dim: usize) {
    let half_dim = head_dim / 2;
    for h in 0..n_heads {
        let head_offset = h * head_dim;
        for i in 0..half_dim {
            let freq = 1.0 / 10000.0_f32.powf((2 * i) as f32 / (head_dim as f32));
            let theta = (pos as f32) * freq;
            let (sin, cos) = theta.sin_cos();

            let x0 = vec[head_offset + i];
            let x1 = vec[head_offset + i + half_dim];
            vec[head_offset + i] = x0 * cos - x1 * sin;
            vec[head_offset + i + half_dim] = x0 * sin + x1 * cos;
        }
    }
}

/// per-head RMS normalisation applied to Queries and Keys after RoPE
pub fn qk_norm(vec: &mut [f32], n_heads: usize, head_dim: usize) {
    for h in 0..n_heads {
        let head = &mut vec[h * head_dim..(h + 1) * head_dim];
        let mut sum_sq = 0.0;
        for d in 0..head_dim {
            sum_sq += head[d] * head[d];
        }
        let inv_rms = 1.0 / (sum_sq / (head_dim as f32) + 1e-6).sqrt();
        for d in 0..head_dim {
            head[d] *= inv_rms;
        }
    }
}