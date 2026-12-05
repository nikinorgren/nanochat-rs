use nanochat_rs::engine::gqa_attention;
use nanochat_rs::math::{apply_rope, matmul, rms_norm, softmax};

#[test]
fn test_rms_norm_unit_scale() {
    let x = vec![1.0, 2.0, 3.0, 4.0];
    let mut out = vec![0.0; 4];
    rms_norm(&mut out, &x);

    // RMS of [1, 2, 3, 4] is sqrt((1 + 4 + 9 + 16)/4) = sqrt(7.5) ≈ 2.7386128
    assert!((out[0] - 0.365148).abs() < 1e-4);
    assert!((out[3] - 1.460593).abs() < 1e-4);
}

#[test]
fn test_matmul_strides() {
    let x = vec![1.0, 2.0, 3.0, 4.0];
    let w = vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0];
    let mut out = vec![0.0; 2];
    matmul(&mut out, &x, &w, 2, 4);
    assert_eq!(out, vec![1.0, 5.0]);
}

#[test]
fn test_softmax_sums_to_one() {
    let mut scores = vec![1.0, 2.0, 3.0];
    softmax(&mut scores);
    let sum: f32 = scores.iter().sum();
    assert!((sum - 1.0).abs() < 1e-6);
}

#[test]
fn test_rope_pos_zero_identity() {
    let orig = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let mut q = orig.clone();
    apply_rope(&mut q, 0, 2, 4);
    assert_eq!(q, orig);
}

#[test]
fn test_gqa_single_token_attention() {
    let mut out = vec![0.0; 16];
    let q = vec![1.0; 16];
    let k_cache = vec![0.5; 8];
    let v_cache = vec![3.0; 8];

    gqa_attention(&mut out, &q, &k_cache, &v_cache, 0, 4, 2, 4);
    for val in out {
        assert!((val - 3.0).abs() < 1e-5);
    }
}