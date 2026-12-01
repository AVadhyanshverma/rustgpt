use crate::backend::{Backend, Buffer};
use crate::error::{Error, Result};

/// Pre-allocated per-layer Key/Value cache for `O(1)`-per-step autoregressive decoding.
pub struct KvCache {
    pub backend: Backend,
    pub n_layer: usize,
    pub n_kv_head: usize,
    pub max_seq: usize,
    pub head_dim: usize,
    pub cur_len: usize,
    pub k: Vec<Buffer>,
    pub v: Vec<Buffer>,
}

impl KvCache {
    pub fn new(
        backend: &Backend,
        n_layer: usize,
        n_kv_head: usize,
        max_seq: usize,
        head_dim: usize,
    ) -> Result<Self> {
        let layer_elems = n_kv_head * max_seq * head_dim;
        let mut k = Vec::with_capacity(n_layer);
        let mut v = Vec::with_capacity(n_layer);
        for _ in 0..n_layer {
            k.push(backend.alloc_zeros(layer_elems)?);
            v.push(backend.alloc_zeros(layer_elems)?);
        }
        Ok(Self {
            backend: backend.clone(),
            n_layer,
            n_kv_head,
            max_seq,
            head_dim,
            cur_len: 0,
            k,
            v,
        })
    }

    pub fn len(&self) -> usize {
        self.cur_len
    }

    pub fn is_empty(&self) -> bool {
        self.cur_len == 0
    }

    pub fn reset(&mut self) {
        self.cur_len = 0;
    }

    pub fn append_layer(
        &mut self,
        layer: usize,
        k_new: &Buffer,
        v_new: &Buffer,
        seq_len: usize,
    ) -> Result<()> {
        if self.cur_len + seq_len > self.max_seq {
            return Err(Error::Shape(format!(
                "KV-cache overflow: cur_len {} + seq_len {} > max_seq {}",
                self.cur_len, seq_len, self.max_seq
            )));
        }
        self.backend.kv_cache_write(
            k_new,
            &mut self.k[layer],
            self.n_kv_head,
            self.max_seq,
            self.head_dim,
            self.cur_len,
            seq_len,
        )?;
        self.backend.kv_cache_write(
            v_new,
            &mut self.v[layer],
            self.n_kv_head,
            self.max_seq,
            self.head_dim,
            self.cur_len,
            seq_len,
        )?;
        Ok(())
    }

    pub fn advance(&mut self, seq_len: usize) {
        self.cur_len += seq_len;
    }
}
