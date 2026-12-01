typedef unsigned long long u64_t;
#define NEG_INF (-3.402823466e+38f)

extern "C" {

// Warp/block reduction helpers
__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* shared) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) shared[wid] = val;
    __syncthreads();
    int num_warps = (blockDim.x + 31) >> 5;
    val = (tid < num_warps) ? shared[tid] : 0.0f;
    if (wid == 0) val = warp_reduce_sum(val);
    return val;
}

__device__ __forceinline__ float block_reduce_max(float val, float* shared) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    val = warp_reduce_max(val);
    if (lane == 0) shared[wid] = val;
    __syncthreads();
    int num_warps = (blockDim.x + 31) >> 5;
    val = (tid < num_warps) ? shared[tid] : NEG_INF;
    if (wid == 0) val = warp_reduce_max(val);
    return val;
}

// Stateless counter-based hash PRNG for reproducible GPU dropout
__device__ __forceinline__ float hash_uniform01(u64_t seed, u64_t idx) {
    u64_t x = seed ^ (idx * 0x9e3779b97f4a7c15ULL);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x = x ^ (x >> 31);
    return (float)(x >> 40) * (1.0f / 16777216.0f);
}

// 1. Embeddings: out[b, t, c] = wte[idx[b, t], c] + wpe[t, c]
__global__ void embedding_forward(
    const unsigned int* __restrict__ idx,
    const float* __restrict__ wte,
    const float* __restrict__ wpe,
    float* __restrict__ out,
    int B, int T, int C
) {
    int total = B * T * C;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int bt = i / C;
    int c = i % C;
    int t = bt % T;
    unsigned int tok = idx[bt];
    out[i] = wte[tok * C + c] + wpe[t * C + c];
}

__global__ void embedding_backward(
    const unsigned int* __restrict__ idx,
    const float* __restrict__ d_out,
    float* __restrict__ d_wte,
    float* __restrict__ d_wpe,
    int B, int T, int C
) {
    int total = B * T * C;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int bt = i / C;
    int c = i % C;
    int t = bt % T;
    unsigned int tok = idx[bt];
    float g = d_out[i];
    atomicAdd(&d_wte[tok * C + c], g);
    atomicAdd(&d_wpe[t * C + c], g);
}

// 2. LayerNorm (N rows of width C)
__global__ void layernorm_forward(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ out,
    float* __restrict__ mean,
    float* __restrict__ rstd,
    int N, int C
) {
    __shared__ float shared[32];
    __shared__ float s_mean;
    __shared__ float s_rstd;

    int row = blockIdx.x;
    if (row >= N) return;
    const float* xr = x + row * C;
    float* orow = out + row * C;

    float sum = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        sum += xr[c];
    }
    sum = block_reduce_sum(sum, shared);
    if (threadIdx.x == 0) {
        s_mean = sum / (float)C;
        mean[row] = s_mean;
    }
    __syncthreads();

    float m = s_mean;
    float var_sum = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float d = xr[c] - m;
        var_sum += d * d;
    }
    var_sum = block_reduce_sum(var_sum, shared);
    if (threadIdx.x == 0) {
        float rs = rsqrtf(var_sum / (float)C + 1e-5f);
        s_rstd = rs;
        rstd[row] = rs;
    }
    __syncthreads();

    float rs = s_rstd;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float xhat = (xr[c] - m) * rs;
        orow[c] = xhat * gamma[c] + beta[c];
    }
}

__global__ void layernorm_backward_dx(
    const float* __restrict__ d_out,
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    float* __restrict__ d_x,
    int N, int C
) {
    __shared__ float shared[32];
    __shared__ float s_dnorm;
    __shared__ float s_dnorm_xhat;

    int row = blockIdx.x;
    if (row >= N) return;

    const float* xr = x + row * C;
    const float* dor = d_out + row * C;
    float* dxr = d_x + row * C;
    float m = mean[row];
    float rs = rstd[row];

    float sum1 = 0.0f;
    float sum2 = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float dnorm = dor[c] * gamma[c];
        float xhat = (xr[c] - m) * rs;
        sum1 += dnorm;
        sum2 += dnorm * xhat;
    }
    sum1 = block_reduce_sum(sum1, shared);
    __syncthreads();
    sum2 = block_reduce_sum(sum2, shared);
    if (threadIdx.x == 0) {
        s_dnorm = sum1 / (float)C;
        s_dnorm_xhat = sum2 / (float)C;
    }
    __syncthreads();

    float mean_dnorm = s_dnorm;
    float mean_dnorm_xhat = s_dnorm_xhat;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float dnorm = dor[c] * gamma[c];
        float xhat = (xr[c] - m) * rs;
        dxr[c] = rs * (dnorm - mean_dnorm - xhat * mean_dnorm_xhat);
    }
}

__global__ void layernorm_backward_dgamma_dbeta(
    const float* __restrict__ d_out,
    const float* __restrict__ x,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    float* __restrict__ d_gamma,
    float* __restrict__ d_beta,
    int N, int C
) {
    __shared__ float shared[32];
    int c = blockIdx.x;
    if (c >= C) return;

    float dg = 0.0f;
    float db = 0.0f;
    for (int row = threadIdx.x; row < N; row += blockDim.x) {
        float dout_rc = d_out[row * C + c];
        float xhat = (x[row * C + c] - mean[row]) * rstd[row];
        dg += dout_rc * xhat;
        db += dout_rc;
    }
    dg = block_reduce_sum(dg, shared);
    __syncthreads();
    db = block_reduce_sum(db, shared);
    if (threadIdx.x == 0) {
        d_gamma[c] += dg;
        d_beta[c] += db;
    }
}

// 3. GELU (tanh approximation matching GPT-2)
__global__ void gelu_forward(const float* __restrict__ x, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float k0 = 0.7978845608f; // sqrt(2 / pi)
    const float k1 = 0.044715f;
    float xi = x[i];
    float inner = k0 * (xi + k1 * xi * xi * xi);
    float th = tanhf(inner);
    out[i] = 0.5f * xi * (1.0f + th);
}

__global__ void gelu_backward(
    const float* __restrict__ d_out,
    const float* __restrict__ x,
    float* __restrict__ d_x,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float k0 = 0.7978845608f;
    const float k1 = 0.044715f;
    float xi = x[i];
    float x2 = xi * xi;
    float inner = k0 * (xi + k1 * xi * x2);
    float th = tanhf(inner);
    float sech2 = 1.0f - th * th;
    float d_inner = k0 * (1.0f + 3.0f * k1 * x2);
    float grad = 0.5f * (1.0f + th) + 0.5f * xi * sech2 * d_inner;
    d_x[i] = d_out[i] * grad;
}

// 4. Split QKV: [B, T, 3*C] -> Q, K, V each [B, n_head, T, head_dim]
__global__ void split_qkv_forward(
    const float* __restrict__ qkv,
    float* __restrict__ q,
    float* __restrict__ k,
    float* __restrict__ v,
    int B, int T, int n_head, int head_dim
) {
    int C = n_head * head_dim;
    int total = B * n_head * T * head_dim;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int d = idx % head_dim;
    int t = (idx / head_dim) % T;
    int h = (idx / (head_dim * T)) % n_head;
    int b = idx / (head_dim * T * n_head);

    int src_base = (b * T + t) * 3 * C + h * head_dim + d;
    q[idx] = qkv[src_base];
    k[idx] = qkv[src_base + C];
    v[idx] = qkv[src_base + 2 * C];
}

__global__ void split_qkv_backward(
    const float* __restrict__ d_q,
    const float* __restrict__ d_k,
    const float* __restrict__ d_v,
    float* __restrict__ d_qkv,
    int B, int T, int n_head, int head_dim
) {
    int C = n_head * head_dim;
    int total = B * n_head * T * head_dim;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int d = idx % head_dim;
    int t = (idx / head_dim) % T;
    int h = (idx / (head_dim * T)) % n_head;
    int b = idx / (head_dim * T * n_head);

    int dst_base = (b * T + t) * 3 * C + h * head_dim + d;
    d_qkv[dst_base] = d_q[idx];
    d_qkv[dst_base + C] = d_k[idx];
    d_qkv[dst_base + 2 * C] = d_v[idx];
}

// 5. Merge Heads: [B, n_head, T, head_dim] <-> [B, T, C]
__global__ void merge_heads_forward(
    const float* __restrict__ in,
    float* __restrict__ out,
    int B, int T, int n_head, int head_dim
) {
    int C = n_head * head_dim;
    int total = B * T * C;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int d = idx % head_dim;
    int h = (idx / head_dim) % n_head;
    int t = (idx / C) % T;
    int b = idx / (T * C);

    int src = ((b * n_head + h) * T + t) * head_dim + d;
    out[idx] = in[src];
}

__global__ void merge_heads_backward(
    const float* __restrict__ d_out,
    float* __restrict__ d_in,
    int B, int T, int n_head, int head_dim
) {
    int C = n_head * head_dim;
    int total = B * T * C;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int d = idx % head_dim;
    int h = (idx / head_dim) % n_head;
    int t = (idx / C) % T;
    int b = idx / (T * C);

    int dst = ((b * n_head + h) * T + t) * head_dim + d;
    d_in[dst] = d_out[idx];
}

// 6. Causal Scaled Softmax: [B*n_head, T, T]
__global__ void causal_softmax_forward(
    const float* __restrict__ scores,
    float* __restrict__ probs,
    int BH, int T, float scale
) {
    __shared__ float shared[32];
    __shared__ float s_max;
    __shared__ float s_sum;

    int row_idx = blockIdx.x;
    if (row_idx >= BH * T) return;
    int q_pos = row_idx % T;
    const float* s_row = scores + row_idx * T;
    float* p_row = probs + row_idx * T;

    float local_max = NEG_INF;
    for (int j = threadIdx.x; j <= q_pos; j += blockDim.x) {
        local_max = fmaxf(local_max, s_row[j] * scale);
    }
    float row_max = block_reduce_max(local_max, shared);
    if (threadIdx.x == 0) s_max = row_max;
    __syncthreads();
    row_max = s_max;

    float local_sum = 0.0f;
    for (int j = threadIdx.x; j <= q_pos; j += blockDim.x) {
        float e = expf(s_row[j] * scale - row_max);
        p_row[j] = e;
        local_sum += e;
    }
    float row_sum = block_reduce_sum(local_sum, shared);
    if (threadIdx.x == 0) s_sum = row_sum;
    __syncthreads();
    float inv_sum = 1.0f / s_sum;

    for (int j = threadIdx.x; j < T; j += blockDim.x) {
        p_row[j] = (j <= q_pos) ? (p_row[j] * inv_sum) : 0.0f;
    }
}

__global__ void causal_softmax_backward(
    const float* __restrict__ d_probs,
    const float* __restrict__ probs,
    float* __restrict__ d_scores,
    int BH, int T, float scale
) {
    __shared__ float shared[32];
    __shared__ float s_dot;

    int row_idx = blockIdx.x;
    if (row_idx >= BH * T) return;
    int q_pos = row_idx % T;
    const float* dp_row = d_probs + row_idx * T;
    const float* p_row = probs + row_idx * T;
    float* ds_row = d_scores + row_idx * T;

    float local_dot = 0.0f;
    for (int j = threadIdx.x; j <= q_pos; j += blockDim.x) {
        local_dot += dp_row[j] * p_row[j];
    }
    float dot = block_reduce_sum(local_dot, shared);
    if (threadIdx.x == 0) s_dot = dot;
    __syncthreads();
    dot = s_dot;

    for (int j = threadIdx.x; j < T; j += blockDim.x) {
        ds_row[j] = (j <= q_pos) ? (p_row[j] * (dp_row[j] - dot) * scale) : 0.0f;
    }
}

// 7. Fused Cross-Entropy Forward + Backward over logits [BT, V]
__global__ void cross_entropy_forward_backward(
    const float* __restrict__ logits,
    const unsigned int* __restrict__ targets,
    float* __restrict__ losses,
    float* __restrict__ d_logits,
    int BT, int V, float grad_scale, int write_grad
) {
    __shared__ float shared[32];
    __shared__ float s_max;
    __shared__ float s_sum;

    int row = blockIdx.x;
    if (row >= BT) return;
    const float* l_row = logits + row * V;
    float* dl_row = d_logits + row * V;
    unsigned int tgt = targets[row];

    float local_max = NEG_INF;
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        local_max = fmaxf(local_max, l_row[v]);
    }
    float row_max = block_reduce_max(local_max, shared);
    if (threadIdx.x == 0) s_max = row_max;
    __syncthreads();
    row_max = s_max;

    float local_sum = 0.0f;
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        local_sum += expf(l_row[v] - row_max);
    }
    float row_sum = block_reduce_sum(local_sum, shared);
    if (threadIdx.x == 0) {
        s_sum = row_sum;
        losses[row] = -(l_row[tgt] - row_max - logf(row_sum));
    }
    __syncthreads();
    float inv_sum = 1.0f / s_sum;

    if (write_grad != 0) {
        for (int v = threadIdx.x; v < V; v += blockDim.x) {
            float prob = expf(l_row[v] - row_max) * inv_sum;
            float indicator = ((unsigned int)v == tgt) ? 1.0f : 0.0f;
            dl_row[v] = grad_scale * (prob - indicator);
        }
    }
}

// 8. Elementwise, Bias & Dropout
__global__ void add_forward(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

__global__ void add_inplace(float* __restrict__ a, const float* __restrict__ b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] += b[i];
}

__global__ void bias_add_forward(const float* __restrict__ x, const float* __restrict__ bias, float* __restrict__ out, int N, int C) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N * C) {
        out[i] = x[i] + bias[i % C];
    }
}

__global__ void bias_add_backward(const float* __restrict__ d_out, float* __restrict__ d_bias, int N, int C) {
    __shared__ float shared[32];
    int c = blockIdx.x;
    if (c >= C) return;
    float sum = 0.0f;
    for (int r = threadIdx.x; r < N; r += blockDim.x) {
        sum += d_out[r * C + c];
    }
    sum = block_reduce_sum(sum, shared);
    if (threadIdx.x == 0) {
        d_bias[c] += sum;
    }
}

__global__ void dropout_forward(
    const float* __restrict__ x,
    float* __restrict__ out,
    int n, float p, float scale, u64_t seed
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float r = hash_uniform01(seed, (u64_t)i);
    out[i] = (r >= p) ? (x[i] * scale) : 0.0f;
}

__global__ void dropout_backward(
    const float* __restrict__ d_out,
    float* __restrict__ d_x,
    int n, float p, float scale, u64_t seed
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float r = hash_uniform01(seed, (u64_t)i);
    d_x[i] = (r >= p) ? (d_out[i] * scale) : 0.0f;
}

// 9. Optimizer & Gradient Clipping
__global__ void sum_squares_partial(const float* __restrict__ x, float* __restrict__ partial, int n) {
    __shared__ float shared[32];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;
    int stride = gridDim.x * blockDim.x;
    float sum = 0.0f;
    for (; i < n; i += stride) {
        float v = x[i];
        sum += v * v;
    }
    sum = block_reduce_sum(sum, shared);
    if (tid == 0) partial[blockIdx.x] = sum;
}

__global__ void scale_buffer(float* __restrict__ buf, float scale, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) buf[i] *= scale;
}

__global__ void adamw_step(
    float* __restrict__ param,
    const float* __restrict__ grad,
    float* __restrict__ m,
    float* __restrict__ v,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float inv_bc1,
    float inv_bc2,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float p = param[i];
    float g = grad[i];
    float mi = beta1 * m[i] + (1.0f - beta1) * g;
    float vi = beta2 * v[i] + (1.0f - beta2) * g * g;
    m[i] = mi;
    v[i] = vi;
    float m_hat = mi * inv_bc1;
    float v_hat = vi * inv_bc2;
    p -= lr * (m_hat / (sqrtf(v_hat) + eps) + weight_decay * p);
    param[i] = p;
}

// ============================================================
// V2 Modern SLM Kernels: RMSNorm, SwiGLU, RoPE, GQA, KV-Cache
// ============================================================

// 10. RMSNorm: N rows of width C
__global__ void rmsnorm_forward(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    float* __restrict__ out,
    float* __restrict__ rstd,
    int N, int C
) {
    __shared__ float shared[32];
    __shared__ float s_rstd;

    int row = blockIdx.x;
    if (row >= N) return;
    const float* xr = x + row * C;
    float* orow = out + row * C;

    float sq_sum = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float v = xr[c];
        sq_sum += v * v;
    }
    sq_sum = block_reduce_sum(sq_sum, shared);
    if (threadIdx.x == 0) {
        float rs = rsqrtf(sq_sum / (float)C + 1e-5f);
        s_rstd = rs;
        rstd[row] = rs;
    }
    __syncthreads();

    float rs = s_rstd;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        orow[c] = xr[c] * rs * gamma[c];
    }
}

__global__ void rmsnorm_backward_dx(
    const float* __restrict__ d_out,
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ rstd,
    float* __restrict__ d_x,
    int N, int C
) {
    __shared__ float shared[32];
    __shared__ float s_dot;

    int row = blockIdx.x;
    if (row >= N) return;
    const float* xr = x + row * C;
    const float* dor = d_out + row * C;
    float* dxr = d_x + row * C;
    float rs = rstd[row];

    float dot_sum = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float dnorm = dor[c] * gamma[c];
        float xhat = xr[c] * rs;
        dot_sum += dnorm * xhat;
    }
    dot_sum = block_reduce_sum(dot_sum, shared);
    if (threadIdx.x == 0) {
        s_dot = dot_sum / (float)C;
    }
    __syncthreads();

    float mean_dot = s_dot;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float dnorm = dor[c] * gamma[c];
        float xhat = xr[c] * rs;
        dxr[c] = rs * (dnorm - xhat * mean_dot);
    }
}

__global__ void rmsnorm_backward_dgamma(
    const float* __restrict__ d_out,
    const float* __restrict__ x,
    const float* __restrict__ rstd,
    float* __restrict__ d_gamma,
    int N, int C
) {
    __shared__ float shared[32];
    int c = blockIdx.x;
    if (c >= C) return;

    float dg = 0.0f;
    for (int row = threadIdx.x; row < N; row += blockDim.x) {
        dg += d_out[row * C + c] * x[row * C + c] * rstd[row];
    }
    dg = block_reduce_sum(dg, shared);
    if (threadIdx.x == 0) {
        d_gamma[c] += dg;
    }
}

// 11. SwiGLU: out = silu(gate) * up
__global__ void swiglu_forward(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    float sig = 1.0f / (1.0f + expf(-g));
    out[i] = (g * sig) * up[i];
}

__global__ void swiglu_backward(
    const float* __restrict__ d_out,
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ d_gate,
    float* __restrict__ d_up,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    float u = up[i];
    float dout = d_out[i];
    float sig = 1.0f / (1.0f + expf(-g));
    float silu = g * sig;
    float d_silu = sig * (1.0f + g * (1.0f - sig));
    d_up[i] = dout * silu;
    d_gate[i] = dout * u * d_silu;
}

// 12. RoPE: [B, n_heads, T, head_dim] rotating (d, d + half)
__global__ void rope_forward(
    const float* __restrict__ x,
    float* __restrict__ out,
    int B, int n_heads, int T, int head_dim, int pos_offset, float theta
) {
    int half = head_dim >> 1;
    int total = B * n_heads * T * half;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int d = idx % half;
    int t = (idx / half) % T;
    int bh = idx / (half * T);

    int pos = pos_offset + t;
    float freq = 1.0f / powf(theta, (float)(2 * d) / (float)head_dim);
    float angle = (float)pos * freq;
    float ca = cosf(angle);
    float sa = sinf(angle);

    int base = (bh * T + t) * head_dim;
    float x0 = x[base + d];
    float x1 = x[base + d + half];
    out[base + d] = x0 * ca - x1 * sa;
    out[base + d + half] = x0 * sa + x1 * ca;
}

__global__ void rope_backward(
    const float* __restrict__ d_out,
    float* __restrict__ d_x,
    int B, int n_heads, int T, int head_dim, int pos_offset, float theta
) {
    int half = head_dim >> 1;
    int total = B * n_heads * T * half;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int d = idx % half;
    int t = (idx / half) % T;
    int bh = idx / (half * T);

    int pos = pos_offset + t;
    float freq = 1.0f / powf(theta, (float)(2 * d) / (float)head_dim);
    float angle = (float)pos * freq;
    float ca = cosf(angle);
    float sa = sinf(angle);

    int base = (bh * T + t) * head_dim;
    float g0 = d_out[base + d];
    float g1 = d_out[base + d + half];
    d_x[base + d] = g0 * ca + g1 * sa;
    d_x[base + d + half] = -g0 * sa + g1 * ca;
}

// 13. GQA Repeat KV: [B, n_kv_head, T, head_dim] <-> [B, n_head, T, head_dim]
__global__ void repeat_kv_forward(
    const float* __restrict__ kv,
    float* __restrict__ out,
    int B, int n_kv_head, int group_size, int T, int head_dim
) {
    int n_head = n_kv_head * group_size;
    int total = B * n_head * T * head_dim;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int rem = idx / (T * head_dim);
    int offset = idx % (T * head_dim);
    int h = rem % n_head;
    int b = rem / n_head;
    int kv_h = h / group_size;
    int src = (b * n_kv_head + kv_h) * (T * head_dim) + offset;
    out[idx] = kv[src];
}

__global__ void repeat_kv_backward(
    const float* __restrict__ d_out,
    float* __restrict__ d_kv,
    int B, int n_kv_head, int group_size, int T, int head_dim
) {
    int n_head = n_kv_head * group_size;
    int thd = T * head_dim;
    int total = B * n_kv_head * thd;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int offset = idx % thd;
    int rem = idx / thd;
    int kv_h = rem % n_kv_head;
    int b = rem / n_kv_head;

    float sum = 0.0f;
    int h_base = (b * n_head + kv_h * group_size) * thd + offset;
    for (int g = 0; g < group_size; ++g) {
        sum += d_out[h_base + g * thd];
    }
    d_kv[idx] = sum;
}

// 14. KV-Cache write & single-token GQA decode attention (B=1)
__global__ void kv_cache_write(
    const float* __restrict__ src,
    float* __restrict__ cache,
    int n_kv_head, int max_seq, int head_dim, int pos_offset, int seq_len
) {
    int total = n_kv_head * seq_len * head_dim;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int d = idx % head_dim;
    int t = (idx / head_dim) % seq_len;
    int h = idx / (head_dim * seq_len);
    int dst = (h * max_seq + (pos_offset + t)) * head_dim + d;
    cache[dst] = src[idx];
}

__global__ void gqa_decode_attention(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    float* __restrict__ out,
    int n_head, int n_kv_head, int max_seq, int kv_len, int head_dim, float scale
) {
    // 1 block per query head; caches attention weights in shared memory (supports kv_len <= 2048)
    __shared__ float shared[32];
    __shared__ float s_probs[2048];
    __shared__ float s_max;
    __shared__ float s_inv_sum;

    int h = blockIdx.x;
    if (h >= n_head) return;
    int group_size = n_head / n_kv_head;
    int kv_h = h / group_size;

    const float* q_vec = q + h * head_dim;
    const float* kc = k_cache + kv_h * max_seq * head_dim;
    const float* vc = v_cache + kv_h * max_seq * head_dim;
    float* o_vec = out + h * head_dim;

    float local_max = NEG_INF;
    for (int t = threadIdx.x; t < kv_len; t += blockDim.x) {
        const float* kt = kc + t * head_dim;
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
            dot += q_vec[d] * kt[d];
        }
        float sc = dot * scale;
        if (t < 2048) s_probs[t] = sc;
        local_max = fmaxf(local_max, sc);
    }
    float row_max = block_reduce_max(local_max, shared);
    if (threadIdx.x == 0) s_max = row_max;
    __syncthreads();
    row_max = s_max;

    float local_sum = 0.0f;
    for (int t = threadIdx.x; t < kv_len; t += blockDim.x) {
        float e = expf(s_probs[t] - row_max);
        s_probs[t] = e;
        local_sum += e;
    }
    float row_sum = block_reduce_sum(local_sum, shared);
    if (threadIdx.x == 0) s_inv_sum = 1.0f / row_sum;
    __syncthreads();
    float inv_sum = s_inv_sum;

    for (int t = threadIdx.x; t < kv_len; t += blockDim.x) {
        s_probs[t] *= inv_sum;
    }
    __syncthreads();

    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int t = 0; t < kv_len; ++t) {
            acc += s_probs[t] * vc[t * head_dim + d];
        }
        o_vec[d] = acc;
    }
}

// 15. Token-only embedding (for RoPE models without wpe)
__global__ void token_embedding_forward(
    const unsigned int* __restrict__ idx,
    const float* __restrict__ wte,
    float* __restrict__ out,
    int BT, int C
) {
    int total = BT * C;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int bt = i / C;
    int c = i % C;
    out[i] = wte[idx[bt] * C + c];
}

__global__ void token_embedding_backward(
    const unsigned int* __restrict__ idx,
    const float* __restrict__ d_out,
    float* __restrict__ d_wte,
    int BT, int C
) {
    int total = BT * C;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int bt = i / C;
    int c = i % C;
    atomicAdd(&d_wte[idx[bt] * C + c], d_out[i]);
}

// 16. Masked Cross-Entropy for SFT (target == 0xFFFFFFFFu is ignored with 0 loss & 0 grad)
__global__ void cross_entropy_masked_forward_backward(
    const float* __restrict__ logits,
    const unsigned int* __restrict__ targets,
    float* __restrict__ losses,
    float* __restrict__ d_logits,
    int BT, int V, float grad_scale, int write_grad
) {
    __shared__ float shared[32];
    __shared__ float s_max;
    __shared__ float s_sum;

    int row = blockIdx.x;
    if (row >= BT) return;
    unsigned int tgt = targets[row];
    float* dl_row = d_logits + row * V;

    if (tgt == 0xFFFFFFFFu) {
        if (threadIdx.x == 0) losses[row] = 0.0f;
        if (write_grad != 0) {
            for (int v = threadIdx.x; v < V; v += blockDim.x) {
                dl_row[v] = 0.0f;
            }
        }
        return;
    }

    const float* l_row = logits + row * V;
    float local_max = NEG_INF;
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        local_max = fmaxf(local_max, l_row[v]);
    }
    float row_max = block_reduce_max(local_max, shared);
    if (threadIdx.x == 0) s_max = row_max;
    __syncthreads();
    row_max = s_max;

    float local_sum = 0.0f;
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        local_sum += expf(l_row[v] - row_max);
    }
    float row_sum = block_reduce_sum(local_sum, shared);
    if (threadIdx.x == 0) {
        s_sum = row_sum;
        losses[row] = -(l_row[tgt] - row_max - logf(row_sum));
    }
    __syncthreads();
    float inv_sum = 1.0f / s_sum;

    if (write_grad != 0) {
        for (int v = threadIdx.x; v < V; v += blockDim.x) {
            float prob = expf(l_row[v] - row_max) * inv_sum;
            float indicator = ((unsigned int)v == tgt) ? 1.0f : 0.0f;
            dl_row[v] = grad_scale * (prob - indicator);
        }
    }
}

} // extern "C"
