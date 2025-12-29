#include <torch/extension.h>
#include <cmath>

template <typename scalar_t>
__global__ void q_backward_kernel(
    const at::PackedTensorAccessor32<scalar_t, 4, at::RestrictPtrTraits> grad_attn_topk,
    const at::PackedTensorAccessor32<scalar_t, 5, at::RestrictPtrTraits> k_patches,
    const at::PackedTensorAccessor64<int64_t, 4, at::RestrictPtrTraits> topk_patch_index,
    const at::PackedTensorAccessor32<scalar_t, 4, at::RestrictPtrTraits> r_weight,
    at::PackedTensorAccessor32<scalar_t, 4, at::RestrictPtrTraits> grad_q,
    int B, int num_heads, int N, int num_patches, int tokens_per_patch, int head_dim, int topk)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;
    if (x < B * num_heads && y < N && z < head_dim)
    {
        const int b = x / num_heads;
        const int h = x % num_heads;
        const int n = y;
        const int d = z;
        scalar_t updt = scalar_t(0);

        #pragma unroll
        for (int t = 0; t < topk; ++t)
        {
            #pragma unroll
            for (int p2 = 0; p2 < tokens_per_patch; ++p2)
            {
                int patch_index = topk_patch_index[b][h][n][t];
                if (patch_index >= 0 && patch_index < num_patches)
                {
                scalar_t weight = r_weight[b][h][n][t];
                scalar_t grad_sum = grad_attn_topk[b][h][n][t * tokens_per_patch + p2];
                scalar_t k_value = k_patches[b][h][patch_index][p2][d];
                updt += grad_sum * k_value * weight;
                }
                else{
                    updt = scalar_t(-INFINITY);
                }
            }
        }
        grad_q[b][h][n][d] = updt;
    } 
}

template <typename scalar_t>
__global__ void k_backward_kernel(
    const at::PackedTensorAccessor32<scalar_t, 4, at::RestrictPtrTraits> grad_attn_topk,
    const at::PackedTensorAccessor32<scalar_t, 4, at::RestrictPtrTraits> q,
    const at::PackedTensorAccessor64<int64_t, 4, at::RestrictPtrTraits> topk_patch_index,
    const at::PackedTensorAccessor32<scalar_t, 4, at::RestrictPtrTraits> r_weight,
    at::PackedTensorAccessor32<scalar_t, 5, at::RestrictPtrTraits> grad_k_patches,
    int B, int num_heads, int N, int num_patches, int tokens_per_patch, int head_dim, int topk)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < B * num_heads && y < num_patches * tokens_per_patch  && z < head_dim)
    {
        const int b = x / num_heads;
        const int h = x % num_heads;
        const int patch_index = y / tokens_per_patch;
        const int p2 = y % tokens_per_patch;
        const int d = z;

        scalar_t k_sum = scalar_t(0);
        #pragma unroll
        for (int n = 0; n < N; ++n)
        {
            #pragma unroll
            for (int t = 0; t < topk; ++t)
            {
                int topk_patch = topk_patch_index[b][h][n][t];
                if (topk_patch == patch_index)
                {
                    scalar_t weight = r_weight[b][h][n][t];
                    scalar_t grad_sum = grad_attn_topk[b][h][n][t * tokens_per_patch + p2];
                    scalar_t q_value = q[b][h][n][d];
                    k_sum += grad_sum * q_value * weight;
                }
            }
        }
        grad_k_patches[b][h][patch_index][p2][d] = k_sum;
    }
}

std::vector<at::Tensor> qk_backward_cuda(
    const at::Tensor& grad_attn_topk,
    const at::Tensor& q,
    const at::Tensor& k_patches,
    const at::Tensor& topk_patch_index,
    const at::Tensor& r_weight,
    int cuda_threads)
{
    const int B = k_patches.size(0);
    const int num_heads = k_patches.size(1);
    const int num_patches = k_patches.size(2);
    const int tokens_per_patch = k_patches.size(3);
    const int head_dim = k_patches.size(4);
    const int N = topk_patch_index.size(-2);
    const int topk = topk_patch_index.size(-1);

    torch::Tensor grad_q = torch::empty({B, num_heads, N, head_dim}, q.options());
    torch::Tensor grad_k_patches = torch::empty({B, num_heads, num_patches, tokens_per_patch, head_dim}, k_patches.options());


    const int DIMTHREADS = min(cuda_threads, head_dim);
    const int PIXELTHREADS = min(int(cuda_threads / DIMTHREADS), N);
    const int BATCHTHREADS = max(1, cuda_threads / (PIXELTHREADS * DIMTHREADS));
    const dim3 threads(BATCHTHREADS, PIXELTHREADS, DIMTHREADS);
    const dim3 blocks((B * num_heads + threads.x - 1) / threads.x, (N + threads.y - 1) / threads.y, (head_dim + threads.z - 1) / threads.z);

    AT_DISPATCH_FLOATING_TYPES_AND_HALF(q.scalar_type(), "qk_backward_cuda", ([&] {
        q_backward_kernel<scalar_t><<<blocks, threads>>>(
            grad_attn_topk.packed_accessor32<scalar_t, 4, at::RestrictPtrTraits>(),
            k_patches.packed_accessor32<scalar_t, 5, at::RestrictPtrTraits>(),
            topk_patch_index.packed_accessor64<int64_t, 4, at::RestrictPtrTraits>(),
            r_weight.packed_accessor32<scalar_t, 4, at::RestrictPtrTraits>(),
            grad_q.packed_accessor32<scalar_t, 4, at::RestrictPtrTraits>(),
            B, num_heads, N, num_patches, tokens_per_patch, head_dim, topk
        );
        k_backward_kernel<scalar_t><<<blocks, threads>>>(
            grad_attn_topk.packed_accessor32<scalar_t, 4, at::RestrictPtrTraits>(),
            q.packed_accessor32<scalar_t, 4, at::RestrictPtrTraits>(),
            topk_patch_index.packed_accessor64<int64_t, 4, at::RestrictPtrTraits>(),
            r_weight.packed_accessor32<scalar_t, 4, at::RestrictPtrTraits>(),
            grad_k_patches.packed_accessor32<scalar_t, 5, at::RestrictPtrTraits>(),
            B, num_heads, N, num_patches, tokens_per_patch, head_dim, topk
        );
    }));

    return {grad_q, grad_k_patches};
}