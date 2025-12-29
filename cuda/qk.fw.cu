#include <torch/extension.h>
#include <cmath>


template <typename scalar_t>
__global__ void qk_forward_kernel(
    const at::PackedTensorAccessor32<scalar_t, 4, at::RestrictPtrTraits> q,
    const at::PackedTensorAccessor32<scalar_t, 5, at::RestrictPtrTraits> k_patches,
    const at::PackedTensorAccessor64<int64_t, 4, at::RestrictPtrTraits> topk_patch_index,
    const at::PackedTensorAccessor32<scalar_t, 4, at::RestrictPtrTraits> r_weight,
    at::PackedTensorAccessor32<scalar_t, 4, at::RestrictPtrTraits> attn_topk,
    int B, int num_heads, int N, int num_patches, int tokens_per_patch, int head_dim, int topk)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;
    if (x < B * num_heads && y < N && z < topk * tokens_per_patch)
        {
            const int b = x / num_heads;
            const int h = x % num_heads;
            const int n = y;
            const int t_p2 = z;

            const int t = t_p2 / tokens_per_patch;
            const int p2 = t_p2 % tokens_per_patch;
            int patch_index = topk_patch_index[b][h][n][t];
            scalar_t updt = scalar_t(0);
            if (patch_index >= 0 && patch_index < num_patches)
            {
                scalar_t weight = r_weight[b][h][n][t];
                #pragma unroll
                for (int d = 0; d < head_dim; ++d)
                {
                    scalar_t q_value = q[b][h][n][d];
                    scalar_t k_value = k_patches[b][h][patch_index][p2][d];
                    updt += q_value * k_value * weight;
                }
            }
            else{
                    updt = scalar_t(-INFINITY);
                }
                attn_topk[b][h][n][t_p2] = updt;
            }
}


at::Tensor qk_forward_cuda(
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
    const int t_p2 = topk * tokens_per_patch;


    torch::Tensor attn_topk = torch::empty({B, num_heads, N, t_p2}, q.options());

    const int DIMTHREADS = min(cuda_threads, tokens_per_patch * topk);
    const int PIXELTHREADS = min(int(cuda_threads / DIMTHREADS), N);
    const int BATCHTHREADS = max(1, cuda_threads / (PIXELTHREADS * DIMTHREADS));
    const dim3 threads(BATCHTHREADS, PIXELTHREADS, DIMTHREADS);
    const dim3 blocks((B * num_heads + threads.x - 1) / threads.x, (N + threads.y - 1) / threads.y, (tokens_per_patch * topk + threads.z - 1) / threads.z);


    AT_DISPATCH_FLOATING_TYPES_AND_HALF(q.scalar_type(), "qk_forward_cuda", ([&] {
            qk_forward_kernel<scalar_t><<<blocks, threads>>>(
            q.packed_accessor32<scalar_t, 4, at::RestrictPtrTraits>(),
            k_patches.packed_accessor32<scalar_t, 5, at::RestrictPtrTraits>(),
            topk_patch_index.packed_accessor64<int64_t, 4, at::RestrictPtrTraits>(),
            r_weight.packed_accessor32<scalar_t, 4, at::RestrictPtrTraits>(),
            attn_topk.packed_accessor32<scalar_t, 4, at::RestrictPtrTraits>(),
            // k_selected.packed_accessor32<scalar_t, 5, at::RestrictPtrTraits>(),
            B, num_heads, N, num_patches, tokens_per_patch, head_dim, topk
        );
    }));

    return attn_topk;
}