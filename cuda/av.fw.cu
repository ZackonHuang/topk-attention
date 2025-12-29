#include <torch/extension.h>
#include <cmath>


template <typename scalar_t>
__global__ void attnv_forward_kernel(
    const at::PackedTensorAccessor32<scalar_t, 4, at::RestrictPtrTraits> attn_topk,
    const at::PackedTensorAccessor32<scalar_t, 5, at::RestrictPtrTraits> v_patches,
    const at::PackedTensorAccessor64<int64_t, 4, at::RestrictPtrTraits> topk_patch_index,
    const at::PackedTensorAccessor32<scalar_t, 4, at::RestrictPtrTraits> r_weight,
    at::PackedTensorAccessor32<scalar_t, 4, at::RestrictPtrTraits> output,
    int B, int num_heads, int N, int num_patches, int tokens_per_patch, int head_dim, int topk)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < (B * num_heads) && y < N && z < head_dim)
    {
        const int b = x / num_heads;
        const int h = x % num_heads;
        const int n = y;
        const int d = z;
        scalar_t sum = scalar_t(0);
        #pragma unroll
        for (int t = 0; t < topk; ++t)
        {
            int patch_index = topk_patch_index[b][h][n][t];
            if (patch_index >= 0 && patch_index < num_patches)
            {
                #pragma unroll
                for (int p2 = 0; p2 < tokens_per_patch; ++p2)
                {
                    scalar_t v_value = v_patches[b][h][patch_index][p2][d];
                    scalar_t weight = r_weight[b][h][n][t];         
                    sum += attn_topk[b][h][n][t * tokens_per_patch + p2] * v_value * weight;
                }
            }
        }
        output[b][h][n][d] = sum;
    }
}

at::Tensor attnv_forward_cuda(
    const at::Tensor& attn_topk,
    const at::Tensor& v_patches,
    const at::Tensor& topk_patch_index,
    const at::Tensor& r_weight,
    int cuda_threads)
{
    const int B = v_patches.size(0);
    const int num_heads = v_patches.size(1);
    const int num_patches = v_patches.size(2);
    const int tokens_per_patch = v_patches.size(3);
    const int head_dim = v_patches.size(4);
    const int N = topk_patch_index.size(-2);
    const int topk = topk_patch_index.size(-1);

    torch::Tensor output = torch::empty({B, num_heads, N, head_dim}, attn_topk.options());


    const int DIMTHREADS = min(cuda_threads, head_dim);
    const int PIXELTHREADS = min(int(cuda_threads / DIMTHREADS), N);
    const int BATCHTHREADS = max(1, cuda_threads / (PIXELTHREADS * DIMTHREADS));

    const dim3 threads(BATCHTHREADS, PIXELTHREADS, DIMTHREADS);
    const dim3 blocks(((B * num_heads) + threads.x - 1) / threads.x, (N + threads.y - 1) / threads.y, (head_dim + threads.z - 1) / threads.z);

    AT_DISPATCH_FLOATING_TYPES_AND_HALF(v_patches.scalar_type(), "kv_attnv_forward_cuda", ([&] {
        attnv_forward_kernel<scalar_t><<<blocks, threads>>>(
            attn_topk.packed_accessor32<scalar_t, 4, at::RestrictPtrTraits>(),
            v_patches.packed_accessor32<scalar_t, 5, at::RestrictPtrTraits>(),
            topk_patch_index.packed_accessor64<int64_t, 4, at::RestrictPtrTraits>(),
            r_weight.packed_accessor32<scalar_t, 4, at::RestrictPtrTraits>(),
            output.packed_accessor32<scalar_t, 4, at::RestrictPtrTraits>(),
            // v_selected.packed_accessor32<scalar_t, 5, at::RestrictPtrTraits>(),
            B, num_heads, N, num_patches, tokens_per_patch, head_dim, topk
        );
    }));

    return output;
}