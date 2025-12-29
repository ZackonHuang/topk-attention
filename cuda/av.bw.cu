#include <torch/extension.h>
#include <cmath>

template <typename scalar_t>
__global__ void attn_backward_kernel(
    const at::PackedTensorAccessor32<scalar_t, 4, at::RestrictPtrTraits> grad_output,
    const at::PackedTensorAccessor32<scalar_t, 5, at::RestrictPtrTraits> v_patches,
    const at::PackedTensorAccessor64<int64_t, 4, at::RestrictPtrTraits> topk_patch_index,
    const at::PackedTensorAccessor32<scalar_t, 4, at::RestrictPtrTraits> r_weight,
    at::PackedTensorAccessor32<scalar_t, 4, at::RestrictPtrTraits> grad_attn_topk,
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
            scalar_t sum = scalar_t(0);

            if (patch_index >= 0 && patch_index < num_patches)
            {
                scalar_t weight = r_weight[b][h][n][t];
                #pragma unroll
                for (int d = 0; d < head_dim; ++d)
                {
                    scalar_t grad_output_value = grad_output[b][h][n][d];
                    scalar_t v_value = v_patches[b][h][patch_index][p2][d];
                    sum += grad_output_value * v_value * weight;
                }
                grad_attn_topk[b][h][n][t_p2] = sum;
            }
            
        }
}

template <typename scalar_t>
__global__ void v_backward_kernel(
    const at::PackedTensorAccessor32<scalar_t, 4, at::RestrictPtrTraits> grad_output,
    const at::PackedTensorAccessor32<scalar_t, 4, at::RestrictPtrTraits> attn_topk,
    const at::PackedTensorAccessor64<int64_t, 4, at::RestrictPtrTraits> topk_patch_index,
    const at::PackedTensorAccessor32<scalar_t, 4, at::RestrictPtrTraits> r_weight,
    at::PackedTensorAccessor32<scalar_t, 5, at::RestrictPtrTraits> grad_v_patches,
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

        scalar_t v_sum = 0;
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
                    scalar_t grad_sum = grad_output[b][h][n][d];
                    scalar_t attn_topk_value = attn_topk[b][h][n][t * tokens_per_patch + p2];
                    v_sum += grad_sum * attn_topk_value * weight;
                }
            }
        }
        grad_v_patches[b][h][patch_index][p2][d] = v_sum;
    }




}

std::vector<at::Tensor> attnv_backward_cuda(
    const at::Tensor& grad_output,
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
    const int t_p2 = topk * tokens_per_patch;


    torch::Tensor grad_attn_topk = torch::empty({B, num_heads, N, t_p2}, attn_topk.options());
    torch::Tensor grad_v_patches = torch::empty({B, num_heads, num_patches, tokens_per_patch, head_dim}, v_patches.options());


    const int DIMTHREADS = min(cuda_threads, head_dim);
    const int PIXELTHREADS = min(int(cuda_threads / DIMTHREADS), N);
    const int BATCHTHREADS = max(1, cuda_threads / (PIXELTHREADS * DIMTHREADS));
    const dim3 threads(BATCHTHREADS, PIXELTHREADS, DIMTHREADS);
    const dim3 blocks((B * num_heads + threads.x - 1) / threads.x, (N + threads.y - 1) / threads.y, (head_dim + threads.z - 1) / threads.z);

    const int A_DIMTHREADS = min(cuda_threads, tokens_per_patch * topk);
    const int A_PIXELTHREADS = min(int(cuda_threads / DIMTHREADS), N);
    const int A_BATCHTHREADS = max(1, cuda_threads / (PIXELTHREADS * DIMTHREADS));
    const dim3 A_threads(A_BATCHTHREADS, A_PIXELTHREADS, A_DIMTHREADS);
    const dim3 A_blocks((B * num_heads + threads.x - 1) / threads.x, (N + threads.y - 1) / threads.y, (tokens_per_patch * topk + threads.z - 1) / threads.z);

    AT_DISPATCH_FLOATING_TYPES_AND_HALF(attn_topk.scalar_type(), "attnv_backward_cuda", ([&] {
        attn_backward_kernel<scalar_t><<<A_blocks, A_threads>>>(
            grad_output.packed_accessor32<scalar_t, 4, at::RestrictPtrTraits>(),
            v_patches.packed_accessor32<scalar_t, 5, at::RestrictPtrTraits>(),
            topk_patch_index.packed_accessor64<int64_t, 4, at::RestrictPtrTraits>(),
            r_weight.packed_accessor32<scalar_t, 4, at::RestrictPtrTraits>(),
            grad_attn_topk.packed_accessor32<scalar_t, 4, at::RestrictPtrTraits>(),
            B, num_heads, N, num_patches, tokens_per_patch, head_dim, topk
        );
        v_backward_kernel<scalar_t><<<blocks, threads>>>(
            grad_output.packed_accessor32<scalar_t, 4, at::RestrictPtrTraits>(),
            attn_topk.packed_accessor32<scalar_t, 4, at::RestrictPtrTraits>(),
            topk_patch_index.packed_accessor64<int64_t, 4, at::RestrictPtrTraits>(),
            r_weight.packed_accessor32<scalar_t, 4, at::RestrictPtrTraits>(),
            grad_v_patches.packed_accessor32<scalar_t, 5, at::RestrictPtrTraits>(),
            B, num_heads, N, num_patches, tokens_per_patch, head_dim, topk
        );

    }));

    return {grad_attn_topk, grad_v_patches};
}