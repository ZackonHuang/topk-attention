#include <torch/extension.h>
#include <ATen/ATen.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

template <typename scalar_t>
__global__ void mask_backward_kernel(
    const at::PackedTensorAccessor32<scalar_t, 4, at::RestrictPtrTraits> grad_mask_selected,
    const at::PackedTensorAccessor64<int64_t, 4, at::RestrictPtrTraits> topk_patch_index,
    at::PackedTensorAccessor32<scalar_t, 4, at::RestrictPtrTraits> grad_mask_patches,
    int B, int num_heads, int N, int num_patches, int tokens_per_patch, int topk)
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

        scalar_t grad_sum = 0;

        if (patch_index >= 0 && patch_index < num_patches)
        {
            grad_sum = grad_mask_selected[h][n][patch_index][p2];
        }
        grad_mask_patches[h][n][patch_index][p2] = grad_sum;

    }
}

at::Tensor mask_backward_cuda(
    const at::Tensor& grad_mask_selected,
    const at::Tensor& topk_patch_index,
    int cuda_threads)
{
    const int B = topk_patch_index.size(0);
    const int num_heads = grad_mask_selected.size(0);
    const int N = grad_mask_selected.size(2);
    const int num_patches = grad_mask_selected.size(1);
    const int tokens_per_patch = grad_mask_selected.size(3);
    const int topk = topk_patch_index.size(-1);

    torch::Tensor grad_mask_patches = torch::empty({num_heads, N, num_patches, tokens_per_patch}, grad_mask_selected.options());



    const int DIMTHREADS = min(cuda_threads, topk);
    const int PIXELTHREADS = min(int(cuda_threads / DIMTHREADS), num_patches * tokens_per_patch);
    const int BATCHTHREADS = max(1, cuda_threads / (PIXELTHREADS * DIMTHREADS));
    const dim3 threads(BATCHTHREADS, PIXELTHREADS, DIMTHREADS);
    const dim3 blocks((B * num_heads + threads.x - 1) / threads.x, (num_patches * tokens_per_patch + threads.y - 1) / threads.y, (topk + threads.z - 1) / threads.z);

    AT_DISPATCH_FLOATING_TYPES_AND_HALF(grad_mask_selected.scalar_type(), "mask_backward_cuda", ([&] {
        mask_backward_kernel<scalar_t><<<blocks, threads>>>(
            grad_mask_selected.packed_accessor32<scalar_t, 4, at::RestrictPtrTraits>(),
            topk_patch_index.packed_accessor64<int64_t, 4, at::RestrictPtrTraits>(),
            grad_mask_patches.packed_accessor32<scalar_t, 4, at::RestrictPtrTraits>(),
            B, num_heads, N, num_patches, tokens_per_patch, topk
        );
    }));

    return grad_mask_patches;
}