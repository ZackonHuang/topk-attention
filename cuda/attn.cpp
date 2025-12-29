#include <torch/extension.h>
#include <vector>

#define CHECK_CUDA(x) TORCH_CHECK(x.is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")
#define CHECK_INPUT(x) CHECK_CUDA(x); CHECK_CONTIGUOUS(x)

// CUDA forward declarations
at::Tensor qk_forward_cuda(
    const at::Tensor& q,
    const at::Tensor& k_patches,
    const at::Tensor& topk_patch_index,
    const at::Tensor& r_weight,
    int cuda_threads);
std::vector<at::Tensor> qk_backward_cuda(
    const at::Tensor& grad_attn,
    const at::Tensor& q,
    const at::Tensor& k_patches,
    const at::Tensor& topk_patch_index,
    const at::Tensor& r_weight,
    int cuda_threads);

// C++ interface
at::Tensor qk_forward(
    const at::Tensor& q,
    const at::Tensor& k_patches,
    const at::Tensor& topk_patch_index,
    const at::Tensor& r_weight,
    int cuda_threads)
{
    // Ensure the inputs are on the same device
    CHECK_INPUT(q);
    CHECK_INPUT(k_patches);

    return qk_forward_cuda(q, k_patches, topk_patch_index, r_weight, cuda_threads);
}

std::vector<at::Tensor> qk_backward(
    const at::Tensor& grad_attn,
    const at::Tensor& q,
    const at::Tensor& k_patches,
    const at::Tensor& topk_patch_index,
    const at::Tensor& r_weight,
    int cuda_threads)
{
    return qk_backward_cuda(grad_attn, q, k_patches, topk_patch_index, r_weight, cuda_threads);
}


// CUDA forward declarations
at::Tensor attnv_forward_cuda(
    const at::Tensor& attn_topk,
    const at::Tensor& v_patches,
    const at::Tensor& topk_patch_index,
    const at::Tensor& r_weight,
    int cuda_threads);
std::vector<at::Tensor> attnv_backward_cuda(
    const at::Tensor& grad_output,
    const at::Tensor& attn_topk,
    const at::Tensor& v_patches,
    const at::Tensor& topk_patch_index,
    const at::Tensor& r_weight,
    int cuda_threads);

// C++ interface
at::Tensor attnv_forward(
    const at::Tensor& attn_topk,
    const at::Tensor& v_patches,
    const at::Tensor& topk_patch_index,
    const at::Tensor& r_weight,
    int cuda_threads)
{
    CHECK_INPUT(v_patches);
    return attnv_forward_cuda(attn_topk, v_patches, topk_patch_index, r_weight, cuda_threads);
}
std::vector<at::Tensor> attnv_backward(
    const at::Tensor& grad_output,
    const at::Tensor& attn_topk,
    const at::Tensor& v_patches,
    const at::Tensor& topk_patch_index,
    const at::Tensor& r_weight,
    int cuda_threads)
{
    return attnv_backward_cuda(grad_output, attn_topk, v_patches, topk_patch_index, r_weight, cuda_threads);
}


// CUDA forward declarations
at::Tensor mask_forward_cuda(
    const at::Tensor& mask_patches,
    const at::Tensor& topk_patch_index,
    int cuda_threads);
at::Tensor mask_backward_cuda(
    const at::Tensor& grad_mask_selected,
    const at::Tensor& topk_patch_index,
    int cuda_threads);

// C++ interface
at::Tensor mask_forward(
    const at::Tensor& mask_patches,
    const at::Tensor& topk_patch_index,
    int cuda_threads)
{
    CHECK_INPUT(mask_patches);
    return mask_forward_cuda(mask_patches, topk_patch_index, cuda_threads);
}

at::Tensor mask_backward(
    const at::Tensor& grad_mask_selected,
    const at::Tensor& topk_patch_index,
    int cuda_threads)
{
    return mask_backward_cuda(grad_mask_selected, topk_patch_index, cuda_threads);
}





PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("qk_forward", &qk_forward, "Calculate QK Multiply Forward (CUDA)");
    m.def("qk_backward", &qk_backward, "Calculate QK Multiply Backward (CUDA)");
    m.def("attnv_forward", &attnv_forward, "Calculate AttnV Multiply Forward (CUDA)");
    m.def("attnv_backward", &attnv_backward, "Calculate AttnV Multiply Backward (CUDA)");
    m.def("mask_forward", &mask_forward, "Calculate Mask Multiply Forward (CUDA)");
    m.def("mask_backward", &mask_backward, "Calculate Mask Multiply Backward (CUDA)");
}