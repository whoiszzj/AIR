#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include "bindings.h"
#include "helpers.cuh"
#include "forward.cuh"
#include "forward2d.cuh"
#include "backward.cuh"
#include "backward2d.cuh"
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cstdio>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#include <iostream>
#include <limits>
#include <math.h>
#include <torch/extension.h>
#include <tuple>

namespace cg = cooperative_groups;

namespace {

static_assert(BLOCK_X == 16 && BLOCK_Y == 16 && BLOCK_SIZE == 256,
              "native raster kernels require 16x16 tiles");

void check_tensor(const torch::Tensor &tensor, at::ScalarType dtype,
                  const torch::Tensor &reference, const char *name,
                  bool require_contiguous = true) {
    if (require_contiguous) {
        CHECK_INPUT(tensor);
    } else {
        // Autograd may supply expanded/strided gradients; launches normalize them.
        CHECK_CUDA(tensor);
    }
    TORCH_CHECK(tensor.scalar_type() == dtype, name, " has an unsupported dtype");
    TORCH_CHECK(tensor.device() == reference.device(), name,
                " must be on the same CUDA device as the point tensors");
}

void check_shape(const torch::Tensor &tensor, at::IntArrayRef shape,
                 at::ScalarType dtype, const torch::Tensor &reference,
                 const char *name, bool require_contiguous = true) {
    check_tensor(tensor, dtype, reference, name, require_contiguous);
    TORCH_CHECK(tensor.sizes() == shape, name, " must have shape ", shape);
}

// Contiguous (N,) and (N, 1) have the same flattened native layout.
void check_point_vector(const torch::Tensor &tensor, int64_t num_points,
                        at::ScalarType dtype, const torch::Tensor &reference,
                        const char *name, bool require_contiguous = true) {
    check_tensor(tensor, dtype, reference, name, require_contiguous);
    TORCH_CHECK((tensor.dim() == 1 && tensor.size(0) == num_points) ||
                    (tensor.dim() == 2 && tensor.size(0) == num_points && tensor.size(1) == 1),
                name, " must have shape (N,) or (N, 1)");
}

void check_num_points(int64_t num_points) {
    TORCH_CHECK(num_points > 0 && num_points <= std::numeric_limits<int>::max(),
                "num_points must be positive and fit int32; N=0 is unsupported");
}

void check_image_size(int64_t img_height, int64_t img_width) {
    TORCH_CHECK(img_height > 0 && img_width > 0 &&
                    img_height <= std::numeric_limits<int>::max() &&
                    img_width <= std::numeric_limits<int>::max() &&
                    img_height * img_width <= std::numeric_limits<int>::max(),
                "image height/width must be positive and pixel count must fit int32");
}

int check_tile_bounds(const std::tuple<int, int, int> &tile_bounds) {
    const int64_t tiles_x = std::get<0>(tile_bounds);
    const int64_t tiles_y = std::get<1>(tile_bounds);
    TORCH_CHECK(tiles_x > 0 && tiles_y > 0 && std::get<2>(tile_bounds) == 1,
                "tile_bounds must be positive (tiles_x, tiles_y, 1)");
    const int64_t num_tiles = tiles_x * tiles_y;
    TORCH_CHECK(num_tiles <= std::numeric_limits<int>::max(),
                "tile_bounds product must fit int32");
    return static_cast<int>(num_tiles);
}

int check_image_tiles(const std::tuple<int, int, int> &tile_bounds,
                      int64_t img_height, int64_t img_width) {
    check_image_size(img_height, img_width);
    const int num_tiles = check_tile_bounds(tile_bounds);
    TORCH_CHECK(std::get<0>(tile_bounds) == (img_width - 1) / 16 + 1 &&
                    std::get<1>(tile_bounds) == (img_height - 1) / 16 + 1,
                "tile_bounds must equal (ceil(width/16), ceil(height/16), 1)");
    return num_tiles;
}

void check_block(int64_t block_height, int64_t block_width, int64_t block_z) {
    TORCH_CHECK(block_height == 16 && block_width == 16 && block_z == 1,
                "raster block must be (16, 16, 1)");
}

void check_projection_inputs(int num_points, const torch::Tensor &means2d,
                             const torch::Tensor &scales2d, const torch::Tensor &rotation,
                             int64_t img_height, int64_t img_width) {
    check_num_points(num_points);
    check_image_size(img_height, img_width);
    check_shape(means2d, {num_points, 2}, torch::kFloat32, means2d, "means2d");
    check_shape(scales2d, {num_points, 2}, torch::kFloat32, means2d, "scales2d");
    check_shape(rotation, {num_points, 1}, torch::kFloat32, means2d, "rotation");
}

int check_raster_inputs(const torch::Tensor &gaussian_ids_sorted,
                        const torch::Tensor &tile_bins, const torch::Tensor &xys,
                        const torch::Tensor &conics, const torch::Tensor &colors,
                        const torch::Tensor &opacities, const torch::Tensor &background,
                        int num_tiles) {
    TORCH_CHECK(xys.dim() == 2 && xys.size(1) == 2, "xys must have shape (N, 2)");
    const int64_t num_points = xys.size(0);
    check_num_points(num_points);
    check_shape(xys, {num_points, 2}, torch::kFloat32, xys, "xys");
    check_shape(conics, {num_points, 3}, torch::kFloat32, xys, "conics");
    check_shape(colors, {num_points, 3}, torch::kFloat32, xys, "colors (RGB only)");
    check_shape(opacities, {num_points, 1}, torch::kFloat32, xys, "opacities");
    check_shape(background, {3}, torch::kFloat32, xys, "background");
    check_tensor(gaussian_ids_sorted, torch::kInt32, xys, "gaussian_ids_sorted");
    TORCH_CHECK(gaussian_ids_sorted.dim() == 1 &&
                    gaussian_ids_sorted.numel() <= std::numeric_limits<int>::max(),
                "gaussian_ids_sorted must be an int32 vector with length fitting int32");
    check_shape(tile_bins, {num_tiles, 2}, torch::kInt32, xys, "tile_bins");
    return static_cast<int>(num_points);
}

} // namespace

__global__ void compute_cov2d_bounds_kernel(
    const unsigned num_pts, const float* __restrict__ covs2d, float* __restrict__ conics, float* __restrict__ radii
) {
    unsigned row = cg::this_grid().thread_rank();
    if (row >= num_pts) {
        return;
    }
    int index = row * 3;
    float3 conic;
    float radius;
    float3 cov2d{
        (float)covs2d[index], (float)covs2d[index + 1], (float)covs2d[index + 2]
    };
    compute_cov2d_bounds(cov2d, conic, radius);
    conics[index] = conic.x;
    conics[index + 1] = conic.y;
    conics[index + 2] = conic.z;
    radii[row] = radius;
}

std::tuple<
    torch::Tensor, // output conics
    torch::Tensor> // output radii
compute_cov2d_bounds_tensor(const int num_pts, torch::Tensor &covs2d) {
    check_num_points(num_pts);
    check_shape(covs2d, {num_pts, 3}, torch::kFloat32, covs2d, "covs2d");
    torch::Tensor conics = torch::zeros(
        {num_pts, covs2d.size(1)}, covs2d.options().dtype(torch::kFloat32)
    );
    torch::Tensor radii =
        torch::zeros({num_pts, 1}, covs2d.options().dtype(torch::kFloat32));

    int blocks = (num_pts - 1) / N_THREADS + 1;

    compute_cov2d_bounds_kernel<<<blocks, N_THREADS>>>(
        num_pts,
        covs2d.contiguous().data_ptr<float>(),
        conics.contiguous().data_ptr<float>(),
        radii.contiguous().data_ptr<float>()
    );
    CUDA_CALL(cudaDeviceSynchronize());
    return std::make_tuple(conics, radii);
}

std::tuple<torch::Tensor, torch::Tensor> map_gaussian_to_intersects_tensor(
    const int num_points,
    const int num_intersects,
    const torch::Tensor &xys,
    const torch::Tensor &depths,
    const torch::Tensor &radii,
    const torch::Tensor &cum_tiles_hit,
    const std::tuple<int, int, int> tile_bounds
) {
    TORCH_CHECK(xys.is_cuda(), "sync-control native reference must be a CUDA tensor");
    const c10::cuda::CUDAGuard device_guard(xys.device());
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream(xys.get_device()).stream();

    check_num_points(num_points);
    TORCH_CHECK(num_intersects >= 0, "num_intersects must be nonnegative");
    check_tile_bounds(tile_bounds);
    check_shape(xys, {num_points, 2}, torch::kFloat32, xys, "xys");
    check_point_vector(depths, num_points, torch::kFloat32, xys, "depths");
    check_point_vector(radii, num_points, torch::kInt32, xys, "radii");
    check_point_vector(cum_tiles_hit, num_points, torch::kInt32, xys, "cum_tiles_hit");
    // Raw IEEE bits preserve depth order only for finite, nonnegative depths.
    // Reject invalid depths before the native map launch, even for inactive points.
    TORCH_CHECK(at::isfinite(depths).logical_and(depths.ge(0)).all().item<bool>(),
                "depths must be finite and nonnegative (negative zero is accepted)");

    dim3 tile_bounds_dim3;
    tile_bounds_dim3.x = std::get<0>(tile_bounds);
    tile_bounds_dim3.y = std::get<1>(tile_bounds);
    tile_bounds_dim3.z = std::get<2>(tile_bounds);

    torch::Tensor gaussian_ids_unsorted =
        torch::zeros({num_intersects}, xys.options().dtype(torch::kInt32));
    torch::Tensor isect_ids_unsorted =
        torch::zeros({num_intersects}, xys.options().dtype(torch::kInt64));

    map_gaussian_to_intersects<<<
        (num_points - 1) / N_THREADS + 1,
        N_THREADS, 0, stream>>>(
        num_points,
        (float2 *)xys.contiguous().data_ptr<float>(),
        depths.contiguous().data_ptr<float>(),
        radii.contiguous().data_ptr<int32_t>(),
        cum_tiles_hit.contiguous().data_ptr<int32_t>(),
        tile_bounds_dim3,
        // Outputs.
        isect_ids_unsorted.contiguous().data_ptr<int64_t>(),
        gaussian_ids_unsorted.contiguous().data_ptr<int32_t>()
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return std::make_tuple(isect_ids_unsorted, gaussian_ids_unsorted);
}

// torch::Tensor get_tile_bin_edges_tensor(
//     int num_intersects, const torch::Tensor &isect_ids_sorted
// ) {
//     CHECK_INPUT(isect_ids_sorted);
//     torch::Tensor tile_bins = torch::zeros(
//         {num_intersects, 2}, isect_ids_sorted.options().dtype(torch::kInt32)
//     );
//     get_tile_bin_edges<<<
//         (num_intersects + N_THREADS - 1) / N_THREADS,
//         N_THREADS>>>(
//         num_intersects,
//         isect_ids_sorted.contiguous().data_ptr<int64_t>(),
//         (int2 *)tile_bins.contiguous().data_ptr<int>()
//     );
//     CUDA_CALL(cudaDeviceSynchronize());
//     return tile_bins;
// }

torch::Tensor get_tile_bin_edges_tensor(
    int num_intersects,
    const torch::Tensor &isect_ids_sorted,
    const std::tuple<int,int,int> &tile_bounds
) {
    TORCH_CHECK(isect_ids_sorted.is_cuda(), "sync-control native reference must be a CUDA tensor");
    const c10::cuda::CUDAGuard device_guard(isect_ids_sorted.device());
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream(isect_ids_sorted.get_device()).stream();

    TORCH_CHECK(num_intersects >= 0, "num_intersects must be nonnegative");
    check_shape(isect_ids_sorted, {num_intersects}, torch::kInt64,
                isect_ids_sorted, "isect_ids_sorted");
    const int num_tiles = check_tile_bounds(tile_bounds);

    torch::Tensor tile_bins = torch::zeros(
        {num_tiles, 2}, isect_ids_sorted.options().dtype(torch::kInt32)
    );
    // Empty intersection lists have zero bins and must not launch a zero grid.
    if (num_intersects == 0) {
        return tile_bins;
    }
    get_tile_bin_edges<<<
        (num_intersects - 1) / N_THREADS + 1,
        N_THREADS, 0, stream>>>(
        num_intersects,
        isect_ids_sorted.contiguous().data_ptr<int64_t>(),
        (int2 *)tile_bins.contiguous().data_ptr<int>()
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return tile_bins;
}


std::tuple<
    torch::Tensor,
    torch::Tensor,
    torch::Tensor
> rasterize_forward_sum_tensor(
    const std::tuple<int, int, int> tile_bounds,
    const std::tuple<int, int, int> block,
    const std::tuple<int, int, int> img_size,
    const torch::Tensor &gaussian_ids_sorted,
    const torch::Tensor &tile_bins,
    const torch::Tensor &xys,
    const torch::Tensor &conics,
    const torch::Tensor &colors,
    const torch::Tensor &opacities,
    const torch::Tensor &background
) {
    TORCH_CHECK(xys.is_cuda(), "sync-control native reference must be a CUDA tensor");
    const c10::cuda::CUDAGuard device_guard(xys.device());
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream(xys.get_device()).stream();

    check_block(std::get<1>(block), std::get<0>(block), std::get<2>(block));
    TORCH_CHECK(std::get<2>(img_size) == 1, "img_size must have z=1");
    const int num_tiles = check_image_tiles(tile_bounds, std::get<1>(img_size),
                                            std::get<0>(img_size));
    check_raster_inputs(gaussian_ids_sorted, tile_bins, xys, conics, colors,
                        opacities, background, num_tiles);

    dim3 tile_bounds_dim3;
    tile_bounds_dim3.x = std::get<0>(tile_bounds);
    tile_bounds_dim3.y = std::get<1>(tile_bounds);
    tile_bounds_dim3.z = std::get<2>(tile_bounds);

    dim3 block_dim3;
    block_dim3.x = std::get<0>(block);
    block_dim3.y = std::get<1>(block);
    block_dim3.z = std::get<2>(block);

    dim3 img_size_dim3;
    img_size_dim3.x = std::get<0>(img_size);
    img_size_dim3.y = std::get<1>(img_size);
    img_size_dim3.z = std::get<2>(img_size);

    const int channels = colors.size(1);
    const int img_width = img_size_dim3.x;
    const int img_height = img_size_dim3.y;

    torch::Tensor out_img = torch::zeros(
        {img_height, img_width, channels}, xys.options().dtype(torch::kFloat32)
    );
    torch::Tensor final_Ts = torch::zeros(
        {img_height, img_width}, xys.options().dtype(torch::kFloat32)
    );
    torch::Tensor final_idx = torch::zeros(
        {img_height, img_width}, xys.options().dtype(torch::kInt32)
    );

    rasterize_forward_sum<<<tile_bounds_dim3, block_dim3, 0, stream>>>(
        tile_bounds_dim3,
        img_size_dim3,
        gaussian_ids_sorted.contiguous().data_ptr<int32_t>(),
        (int2 *)tile_bins.contiguous().data_ptr<int>(),
        (float2 *)xys.contiguous().data_ptr<float>(),
        (float3 *)conics.contiguous().data_ptr<float>(),
        (float3 *)colors.contiguous().data_ptr<float>(),
        opacities.contiguous().data_ptr<float>(),
        final_Ts.contiguous().data_ptr<float>(),
        final_idx.contiguous().data_ptr<int>(),
        (float3 *)out_img.contiguous().data_ptr<float>(),
        (float3 *)background.contiguous().data_ptr<float>()
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(out_img, final_Ts, final_idx);
}


std::tuple<
    torch::Tensor, // dL_dxy
    torch::Tensor, // dL_dconic
    torch::Tensor, // dL_dcolors
    torch::Tensor  // dL_dopacity
> rasterize_backward_sum_tensor(
    const unsigned img_height,
    const unsigned img_width,
    const unsigned BLOCK_H,
    const unsigned BLOCK_W,
    const torch::Tensor &gaussians_ids_sorted,
    const torch::Tensor &tile_bins,
    const torch::Tensor &xys,
    const torch::Tensor &conics,
    const torch::Tensor &colors,
    const torch::Tensor &opacities,
    const torch::Tensor &background,
    const torch::Tensor &final_Ts,
    const torch::Tensor &final_idx,
    const torch::Tensor &v_output, // dL_dout_color
    const torch::Tensor &v_output_alpha
){
    TORCH_CHECK(xys.is_cuda(), "sync-control native reference must be a CUDA tensor");
    const c10::cuda::CUDAGuard device_guard(xys.device());
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream(xys.get_device()).stream();

    check_block(BLOCK_H, BLOCK_W, 1);
    check_image_size(img_height, img_width);
    const std::tuple<int, int, int> tile_bounds_tuple = {
        (img_width - 1) / 16 + 1, (img_height - 1) / 16 + 1, 1
    };
    const int num_tiles = check_image_tiles(tile_bounds_tuple, img_height, img_width);
    const int num_points = check_raster_inputs(gaussians_ids_sorted, tile_bins, xys,
                                               conics, colors, opacities, background, num_tiles);
    check_shape(final_Ts, {img_height, img_width}, torch::kFloat32, xys, "final_Ts");
    check_shape(final_idx, {img_height, img_width}, torch::kInt32, xys, "final_idx");
    check_shape(v_output, {img_height, img_width, 3}, torch::kFloat32, xys, "v_output", false);
    check_shape(v_output_alpha, {img_height, img_width}, torch::kFloat32, xys, "v_output_alpha", false);

    const dim3 tile_bounds = {
        static_cast<unsigned>(std::get<0>(tile_bounds_tuple)),
        static_cast<unsigned>(std::get<1>(tile_bounds_tuple)), 1
    };
    const dim3 block(BLOCK_W, BLOCK_H, 1);
    const dim3 img_size = {img_width, img_height, 1};
    const int channels = colors.size(1);

    torch::Tensor v_xy = torch::zeros({num_points, 2}, xys.options());
    torch::Tensor v_conic = torch::zeros({num_points, 3}, xys.options());
    torch::Tensor v_colors =
        torch::zeros({num_points, channels}, xys.options());
    torch::Tensor v_opacity = torch::zeros({num_points, 1}, xys.options());

    rasterize_backward_sum_kernel<<<tile_bounds, block, 0, stream>>>(
        tile_bounds,
        img_size,
        gaussians_ids_sorted.contiguous().data_ptr<int>(),
        (int2 *)tile_bins.contiguous().data_ptr<int>(),
        (float2 *)xys.contiguous().data_ptr<float>(),
        (float3 *)conics.contiguous().data_ptr<float>(),
        (float3 *)colors.contiguous().data_ptr<float>(),
        opacities.contiguous().data_ptr<float>(),
        (float3 *)background.contiguous().data_ptr<float>(),
        final_Ts.contiguous().data_ptr<float>(),
        final_idx.contiguous().data_ptr<int>(),
        (float3 *)v_output.contiguous().data_ptr<float>(),
        v_output_alpha.contiguous().data_ptr<float>(),
        (float2 *)v_xy.contiguous().data_ptr<float>(),
        (float3 *)v_conic.contiguous().data_ptr<float>(),
        (float3 *)v_colors.contiguous().data_ptr<float>(),
        v_opacity.contiguous().data_ptr<float>()
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(v_xy, v_conic, v_colors, v_opacity);
}

std::tuple<
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor
> project_gaussians_2d_scale_rot_forward_tensor(
    const int num_points,
    torch::Tensor &means2d,
    torch::Tensor &scales2d,
    torch::Tensor &rotation,
    const unsigned img_height,
    const unsigned img_width,
    const std::tuple<int, int, int> tile_bounds,
    const float clip_thresh
) {
    TORCH_CHECK(means2d.is_cuda(), "sync-control native reference must be a CUDA tensor");
    const c10::cuda::CUDAGuard device_guard(means2d.device());
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream(means2d.get_device()).stream();

    check_projection_inputs(num_points, means2d, scales2d, rotation, img_height, img_width);
    check_image_tiles(tile_bounds, img_height, img_width);

    dim3 img_size_dim3;
    img_size_dim3.x = img_width;
    img_size_dim3.y = img_height;

    dim3 tile_bounds_dim3;
    tile_bounds_dim3.x = std::get<0>(tile_bounds);
    tile_bounds_dim3.y = std::get<1>(tile_bounds);
    tile_bounds_dim3.z = std::get<2>(tile_bounds);

    // Triangular covariance.
    torch::Tensor xys_d =
        torch::zeros({num_points, 2}, means2d.options().dtype(torch::kFloat32));
    torch::Tensor depths_d =
        torch::zeros({num_points}, means2d.options().dtype(torch::kFloat32));
    torch::Tensor radii_d =
        torch::zeros({num_points}, means2d.options().dtype(torch::kInt32));
    torch::Tensor conics_d =
        torch::zeros({num_points, 3}, means2d.options().dtype(torch::kFloat32));
    torch::Tensor num_tiles_hit_d =
        torch::zeros({num_points}, means2d.options().dtype(torch::kInt32));

    // printf("hello! this is in project_gaussians_2d_scale_rot_forward_tensor\n");
    // printf("num_points: %d\n", num_points);
    // printf("img_width: %d\n", img_width);
    // printf("img_height: %d\n", img_height);
    // printf("tile_bounds: %d %d %d\n", std::get<0>(tile_bounds), std::get<1>(tile_bounds), std::get<2>(tile_bounds));
    // printf("clip_thresh: %f\n", clip_thresh);

    project_gaussians_2d_scale_rot_forward_kernel<<<(num_points - 1) / N_THREADS + 1, N_THREADS, 0, stream>>>(
        num_points,
        (float2 *)means2d.contiguous().data_ptr<float>(),
        (float2 *)scales2d.contiguous().data_ptr<float>(),
        (float *)rotation.contiguous().data_ptr<float>(),
        img_size_dim3,
        tile_bounds_dim3,
        clip_thresh,
        // Outputs.
        (float2 *)xys_d.contiguous().data_ptr<float>(),
        depths_d.contiguous().data_ptr<float>(),
        radii_d.contiguous().data_ptr<int>(),
        (float3 *)conics_d.contiguous().data_ptr<float>(),
        num_tiles_hit_d.contiguous().data_ptr<int32_t>()
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(
        xys_d, depths_d, radii_d, conics_d, num_tiles_hit_d
    );
}


std::tuple<
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor
> project_gaussians_2d_scale_rot_backward_tensor(
    const int num_points,
    torch::Tensor &means2d,
    torch::Tensor &scales2d,
    torch::Tensor &rotation,
    const unsigned img_height,
    const unsigned img_width,
    torch::Tensor &radii,
    torch::Tensor &conics,
    torch::Tensor &v_xy,
    torch::Tensor &v_depth,
    torch::Tensor &v_conic
) {
    TORCH_CHECK(means2d.is_cuda(), "sync-control native reference must be a CUDA tensor");
    const c10::cuda::CUDAGuard device_guard(means2d.device());
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream(means2d.get_device()).stream();

    check_projection_inputs(num_points, means2d, scales2d, rotation, img_height, img_width);
    check_point_vector(radii, num_points, torch::kInt32, means2d, "radii");
    check_shape(conics, {num_points, 3}, torch::kFloat32, means2d, "conics");
    check_shape(v_xy, {num_points, 2}, torch::kFloat32, means2d, "v_xy", false);
    check_point_vector(v_depth, num_points, torch::kFloat32, means2d, "v_depth", false);
    check_shape(v_conic, {num_points, 3}, torch::kFloat32, means2d, "v_conic", false);

    dim3 img_size_dim3;
    img_size_dim3.x = img_width;
    img_size_dim3.y = img_height;

    // Triangular covariance.
    torch::Tensor v_cov2d =
        torch::zeros({num_points, 3}, means2d.options().dtype(torch::kFloat32));
    torch::Tensor v_scale =
        torch::zeros({num_points, 2}, means2d.options().dtype(torch::kFloat32));
    torch::Tensor v_rot =
        torch::zeros({num_points, 1}, means2d.options().dtype(torch::kFloat32));
    torch::Tensor v_mean2d =
        torch::zeros({num_points, 2}, means2d.options().dtype(torch::kFloat32));

    project_gaussians_2d_scale_rot_backward_kernel<<<
        (num_points - 1) / N_THREADS + 1,
        N_THREADS, 0, stream>>>(
        num_points,
        (float2 *)means2d.contiguous().data_ptr<float>(),
        (float2 *)scales2d.contiguous().data_ptr<float>(),
        (float *)rotation.contiguous().data_ptr<float>(),
        img_size_dim3,
        radii.contiguous().data_ptr<int32_t>(),
        (float3 *)conics.contiguous().data_ptr<float>(),
        (float2 *)v_xy.contiguous().data_ptr<float>(),
        v_depth.contiguous().data_ptr<float>(),
        (float3 *)v_conic.contiguous().data_ptr<float>(),
        // Outputs.
        (float3 *)v_cov2d.contiguous().data_ptr<float>(),
        (float2 *)v_mean2d.contiguous().data_ptr<float>(),
        (float2 *)v_scale.contiguous().data_ptr<float>(),
        (float *)v_rot.contiguous().data_ptr<float>()
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    // printf("project_gaussians_2d_scale_rot_backward_tensor done\n");
    return std::make_tuple(v_cov2d, v_mean2d, v_scale, v_rot);
} 