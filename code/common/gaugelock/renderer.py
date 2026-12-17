from __future__ import annotations

import torch

from .camera import RasterCamera


def validate_center_gradient_mode(
    means: torch.Tensor, *, allow_trainable_centers: bool
) -> None:
    """Enforce the requested center mode without breaking evaluation.

    Frozen GaugeLock runs reject any autograd path through ``means3D``.
    The explicit free-center control permits that path during training, while
    evaluation under ``torch.no_grad()`` is expected to materialize detached
    centers.
    """

    if allow_trainable_centers:
        if torch.is_grad_enabled() and not means.requires_grad:
            raise RuntimeError(
                "Trainable-center rasterization lost the means3D gradient path"
            )
    elif means.requires_grad:
        raise RuntimeError("GaugeLock centers must be frozen")


class FrozenSurfelRasterizer:
    """Native 2DGS rasterizer, frozen by default with an explicit control mode."""

    def __init__(self, background=(1.0, 1.0, 1.0), debug: bool = False,
                 validate_inputs: bool = False,
                 allow_trainable_centers: bool = False):
        try:
            from diff_surfel_rasterization import GaussianRasterizationSettings, GaussianRasterizer
        except Exception as exc:  # pragma: no cover - CUDA-only
            raise RuntimeError(
                "diff_surfel_rasterization is unavailable. Run install_backend.sh first."
            ) from exc
        self.settings_cls = GaussianRasterizationSettings
        self.rasterizer_cls = GaussianRasterizer
        self.background = tuple(float(x) for x in background)
        self.debug = bool(debug)
        self.validate_inputs = bool(validate_inputs)
        self.allow_trainable_centers = bool(allow_trainable_centers)

    def __call__(self, components: dict[str, torch.Tensor], camera: RasterCamera) -> dict[str, torch.Tensor]:
        means = components["means3D"]
        scales = components["scales"]
        rotations = components["rotations"]
        opacities = components["opacities"]
        shs = components.get("shs")
        colors = components.get("colors")
        sh_degree = int(components.get("sh_degree", 0))
        if (shs is None) == (colors is None):
            raise RuntimeError("Provide exactly one of shs or colors")
        validate_center_gradient_mode(
            means, allow_trainable_centers=self.allow_trainable_centers
        )
        check_values = [("means", means), ("scales", scales), ("rotations", rotations),
                        ("opacities", opacities)]
        check_values.append(("shs", shs) if shs is not None else ("colors", colors))
        for name, value in check_values:
            if not value.is_cuda:
                raise RuntimeError(f"{name} must be on CUDA")
            if self.validate_inputs and not torch.isfinite(value).all():
                raise RuntimeError(f"{name} contains non-finite values")

        bg = means.new_tensor(self.background)
        settings = self.settings_cls(
            image_height=int(camera.H),
            image_width=int(camera.W),
            tanfovx=float(camera.tanfovx),
            tanfovy=float(camera.tanfovy),
            bg=bg,
            scale_modifier=1.0,
            viewmatrix=camera.world_view_transform,
            projmatrix=camera.full_proj_transform,
            sh_degree=sh_degree,
            campos=camera.camera_center,
            prefiltered=False,
            debug=self.debug,
        )
        rasterizer = self.rasterizer_cls(raster_settings=settings)
        # Frozen runs retain the original no-center-gradient behavior.  The
        # explicit free-center control opts into the native screen-space
        # gradient path as well; this mirrors the standard 2DGS training call
        # but still performs no densification.
        track_center_grad = self.allow_trainable_centers and torch.is_grad_enabled()
        means2D = torch.zeros_like(means, requires_grad=track_center_grad)
        image, radii, allmap = rasterizer(
            means3D=means,
            means2D=means2D,
            shs=shs,
            colors_precomp=colors,
            opacities=opacities,
            scales=scales,
            rotations=rotations,
            cov3D_precomp=None,
        )
        alpha = allmap[1:2]
        depth_expected = torch.nan_to_num(allmap[0:1] / alpha.clamp_min(1e-8), 0.0)
        depth_median = torch.nan_to_num(allmap[5:6], 0.0)
        normal_view = allmap[2:5]
        normal_world = (normal_view.permute(1, 2, 0) @ camera.world_view_transform[:3, :3].T).permute(2, 0, 1)
        return {
            "rgb": image,
            "alpha": alpha,
            "depth_expected": depth_expected,
            "depth_median": depth_median,
            "normal_world": normal_world,
            "distortion": allmap[6:7],
            "radii": radii,
            "visibility": radii > 0,
            "means2D": means2D,
        }
