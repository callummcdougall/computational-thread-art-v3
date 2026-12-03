"""
Other ways to split an image into one image per thread color, as an alternative to dithering. Set `color_method` in a
recipe to "mix" or "layers" to use them.

Both treat each pixel as a blend of the palette: pixel = sum(weight * color), weights >= 0 and adding up to 1.

  mix:    solves for the weights directly
  layers: from Tan et al. 2016, "Decomposing Images into Layers via RGB-space Geometry". Finds the opacity of each color
          as if they were painted over each other in palette order, then works out how much of each stays visible. (We
          skip their way of choosing a palette, since recipes already have one.)
"""

import numpy as np
import torch as t
from jaxtyping import Float
from scipy.optimize import minimize
from torch import Tensor
from torch.nn.functional import interpolate


def visible_weights(alphas: Float[Tensor, "n y x"]) -> Float[Tensor, "n+1 y x"]:
    """How much of the background and each layer you can see, given the opacity of each layer (bottom to top)."""
    weights = [t.ones_like(alphas[0])]
    for alpha in alphas:
        weights = [w * (1 - alpha) for w in weights] + [alpha]
    return t.stack(weights)


def roughness(x: Float[Tensor, "n y x"]) -> Tensor:
    """Mean squared change between neighbouring pixels."""
    return (x[:, 1:] - x[:, :-1]).pow(2).mean() + (x[:, :, 1:] - x[:, :, :-1]).pow(2).mean()


def _minimize(loss_fn, x0: Tensor, n_iters: int) -> Tensor:
    """Minimizes with L-BFGS-B, keeping all values between 0 and 1."""

    def value_and_grad(x: np.ndarray):
        x = t.tensor(x, dtype=t.float32).reshape(x0.shape).requires_grad_()
        loss = loss_fn(x)
        (grad,) = t.autograd.grad(loss, x)
        return loss.item(), grad.numpy().astype(np.float64).ravel()

    result = minimize(
        value_and_grad, x0.double().numpy().ravel(), jac=True, method="L-BFGS-B", bounds=[(0, 1)] * x0.numel(),
        options={"maxiter": n_iters, "ftol": 1e-12, "gtol": 1e-10},
    )  # fmt: skip
    return t.tensor(result.x, dtype=t.float32).reshape(x0.shape)


def split_colors(
    image: Float[Tensor, "y x 3"],
    palette: list[tuple[int, int, int]],
    method: str = "mix",
    size: int = 240,
    smooth: float = 0.02,
    sparse: float = 0.002,
    n_iters: int = 120,
) -> Float[Tensor, "n_colors y x"]:
    """
    Args:
        image: RGB image, values 0 to 255
        size: the longest side we solve at (the result is scaled back up, then blurred later anyway)
        smooth: how strongly neighbouring pixels should agree
        sparse: how strongly to prefer using few colors per pixel
    """
    assert method in ["mix", "layers"], f"Unknown color_method: {method!r}"
    y, x = image.shape[:2]
    target_full = image.float().permute(2, 0, 1)[None] / 255
    colors = t.tensor(palette).float() / 255
    n_free = len(palette) - (method == "layers")
    solution = t.full((n_free, 2, 2), 0.5 if method == "layers" else 1 / n_free)

    def get_weights(v: Tensor) -> Tensor:
        return visible_weights(v) if method == "layers" else v

    # Solve at a small size first, then use that as the starting point for the next size up
    for scale in [size // 4, size // 2, size]:
        sf = min(1.0, scale / max(y, x))
        shape = (max(8, round(y * sf)), max(8, round(x * sf)))
        target = interpolate(target_full, shape, mode="area")[0]
        solution = interpolate(solution[None], shape, mode="bilinear")[0].clamp(0, 1)

        def loss_fn(v: Tensor) -> Tensor:
            weights = get_weights(v)
            loss = (t.einsum("nyx,nc->cyx", weights, colors) - target).pow(2).mean()
            if method == "mix":
                loss = loss + 10 * (weights.sum(0) - 1).pow(2).mean()
            # Rewarding big weights is the same as preferring few colors (the weights add up to 1). For "layers" this is
            # the paper's opacity term, which rewards see-through layers
            concentration = (1 - v).pow(2).mean() if method == "layers" else weights.pow(2).sum(0).mean()
            return loss + smooth * roughness(v) - sparse * concentration

        solution = _minimize(loss_fn, solution, n_iters)

    weights = get_weights(solution)
    weights = weights / weights.sum(0).clamp(min=1e-6)
    return interpolate(weights[None], (y, x), mode="bilinear")[0]
