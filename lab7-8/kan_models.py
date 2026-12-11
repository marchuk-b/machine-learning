import math

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["KANLayer", "KAN", "MLP", "count_params"]


class KANLayer(nn.Module):
    # Один шар KAN: матриця навчуваних одновимірних функцій
    # phi_{j,i}(x_i) = w_b*silu(x_i) + sum_m c_m B_m(x_i)

    def __init__(self, in_features, out_features, grid_size=5, spline_order=3,
                 grid_range=(-3.0, 3.0), init_scale=0.1):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.G, self.k = grid_size, spline_order
        h = (grid_range[1] - grid_range[0]) / grid_size
        knots = torch.arange(-spline_order, grid_size + spline_order + 1, dtype=torch.float32) * h + grid_range[0]
        self.register_buffer("grid", knots.expand(in_features, -1).contiguous())      # [in, G+2k+1]
        self.base_weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5))
        self.spline_weight = nn.Parameter(torch.empty(out_features, in_features, grid_size + spline_order))
        nn.init.normal_(self.spline_weight, mean=0.0, std=init_scale)
        self.base_act = nn.SiLU()

    def b_splines(self, x):
        # Базис B-сплайнів. x: [B, in] -> [B, in, G+k] (рекурсія Кокса — де Бура)
        grid = self.grid
        x = x.unsqueeze(-1)                                                           # [B, in, 1]
        bases = ((x >= grid[:, :-1]) & (x < grid[:, 1:])).to(x.dtype)                 # порядок 0
        for p in range(1, self.k + 1):
            left = (x - grid[:, :-(p + 1)]) / (grid[:, p:-1] - grid[:, :-(p + 1)]) * bases[:, :, :-1]
            right = (grid[:, p + 1:] - x) / (grid[:, p + 1:] - grid[:, 1:-p]) * bases[:, :, 1:]
            bases = left + right
        return bases.contiguous()

    def forward(self, x):
        base_out = F.linear(self.base_act(x), self.base_weight)                       # [B, out]
        spline_out = F.linear(self.b_splines(x).reshape(x.size(0), -1),
                              self.spline_weight.reshape(self.out_features, -1))      # [B, out]
        return base_out + spline_out

    @torch.no_grad()
    def update_grid(self, x, grid_eps=0.5, margin=0.01):
        # Підлаштовує вузли сітки під розподіл входів x [B, in] і перераховує коефіцієнти (МНК),
        # щоб зберегти поточну сплайнову функцію
        B = x.size(0)
        splines = self.b_splines(x).permute(1, 0, 2)                                  # [in, B, nc]
        coeff = self.spline_weight.permute(1, 2, 0)                                   # [in, nc, out]
        y_spline = torch.bmm(splines, coeff).permute(1, 0, 2)                         # [B, in, out]

        x_sorted = torch.sort(x, dim=0)[0]                                            # [B, in]
        idx = torch.linspace(0, B - 1, self.G + 1).round().long()
        grid_adaptive = x_sorted[idx]                                                 # [G+1, in]
        step = (x_sorted[-1] - x_sorted[0] + 2 * margin) / self.G                     # [in]
        grid_uniform = torch.arange(self.G + 1, dtype=x.dtype).unsqueeze(1) * step.unsqueeze(0) + x_sorted[0] - margin
        g = grid_eps * grid_uniform + (1 - grid_eps) * grid_adaptive                  # [G+1, in]
        g = torch.cat([g[:1] - step * torch.arange(self.k, 0, -1, dtype=x.dtype).unsqueeze(1),
                       g,
                       g[-1:] + step * torch.arange(1, self.k + 1, dtype=x.dtype).unsqueeze(1)], dim=0)
        self.grid.copy_(g.T)                                                          # [in, G+2k+1]

        A = self.b_splines(x).permute(1, 0, 2)                                        # [in, B, nc]
        sol = torch.linalg.lstsq(A, y_spline.permute(1, 0, 2)).solution               # [in, nc, out]
        if torch.isfinite(sol).all():                                                 # захист від виродженого МНК
            self.spline_weight.copy_(sol.permute(2, 0, 1))

    @torch.no_grad()
    def edge_function(self, i, j, xs):
        # Значення функції ребра i->j у точках xs [N] (базова гілка + сплайн)
        full = torch.zeros(xs.numel(), self.in_features, dtype=xs.dtype)
        full[:, i] = xs
        spline = self.b_splines(full)[:, i, :] @ self.spline_weight[j, i]
        return self.base_weight[j, i] * self.base_act(xs) + spline

    def regularization(self, entropy_weight=0.0):
        # Штраф розрідженості: сума середніх |c| по ребрах (+ опційно ентропія розподілу)
        l1 = self.spline_weight.abs().mean(-1)                                        # [out, in]
        reg = l1.sum()
        if entropy_weight > 0:
            p = l1 / (reg + 1e-8)
            reg = reg + entropy_weight * (-(p * torch.log(p + 1e-8)).sum())
        return reg


class KAN(nn.Module):
    # Мережа KAN: композиція шарів KANLayer. widths = [n_in, h1, ..., n_out]

    def __init__(self, widths, grid_size=5, spline_order=3, grid_range=(-3.0, 3.0), adapt_hidden_grids=True):
        # adapt_hidden_grids=False: update_grid_from_samples підлаштовує лише сітку 1-го шару,
        # сітки прихованих шарів лишаються фіксованими (див. розд. 8.1 ноутбука)
        super().__init__()
        self.widths = list(widths)
        self.adapt_hidden_grids = adapt_hidden_grids
        self.layers = nn.ModuleList(
            [KANLayer(widths[i], widths[i + 1], grid_size, spline_order, grid_range) for i in range(len(widths) - 1)])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def regularization(self):
        return sum(layer.regularization() for layer in self.layers)

    @torch.no_grad()
    def update_grid_from_samples(self, x):
        # Послідовно підлаштовує сітки всіх шарів під реальні активації на вибірці x
        for idx, layer in enumerate(self.layers):
            if idx == 0 or self.adapt_hidden_grids:
                layer.update_grid(x)
            x = layer(x)


class MLP(nn.Module):
    # Класичний MLP: Linear -> activation -> ... -> Linear(1)

    def __init__(self, n_in, hidden=(32, 32), act="relu"):
        super().__init__()
        acts = {"relu": nn.ReLU, "tanh": nn.Tanh}
        dims, layers = [n_in, *hidden], []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), acts[act]()]
        layers.append(nn.Linear(dims[-1], 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def count_params(model):
    # Кількість навчуваних параметрів моделі (буфер grid не рахується)
    return sum(p.numel() for p in model.parameters())
