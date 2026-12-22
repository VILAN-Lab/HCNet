from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.init as init
import torch.nn.functional as F
import models.hyptorch.pmath as pmath
import geoopt

from torch import Tensor


class HyperbolicMLR(nn.Module):

    def __init__(self, ball_dim, n_classes, c):
        super(HyperbolicMLR, self).__init__()
        self.a_vals = nn.Parameter(torch.Tensor(n_classes, ball_dim))
        self.p_vals = nn.Parameter(torch.Tensor(n_classes, ball_dim))
        self.c = c
        self.n_classes = n_classes
        self.ball_dim = ball_dim
        self.reset_parameters()

    def forward(self, x, c=None):
        if c is None:
            c = torch.as_tensor(self.c).type_as(x)
        else:
            c = torch.as_tensor(c).type_as(x)
        p_vals_poincare = pmath.expmap0(self.p_vals, c=c)
        conformal_factor = 1 - c * p_vals_poincare.pow(2).sum(dim=1, keepdim=True)
        a_vals_poincare = self.a_vals * conformal_factor
        logits = pmath._hyperbolic_softmax(x, a_vals_poincare, p_vals_poincare, c)
        return logits

    def extra_repr(self):
        return "Poincare ball dim={}, n_classes={}, c={}".format(
            self.ball_dim, self.n_classes, self.c
        )

    def reset_parameters(self):
        init.kaiming_uniform_(self.a_vals, a=math.sqrt(5))
        init.kaiming_uniform_(self.p_vals, a=math.sqrt(5))


class HypLinear(nn.Module):
    def __init__(self, in_features, out_features, c, bias=True):
        super(HypLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.c = c
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_features))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self):
        init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in)
            init.uniform_(self.bias, -bound, bound)

    def forward(self, x, c=None):
        if c is None:
            c = self.c
        mv = pmath.mobius_matvec(self.weight, x, c=c)
        if self.bias is None:
            return pmath.project(mv, c=c)
        else:
            bias = pmath.expmap0(self.bias, c=c)
            return pmath.project(pmath.mobius_add(mv, bias), c=c)

    def extra_repr(self):
        return "in_features={}, out_features={}, bias={}, c={}".format(
            self.in_features, self.out_features, self.bias is not None, self.c
        )


class ConcatPoincareLayer(nn.Module):
    def __init__(self, d1, d2, d_out, c):
        super(ConcatPoincareLayer, self).__init__()
        self.d1 = d1
        self.d2 = d2
        self.d_out = d_out

        self.l1 = HypLinear(d1, d_out, bias=False, c=c)
        self.l2 = HypLinear(d2, d_out, bias=False, c=c)
        self.c = c

    def forward(self, x1, x2, c=None):
        if c is None:
            c = self.c
        return pmath.mobius_add(self.l1(x1), self.l2(x2), c=c)

    def extra_repr(self):
        return "dims {} and {} ---> dim {}".format(self.d1, self.d2, self.d_out)


class HyperbolicDistanceLayer(nn.Module):
    def __init__(self, c):
        super(HyperbolicDistanceLayer, self).__init__()
        self.c = c

    def forward(self, x1, x2, c=None):
        if c is None:
            c = self.c
        return pmath.dist(x1, x2, c=c, keepdim=True)

    def extra_repr(self):
        return "c={}".format(self.c)


class ToPoincare_constraint(nn.Module):

    def __init__(self, c, train_c=False, train_x=False, ball_dim=None, riemannian=True, eps=1e-3):
        super(ToPoincare_constraint, self).__init__()
        if train_x:
            if ball_dim is None:
                raise ValueError(
                    "if train_x=True, ball_dim has to be integer, got {}".format(
                        ball_dim
                    )
                )
            self.xp = nn.Parameter(torch.zeros((ball_dim,)))
        else:
            self.register_parameter("xp", None)

        if train_c:
            self.c = nn.Parameter(torch.Tensor([c, ]))
        else:
            self.c = c

        self.eps = eps
        self.train_x = train_x

        self.riemannian = pmath.RiemannianGradient
        self.riemannian.c = c

        if riemannian:
            self.grad_fix = lambda x: self.riemannian.apply(x)
        else:
            self.grad_fix = lambda x: x

    def forward(self, x):

        if self.train_x:
            xp = pmath.project_constraint(pmath.expmap0(self.xp, c=self.c), c=self.c, eps=self.eps)
            return self.grad_fix(pmath.project_constraint(pmath.expmap(xp, x, c=self.c), c=self.c, eps=self.eps))
        return self.grad_fix(pmath.project_constraint(pmath.expmap0(x, c=self.c), c=self.c, eps=self.eps))

    def extra_repr(self):
        return "c={}, train_x={}".format(self.c, self.train_x)


class ToPoincare(nn.Module):

    def __init__(self, c, train_c=False, train_x=False, ball_dim=None, riemannian=True):
        super(ToPoincare, self).__init__()
        if train_x:
            if ball_dim is None:
                raise ValueError(
                    "if train_x=True, ball_dim has to be integer, got {}".format(
                        ball_dim
                    )
                )
            self.xp = nn.Parameter(torch.zeros((ball_dim,)))
        else:
            self.register_parameter("xp", None)

        if train_c:
            self.c = nn.Parameter(torch.Tensor([c, ]))
        else:
            self.c = c

        self.train_x = train_x

        self.riemannian = pmath.RiemannianGradient
        self.riemannian.c = c

        if riemannian:
            self.grad_fix = lambda x: self.riemannian.apply(x)
        else:
            self.grad_fix = lambda x: x

    def forward(self, x):

        if self.train_x:
            xp = pmath.project(pmath.expmap0(self.xp, c=self.c), c=self.c)
            return self.grad_fix(pmath.project(pmath.expmap(xp, x, c=self.c), c=self.c))
        return self.grad_fix(pmath.project(pmath.expmap0(x, c=self.c), c=self.c))

    def extra_repr(self):
        return "c={}, train_x={}".format(self.c, self.train_x)


class FromPoincare(nn.Module):

    def __init__(self, c, train_c=False, train_x=False, ball_dim=None):

        super(FromPoincare, self).__init__()

        if train_x:
            if ball_dim is None:
                raise ValueError(
                    "if train_x=True, ball_dim has to be integer, got {}".format(
                        ball_dim
                    )
                )
            self.xp = nn.Parameter(torch.zeros((ball_dim,)))
        else:
            self.register_parameter("xp", None)

        if train_c:
            self.c = nn.Parameter(torch.Tensor([c, ]))
        else:
            self.c = c

        self.train_c = train_c
        self.train_x = train_x

    def forward(self, x):
        if self.train_x:
            xp = pmath.project(pmath.expmap0(self.xp, c=self.c), c=self.c)
            return pmath.logmap(xp, x, c=self.c)
        return pmath.logmap0(x, c=self.c)

    def extra_repr(self):
        return "train_c={}, train_x={}".format(self.train_c, self.train_x)


class ReLU_hyperbolic(nn.Module):
    def __init__(self, c, inplace=False):
        super(ReLU_hyperbolic, self).__init__()
        self.c = c
        self.inplace = inplace

    def forward(self, input):
        out = pmath.expmap0(F.relu(pmath.logmap0(input, c=self.c), inplace=self.inplace), c=self.c)
        return out


class ToLorentz(nn.Module):

    def __init__(self, train_x=False, ball_dim=None, manifold=None):
        super(ToLorentz, self).__init__()

        if train_x:
            if ball_dim is None:
                raise ValueError(f"If train_x=True, ball_dim must be set (got {ball_dim})")
            self.xp = nn.Parameter(torch.zeros((ball_dim,)))
        else:
            self.register_parameter("xp", None)

        self.train_x = train_x

        self.riemannian = pmath.RiemannianGradient
        self.riemannian.c = 1.0

        self.grad_fix = lambda x: self.riemannian.apply(x)

        self.manifold = geoopt.manifolds.Lorentz() if manifold is None else manifold

    def forward(self, x):







        return exp_map0(x)

    def extra_repr(self):
        return f"train_x={self.train_x}"


class LorentzInnerProductLayer(nn.Module):
    def __init__(self, manifold=None, curv=1.0):
        super(LorentzInnerProductLayer, self).__init__()
        self.manifold = geoopt.manifolds.Lorentz() if manifold is None else manifold
        self.curv = curv

    def forward(self, x1, x2):


        return lorentz_inner(x1, x2, self.curv)


    def extra_repr(self):
        return "Lorentz inner product (Minkowski metric), c={}".format(self.curv)


class LorentzDistanceLayer(nn.Module):
    def __init__(self, manifold=None):
        super(LorentzDistanceLayer, self).__init__()
        self.manifold = geoopt.manifolds.Lorentz() if manifold is None else manifold

    def forward(self, x1, x2):



        return pairwise_dist(x1, x2)

    def extra_repr(self):
        return "Lorentz distance in hyperboloid model"
























def lorentz_inner(x: Tensor, y: Tensor, curv: float | Tensor = 1.0) -> Tensor:
    x_time = torch.sqrt(1 / curv + torch.sum(x ** 2, dim=-1))
    y_time = torch.sqrt(1 / curv + torch.sum(y ** 2, dim=-1))
    spatial_inner = torch.sum(x * y, dim=-1)
    return spatial_inner - x_time * y_time


























def pairwise_dist(
        x: Tensor, y: Tensor, curv: float | Tensor = 1.0, eps: float = 1e-8
) -> Tensor:


    c_xyl = -curv * lorentz_inner(x, y, curv)
    _distance = torch.acosh(torch.clamp(c_xyl, min=1 + eps))
    return _distance / curv ** 0.5


def exp_map0(x: Tensor, curv: float | Tensor = 1.0, eps: float = 1e-8) -> Tensor:

    rc_xnorm = curv ** 0.5 * torch.norm(x, dim=-1, keepdim=True)


    sinh_input = torch.clamp(rc_xnorm, min=eps, max=math.asinh(2 ** 15))
    _output = torch.sinh(sinh_input) * x / torch.clamp(rc_xnorm, min=eps)
    return _output


def log_map0(x: Tensor, curv: float | Tensor = 1.0, eps: float = 1e-8) -> Tensor:


    rc_x_time = torch.sqrt(1 + curv * torch.sum(x ** 2, dim=-1, keepdim=True))
    _distance0 = torch.acosh(torch.clamp(rc_x_time, min=1 + eps))

    rc_xnorm = curv ** 0.5 * torch.norm(x, dim=-1, keepdim=True)
    _output = _distance0 * x / torch.clamp(rc_xnorm, min=eps)
    return _output


def half_aperture(
        x: Tensor, curv: float | Tensor = 1.0, min_radius: float = 0.1, eps: float = 1e-8
) -> Tensor:





    def safe_curv(curv, like: torch.Tensor, eps: float):
        curv_t = torch.as_tensor(curv, dtype=like.dtype, device=like.device)
        return torch.clamp(curv_t, min=eps)

    curv = safe_curv(curv, x, eps)


    norm_x = torch.norm(x, dim=-1).clamp_min(eps)
    denom = norm_x * torch.sqrt(torch.clamp(curv, min=eps)) + eps
    asin_input = 2.0 * min_radius / denom
    asin_input = torch.clamp(asin_input, -1.0 + eps, 1.0 - eps)
    _half_aperture = torch.asin(asin_input)
    return _half_aperture


def oxy_angle(x: Tensor, y: Tensor, curv: float | Tensor = 1.0, eps: float = 1e-8):

















    def safe_curv(curv, like: torch.Tensor, eps: float):
        curv_t = torch.as_tensor(curv, dtype=like.dtype, device=like.device)
        return torch.clamp(curv_t, min=eps)

    curv = safe_curv(curv, x, eps)


    def time_comp(v):
        arg = 1.0 / torch.clamp(curv, min=eps) + torch.sum(v ** 2, dim=-1)
        return torch.sqrt(torch.clamp(arg, min=eps))

    x_time = time_comp(x)
    y_time = time_comp(y)


    c_xyl = curv * (torch.sum(x * y, dim=-1) - x_time * y_time)


    acos_numer = y_time + c_xyl * x_time
    acos_denom = torch.sqrt(torch.clamp(c_xyl ** 2 - 1.0, min=eps))

    norm_x = torch.norm(x, dim=-1).clamp_min(eps)
    acos_input = acos_numer / (norm_x * acos_denom + eps)
    acos_input = torch.clamp(acos_input, -1.0 + eps, 1.0 - eps)
    _angle = torch.acos(acos_input)
    return _angle

