from collections import OrderedDict

import cv2
import numpy as np


def _img(x):
    x = np.asarray(x)

    if x.ndim == 3:
        if x.shape[2] == 1:
            x = x[..., 0]
        else:
            x = x.astype(np.float64)
            if x.max() <= 1.0:
                x = x * 255.0
            x = np.clip(x, 0.0, 255.0)
            # 三通道输入按 BGR 排列。
            x = 0.114 * x[..., 0] + 0.587 * x[..., 1] + 0.299 * x[..., 2]
            return np.clip(x, 0.0, 255.0)

    x = x.astype(np.float64)
    if x.max() <= 1.0:
        x = x * 255.0
    return np.clip(x, 0.0, 255.0)


def entropy(img):
    img = np.clip(np.round(img), 0, 255).astype(np.uint8)
    hist = np.bincount(img.ravel(), minlength=256).astype(np.float64)
    p = hist / max(hist.sum(), 1.0)
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def average_gradient(img):
    gx = np.zeros_like(img, dtype=np.float64)
    gy = np.zeros_like(img, dtype=np.float64)
    gx[:, :-1] = np.diff(img, axis=1)
    gy[:-1, :] = np.diff(img, axis=0)
    return float(np.mean(np.sqrt((gx ** 2 + gy ** 2) / 2.0)))


def spatial_frequency(img):
    rf = np.diff(img, axis=0)
    cf = np.diff(img, axis=1)
    rf_val = np.sqrt(np.mean(rf ** 2))
    cf_val = np.sqrt(np.mean(cf ** 2))
    return float(np.sqrt(rf_val ** 2 + cf_val ** 2))


def standard_deviation(img):
    return float(np.std(img, ddof=0))


def corrcoef_safe(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    a_mean = np.mean(a)
    b_mean = np.mean(b)
    num = np.sum((a - a_mean) * (b - b_mean))
    den = np.sqrt(np.sum((a - a_mean) ** 2) * np.sum((b - b_mean) ** 2)) + 1e-12
    return float(num / den)


def scd_metric(ir, vis, fused):
    return float(corrcoef_safe(fused - vis, ir) + corrcoef_safe(fused - ir, vis))


def _gaussian_blur(image, kernel_size, sigma):
    kernel_size = int(kernel_size)
    sigma = float(sigma)

    kernel_size = max(kernel_size, 1)
    if kernel_size % 2 == 0:
        kernel_size += 1

    image = np.asarray(image)

    return cv2.GaussianBlur(
        image,
        (kernel_size, kernel_size),
        sigmaX=sigma,
        sigmaY=sigma,
        borderType=cv2.BORDER_REFLECT
    )


def _sobel(img):
    img = np.asarray(img, dtype=np.float64)
    h1 = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=np.float64)
    h3 = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)

    sx = cv2.filter2D(img, cv2.CV_64F, h3, borderType=cv2.BORDER_REFLECT)
    sy = cv2.filter2D(img, cv2.CV_64F, h1, borderType=cv2.BORDER_REFLECT)

    g = np.sqrt(sx ** 2 + sy ** 2)
    a = np.empty_like(g)
    mask = np.abs(sx) > 1e-12
    a[mask] = np.arctan2(sy[mask], sx[mask])
    a[~mask] = np.pi / 2.0
    return g, a


def qabf_metric(ir, vis, fused):
    Tg, kg, Dg = 0.9994, -15.0, 0.5
    Ta, ka, Da = 0.9879, -22.0, 0.8
    eps = 1e-12

    gA, aA = _sobel(ir)
    gB, aB = _sobel(vis)
    gF, aF = _sobel(fused)

    GAF = np.minimum(gA, gF) / (np.maximum(gA, gF) + eps)
    GBF = np.minimum(gB, gF) / (np.maximum(gB, gF) + eps)

    AAF = 1.0 - np.abs(aA - aF) / (np.pi / 2.0)
    ABF = 1.0 - np.abs(aB - aF) / (np.pi / 2.0)
    AAF = np.clip(AAF, 0.0, 1.0)
    ABF = np.clip(ABF, 0.0, 1.0)

    QgAF = Tg / (1.0 + np.exp(kg * (GAF - Dg)))
    QaAF = Ta / (1.0 + np.exp(ka * (AAF - Da)))
    QAF = QgAF * QaAF

    QgBF = Tg / (1.0 + np.exp(kg * (GBF - Dg)))
    QaBF = Ta / (1.0 + np.exp(ka * (ABF - Da)))
    QBF = QgBF * QaBF

    denom = np.sum(gA + gB) + eps
    numer = np.sum(QAF * gA + QBF * gB)
    return float(numer / denom)


def vifp_mscale(ref, dist, eps=1e-10):
    ref = ref.astype(np.float64)
    dist = dist.astype(np.float64)
    sigma_nsq = 2.0
    num = 0.0
    den = 0.0

    for scale in range(1, 5):
        N = int(2 ** (4 - scale + 1) + 1)
        sd = float(N / 5.0)

        if scale > 1:
            ref = _gaussian_blur(ref, N, sd)
            dist = _gaussian_blur(dist, N, sd)

            ref = ref[::2, ::2]
            dist = dist[::2, ::2]

        mu1 = _gaussian_blur(ref, N, sd)
        mu2 = _gaussian_blur(dist, N, sd)

        mu1_sq = mu1 * mu1
        mu2_sq = mu2 * mu2
        mu1_mu2 = mu1 * mu2

        sigma1_sq = _gaussian_blur(ref * ref, N, sd) - mu1_sq
        sigma2_sq = _gaussian_blur(dist * dist, N, sd) - mu2_sq
        sigma12 = _gaussian_blur(ref * dist, N, sd) - mu1_mu2

        sigma1_sq = np.maximum(0.0, sigma1_sq)
        sigma2_sq = np.maximum(0.0, sigma2_sq)

        g = sigma12 / (sigma1_sq + eps)
        sv_sq = sigma2_sq - g * sigma12

        g[sigma1_sq < eps] = 0.0
        sv_sq[sigma1_sq < eps] = sigma2_sq[sigma1_sq < eps]
        sigma1_sq[sigma1_sq < eps] = 0.0

        g[sigma2_sq < eps] = 0.0
        sv_sq[sigma2_sq < eps] = 0.0

        neg = g < 0
        sv_sq[neg] = sigma2_sq[neg]
        g[neg] = 0.0
        sv_sq[sv_sq <= eps] = eps

        num += np.sum(np.log10(1.0 + (g * g) * sigma1_sq / (sv_sq + sigma_nsq)))
        den += np.sum(np.log10(1.0 + sigma1_sq / sigma_nsq))

    return float(num / (den + eps))


def fusion_vif(ir, vis, fused):
    return float(vifp_mscale(ir, fused) + vifp_mscale(vis, fused))


def ssim_single(x, y, data_range=255.0, k1=0.01, k2=0.03):
    x = x.astype(np.float64)
    y = y.astype(np.float64)

    C1 = (k1 * data_range) ** 2
    C2 = (k2 * data_range) ** 2

    mu_x = cv2.GaussianBlur(x, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT)
    mu_y = cv2.GaussianBlur(y, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT)

    mu_x_sq = mu_x * mu_x
    mu_y_sq = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x_sq = cv2.GaussianBlur(x * x, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT) - mu_x_sq
    sigma_y_sq = cv2.GaussianBlur(y * y, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT) - mu_y_sq
    sigma_xy = cv2.GaussianBlur(x * y, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT) - mu_xy

    ssim_map = ((2.0 * mu_xy + C1) * (2.0 * sigma_xy + C2)) / (
        (mu_x_sq + mu_y_sq + C1) * (sigma_x_sq + sigma_y_sq + C2) + 1e-12
    )
    return float(np.mean(ssim_map))


def fusion_ssim(ir, vis, fused):
    return float(0.5 * (ssim_single(ir, fused) + ssim_single(vis, fused)))


def compute_fusion_metrics_full(ir, vis, fused):
    ir = _img(ir)
    vis = _img(vis)
    fused = _img(fused)
    return OrderedDict({
        'EN': entropy(fused),
        'AG': average_gradient(fused),
        'SF': spatial_frequency(fused),
        'SD': standard_deviation(fused),
        'SCD': scd_metric(ir, vis, fused),
        'QABF': qabf_metric(ir, vis, fused),
        'VIF': fusion_vif(ir, vis, fused),
        'SSIM': fusion_ssim(ir, vis, fused),
    })


def metrics_to_ordered_dict_full(metrics_list):
    if not metrics_list:
        return OrderedDict()
    keys = metrics_list[0].keys()
    out = OrderedDict()
    for k in keys:
        out[k] = float(np.mean([m[k] for m in metrics_list]))
    return out
