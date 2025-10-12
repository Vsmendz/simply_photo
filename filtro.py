import numpy as np
import matplotlib.pyplot as plt
import cv2
from numpy.fft import fft2, ifft2, fftshift, ifftshift

def filtroBox(k=3):
    if k % 2 == 0:
        k += 1
    kernel = np.ones((k, k), dtype=np.float32)
    kernel = kernel / (k ** 2)
    return kernel

def filtroGauss(size=3, sigma=1.0):
    k = size // 2
    x, y = np.meshgrid(np.arange(-k, k + 1), np.arange(-k, k + 1))
    kernel = np.exp(-(x**2 + y**2) / (2 * sigma**2)).astype(np.float32)
    kernel /= np.sum(kernel, dtype=np.float32)
    return kernel

def filtroLaplaciano(variante = 1):
    if variante == 1:
        return np.array([
            [0,  1,  0],
            [1, -4,  1],
            [0,  1,  0]
        ], dtype=np.float32)
    elif variante == 2:
        return np.array([
            [1,  1,  1],
            [1, -8,  1],
            [1,  1,  1]
        ], dtype=np.float32)
    elif variante == 3:
        return np.array([
            [0,  -1,  0],
            [-1, 4,  -1],
            [0,  -1,  0]
        ], dtype=np.float32)
    elif variante == 4:
        return np.array([
            [-1,  -1,  -1],
            [-1,   8,  -1],
            [-1,  -1,  -1]
        ], dtype=np.float32)

def filtroSobel() -> tuple[np.ndarray, np.ndarray]:
    kernel_sobel_x = np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]
    ], dtype=np.float32)

    kernel_sobel_y = np.array([
        [-1, -2, -1],
        [ 0,  0,  0],
        [ 1,  2,  1]
    ], dtype=np.float32)
    return (kernel_sobel_x, kernel_sobel_y)

def filtroIdeal(img ,D0=30,alta=0):
    N, M  = img.shape[0] * 2, img.shape[1] * 2
    u = np.arange(M)
    v = np.arange(N)
    U, V = np.meshgrid(u, v)
    D = np.sqrt((U - M/2)**2 + (V - N/2)**2)
    H = np.zeros((N, M), dtype=np.float32)
    H[D <= D0] = 1.0
    if alta:
        H = np.ones((N, M), dtype=np.float32)
        H[D <= D0] = 0.0
    return H

def filtroGaussFF(img ,D0=30,alta=0):
    N, M  = img.shape[0]*2 , img.shape[1]*2
    u = np.arange(M)
    v = np.arange(N)
    U, V = np.meshgrid(u, v)
    D = np.sqrt((U - M/2)**2 + (V - N/2)**2)
    H = np.exp((-D**2) / (2 * (D0**2))).astype(np.float32)
    if alta:
        H = 1.0 - H
    return H
##############################################
##############################################
##############################################
##### Filtro butterwoth passa alta implementado porem faltou o botao na interface
##############################################
##############################################
##############################################

def filtroButterFF(img ,D0=30,n=2,alta=0):
    N, M  = img.shape[0] * 2, img.shape[1] * 2
    u = np.arange(M)
    v = np.arange(N)
    U, V = np.meshgrid(u, v)
    D = np.sqrt((U - M/2)**2 + (V - N/2)**2)
    
    if alta:
        H = (1.0 / (1.0 + (D0 / D)**(2 * n))).astype(np.float32)
    else:
        H = (1.0 / (1.0 + (D / D0)**(2 * n))).astype(np.float32)

    return H