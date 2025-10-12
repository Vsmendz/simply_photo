import numpy as np
import matplotlib.pyplot as plt
import cv2
from numpy.fft import fft2, ifft2, fftshift, ifftshift
from numpy.lib.stride_tricks import sliding_window_view
from filtro import *
from rgb_to_hsi import *
from histeq import *


def resizeImg(img, sch, scw):
    #resize por vizinho mais proximo
    h, w, c = img.shape
    nh = int(round(h * sch))
    nw = int(round(w * scw))
    Sr = float(h) / float(nh)
    Sc = float(w) / float(nw)
    R = np.clip(np.round(np.arange(nh) * Sr).astype(int), 0, h - 1)
    C = np.clip(np.round(np.arange(nw) * Sc).astype(int), 0, w - 1)
    newImg = img[R[:, None], C[None, :], :]
    return newImg

def gamma(img, lamb = 1.0):
    # LUT para grayscale; HSI para RGB permanece (preserva matiz/saturação)
    if img.ndim == 3:
        hsi_img = rgb_2_hsi(img.astype(np.float32) / 255.0)
        hsi_img[:, :, 2] = np.clip(hsi_img[:, :, 2] ** float(lamb), 0.0, 1.0)
        img_out = hsi_2_rgb(hsi_img)
        return np.clip(img_out, 0, 255).astype(np.uint8)
    else:
        x = np.arange(256, dtype=np.float32)
        lut = np.clip((255.0 / (255.0 ** float(lamb))) * (x ** float(lamb)), 0, 255).astype(np.uint8)
        return lut[img]

def brilho(img, c):
    # Mantém HSI para RGB (consistente com seu objetivo), grayscale é vetor.
    if img.ndim == 3:
        hsi_img = rgb_2_hsi(img.astype(np.float32) / 255.0)
        hsi_img[:, :, 2] = hsi_img[:, :, 2] * float(c)
        img_out = hsi_2_rgb(hsi_img)
        return np.clip(img_out, 0, 255).astype(np.uint8)
    else:
        img_out = img.astype(np.float32) * float(c)
        return np.clip(img_out, 0, 255).astype(np.uint8)

def negativo(img):
    return 255 - img

def nitidez(imagem, size = 3, sigma = 1.0, i = 1):
    # Unsharp mask; convolução acelerada em aplicar_filtro
    imagem_float = imagem.astype(np.float32)
    imagem_suavizada = aplicar_filtro(imagem_float, filtroGauss(size, sigma), 0, 1).astype(np.float32)
    imagem_agucada = imagem_float + ((imagem_float - imagem_suavizada) * float(i))
    return np.clip(imagem_agucada, 0, 255).astype(np.uint8)

def pad_reflect(imagem, pad_altura, pad_largura):
    # Usa np.pad em C (muito mais rápido)
    if imagem.ndim == 2:
        return np.pad(imagem, ((pad_altura, pad_altura), (pad_largura, pad_largura)), mode='reflect')
    else:
        return np.pad(imagem, ((pad_altura, pad_altura), (pad_largura, pad_largura), (0, 0)), mode='reflect')

def pad_reflect_channel(imagem, pad_altura, pad_largura):
    # Mantido por compatibilidade: agora é só um alias para np.pad
    return np.pad(imagem, ((pad_altura, pad_altura), (pad_largura, pad_largura)), mode='reflect')

def convolucao_2d(imagem, kernel ,f=0,kernely=None): # f indica o filtro a ser aplicado, kernely é utilizado no filtro de sobel
    # Obter as dimensoes da img e do kernel
    img_altura, img_largura = imagem.shape
    k_altura, k_largura = kernel.shape

    # calcular o padding para as bordas
    pad_altura = k_altura // 2
    pad_largura = k_largura // 2

    # Criar a imagem de saída, com o mesmo tamanho da original
    imagem_saida = np.zeros_like(imagem, dtype=np.float32)

    # adicionar padding de zeros ao redor da imagem de entrada
    imagem_pad = pad_reflect(imagem,pad_altura,pad_largura) 
    
    match f:
        case 0:#filtro box , gausiano e laplaciano 
            for y in range(img_altura):
                for x in range(img_largura):
                    # extrair a regiao da imagem 
                    regiao = imagem_pad[y : y + k_altura, x : x + k_largura]
                    
                    # aplicar a convolucao: multiplicacao elemento a elemento e depois a soma
                    pixel_resultante = np.sum(regiao * kernel)
                    
                    # salvar o resultado na imagem de saída
                    imagem_saida[y, x] = pixel_resultante
        case 1: # sobel
            for y in range(img_altura):
                for x in range(img_largura):
                    # extrair a regiao da imagem
                    regiao = imagem_pad[y : y + k_altura, x : x + k_largura]
                    kx = np.sum(regiao * kernel)
                    ky = np.sum(regiao * kernely)

                    # aplicar a convolucao
                    pixel_resultante =  np.sqrt((kx**2)+(ky**2))
                    
                    # salvar o resultado
                    imagem_saida[y, x] = pixel_resultante
        case 2: # mediana
            for y in range(img_altura):
                for x in range(img_largura):
                    # extrair a regiao da imagem
                    regiao = imagem_pad[y : y + k_altura, x : x + k_largura]
                    # aplica a convolucao
                    pixel_resultante = np.median(regiao)
                    # img saida
                    imagem_saida[y, x] = pixel_resultante
    return imagem_saida

def aplicar_filtro(imagem, kernelx, filt=0, dominio=1, kernely=None):
    kernelx = np.asarray(kernelx, dtype=np.float32)

    if imagem.ndim == 3:
        # Loop por 3 canais é barato; mantém memória sob controle
        canais = [imagem[:, :, i] for i in range(3)]
        canais_filtrados = []
        for canal in canais:
            if dominio == 1:
                canal_filtrado = convolucao_2d(canal, kernelx, filt, kernely)
            else:
                canal_filtrado = convolucao_frequencia(canal, kernelx, filt)
            canais_filtrados.append(canal_filtrado)
        imagem_final = np.stack(canais_filtrados, axis=-1)
    else:
        if dominio == 1:
            imagem_final = convolucao_2d(imagem, kernelx, filt, kernely)
        else:
            imagem_final = convolucao_frequencia(imagem, kernelx, filt)

    return np.clip(imagem_final, 0, 255).astype(np.uint8)

def convolucao_frequencia(img, kernel, f=0):
    # Usa tamanhos FFT "rápidos" e remove laços desnecessários
    img = img.astype(np.float32)
    if f == 0:
        A, B = img.shape
        C, D = kernel.shape
        Hf = A + C - 1
        Wf = B + D - 1

        pad_img = np.zeros((Hf, Wf), dtype=np.float32)
        pad_kernel = np.zeros((Hf, Wf), dtype=np.float32)
        pad_img[:A, :B] = img
        pad_kernel[:C, :D] = kernel.astype(np.float32)

        F_img = np.fft.rfft2(pad_img)
        F_kernel = np.fft.rfft2(pad_kernel)
        F_prod = F_img * F_kernel
        conv_full = np.fft.irfft2(F_prod, s=(Hf, Wf)).real

        # recorta para mesma saída da sua implementação (alinhamento central)
        n = C // 2
        m = D // 2
        result = conv_full[n:n + A, m:m + B]
        return result.astype(np.float32)

    elif f == 1:
        # Filtro no domínio da frequência (H já vem do gerador de filtro)
        A, B = img.shape[0], img.shape[1]
        pad_img = np.zeros((A * 2, B * 2), dtype=np.float32)
        pad_img[:A, :B] = img
        F_img = np.fft.fftshift(np.fft.fft2(pad_img))
        img_filtrada = kernel.astype(np.float32) * F_img
        result = np.fft.ifft2(np.fft.ifftshift(img_filtrada)).real
        result = result[:A, :B]
        return result.astype(np.float32)

def equaliza(img):
    if len(img.shape) == 3 and img.shape[2] == 3:
        img_hsi = rgb_2_hsi(img/255)
        img_eq = histeq(img_hsi)
        return hsi_2_rgb(img_eq)
    else:
        return histeq(img)

def binarizar(img):
    if img.ndim == 3:
        img_gray = (cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) / np.max(img)).astype(np.float32)
    else:
        img_gray = img/np.max(img)

    img_gray -= 0.5
    img_gray[img_gray > 0] += 1
    return np.clip(img_gray, 0, 1).astype(np.float32)
    
def ero(img,k):
    img = binarizar(img)

    x,y = img.shape
    h, w = k,k
    pad_h = h//2
    pad_w = w//2
    
    padded_img = np.zeros((x+2*pad_h,y+2*pad_w))
    padded_img[pad_h:x+pad_h,pad_w:y+pad_w] = img
    
    img_f = np.zeros(img.shape)
    
    for i in range(pad_h,x+pad_h):
        for j in range(pad_w,y+pad_w):
            patch = padded_img[i-pad_h:i+pad_h,j-pad_w:j+pad_w]
            img_f[i-pad_h,j-pad_w] = np.min(patch)
    return (img_f*255).astype(np.uint8)

def dil(img, k):
    img = binarizar(img)
    x, y = img.shape
    h, w = k,k
    pad_h = h // 2
    pad_w = w // 2
    
    padded_img = np.zeros((x + 2*pad_h, y + 2*pad_w))
    padded_img[pad_h:x+pad_h, pad_w:y+pad_w] = img
    
    img_f = np.zeros(img.shape)
    
    for i in range(pad_h, x + pad_h):
        for j in range(pad_w, y + pad_w):
            patch = padded_img[i-pad_h : i+pad_h, j-pad_w : j+pad_w]
            img_f[i-pad_h, j-pad_w] = np.max(patch)
    return (img_f*255).astype(np.uint8)

def extrair_contorno(img,k):
    ero_img = ero(img,k)
    return ((binarizar(img)*255) - ero_img).astype(np.uint8)

def abertura(img,k):
    img_ero = ero(img,k)
    return dil(img_ero,k)

def fechamento(img,k):
    img_dil = dil(img,k)
    return ero(img_dil,k)
