import numpy as np
import matplotlib.pyplot as plt
import cv2

def histeq(img):
    new_img = img.copy()
    total_pixel = img.shape[0] * img.shape[1]
    freq = np.zeros(256)
    pdf = np.zeros(256)
    cdf = np.zeros(256)
    new_pixel = np.zeros(256)

    # Verifica se a imagem e colorida (3 canais) ou em escala de cinza (1 canal)
    if len(img.shape) == 3:
        # Imagem colorida, processa o canal de intensidade (I) no HSI
        itensi = (new_img[:, :, 2]*255).astype(np.uint8)  # Canal de intensidade (I) do HSI 
        # rescala para 256 pixel
        # Calcula o histograma (frequencia de pixels)
        for i in range(itensi.shape[0]):
            for j in range(itensi.shape[1]):
                valor = int(itensi[i,j])
                freq[valor] += 1

        # PDF (distribuicao de probabilidade)
        pdf[:] = freq[:] / total_pixel

        # CDF (função de distribuicao acumulada) e novo mapeamento
        cdf[0] = pdf[0]
        new_pixel[0] = cdf[0] * 255
        for n in range(1, 256):
            cdf[n] = cdf[n-1] + pdf[n]
            new_pixel[n] = cdf[n] * 255

        # Arredondar e converter para uint8
        new_pixel[:] = np.around(new_pixel[:])
        new_pixel = new_pixel.astype(np.uint8)

        # Aplicar  CDF para a intensidade
        itensi = new_pixel[itensi]

        # Converter de volta para [0,1] e salvar no canal de intensidade
        new_img[:, :, 2] = itensi.astype(np.float32) / 255

    elif len(img.shape) == 2:  # Para imagem em escala de cinza (1 canal)
        itensi = (new_img).astype(np.uint8)  # Imagem ja em escala de cinza

        # Calcula o histograma (frequencia de pixels)
        for i in range(itensi.shape[0]):
            for j in range(itensi.shape[1]):
                valor = int(itensi[i,j])
                freq[valor] += 1

        # PDF (distribuicao de probabilidade)
        pdf[:] = freq[:] / total_pixel

        # CDF (função de distribuicao acumulada) e novo mapeamento
        cdf[0] = pdf[0]
        new_pixel[0] = cdf[0] * 255
        for n in range(1, 256):
            cdf[n] = cdf[n-1] + pdf[n]
            new_pixel[n] = cdf[n] * 255

        # Arredondar e converter para uint8
        new_pixel[:] = np.around(new_pixel[:])
        new_pixel = new_pixel.astype(np.uint8)

        # Aplicar mapeamento da CDF para a intensidade
        itensi = new_pixel[itensi]

        # Salvar a imagem equalizada (corrigido para uint8)
        new_img = itensi.astype(np.uint8)
    return new_img