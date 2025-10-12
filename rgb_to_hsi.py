import numpy as np

def rgb_2_hsi(img):
    if len(img.shape) == 3:
        R, G, B = img[:, :, 0], img[:, :, 1], img[:, :, 2]

        # Intensidade (I)
        I = (R + G + B) / 3.0

        # Saturação (S)
        S = 1 - ((3 * np.minimum(np.minimum(R, G), B)) / (R + G + B + 1e-6))
        S = np.clip(S, 0, 1)

        # Theta
        num = 0.5 * ((R - G) + (R - B))
        den = np.sqrt((R - G)**2 + (R - B)*(G - B)) + 1e-6
        theta = np.arccos(num / den)
        theta = np.degrees(theta)

        # Matiz (H)
        H = theta.copy()
        H[B > G] = 360 - theta[B > G]
        H = np.clip(H, 0, 360)

        img_hsi = np.dstack((H, S, I))
        return img_hsi

def hsi_2_rgb(img_hsi):
    """Converte uma imagem HSI para o espaço de cor RGB, retornando valores entre 0 e 255."""
    if len(img_hsi.shape) == 3:
        H, S, I = img_hsi[:, :, 0], img_hsi[:, :, 1], img_hsi[:, :, 2]
        RGB = np.zeros(img_hsi.shape, dtype=np.float32)

        # Setor 1 (0 a 119 graus)
        setor_1 = (H >= 0) & (H < 120)
        H1, S1, I1 = np.radians(H[setor_1]), S[setor_1], I[setor_1]
        B1 = I1 * (1 - S1)
        R1 = I1 * (1 + (S1 * np.cos(H1)) / (np.cos(np.radians(60) - H1) + 1e-6))
        G1 = 3 * I1 - (R1 + B1)
        RGB[setor_1] = np.stack([R1, G1, B1], axis=-1)

        # Setor 2 (120 a 239 graus)
        setor_2 = (H >= 120) & (H < 240)
        H2, S2, I2 = np.radians(H[setor_2] - 120), S[setor_2], I[setor_2]
        R2 = I2 * (1 - S2)
        G2 = I2 * (1 + (S2 * np.cos(H2)) / (np.cos(np.radians(60) - H2) + 1e-6))
        B2 = 3 * I2 - (R2 + G2)
        RGB[setor_2] = np.stack([R2, G2, B2], axis=-1)

        # Setor 3 (240 a 360 graus)
        setor_3 = (H >= 240) & (H <= 360)
        H3, S3, I3 = np.radians(H[setor_3] - 240), S[setor_3], I[setor_3]
        G3 = I3 * (1 - S3)
        B3 = I3 * (1 + (S3 * np.cos(H3)) / (np.cos(np.radians(60) - H3) + 1e-6))
        R3 = 3 * I3 - (G3 + B3)
        RGB[setor_3] = np.stack([R3, G3, B3], axis=-1)

        # Aqui convertemos para [0,255] e tipo uint8
        return np.clip(RGB * 255, 0, 255).astype(np.uint8)