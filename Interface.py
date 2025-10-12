import os
import time
import tkinter as tk
from tkinter import ttk, filedialog
from typing import Optional, Callable
import numpy as np
from PIL import Image, ImageTk
import cv2
import filtro as filtro
import ult as ult

# conversao de canal de cor
def bgr_to_rgb(img_bgr: np.ndarray) -> np.ndarray:
    if img_bgr is None:
        return None
    if img_bgr.ndim == 3 and img_bgr.shape[2] == 3:
        return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return img_bgr

def ensure_uint8(img: np.ndarray) -> np.ndarray:
    if img is None:
        return None
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    return img

def np_to_pil(img: np.ndarray) -> Image.Image:
    if img is None:
        return Image.new("L", (1, 1))
    img = ensure_uint8(img)
    if img.ndim == 2:
        return Image.fromarray(img, mode="L")
    if img.ndim == 3:
        if img.shape[2] >= 3:
            return Image.fromarray(img[:, :, :3], mode="RGB")
        if img.shape[2] == 1:
            return Image.fromarray(img[:, :, 0], mode="L")
    return Image.fromarray(np.atleast_2d(img).astype(np.uint8))

def image_info(img: Optional[np.ndarray]) -> str:
    if img is None:
        return "Sem imagem"
    shape = "x".join(str(s) for s in img.shape)
    return f"{shape}, {img.dtype}"

def parse_int(value: str) -> Optional[int]:
    try:
        return int(value)
    except Exception:
        return None

def parse_float(value: str) -> Optional[float]:
    try:
        return float(value)
    except Exception:
        return None

class ImagePanel(ttk.LabelFrame):
    def __init__(self, master, title: str, width: int = 512, height: int = 512):
        super().__init__(master, text=title)
        self.canvas_w = int(width)
        self.canvas_h = int(height)
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)
        self.canvas = tk.Canvas(self, width=self.canvas_w, height=self.canvas_h, bg="#222222", highlightthickness=0)
        self.canvas.grid(row=0, column=0)
        self._photo: Optional[ImageTk.PhotoImage] = None
        self._image_id: Optional[int] = None

    def show_image(self, img: Optional[np.ndarray]):
        self.canvas.delete("all")
        self._photo = None
        self._image_id = None
        cw = int(self.canvas.cget("width"))
        ch = int(self.canvas.cget("height"))
        if img is None:
            self.canvas.create_text(cw // 2, ch // 2, text="(Sem imagem)", fill="white")
            return
        pil = np_to_pil(img)
        pil_disp = pil.copy()
        pil_disp.thumbnail((cw, ch), Image.LANCZOS)
        self._photo = ImageTk.PhotoImage(pil_disp)
        self._image_id = self.canvas.create_image(cw // 2, ch // 2, image=self._photo, anchor="center")

class StatusBar(ttk.Frame):
    def __init__(self, master):
        super().__init__(master)
        self.var = tk.StringVar(value="Pronto")
        self.label = ttk.Label(self, textvariable=self.var, anchor="w")
        self.label.pack(fill=tk.X)

    def set_status(self, text: str):
        self.var.set(text)

class BaseControlFrame(ttk.Frame):
    def __init__(self, master, app: "ImageApp"):
        super().__init__(master)
        self.app = app

class OperacoesFrame(BaseControlFrame):
    def __init__(self, master, app: "ImageApp"):
        super().__init__(master, app)
        box = ttk.LabelFrame(self, text="Redimensionar")
        box.pack(fill=tk.X, padx=2, pady=2)
        f = ttk.Frame(box); f.pack(fill=tk.X, padx=2, pady=2)
        ttk.Label(f, text="Altura:").grid(row=0, column=0, sticky="w", padx=2)
        self.sch_var = tk.StringVar(value="1.0")
        ttk.Entry(f, textvariable=self.sch_var, width=6).grid(row=0, column=1, sticky="w", padx=2)
        ttk.Label(f, text="Largura:").grid(row=0, column=2, sticky="w", padx=2)
        self.scw_var = tk.StringVar(value="1.0")
        ttk.Entry(f, textvariable=self.scw_var, width=6).grid(row=0, column=3, sticky="w", padx=2)
        ttk.Button(f, text="Aplicar", command=self.apply_resize, width=10).grid(row=0, column=4, padx=2)
        gamma_frame = ttk.LabelFrame(self, text="Correção Gama")
        gamma_frame.pack(fill=tk.X, padx=2, pady=2)
        f = ttk.Frame(gamma_frame); f.pack(fill=tk.X, padx=2, pady=2)
        self.gamma_var = tk.DoubleVar(value=1.0)
        slider_gamma = ttk.Scale(f, from_=0.1, to=3.0, variable=self.gamma_var, command=lambda _=None: self._sync_gamma_entry())
        slider_gamma.grid(row=0, column=0, sticky="ew", padx=2); f.columnconfigure(0, weight=1)
        ttk.Label(f, text="γ:").grid(row=0, column=1, sticky="e")
        self.gamma_entry_var = tk.StringVar(value="1.0")
        ttk.Entry(f, textvariable=self.gamma_entry_var, width=5).grid(row=0, column=2, sticky="w", padx=2)
        ttk.Button(f, text="Aplicar", command=self.apply_gamma, width=10).grid(row=0, column=3, padx=2)
        brilho_frame = ttk.LabelFrame(self, text="Brilho")
        brilho_frame.pack(fill=tk.X, padx=2, pady=2)
        f = ttk.Frame(brilho_frame); f.pack(fill=tk.X, padx=2, pady=2)
        self.brilho_var = tk.DoubleVar(value=1.0)
        slider_brilho = ttk.Scale(f, from_=0.1, to=3.0, variable=self.brilho_var, command=lambda _=None: self._sync_brilho_entry())
        slider_brilho.grid(row=0, column=0, sticky="ew", padx=2); f.columnconfigure(0, weight=1)
        ttk.Label(f, text="c:").grid(row=0, column=1, sticky="e")
        self.brilho_entry_var = tk.StringVar(value="1.0")
        ttk.Entry(f, textvariable=self.brilho_entry_var, width=5).grid(row=0, column=2, sticky="w", padx=2)
        ttk.Button(f, text="Aplicar", command=self.apply_brilho, width=10).grid(row=0, column=3, padx=2)
        nit_frame = ttk.LabelFrame(self, text="Nitidez (Unsharp - Gaussiana)")
        nit_frame.pack(fill=tk.X, padx=2, pady=2)
        f2 = ttk.Frame(nit_frame); f2.pack(fill=tk.X, padx=2, pady=2)
        ttk.Label(f2, text="Size:").grid(row=0, column=0, sticky="w", padx=2)
        self.nit_size_var = tk.StringVar(value="3")
        ttk.Entry(f2, textvariable=self.nit_size_var, width=5).grid(row=0, column=1, sticky="w", padx=2)
        ttk.Label(f2, text="Sigma:").grid(row=0, column=2, sticky="w", padx=2)
        self.nit_sigma_var = tk.StringVar(value="1.0")
        ttk.Entry(f2, textvariable=self.nit_sigma_var, width=5).grid(row=0, column=3, sticky="w", padx=2)
        ttk.Label(f2, text="Int.:").grid(row=0, column=4, sticky="w", padx=2)
        self.nit_i_var = tk.StringVar(value="1.0")
        ttk.Entry(f2, textvariable=self.nit_i_var, width=5).grid(row=0, column=5, sticky="w", padx=2)
        self.btn_nit = ttk.Button(f2, text="Aplicar", command=self.apply_nitidez, width=8)
        self.btn_nit.grid(row=0, column=6, padx=2)
        f = ttk.Frame(self); f.pack(fill=tk.X, padx=2, pady=2)
        ttk.Button(f, text="Negativo", command=self.apply_negativo).pack(side=tk.LEFT, padx=2, pady=2)
        ttk.Button(f, text="Equalização", command=self.apply_equaliza).pack(side=tk.LEFT, padx=2, pady=2)
        self.nit_size_var.trace_add("write", lambda *_: self._update_nit_apply_state())
        self._update_nit_apply_state()

    def _sync_gamma_entry(self):
        self.gamma_entry_var.set(f"{self.gamma_var.get():.2f}")

    def _sync_brilho_entry(self):
        self.brilho_entry_var.set(f"{self.brilho_var.get():.2f}")

    def _update_nit_apply_state(self):
        size = parse_int(self.nit_size_var.get() or "0")
        if size is None or size < 1 or (size % 2 == 0):
            self.btn_nit.configure(state="disabled")
        else:
            self.btn_nit.configure(state="normal")

    def apply_resize(self):
        img_in = self.app.get_input_image_or_warn()
        if img_in is None:
            return
        sch = parse_float(self.sch_var.get())
        scw = parse_float(self.scw_var.get())
        if sch is None or scw is None or sch <= 0 or scw <= 0:
            return
        self.app.run_and_show(lambda: ult.resizeImg(img_in, sch, scw), op_name=f"Redimensionar (sch={sch}, scw={scw})")

    def apply_gamma(self):
        img_in = self.app.get_input_image_or_warn()
        if img_in is None:
            return
        gamma = parse_float(self.gamma_entry_var.get())
        if gamma is None or gamma <= 0:
            return
        self.app.run_and_show(lambda: ult.gamma(img_in, gamma), op_name=f"Gamma (γ={gamma})")

    def apply_brilho(self):
        img_in = self.app.get_input_image_or_warn()
        if img_in is None:
            return
        c = parse_float(self.brilho_entry_var.get())
        if c is None or c <= 0:
            return
        self.app.run_and_show(lambda: ult.brilho(img_in, c), op_name=f"Brilho (c={c})")

    def apply_negativo(self):
        img_in = self.app.get_input_image_or_warn()
        if img_in is None:
            return
        self.app.run_and_show(lambda: ult.negativo(img_in), op_name="Negativo")

    def apply_nitidez(self):
        img_in = self.app.get_input_image_or_warn()
        if img_in is None:
            return
        size_raw = parse_int(self.nit_size_var.get() or "0")
        sigma = parse_float(self.nit_sigma_var.get() or "0")
        i_val = parse_float(self.nit_i_var.get() or "0")
        if size_raw is None or size_raw < 1 or (size_raw % 2 == 0):
            return
        if sigma is None or sigma <= 0:
            return
        if i_val is None:
            return
        self.app.run_and_show(lambda: ult.nitidez(img_in, size=size_raw, sigma=sigma, i=i_val), op_name=f"Nitidez (Gauss) size={size_raw}, sigma={sigma}, i={i_val}")

    def apply_equaliza(self):
        img_in = self.app.get_input_image_or_warn()
        if img_in is None:
            return
        self.app.run_and_show(lambda: ult.equaliza(img_in), op_name="Equalização")

class FiltrosEspaciaisFrame(BaseControlFrame):
    def __init__(self, master, app: "ImageApp"):
        super().__init__(master, app)
        sel_frame = ttk.Frame(self); sel_frame.pack(fill=tk.X, padx=2, pady=2)
        ttk.Label(sel_frame, text="Filtro:").pack(side=tk.LEFT)
        self.filtro_var = tk.StringVar(value="Box")
        cmb = ttk.Combobox(sel_frame, textvariable=self.filtro_var, state="readonly", values=["Box", "Gaussiano", "Laplaciano", "Sobel", "Mediana"], width=15)
        cmb.pack(side=tk.LEFT, padx=4)
        cmb.bind("<<ComboboxSelected>>", lambda _e: self._on_filter_changed())
        self.domain_frame = ttk.Frame(self); self.domain_frame.pack(fill=tk.X, padx=2, pady=2)
        ttk.Label(self.domain_frame, text="Domínio:").pack(side=tk.LEFT)
        self.domain_var = tk.StringVar(value="Espacial")
        self.domain_cmb = ttk.Combobox(self.domain_frame, textvariable=self.domain_var, state="readonly", values=["Espacial", "Frequência"], width=12)
        self.domain_cmb.pack(side=tk.LEFT, padx=4)
        self.params_frame = ttk.Frame(self); self.params_frame.pack(fill=tk.X, padx=2, pady=2)
        self.btn_aplicar = ttk.Button(self, text="Aplicar", command=self.apply_filter, width=15)
        self.btn_aplicar.pack(anchor="w", padx=4, pady=(0, 8))
        self._build_params_for_current_filter()

    def _clear_params(self):
        for w in self.params_frame.winfo_children():
            w.destroy()

    def _on_filter_changed(self):
        self._build_params_for_current_filter()

    def _build_params_for_current_filter(self):
        self._clear_params()
        f = self.filtro_var.get()
        if f in ("Box", "Gaussiano", "Laplaciano"):
            self.domain_cmb.configure(state="readonly")
        else:
            self.domain_var.set("Espacial")
            self.domain_cmb.configure(state="disabled")
        if f == "Box":
            ttk.Label(self.params_frame, text="k (ímpar):").grid(row=0, column=0, sticky="e", padx=2, pady=2)
            self.box_k_var = tk.StringVar(value="3")
            ttk.Entry(self.params_frame, textvariable=self.box_k_var, width=6).grid(row=0, column=1, sticky="w", padx=2, pady=2)
            self.box_k_var.trace_add("write", lambda *_: self._update_apply_button_state())
        elif f == "Gaussiano":
            ttk.Label(self.params_frame, text="size:").grid(row=0, column=0, sticky="e", padx=2, pady=2)
            self.gauss_size_var = tk.StringVar(value="3")
            ttk.Entry(self.params_frame, textvariable=self.gauss_size_var, width=6).grid(row=0, column=1, sticky="w", padx=2, pady=2)
            ttk.Label(self.params_frame, text="sigma:").grid(row=0, column=2, sticky="e", padx=2, pady=2)
            self.gauss_sigma_var = tk.StringVar(value="1.0")
            ttk.Entry(self.params_frame, textvariable=self.gauss_sigma_var, width=6).grid(row=0, column=3, sticky="w", padx=2, pady=2)
            self.gauss_size_var.trace_add("write", lambda *_: self._update_apply_button_state())
        elif f == "Laplaciano":
            ttk.Label(self.params_frame, text="variante (1-4):").grid(row=0, column=0, sticky="e", padx=2, pady=2)
            self.lap_var_var = tk.StringVar(value="1")
            ttk.Entry(self.params_frame, textvariable=self.lap_var_var, width=6).grid(row=0, column=1, sticky="w", padx=2, pady=2)
        elif f == "Sobel":
            ttk.Label(self.params_frame, text="Sobel 3x3").grid(row=0, column=0, sticky="w", padx=2, pady=2)
        elif f == "Mediana":
            ttk.Label(self.params_frame, text="k (ímpar):").grid(row=0, column=0, sticky="e", padx=2, pady=2)
            self.med_k_var = tk.StringVar(value="3")
            ttk.Entry(self.params_frame, textvariable=self.med_k_var, width=6).grid(row=0, column=1, sticky="w", padx=2, pady=2)
            self.med_k_var.trace_add("write", lambda *_: self._update_apply_button_state())
        self._update_apply_button_state()

    def _update_apply_button_state(self):
        f = self.filtro_var.get()
        need_odd = None
        if f == "Box":
            need_odd = parse_int(getattr(self, "box_k_var", tk.StringVar(value="0")).get() or "0")
        elif f == "Gaussiano":
            need_odd = parse_int(getattr(self, "gauss_size_var", tk.StringVar(value="0")).get() or "0")
        elif f == "Mediana":
            need_odd = parse_int(getattr(self, "med_k_var", tk.StringVar(value="0")).get() or "0")
        if need_odd is not None:
            if need_odd is None or need_odd < 1 or (need_odd % 2 == 0):
                self.btn_aplicar.configure(state="disabled"); return
        self.btn_aplicar.configure(state="normal")

    def apply_filter(self):
        img_in = self.app.get_input_image_or_warn()
        if img_in is None:
            return
        f = self.filtro_var.get()
        dominio = 1 if self.domain_var.get() == "Espacial" else 2
        if f == "Box":
            k_raw = parse_int(self.box_k_var.get() or "0")
            if k_raw is None or k_raw < 1 or (k_raw % 2 == 0):
                return
            kernel = filtro.filtroBox(k_raw)
            self.app.run_and_show(lambda: ult.aplicar_filtro(img_in, kernel, filt=0, dominio=dominio), op_name=f"Box k={k_raw} ({'Espacial' if dominio==1 else 'Freq.'})")
        elif f == "Gaussiano":
            size_raw = parse_int(self.gauss_size_var.get() or "0")
            sigma = parse_float(self.gauss_sigma_var.get() or "0")
            if size_raw is None or size_raw < 1 or (size_raw % 2 == 0):
                return
            if sigma is None or sigma <= 0:
                return
            kernel = filtro.filtroGauss(size=size_raw, sigma=sigma)
            self.app.run_and_show(lambda: ult.aplicar_filtro(img_in, kernel, filt=0, dominio=dominio), op_name=f"Gaussiano size={size_raw}, σ={sigma} ({'Espacial' if dominio==1 else 'Freq.'})")
        elif f == "Laplaciano":
            variante = parse_int(self.lap_var_var.get() or "0")
            if variante is None or not (1 <= variante <= 4):
                return
            self.app.run_and_show(lambda: ult.aplicar_filtro(img_in, filtro.filtroLaplaciano(variante), filt=0, dominio=dominio), op_name=f"Laplaciano var={variante} ({'Espacial' if dominio==1 else 'Freq.'})")
        elif f == "Sobel":
            kx, ky = filtro.filtroSobel()
            self.app.run_and_show(lambda: ult.aplicar_filtro(img_in, kx, filt=1, dominio=1, kernely=ky), op_name="Sobel (Espacial)")
        elif f == "Mediana":
            k_raw = parse_int(self.med_k_var.get() or "0")
            if k_raw is None or k_raw < 1 or (k_raw % 2 == 0):
                return
            kernel_dummy = np.ones((k_raw, k_raw), dtype=np.float32)
            self.app.run_and_show(lambda: ult.aplicar_filtro(img_in, kernel_dummy, filt=2, dominio=1), op_name=f"Mediana k={k_raw} (Espacial)")

class FiltrosFrequenciaFrame(BaseControlFrame):
    def __init__(self, master, app: "ImageApp"):
        super().__init__(master, app)
        sel_frame = ttk.Frame(self); sel_frame.pack(fill=tk.X, padx=2, pady=2)
        ttk.Label(sel_frame, text="Filtro FF:").pack(side=tk.LEFT)
        self.filtro_var = tk.StringVar(value="Ideal")
        cmb = ttk.Combobox(sel_frame, textvariable=self.filtro_var, state="readonly", values=["Ideal", "Gaussiano (FF)", "Butterworth"], width=15)
        cmb.pack(side=tk.LEFT, padx=4)
        self.params = ttk.Frame(self); self.params.pack(fill=tk.X, padx=2, pady=2)
        self.btn_aplicar = ttk.Button(self, text="Aplicar", command=self.apply_filter, width=15)
        self.btn_aplicar.pack(anchor="w", padx=4, pady=(0, 8))
        self._build_params()
        cmb.bind("<<ComboboxSelected>>", lambda _e: self._build_params())

    def _clear_params(self):
        for w in self.params.winfo_children():
            w.destroy()

    def _build_params(self):
        self._clear_params()
        f = self.filtro_var.get()
        ttk.Label(self.params, text="D0:").grid(row=0, column=0, sticky="e", padx=2, pady=2)
        self.d0_var = tk.StringVar(value="30")
        ttk.Entry(self.params, textvariable=self.d0_var, width=6).grid(row=0, column=1, sticky="w", padx=2, pady=2)
        if f in ("Ideal", "Gaussiano (FF)"):
            ttk.Label(self.params, text="Tipo:").grid(row=0, column=2, sticky="e", padx=4, pady=2)
            self.tipo_var = tk.StringVar(value="Passa-baixa")
            ttk.Combobox(self.params, textvariable=self.tipo_var, state="readonly", width=12, values=["Passa-baixa", "Passa-alta"]).grid(row=0, column=3, sticky="w", padx=2, pady=2)
        elif f == "Butterworth":
            ttk.Label(self.params, text="Tipo:").grid(row=0, column=2, sticky="e", padx=4, pady=2)
            self.tipo_var = tk.StringVar(value="Passa-baixa")
            ttk.Combobox(self.params, textvariable=self.tipo_var, state="readonly", width=12, values=["Passa-baixa", "Passa-alta"]).grid(row=0, column=3, sticky="w", padx=2, pady=2)
            ttk.Label(self.params, text="n (ordem):").grid(row=0, column=4, sticky="e", padx=4, pady=2)
            self.n_var = tk.StringVar(value="2")
            ttk.Entry(self.params, textvariable=self.n_var, width=6).grid(row=0, column=5, sticky="w", padx=2, pady=2)

    def apply_filter(self):
        img_in = self.app.get_input_image_or_warn()
        if img_in is None:
            return
        d0 = parse_float(self.d0_var.get() or "0")
        if d0 is None or d0 <= 0:
            return
        f = self.filtro_var.get()
        if f == "Ideal":
            alta = 1 if self.tipo_var.get() == "Passa-alta" else 0
            self.app.run_and_show(lambda: ult.aplicar_filtro(img_in, filtro.filtroIdeal(img_in, D0=d0, alta=alta), filt=1, dominio=2), op_name=f"Ideal FF (D0={d0}, {'PA' if alta else 'PB'})")
        elif f == "Gaussiano (FF)":
            alta = 1 if self.tipo_var.get() == "Passa-alta" else 0
            self.app.run_and_show(lambda: ult.aplicar_filtro(img_in, filtro.filtroGaussFF(img_in, D0=d0, alta=alta), filt=1, dominio=2), op_name=f"Gauss FF (D0={d0}, {'PA' if alta else 'PB'})")
        elif f == "Butterworth":
            n = parse_int(self.n_var.get() or "0")
            if n is None or n < 1:
                return
            alta = 1 if self.tipo_var.get() == "Passa-alta" else 0
            self.app.run_and_show(lambda: ult.aplicar_filtro(img_in, filtro.filtroButterFF(img_in, D0=d0, n=n, alta=alta), filt=1, dominio=2), op_name=f"Butterworth FF (D0={d0}, n={n}, {'PA' if alta else 'PB'})")

class MorfologiaFrame(BaseControlFrame):
    def __init__(self, master, app: "ImageApp"):
        super().__init__(master, app)
        sel_frame = ttk.Frame(self); sel_frame.pack(fill=tk.X, padx=2, pady=2)
        ttk.Label(sel_frame, text="Operação:").pack(side=tk.LEFT)
        self.op_var = tk.StringVar(value="Binarizar")
        self.cmb = ttk.Combobox(sel_frame, textvariable=self.op_var, state="readonly", values=["Binarizar", "Erosão", "Dilatação", "Abertura", "Fechamento", "Contorno"], width=15)
        self.cmb.pack(side=tk.LEFT, padx=4)
        self.params = ttk.Frame(self); self.params.pack(fill=tk.X, padx=2, pady=2)
        ttk.Label(self.params, text="k:").grid(row=0, column=0, sticky="e", padx=2, pady=2)
        self.k_var = tk.StringVar(value="3")
        self.k_entry = ttk.Entry(self.params, textvariable=self.k_var, width=6)
        self.k_entry.grid(row=0, column=1, sticky="w", padx=2, pady=2)
        self.cmb.bind("<<ComboboxSelected>>", lambda _e: self._toggle_k())
        self._toggle_k()
        self.btn = ttk.Button(self, text="Aplicar", command=self.apply_morph, width=15)
        self.btn.pack(anchor="w", padx=4, pady=(0, 8))

    def _toggle_k(self):
        op = self.op_var.get()
        if op == "Binarizar":
            self.k_entry.configure(state="disabled")
        else:
            self.k_entry.configure(state="normal")

    def apply_morph(self):
        img_in = self.app.get_input_image_or_warn()
        if img_in is None:
            return
        op = self.op_var.get()
        if op == "Binarizar":
            self.app.run_and_show(lambda: (ult.binarizar(img_in) * 255).astype(np.uint8), op_name="Binarizar")
            return
        k = parse_int(self.k_var.get() or "0")
        if k is None or k < 1:
            return
        if op == "Erosão":
            self.app.run_and_show(lambda: ult.ero(img_in, k), op_name=f"Erosão k={k}")
        elif op == "Dilatação":
            self.app.run_and_show(lambda: ult.dil(img_in, k), op_name=f"Dilatação k={k}")
        elif op == "Abertura":
            self.app.run_and_show(lambda: ult.abertura(img_in, k), op_name=f"Abertura k={k}")
        elif op == "Fechamento":
            self.app.run_and_show(lambda: ult.fechamento(img_in, k), op_name=f"Fechamento k={k}")
        elif op == "Contorno":
            self.app.run_and_show(lambda: ult.extrair_contorno(img_in, k), op_name=f"Contorno k={k}")

class ImageApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Processamento de Imagens - Tkinter")
        self.geometry("1600x650")
        self.original_image: Optional[np.ndarray] = None
        self.result_image: Optional[np.ndarray] = None
        main_pane = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        main_pane.pack(fill=tk.BOTH, expand=True)
        left = ttk.Frame(main_pane, width=280)
        main_pane.add(left, weight=1)
        self.nb = ttk.Notebook(left)
        self.nb.pack(fill=tk.BOTH, expand=True)
        self.frm_oper = OperacoesFrame(self.nb, self)
        self.nb.add(self.frm_oper, text="Operações")
        self.frm_esp = FiltrosEspaciaisFrame(self.nb, self)
        self.nb.add(self.frm_esp, text="Filtros Espaciais")
        self.frm_freq = FiltrosFrequenciaFrame(self.nb, self)
        self.nb.add(self.frm_freq, text="Filtros Frequência")
        self.frm_morf = MorfologiaFrame(self.nb, self)
        self.nb.add(self.frm_morf, text="Morfologia")
        right = ttk.Frame(main_pane)
        main_pane.add(right, weight=3)
        img_pane = ttk.PanedWindow(right, orient=tk.HORIZONTAL)
        img_pane.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)
        self.panel_original = ImagePanel(img_pane, "Original")
        self.panel_resultado = ImagePanel(img_pane, "Resultado")
        img_pane.add(self.panel_original, weight=1)
        img_pane.add(self.panel_resultado, weight=1)
        self.status = StatusBar(self)
        self.status.pack(fill=tk.X, side=tk.BOTTOM)
        self._build_menu()
        self._update_status("Pronto")

        self.bind_all("<Control-o>", lambda _e: self.open_image())
        self.bind_all("<Control-s>", lambda _e: self.save_result())
        self.bind_all("<Control-r>", lambda _e: self.reset_result())

    def _build_menu(self):
        menubar = tk.Menu(self)
        self.config(menu=menubar)
        m_arquivo = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Arquivo", menu=m_arquivo)
        m_arquivo.add_command(label="Abrir... (Ctrl+O)", command=self.open_image)
        m_arquivo.add_command(label="Salvar Resultado... (Ctrl+S)", command=self.save_result)
        m_arquivo.add_separator()
        m_arquivo.add_command(label="Reset (Ctrl+R)", command=self.reset_result)
        m_arquivo.add_separator()
        m_arquivo.add_command(label="Sair", command=self.destroy)

    def open_image(self):
        filename = filedialog.askopenfilename(
            title="Abrir imagem",
            filetypes=[("Imagens", "*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff"), ("Todos os arquivos", "*.*")],
        )
        if not filename:
            return
        img_bgr = cv2.imread(filename, cv2.IMREAD_UNCHANGED)
        if img_bgr is None:
            return
        if img_bgr.ndim == 3 and img_bgr.shape[2] == 3:
            img = bgr_to_rgb(img_bgr)
        elif img_bgr.ndim == 2:
            img = img_bgr
        else:
            try:
                img = cv2.cvtColor(img_bgr, cv2.COLOR_BGRA2BGR)
                img = bgr_to_rgb(img)
            except Exception:
                img = img_bgr
                if img.ndim == 3 and img.shape[2] > 3:
                    img = img[:, :, :3]
        img = ensure_uint8(img)
        self.original_image = img.copy()
        self.result_image = img.copy()
        self.panel_original.show_image(self.original_image)
        self.panel_resultado.show_image(self.result_image)
        self._update_status(f"Abrido: {os.path.basename(filename)} | {image_info(self.original_image)}")

    def save_result(self):
        if self.result_image is None:
            return
        filename = filedialog.asksaveasfilename(
            title="Salvar resultado",
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg;*.jpeg"), ("BMP", "*.bmp"), ("TIFF", "*.tif;*.tiff"), ("Todos os arquivos", "*.*")],
        )
        if not filename:
            return
        try:
            img = self.result_image
            if img.ndim == 2:
                Image.fromarray(img, mode="L").save(filename)
            else:
                Image.fromarray(img, mode="RGB").save(filename)
            self._update_status(f"Resultado salvo em: {filename}")
        except Exception:
            pass

    def reset_result(self):
        if self.original_image is None:
            return
        self.result_image = self.original_image.copy()
        self.panel_resultado.show_image(self.result_image)
        self._update_status("Resultado resetado para Original.")

    def get_input_image_or_warn(self) -> Optional[np.ndarray]:
        if self.original_image is None:
            return None
        return self.result_image if self.result_image is not None else self.original_image

    def run_and_show(self, func: Callable[[], np.ndarray], op_name: str = ""):
        if self.original_image is None:
            return
        t0 = time.perf_counter()
        try:
            out = func()
            out = ensure_uint8(out)
        except Exception:
            return
        dt = (time.perf_counter() - t0) * 1000.0
        self.result_image = out
        self.panel_resultado.show_image(self.result_image)
        self._update_status(f"{op_name} | {image_info(self.result_image)} | {dt:.1f} ms")

    def _update_status(self, text: str):
        self.status.set_status(text)

def main():
    app = ImageApp()
    app.mainloop()

if __name__ == "__main__":
    main()