# **Editor de Processamento Digital de Imagens**

Este é um projeto de um editor de imagens com uma interface gráfica desenvolvida em Python, utilizando a biblioteca Tkinter. A aplicação permite carregar uma imagem e aplicar uma variedade de filtros e operações de processamento, tanto no domínio espacial quanto no domínio da frequência, além de transformações morfológicas.

## **🖼️ Funcionalidades**

A interface gráfica é dividida em abas para facilitar o acesso às diferentes funcionalidades:

### **Operações Básicas**

* **Redimensionar:** Altera a altura e a largura da imagem.  
* **Correção Gama:** Ajusta o gama da imagem para clarear ou escurecer os tons.  
* **Brilho:** Modifica o brilho geral da imagem.  
* **Nitidez (Unsharp Mask):** Aumenta a nitidez da imagem usando um filtro Gaussiano.  
* **Negativo:** Inverte as cores da imagem.  
* **Equalização de Histograma:** Melhora o contraste da imagem redistribuindo a intensidade dos pixels.

### **Filtros Espaciais**

* **Box:** Filtro de média.  
* **Gaussiano:** Filtro de suavização que utiliza uma kernel Gaussiana.  
* **Laplaciano:** Filtro de aguçamento para detecção de bordas.  
* **Sobel:** Filtro para detecção de bordas.  
* **Mediana:** Filtro de suavização eficaz para remover ruído "sal e pimenta".  
* *Todos os filtros (exceto Sobel e Mediana) podem ser aplicados tanto no domínio espacial quanto no da frequência.*

### **Filtros no Domínio da Frequência**

* **Ideal (Passa-baixa / Passa-alta):** Corta ou permite a passagem de frequências abaixo/acima de um raio de corte (D0).  
* **Gaussiano (Passa-baixa / Passa-alta):** Atenua ou permite a passagem de frequências de forma suave.  
* **Butterworth (Passa-baixa / Passa-alta):** Filtro com uma transição mais suave que o Ideal, definido por uma ordem 'n'.

### **Morfologia Matemática**

* **Binarizar:** Converte a imagem para preto e branco.  
* **Erosão:** "Corrói" as bordas das regiões de pixels brancos.  
* **Dilatação:** Expande as regiões de pixels brancos.  
* **Abertura:** Uma erosão seguida de uma dilatação, útil para remover ruídos.  
* **Fechamento:** Uma dilatação seguida de uma erosão, útil para preencher pequenos buracos.  
* **Extração de Contorno:** Exibe apenas as bordas dos objetos na imagem.

## **🛠️ Tecnologias Utilizadas**

* **Python 3**  
* **Tkinter:** Para a construção da interface gráfica.  
* **NumPy:** Para manipulação de matrizes e cálculos numéricos.  
* **OpenCV-Python:** Para leitura de imagens.  
* **Pillow (PIL):** Para a integração das imagens com a interface Tkinter.

## **📁 Estrutura dos Arquivos**

* Interface.py: **(Arquivo Principal)** Contém toda a lógica da interface gráfica, janelas, botões e a chamada para as funções de processamento.  
* ult.py: Módulo de "utilidades" que centraliza as principais funções de processamento de imagem (redimensionamento, gama, aplicação de filtros, operações morfológicas, etc.).  
* filtro.py: Contém as funções que geram os kernels dos filtros espaciais (Box, Gaussiano, Laplaciano, Sobel) e os filtros no domínio da frequência (Ideal, Gaussiano FF, Butterworth FF).  
* histeq.py: Implementa a função de equalização de histograma.  
* rgb\_to\_hsi.py: Fornece as funções para conversão entre os espaços de cores RGB e HSI, essencial para a equalização de histograma em imagens coloridas.

## **🚀 Como Executar**

1. **Pré-requisitos:**  
   * Certifique-se de ter o [Python 3](https://www.python.org/downloads/) instalado.  
2. **Clone o repositório (opcional):**  
   git clone https://github.com/Vsmendz/simply_photo.git 
   cd \simply_photo

3. Instale as dependências:  
   Abra o terminal ou prompt de comando e execute o seguinte comando para instalar as bibliotecas necessárias:  
   pip install numpy opencv-python Pillow

4. Execute a aplicação:  
   Para iniciar a interface gráfica, execute o arquivo Interface.py:  
   python Interface.py  
