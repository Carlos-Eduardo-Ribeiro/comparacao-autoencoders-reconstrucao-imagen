# Autoencoders no Fashion-MNIST (AE, DAE, SAE, CAE, VAE + PCA)

Projeto da disciplina de **Redes Neurais** (UFRPE · Nov/2026) focado na pergunta norteadora:  
**"Autoencoders realmente aprendem representações melhores? Uma comparação entre arquiteturas para reconstrução de imagens."**

**Autores:** Carlos Eduardo Ribeiro · Pedro Saturnino Arruda da Silva · Raphael Silvestre Barbosa

---

## Visão Geral e Protocolo Experimental

O projeto compara cinco arquiteturas de autoencoders frente à linha de base linear **PCA** sob um protocolo controlado no dataset **Fashion-MNIST** ($70.000$ imagens em tons de cinza $28 \times 28$, divididas em $54.000$ treino, $6.000$ validação com permutação fixa `seed=123` e $10.000$ teste):

| Modelo | Tipo | Arquitetura ($d = 32$) | Parâmetros ($d=32$) | Função de Perda / Regularização |
| :--- | :--- | :--- | :---: | :--- |
| **PCA** | Linear (baseline) | Projeção ortogonal em $d$ componentes | 25.872 | Variância explicada (determinística) |
| **AE** | MLP simétrico | `784-256-128-d-128-256-784` (ReLU + Sigmoid) | 476.720 | MSE |
| **DAE** | Denoising MLP | Mesma arquitetura do AE | 476.720 | MSE com ruído gaussiano $\sigma = 0{,}3$ na entrada (alvo limpo) |
| **SAE** | Sparse MLP | Mesma arquitetura do AE + ReLU no gargalo | 476.720 | $\text{MSE} + \lambda \cdot \text{média}(\|\mathbf{z}\|)$, $\lambda = 10^{-3}$ |
| **CAE** | Convolucional + gargalo denso | `Conv(1→16→32)` + `Linear(1568→d→1568)` + `ConvT(32→16→1)` | 111.521 | MSE ($91{,}4\%$ dos pesos estão no gargalo denso; $8{,}6\%$ nas convoluções) |
| **VAE** | Variacional MLP | MLP simétrico com duas cabeças latentes ($\boldsymbol{\mu}, \log\boldsymbol{\sigma}^2$) | 480.848 | $(\text{BCE} + \beta \cdot D_{\text{KL}}) / 784$, com $\beta = 1{,}0$ |

**Configuração de treino:** Adam ($\text{lr} = 10^{-3}$), *batch size* $128$, seleção do melhor *checkpoint* pela perda de validação.
- **Experimento principal:** $d = 32$ (taxa de compressão $24{,}5\times$), $30$ épocas, $3$ sementes (`0, 1, 2`).
- **Varredura de dimensão latente (*sweep*):** $d \in \{8, 16, 32, 64\}$ (compressões de $98\times$, $49\times$, $24{,}5\times$ e $12{,}25\times$), $20$ épocas, semente `0`.
- **Avaliação complementar:** *probe linear* (regressão logística em $20.000$ amostras de treino e $10.000$ de teste), robustez a ruído gaussiano ($\sigma = 0{,}3$), diagnóstico de divergência KL por dimensão do VAE e geração de imagens a partir de $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$.

---

## Principais Descobertas

> **Conclusão central:** Não existe superioridade absoluta — o "melhor" autoencoder depende diretamente do critério avaliado (fidelidade de reconstrução, custo em CPU, robustez a ruído, separabilidade linear ou capacidade generativa).

1. **CAE domina em fidelidade de reconstrução e eficiência paramétrica, mas é mais lento em CPU:**
   - Alcançou os melhores resultados em imagens limpas ($d = 32$): **MSE 0,0080**, **MAE 0,0434**, **SSIM 0,801** e maior acurácia no *probe linear* (**0,831**), com **$4{,}3\times$ menos parâmetros** que o AE (`111.521` vs. `476.720`).
   - Em contrapartida, teve a maior latência em CPU: **11,17 ms / 256 imagens** ($\approx 5{,}1\times$ mais lento que os `2,21 ms` do AE) e maior tempo médio de treino (`188 s` vs. `103–114 s` de AE/SAE/VAE).
   - É o único modelo que continua evoluindo de forma expressiva até $d = 64$ (**SSIM 0,845**, **MSE 0,0061**).

2. **Ganho sobre a PCA é forte sob alta compressão, mas modesto em separabilidade linear:**
   - Em $d = 32$, o AE reduz o MSE em **~36%** frente à PCA (`0,0093` vs. `0,0145`) e eleva o SSIM de `0,639` para `0,770`. Em $d = 8$ ($98\times$), a diferença de SSIM é ainda maior (`0,701` do AE contra `0,495` da PCA).
   - Já no *probe linear* em $d = 32$, todos os modelos ficam entre **0,809 e 0,831** — a PCA alcança **0,811**, apenas 2 pontos percentuais abaixo do CAE. Em $d = 64$ (20 épocas), a PCA (`0,0098`) empata em MSE com o AE (`0,0099`).

3. **DAE troca nitidez em entradas limpas por forte robustez a ruído:**
   - Em imagens limpas, o DAE fica atrás do AE e tem MSE ligeiramente superior ao da PCA (`0,0151` vs. `0,0145`).
   - Sob ruído gaussiano ($\sigma = 0{,}3$), o cenário se inverte completamente: o DAE mantém **MSE 0,0125** e **SSIM 0,717**, enquanto AE (`0,476`), SAE (`0,456`), CAE (`0,426`) e VAE (`0,187`) degradam severamente.
   - **Achado interessante:** o DAE reconstrói melhor entradas ruidosas (`MSE 0,0125`) do que limpas (`0,0151`), pois o ruído truncado em $[0, 1]$ desloca a média dos pixels de fundo preto em $\mathbb{E}[\max(0, \varepsilon)] = \sigma/\sqrt{2\pi} \approx +0{,}12$, fazendo imagens limpas parecerem fora da distribuição treinada.

4. **SAE sofre com gargalos estreitos e esparsidade instável:**
   - A penalidade $L_1$ ($\lambda = 10^{-3}$) degradou a reconstrução frente ao AE em todas as dimensões, especialmente em $d = 8$ (**SSIM 0,604** vs. `0,701` do AE; apenas `37,3%` de ativações ativas).
   - Em $d = 32$, a fração de unidades ativas variou fortemente entre sementes: **$64{,}9\% \pm 13{,}1\%$** (`52,3%` a `78,5%`).

5. **VAE apresenta colapso posterior parcial, mas é o único modelo verdadeiramente generativo:**
   - Com $\beta = 1{,}0$ e sem *KL annealing*, o VAE não melhora ao aumentar $d$ (SSIM estagnado entre `0,680` e `0,689` de $d = 8$ a $d = 64$).
   - O diagnóstico de KL em $d = 32$ (`results/vae_kl_diag.json`) confirma **colapso posterior parcial**: apenas **7 de 32 dimensões** ficam ativas ($D_{\text{KL}} > 0{,}05\text{ nats}$, variando de `0,96` a `2,65 nats`, total `12,64 nats`), enquanto as outras 25 colapsam para $\approx 0$ ($< 0{,}001\text{ nats}$).
   - Apesar do maior borramento na reconstrução e da baixa robustez a ruído (**SSIM 0,187**), o VAE é o **único modelo capaz de gerar peças de vestuário coerentes** (botas, tênis, bolsas, pulôveres e calças) diretamente de $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, enquanto o decodificador do AE produz artefatos fragmentados.

---

## Tabelas de Resultados

### Experimento principal ($d = 32$, compressão $24{,}5\times$, 30 épocas, média ± desvio em 3 sementes)

| Modelo | MSE ($\downarrow$) | MAE ($\downarrow$) | SSIM ($\uparrow$) | Parâmetros | Inferência (ms / 256 img) | Treino (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PCA** | 0,0145 | 0,0709 | 0,639 | 25.872 | — | — |
| **AE** | 0,0093 ± 0,0002 | 0,0498 ± 0,0005 | 0,770 ± 0,003 | 476.720 | 2,21 ± 0,22 | 114 |
| **DAE** | 0,0151 ± 0,0005 | 0,0639 ± 0,0013 | 0,723 ± 0,003 | 476.720 | 2,27 ± 1,00 | 175* |
| **SAE** | 0,0106 ± 0,0005 | 0,0534 ± 0,0012 | 0,747 ± 0,009 | 476.720 | 2,04 ± 0,15 | 103 |
| **CAE** | **0,0080 ± 0,0000** | **0,0434 ± 0,0002** | **0,801 ± 0,000** | 111.521 | 11,17 ± 2,57 | 188 |
| **VAE** | 0,0149 ± 0,0005 | 0,0636 ± 0,0011 | 0,691 ± 0,005 | 480.848 | 2,09 ± 0,55 | 105 |

*\*A média de treino do DAE inclui uma oscilação de carga do sistema na semente 0 (`319 s`), frente a `107 s` e `98 s` nas sementes 1 e 2.*

### Qualidade da representação e robustez a ruído ($\sigma = 0{,}3$, $d = 32$)

| Modelo | Probe linear: acurácia ($\uparrow$) | MSE com entrada ruidosa ($\downarrow$) | SSIM com entrada ruidosa ($\uparrow$) |
| :--- | :---: | :---: | :---: |
| **PCA** | 0,811 | — | — |
| **AE** | 0,819 ± 0,003 | 0,0275 ± 0,0003 | 0,476 ± 0,002 |
| **DAE** | 0,824 ± 0,001 | **0,0125 ± 0,0001** | **0,717 ± 0,003** |
| **SAE** | 0,812 ± 0,005 | 0,0288 ± 0,0008 | 0,456 ± 0,014 |
| **CAE** | **0,831 ± 0,001** | 0,0339 ± 0,0015 | 0,426 ± 0,013 |
| **VAE** | 0,809 ± 0,007 | 0,0645 ± 0,0013 | 0,187 ± 0,005 |

### Varredura da dimensão latente ($d \in \{8, 16, 32, 64\}$, 1 semente, 20 épocas)

| Modelo | SSIM $d=8$ | SSIM $d=16$ | SSIM $d=32$ | SSIM $d=64$ | Probe $d=8$ | Probe $d=64$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PCA** | 0,495 | 0,567 | 0,639 | 0,721 | 0,728 | 0,829 |
| **AE** | **0,701** | 0,735 | 0,749 | 0,760 | **0,765** | 0,834 |
| **DAE** | 0,655 | 0,688 | 0,703 | 0,713 | 0,763 | 0,833 |
| **SAE** | 0,604 | 0,687 | 0,733 | 0,742 | 0,653 | 0,826 |
| **CAE** | 0,675 | **0,740** | **0,795** | **0,845** | 0,762 | **0,844** |
| **VAE** | 0,689 | 0,680 | 0,688 | 0,687 | **0,765** | 0,831 |

---

## Figuras Geradas

| Métricas de Reconstrução ($d=32$) | Custo Computacional vs. SSIM |
| :---: | :---: |
| ![Métricas de reconstrução](figures/fig_recon_metrics.png) | ![Custo vs qualidade](figures/fig_cost_quality.png) |

| Varredura da Dimensão Latente | Curvas de Validação ($d=32$, semente 0) |
| :---: | :---: |
| ![Varredura latente](figures/fig_latent_sweep.png) | ![Curvas de treino](figures/fig_training_curves.png) |

| Reconstruções (Entrada Limpa) | Reconstruções (Ruído $\sigma=0{,}3$) |
| :---: | :---: |
| ![Reconstrução limpa](figures/fig_recon_grid_clean.png) | ![Reconstrução ruidosa](figures/fig_recon_grid_noisy.png) |

**Geração de amostras aleatórias (VAE vs. AE):**  
![Geração VAE vs AE](figures/fig_generation.png)

---

## Estrutura do Projeto

```text
ae_project/
├── README.md                      # Visão geral, descobertas, resultados e instruções de uso
├── .gitignore                     # Exclusões (ambiente virtual, cache Python, dados brutos, LaTeX)
├── requirements.txt               # Dependências Python do projeto
├── run.py                         # Orquestrador único (download, treino, figuras, tabelas LaTeX e KL do VAE)
├── autoencoders.py                # Implementação dos modelos (AE, DAE, SAE, CAE, VAE, PCA), treino e avaliação
├── analyze.py                     # Agregação de métricas (CSVs/Markdown) e geração das figuras
├── notebooks/
│   ├── autoencoders.ipynb         # Versão interativa fiel de autoencoders.py
│   └── analyze.ipynb              # Versão interativa fiel de analyze.py
├── article/                       # Artigo LaTeX completo pronto para Overleaf
│   ├── main.tex                   # Texto principal do artigo
│   ├── references.bib             # Referências bibliográficas (BibTeX)
│   └── tables/                    # Tabelas .tex geradas automaticamente por run.py
│       ├── table_main.tex
│       ├── table_robust.tex
│       └── table_sweep.tex
├── results/                       # Artefatos gerados na execução
│   ├── main_runs.csv              # Métricas por semente do experimento principal (d=32, 30 épocas)
│   ├── sweep_runs.csv             # Métricas da varredura de dimensão latente (d=8..64, 20 épocas)
│   ├── summary_mean.csv           # Médias agregadas por modelo
│   ├── summary_std.csv            # Desvios padrão por modelo
│   ├── table_main.{csv,md}        # Tabela principal em CSV e Markdown
│   ├── table_robust.{csv,md}      # Tabela de robustez em CSV e Markdown
│   ├── table_sweep.csv            # Tabela da varredura em CSV
│   ├── main_history.json          # Históricos de perda (treino/val) do experimento principal
│   ├── sweep_history.json         # Históricos de perda da varredura
│   ├── hyperparams.json           # Hiperparâmetros registrados
│   ├── vae_kl_diag.json           # Diagnóstico de KL por dimensão do VAE (d=32, semente 0)
│   ├── main.log / sweep.log       # Logs completos da execução
│   └── *_d32_s0.pt                # Pesos salvos (semente 0) de AE, DAE, SAE, CAE e VAE
└── figures/                       # Figuras PNG em 150 DPI usadas no artigo e neste README
    ├── fig_recon_metrics.png
    ├── fig_cost_quality.png
    ├── fig_latent_sweep.png
    ├── fig_training_curves.png
    ├── fig_recon_grid_clean.png
    ├── fig_recon_grid_noisy.png
    └── fig_generation.png
```

---

## Como Executar

### 1. Criar ambiente virtual e instalar dependências (Python 3.10+)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
*(Caso o PowerShell bloqueie o script de ativação, execute diretamente com `.\.venv\Scripts\python.exe` e `.\.venv\Scripts\pip.exe`.)*

### 2. Executar o pipeline completo (~30–60 min em CPU)
```powershell
python run.py
```
O orquestrador [`run.py`](run.py) baixa automaticamente o Fashion-MNIST em `../fashion_data`, executa o experimento principal (`30` épocas, sementes `0 1 2`) e a varredura (`20` épocas, `--sweep`), gera as figuras em `figures/`, exporta as tabelas LaTeX em `article/tables/` e calcula o diagnóstico de KL do VAE.

### Opções úteis
- **Apenas baixar o dataset:** `python run.py --only download`
- **Apenas pós-processamento (figuras, tabelas e KL, sem retreinar):** `python run.py --only post`
- **Alterar pasta dos dados:** `python run.py --data caminho/para/fashion_data`
- **Teste rápido com menos épocas:**
  ```powershell
  python run.py --only download
  python autoencoders.py --data ../fashion_data --out results --epochs 5 --seeds 0
  ```

### 3. Compilar o artigo no Overleaf
Envie `article/main.tex`, `article/references.bib`, `article/tables/` e `figures/` para o Overleaf (`pdfLaTeX`) e clique em **Recompile**.

---

## Ambiente de Execução e Notas de Transparência

- **Ambiente registrado na execução atual:** Windows 11 (`x86-64`, CPU Intel64, `torch.set_num_threads(2)`), Python `3.13.3`, `torch 2.15.0+cpu`, `numpy 2.5.5`, `pandas 3.1.1`, `scikit-learn 1.9.1`, `scikit-image 0.26.0`, `matplotlib 3.11.2`.
- **Convergência:** nas curvas de validação (`results/main_history.json` e `results/sweep_history.json`), AE, DAE, SAE e CAE atingiram o menor erro nas épocas `29–30/30` no experimento principal e `20/20` na varredura, indicando que treinamentos mais longos ou com agendador de taxa ainda poderiam melhorar as métricas.
- **Aviso do *probe linear* no VAE:** em `results/main.log`, `LogisticRegression(max_iter=300)` emitiu `ConvergenceWarning` na semente 2 do VAE ($d = 32$), efeito esperado da amplificação de ruído numérico ao padronizar dimensões colapsadas próximas de zero.
- **Lacunas conhecidas do protocolo original:** tempo de inferência e métricas ruidosas da PCA não são calculados em `autoencoders.py` (marcados como `—`/`---` nas tabelas), e a avaliação de latência ocorreu apenas em CPU (2 threads), sem benchmark em GPU.
- **Notebooks:** os arquivos em `notebooks/` preservam fielmente o código de `autoencoders.py` e `analyze.py` sem alterações; para reprodução automatizada ponta a ponta, prefira `python run.py`.
