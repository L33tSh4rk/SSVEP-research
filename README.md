# SSVEP-research

Extração, seleção e classificação de características de **SSVEP** no dataset BETA. Projeto da disciplina Tópicos Especiais em Sistemas de Computação (UTFPR).

## Sobre o projeto

Interfaces cérebro-computador baseadas em **SSVEP** identificam para qual estímulo visual uma pessoa está olhando. Cada estímulo pisca numa frequência diferente, e essa frequência (e seus harmônicos) aparece no EEG da região occipital.

O objetivo é entender o SSVEP na prática, passando pelas etapas de um pipeline de aprendizado de máquina: carregar, pré-processar, visualizar, extrair, selecionar e classificar características.

- **Dados:** dataset público **BETA**, com 70 subjects, 40 estímulos de 8,0 a 15,8 Hz (passo de 0,2 Hz), 4 blocos por estímulo e 64 canais a 250 Hz.
- **Ferramentas:** MNE, NumPy/SciPy e scikit-learn.

Cada etapa é um notebook. As etapas 01–06 foram feitas com o subject **S1**.

## Notebooks

Rodar em ordem: cada notebook lê o arquivo salvo pelo anterior em `processed/`.

| # | Notebook | O que faz | Lê → salva |
|---|---|---|---|
| 01 | `initial-research.ipynb` | Carrega o BETA, confere os 70 subjects e organiza o S1 num objeto `Epochs` do MNE. | `dataset/*.mat` → `S1-epo.fif` |
| 02 | `pre-processing.ipynb` | Verifica se os dados são usáveis, testa filtros (high-, low- e band-pass, notch) e compara antes × depois. | `S1-epo.fif` → `S1_pre-epo.fif` |
| 03 | `visualization.ipynb` | Compara classes, blocos e canais no espectro; compara estímulo × baseline e métodos de estimar o espectro. | `S1_pre-epo.fif` |
| 04 | `features.ipynb` | Extrai características no domínio da frequência e monta o vetor de características. | `S1_pre-epo.fif` → `S1_feat.npz` |
| 05 | `feature-selection.ipynb` | Visualiza as características (ECDF, ROC AUC) e seleciona as melhores (VarianceThreshold, SelectKBest, RFE, ranking por AUC). | `S1_feat.npz` → `S1_sel.npz` |
| 06 | `classification.ipynb` | Classifica com SVM, compara divisões treino/teste e normalizadores, e analisa os erros. | `S1_feat.npz`, `S1_sel.npz` |

## O que cada etapa encontrou de promissor

### 01: carregamento
- Os 70 arquivos carregam, e formatos, frequências e fases batem com a documentação.
- A FFT de OZ no S1 mostra o pico exatamente na frequência do estímulo e nos harmônicos: os dados e os rótulos estão alinhados.
- A lista de frequências não vem ordenada (a condição 0 é 8,6 Hz).
- S1–S15 têm janela de 2 s e S16–S70 de 3 s.

### 02: pré-processamento
- Os dados são usáveis nos 9 canais occipitais: nenhum dos 160 ensaios passa de 100 µV.
- Os artefatos (referência CZ, mastoides, piscadas nos frontais) ficam fora da região de SSVEP, então nenhum ensaio precisa ser descartado.
- **Não é preciso aplicar notch:** o amplificador já deixa um entalhe de −24 dB em 50 Hz, e não há interferência em 60 Hz.
- O band-pass 6–90 Hz remove o ruído lento sem tocar nos estímulos, mas o ganho é pequeno porque o dado já vem filtrado. Fica como opcional.

### 03: visualização
- A resposta é consistente entre os 4 blocos da mesma classe.
- Nos estímulos baixos, o **2º harmônico é mais forte que a fundamental** (8 Hz responde mais em 16 Hz). Os harmônicos precisam entrar nas características.
- O SSVEP se concentra em **OZ, O1, O2 e POZ**, e PZ e PO5 quase não respondem.
- Só o maior pico do espectro já identifica **31 das 40 classes**. Os erros são classes vizinhas (0,2 Hz, abaixo da resolução de 0,5 Hz de uma janela de 2 s) ou harmônicos.

### 04: características
- O **wide-band SNR** (fundamental + 4 harmônicos), calculado nas 40 frequências candidatas, acerta **122 de 160 epochs (76%) sem nenhum treino**.
- O narrow-band SNR acerta 62 de 160.
- Características genéricas do espectro (FMD, FMN, MMDF, MMNF) não acompanham a frequência do estímulo.
- Calcular os SNRs em todas as candidatas, e não só na verdadeira, evita vazamento de rótulo.

### 05: visualização e seleção de características
- O wide SNR separa alvo de não-alvo com **AUC de 0,993 em OZ** e acima de 0,9 em 7 dos 9 canais. Ganha do narrow SNR em todos os canais.
- Selecionar melhora o SVM: de **58,8%** (774 características) para **73%** (SelectKBest e RFE). O resultado se mantém quando o número de características é escolhido só no treino.
- O VarianceThreshold não serve, porque a variância depende da unidade, e não da informação.
- Os métodos de seleção concordam: escolhem quase só wide SNR, dos canais OZ, O1, POZ e O2.

### 06: classificação
- O SVM de 40 classes fica em até 75%: com 3 epochs de treino por classe, há poucos dados.
- **Reformular como alvo × não-alvo** leva a **93,1% nas 40 classes**, com 9 canais fixos e sem vazamento (validação deixando um bloco de fora; acaso de 2,5%). É um único SVM linear que responde "esta candidata é a frequência do estímulo?" e treina com 4800 pares.
- A normalização só importa quando as características misturam unidades. Ajustada só no treino, StandardScaler e RobustScaler são os melhores.
- 7 dos 11 erros restantes são a frequência vizinha (±0,2 Hz): um limite da janela de 2 s, e não do classificador.
- O formato alvo × não-alvo aprende "como é um alvo", e não "como é a classe de uma pessoa", então pode ser testado em outros subjects sem recalibrar.

## Como executar

Testado com Python 3.14. As versões fixadas no `requirements.txt` podem não instalar em versões mais antigas.

```bash
# clona o repositório; todos os caminhos são relativos a esta pasta
git clone https://github.com/L33tSh4rk/SSVEP-research.git
cd SSVEP-research

# cria e ativa a venv
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# com a venv ativa
pip install -r requirements.txt
python -m ipykernel install --user --name ssvep-venv --display-name "Python (ssvep venv)"
```

- Baixe o dataset no Figshare (arquivo `.zip` de ~5 GB) e extraia os arquivos `S1.mat` … `S70.mat` para `dataset/`. Eles não estão no repositório.
- Abra os notebooks no VS Code (extensão Jupyter) ou instale o JupyterLab na venv (`pip install jupyterlab`, depois `jupyter lab`).
- Execute os notebooks de 01 a 06 com o kernel `ssvep-venv`.

**Dataset:** Liu, B. et al. *BETA: A Large Benchmark Database Toward SSVEP-BCI Application*. Frontiers in Neuroscience, 2020. Download: [Figshare](https://figshare.com/articles/The_BETA_database/12264401).
