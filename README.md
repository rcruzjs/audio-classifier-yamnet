# Classificador de Áudio com YAMNet e MediaPipe

Este projeto utiliza o modelo de aprendizado de máquina **YAMNet** através da biblioteca **MediaPipe** da Google para analisar e classificar arquivos de áudio, identificando as principais classes de som presentes e suas respectivas contagens de ocorrência.

## 🚀 Funcionalidades
- Download automático do modelo YAMNet otimizado (`.tflite`).
- Suporte a múltiplos formatos de áudio (MP3, WAV, FLAC, etc.) utilizando a biblioteca `librosa` para o pré-processamento.
- Agrupamento inteligente para exibir apenas os tipos de som detectados no arquivo, ordenados do mais frequente para o menos frequente.

## 📋 Pré-requisitos e Instalação

Antes de executar o script, instale as dependências necessárias executando:

```bash
pip install mediapipe librosa numpy
```

## 🛠️ Como Usar

1. Abra o arquivo `audio_classifier.py` e configure o caminho correto do seu arquivo de áudio na variável `AUDIO_PATH`:
   ```python
   AUDIO_PATH = "caminho/para/seu/audio.mp3"
   ```

2. Execute o script Python:
   ```bash
   python audio_classifier.py
   ```

## 📊 Exemplo de Saída

```text
=== Categorias detectadas e frequência de ocorrência ===
- Music                          7292 vez(es)
- Disco                          202 vez(es)
- Speech                         89 vez(es)
- Pop music                      2 vez(es)
```

## 🧠 Sobre o Modelo YAMNet
O YAMNet é uma rede neural profunda capaz de identificar mais de 521 classes diferentes de eventos de áudio comuns do dia a dia (como fala, música, sons de animais, tráfego, entre outros).
