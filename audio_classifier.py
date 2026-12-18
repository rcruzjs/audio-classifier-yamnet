from pathlib import Path
from collections import Counter
import os
import urllib.request
import librosa
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import audio
from mediapipe.tasks.python.components import containers

MODEL_PATH = "yamnet.tflite"
AUDIO_PATH = "/content/drive/MyDrive/ContinentalGT180322.mp3"

# Baixa o modelo YAMNet se ele ainda não estiver presente no ambiente
if not os.path.exists(MODEL_PATH):
    print("Baixando o modelo YAMNet tflite...")
    url = "https://storage.googleapis.com/mediapipe-models/audio_classifier/yamnet/float32/1/yamnet.tflite"
    urllib.request.urlretrieve(url, MODEL_PATH)
    print("Download concluído!")


def classify_audio_file(
    audio_path: str | Path,
    model_path: str | Path = MODEL_PATH,
    max_results: int = 4,
    score_threshold: float = 0.2,
) -> None:
    wav_data, sample_rate = librosa.load(audio_path, sr=16000, mono=True)
    wav_data = np.ascontiguousarray(wav_data, dtype=np.float32)
    audio_clip = containers.AudioData.create_from_array(wav_data, sample_rate)

    base_options = python.BaseOptions(model_asset_path=str(model_path))
    options = audio.AudioClassifierOptions(
        base_options=base_options,
        max_results=max_results,
        score_threshold=score_threshold,
    )

    with audio.AudioClassifier.create_from_options(options) as classifier:
        results = classifier.classify(audio_clip)

    contador_categorias = Counter()

    for result in results:
        categories = result.classifications[0].categories
        for cat in categories:
            contador_categorias[cat.category_name] += 1

    print("\n=== Categorias detectadas e frequência de ocorrência ===")
    for categoria, contagem in contador_categorias.most_common():
        print(f"- {categoria:<30} {contagem} vez(es)")


if __name__ == "__main__":
    classify_audio_file(AUDIO_PATH)
