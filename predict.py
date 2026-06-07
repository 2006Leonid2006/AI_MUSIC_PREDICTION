import os
import librosa
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# 1. Точно такая же архитектура нейросети, как при обучении
class MusicEmotionCNN(nn.Module):
    def __init__(self):
        super(MusicEmotionCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)

        self.pool = nn.MaxPool2d(2, 2)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))

        self.fc1 = nn.Linear(64 * 4 * 4, 128)
        self.fc2 = nn.Linear(128, 2)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = self.adaptive_pool(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        return torch.tanh(self.fc2(x))


def process_custom_audio(audio_path, target_sr=22050, duration=45):
    """Загрузка трека и превращение его в тензор спектрограмм"""
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Файл не найден по пути: {audio_path}")

    print(f"-> Обработка файла: {os.path.basename(audio_path)}...")
    y, sr = librosa.load(audio_path, sr=target_sr, duration=duration)
    stft = librosa.stft(y, n_fft=2048, hop_length=512)
    mel_spec = librosa.feature.melspectrogram(S=np.abs(stft) ** 2, sr=sr, n_mels=128)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

    frames_per_sec = sr // 512
    segment_len = 5 * frames_per_sec

    segments = []
    for start in range(0, mel_spec_db.shape[1] - segment_len, segment_len):
        chunk = mel_spec_db[:, start:start + segment_len]
        segments.append(chunk)

    # Превращаем в тензор (Batch_size, Channels, Height, Width)
    segments_tensor = torch.tensor(np.array(segments), dtype=torch.float32).unsqueeze(1)
    return segments_tensor


def interpret_emotions(valence, arousal):
    """Интерпретация значений Valence и Arousal по модели Рассела"""
    # Определяем квадрант
    if valence >= 0 and arousal >= 0:
        return "ВЕСЁЛЫЙ /РАДОСТНЫЙ / ЭНЕРГИЧНЫЙ (Позитивный окрас, высокий темп)"
    elif valence < 0 and arousal >= 0:
        return "ТРЕВОЖНЫЙ / НАПРЯЖЕННЫЙ / АГРЕССИВНЫЙ (Негативный окрас, тяжелый ритм)"
    elif valence < 0 and arousal < 0:
        return "ГРУСТНЫЙ / ДЕПРЕССИВНЫЙ / МЕЛАНХОЛИЧНЫЙ (Негативный окрас, медленный темп)"
    else:
        return "СПОКОЙНЫЙ / РЕЛАКСИРУЮЩИЙ / МИРНЫЙ (Позитивный окрас, мягкий звук)"


if __name__ == "__main__":
    # Выбираем устройство (работает мгновенно даже на CPU)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    MODEL_PATH = 'best_music_emotion_cnn.pth'

    # 1. Укажи здесь путь к абсолютно ЛЮБОМУ своему MP3-файлу для теста!
    # Например, закинь песню в папку проекта и напиши её имя: "my_song.mp3"
    TEST_AUDIO_PATH = r"C:\Users\fifa1\PycharmProjects\PROJECT_DEYATELNOST\EXSTAZZ - TRI BOGATYRA.mp3"

    if not os.path.exists(MODEL_PATH):
        print(f"Ошибка! Не найден файл обученных весов: {MODEL_PATH}")
        print("Сначала запусти обучение main.py!")
    else:
        # 2. Инициализируем модель и накатываем сохраненные веса
        model = MusicEmotionCNN().to(device)
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model.eval()  # Режим предсказания (выключаем BatchNorm и Dropout)

        try:
            # 3. Готовим аудиофайл
            input_data = process_custom_audio(TEST_AUDIO_PATH)
            input_data = input_data.to(device)

            # 4. Прогоняем через нейросеть без расчета градиентов
            with torch.no_grad():
                predictions = model(input_data)

            # Находим среднее значение эмоций по всем 5-секундным фрагментам песни
            mean_predictions = predictions.mean(dim=0).cpu().numpy()
            v_pred, a_pred = mean_predictions[0], mean_predictions[1]

            # 5. Выводим красивый результат
            print("\n" + "=" * 50)
            print("АНАЛИЗ ЭМОЦИОНАЛЬНОЙ ОКРАСКИ МУЗЫКИ")
            print("=" * 50)
            print(f"Валентность (Valence - позитив): {v_pred:+.4f}  (Диапазон: от -1 до +1)")
            print(f"Активация   (Arousal - энергия): {a_pred:+.4f}  (Диапазон: от -1 до +1)")
            print("-" * 50)
            print(f"Вердикт нейросети: {interpret_emotions(v_pred, a_pred)}")
            print("=" * 50)

        except FileNotFoundError:
            print(f"\n[!] Замени в коде 'твой_трек.mp3' на реальное имя файла, который лежит у тебя на диске!")
        except Exception as e:
            print(f"\nПроизошла ошибка при анализе: {e}")