import os
import librosa
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split


class DEAMDataset(Dataset):
    def __init__(self, audio_dir, annotation_dir, target_sr=22050, duration=45, max_tracks=1802):
        self.audio_dir = audio_dir
        self.annotation_dir = annotation_dir
        self.target_sr = target_sr
        self.duration = duration
        # Загружаем полный датасет для максимальной точности
        all_songs = [os.path.splitext(f)[0] for f in os.listdir(audio_dir) if f.endswith('.mp3')]
        self.song_ids = all_songs[:max_tracks]

    def __len__(self):
        return len(self.song_ids)

    def _load_annotation_file(self, path):
        try:
            df = pd.read_csv(path)
            if df.shape[1] > 1:
                df_numeric = df.iloc[:, 1:].apply(pd.to_numeric, errors='coerce')
                return df_numeric
        except Exception:
            pass
        return None

    def __getitem__(self, idx):
        song_id = self.song_ids[idx]
        audio_path = os.path.join(self.audio_dir, f"{song_id}.mp3")

        # Загрузка аудио и извлечение признаков
        y, sr = librosa.load(audio_path, sr=self.target_sr, duration=self.duration)
        stft = librosa.stft(y, n_fft=2048, hop_length=512)
        mel_spec = librosa.feature.melspectrogram(S=np.abs(stft) ** 2, sr=sr, n_mels=128)
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

        # Нарезка на 5-секундные фреймы
        frames_per_sec = sr // 512
        segment_len = 5 * frames_per_sec

        segments = []
        for start in range(0, mel_spec_db.shape[1] - segment_len, segment_len):
            chunk = mel_spec_db[:, start:start + segment_len]
            segments.append(chunk)

        segments_tensor = torch.tensor(np.array(segments), dtype=torch.float32).unsqueeze(1)
        num_chunks = len(segments)

        # Загрузка Valence/Arousal разметки
        arousal_path = os.path.join(self.annotation_dir, 'arousal', f"{song_id}.csv")
        valence_path = os.path.join(self.annotation_dir, 'valence', f"{song_id}.csv")

        labels = []
        a_df = self._load_annotation_file(arousal_path)
        v_df = self._load_annotation_file(valence_path)

        if a_df is not None and v_df is not None:
            a_timeline = a_df.mean(axis=0, skipna=True).values
            v_timeline = v_df.mean(axis=0, skipna=True).values

            if len(a_timeline) == 0 or len(v_timeline) == 0:
                labels = [[0.0, 0.0] for _ in range(num_chunks)]
            else:
                a_chunks = np.array_split(a_timeline, num_chunks)
                v_chunks = np.array_split(v_timeline, num_chunks)

                for i in range(num_chunks):
                    mean_a = np.nanmean(a_chunks[i]) if len(a_chunks[i]) > 0 else 0.0
                    mean_v = np.nanmean(v_chunks[i]) if len(v_chunks[i]) > 0 else 0.0
                    labels.append([mean_v, mean_a])
        else:
            labels = [[0.0, 0.0] for _ in range(num_chunks)]

        labels_tensor = torch.tensor(labels, dtype=torch.float32)
        return segments_tensor, labels_tensor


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


AUDIO_PATH = "deam_raw/audio/DEAM_audio/MEMD_audio"
ANNOTATION_PATH = "deam_raw/annotations/DEAM_Annotations/annotations/annotations per each rater/dynamic (per second annotations)"

if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Используем устройство: {device}")

    full_dataset = DEAMDataset(audio_dir=AUDIO_PATH, annotation_dir=ANNOTATION_PATH, max_tracks=1802)
    total_tracks = len(full_dataset)
    print(f"Взято треков для финального обучения: {total_tracks}")

    if total_tracks > 0:
        train_size = int(0.8 * total_tracks)
        val_size = total_tracks - train_size
        train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

        train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)

        model = MusicEmotionCNN().to(device)
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        # 3 эпохи — идеальный баланс времени и защиты от переобучения
        NUM_EPOCHS = 3
        best_val_loss = float('inf')

        print("\n=== ЗАПУСК СВЕРХМАРАФОНА НА ПОЛНОМ ДАТАСЕТЕ ===")
        for epoch in range(NUM_EPOCHS):
            model.train()
            running_train_loss = 0.0
            for specs, targets in train_loader:
                specs = specs.squeeze(0).to(device)
                targets = targets.squeeze(0).to(device)

                optimizer.zero_grad()
                predictions = model(specs)
                loss = criterion(predictions, targets)
                loss.backward()
                optimizer.step()
                running_train_loss += loss.item()

            model.eval()
            running_val_loss = 0.0
            with torch.no_grad():
                for specs, targets in val_loader:
                    specs = specs.squeeze(0).to(device)
                    targets = targets.squeeze(0).to(device)
                    predictions = model(specs)
                    loss = criterion(predictions, targets)
                    running_val_loss += loss.item()

            epoch_train_loss = running_train_loss / len(train_loader)
            epoch_val_loss = running_val_loss / len(val_loader)

            print(
                f"Эпоха [{epoch + 1}/{NUM_EPOCHS}] -> Train Loss: {epoch_train_loss:.4f} | Val Loss: {epoch_val_loss:.4f}")

            if epoch_val_loss < best_val_loss:
                best_val_loss = epoch_val_loss
                torch.save(model.state_dict(), 'best_music_emotion_cnn.pth')
                print("  [ОК] Модель обновила рекорд точности. Веса перезаписаны!")

        print("\n=== ВСЕ ЭПОХИ ЗАВЕРШЕНЫ. МОДЕЛЬ МАКСИМАЛЬНО ОБУЧЕНА ===")