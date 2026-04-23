import pandas as pd
import numpy as np

# Veriyi yükleme

from sklearn.preprocessing import RobustScaler
df = pd.read_csv('creditcard.csv')

print("--- Veri Setinin Boyutu ---")
print(f"Satır Sayısı: {df.shape[0]}\nSütun Sayısı: {df.shape[1]}\n")

print("--- Eksik Veri Kontrolü ---")
print(f"Toplam Eksik Veri: {df.isnull().sum().max()}\n")

print("--- Sınıf Dağılımı (0: Normal, 1: Dolandırıcılık) ---")
print(df['Class'].value_counts())
print(f"\nDolandırıcılık Oranı: % {round(df['Class'].value_counts()[1]/len(df) * 100, 3)}")

# RobustScaler objesini oluşturuyoruz
rob_scaler = RobustScaler()

# Time ve Amount sütunlarını ölçeklendirip yeni sütunlar olarak ekliyoruz
df['scaled_amount'] = rob_scaler.fit_transform(df['Amount'].values.reshape(-1,1))
df['scaled_time'] = rob_scaler.fit_transform(df['Time'].values.reshape(-1,1))

# Eski ölçeklenmemiş sütunları siliyoruz
df.drop(['Time','Amount'], axis=1, inplace=True)

# Yeni sütunları veri setinin en başına alalım (daha düzenli dursun)
scaled_amount = df['scaled_amount']
scaled_time = df['scaled_time']
df.drop(['scaled_amount', 'scaled_time'], axis=1, inplace=True)
df.insert(0, 'scaled_amount', scaled_amount)
df.insert(1, 'scaled_time', scaled_time)

print("\n--- Ölçeklendirme Sonrası İlk 5 Satır ---")
print(df.head(5))

# Sınıfları ayırıyoruz
dolandiricilik_df = df[df['Class'] == 1]
normal_df = df[df['Class'] == 0]

# Normal işlemlerden 492 tane rastgele seçiyoruz
normal_df_secilen = normal_df.sample(n=492, random_state=42)

# İki veri setini alt alta birleştiriyoruz
yeni_df = pd.concat([normal_df_secilen, dolandiricilik_df])

# Satırları iyice karıştırıyoruz ki model ezberlemesin
yeni_df = yeni_df.sample(frac=1, random_state=42).reset_index(drop=True)

print("\n--- Yeni Dengeli Veri Setinin Sınıf Dağılımı ---")
print(yeni_df['Class'].value_counts())
print(f"\nYeni Veri Seti Satır Sayısı: {len(yeni_df)}")

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Özellikler (X) ve Hedef Değişken (y) ayrımı
X = yeni_df.drop('Class', axis=1) # Class sütunu hariç her şey
y = yeni_df['Class']              # Sadece Class sütunu (Tahmin edeceğimiz şey)

# Veriyi %80 Eğitim, %20 Test olacak şekilde bölüyoruz
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Lojistik Regresyon modelini çağırıyoruz
model = LogisticRegression(max_iter=1000) # max_iter: Öğrenme için maksimum deneme sayısı

# Modeli Eğitim verisiyle eğitiyoruz (Öğrenme aşaması)
model.fit(X_train, y_train)

# Eğitim bitti, şimdi Test verisiyle sınav yapıyoruz
y_pred = model.predict(X_test)

# Sınav sonuçlarını ekrana yazdırıyoruz
print("\n--- Model Performans Sonuçları ---")
print(f"Genel Doğruluk (Accuracy) Skoru: % {round(accuracy_score(y_test, y_pred) * 100, 2)}\n")

print("--- Sınıflandırma Raporu ---")
print(classification_report(y_test, y_pred))

print("--- Karmaşıklık Matrisi (Confusion Matrix) ---")
print(confusion_matrix(y_test, y_pred))

import seaborn as sns
import matplotlib.pyplot as plt

# Modelin veriden öğrendiği katsayıları (ağırlıkları) alıyoruz
katsayilar = model.coef_[0]

# Sütun isimleri ile katsayıları eşleştirip bir tablo (DataFrame) yapıyoruz
ozellik_onem_df = pd.DataFrame({'Ozellik': X_train.columns, 'Onem': katsayilar})

# En çok etki edenleri (pozitif veya negatif fark etmez) görmek için sıralıyoruz
ozellik_onem_df = ozellik_onem_df.sort_values(by='Onem', ascending=False)

# Görselleştirme aşaması
plt.figure(figsize=(10, 8))
sns.barplot(x='Onem', y='Ozellik', data=ozellik_onem_df, palette='coolwarm')
plt.title('Hangi Özellik Dolandırıcılığı Daha Çok Ele Veriyor?')
plt.xlabel('Etki Gücü (Katsayı)')
plt.ylabel('Müşteri/İşlem Özellikleri')
plt.grid(axis='x', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()